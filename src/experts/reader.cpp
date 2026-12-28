#include "experts/reader.hpp"

#include <chrono>

namespace macinfer::experts {

struct Reader::Request {
    RequestId id = 0;
    Done done;
    std::atomic<std::size_t> remaining{0};
    std::mutex error_mutex;
    Status status; // the first error of any chunk
};

Result<std::unique_ptr<Reader>> Reader::open(const std::filesystem::path& path,
                                             ReaderConfig config) {
    if (config.threads < 1) {
        return fail(ErrorCode::InvalidArgument, "the reader needs at least one thread");
    }
    auto file = File::open_read(path);
    if (!file) {
        return forward_error(file);
    }
    if (auto status = file->set_no_cache(config.no_cache); !status) {
        return forward_error(status);
    }
    if (auto status = file->set_read_ahead(false); !status) {
        return forward_error(status);
    }
    std::unique_ptr<Reader> reader(new Reader(std::move(*file), config));
    for (int i = 0; i < config.threads; ++i) {
        reader->threads_.emplace_back(
            [raw = reader.get()](const std::stop_token& stop) { raw->run(stop); });
    }
    return reader;
}

Reader::~Reader() {
    for (auto& thread : threads_) {
        thread.request_stop();
    }
    ready_.notify_all();
    threads_.clear(); // jthread joins in its destructor
}

Reader::RequestId Reader::submit(std::uint64_t offset, std::span<std::byte> target, Done done,
                                 ReadPriority priority) {
    auto request = std::make_shared<Request>();
    request->done = std::move(done);
    const std::size_t chunk = config_.chunk_bytes == 0 ? target.size() : config_.chunk_bytes;
    std::vector<Chunk> chunks;
    // An empty request still becomes one (empty) chunk. Its callback must run on a reader
    // thread like every other: the caller may hold a lock that the callback takes.
    std::size_t start = 0;
    do {
        const std::size_t size = std::min(chunk, target.size() - start);
        chunks.push_back(Chunk{request, offset + start, target.subspan(start, size)});
        start += size;
    } while (start < target.size());
    request->remaining = chunks.size();
    const std::size_t count = chunks.size();
    RequestId id = 0;
    {
        const std::scoped_lock lock(mutex_);
        id = next_id_++;
        request->id = id;
        stats_.requests += 1;
        auto& queue = priority == ReadPriority::Demand ? demand_ : prefetch_;
        for (auto& c : chunks) {
            queue.push_back(std::move(c));
        }
    }
    if (count == 1) {
        ready_.notify_one();
    } else {
        ready_.notify_all();
    }
    return id;
}

bool Reader::promote(RequestId id) {
    bool moved = false;
    {
        const std::scoped_lock lock(mutex_);
        // Stable: the chunks keep their order, and the other prefetches keep theirs.
        std::size_t write = 0;
        for (std::size_t read = 0; read < prefetch_.size(); ++read) {
            if (prefetch_[read].request->id == id) {
                demand_.push_back(std::move(prefetch_[read]));
                moved = true;
            } else {
                if (write != read) {
                    prefetch_[write] = std::move(prefetch_[read]);
                }
                ++write;
            }
        }
        prefetch_.erase(prefetch_.begin() + static_cast<std::ptrdiff_t>(write), prefetch_.end());
        stats_.promoted += moved ? 1 : 0;
    }
    return moved;
}

bool Reader::cancel(RequestId id) {
    const std::scoped_lock lock(mutex_);
    std::size_t queued = 0;
    std::shared_ptr<Request> request;
    for (const auto& chunk : prefetch_) {
        if (chunk.request->id == id) {
            ++queued;
            request = chunk.request;
        }
    }
    // remaining counts the chunks that have not finished. If one of them is not in the
    // queue, a thread is reading it into the target right now, and the target must stay.
    if (request == nullptr || queued != request->remaining.load()) {
        return false;
    }
    std::erase_if(prefetch_, [id](const Chunk& chunk) { return chunk.request->id == id; });
    stats_.cancelled += 1;
    return true;
}

void Reader::resume() {
    {
        const std::scoped_lock lock(mutex_);
        paused_ = false;
    }
    ready_.notify_all();
}

void Reader::run(const std::stop_token& stop) {
    while (true) {
        Chunk chunk;
        {
            std::unique_lock lock(mutex_);
            // Waits until there is work or the reader stops. Returns false on stop.
            if (!ready_.wait(lock, stop, [this] {
                    return !paused_ && (!demand_.empty() || !prefetch_.empty());
                })) {
                return;
            }
            // A demand chunk first, whenever one waits.
            auto& queue = demand_.empty() ? prefetch_ : demand_;
            chunk = std::move(queue.front());
            queue.pop_front();
        }
        const auto start = std::chrono::steady_clock::now();
        const Status status = file_.read_exact(chunk.offset, chunk.target);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        {
            const std::scoped_lock lock(mutex_);
            stats_.reads += 1;
            stats_.bytes += chunk.target.size();
            stats_.read_seconds += elapsed.count();
        }
        finish_chunk(chunk, status);
    }
}

void Reader::finish_chunk(const Chunk& chunk, const Status& status) {
    Request& request = *chunk.request;
    if (!status) {
        const std::scoped_lock lock(request.error_mutex);
        if (request.status) {
            request.status = status;
        }
    }
    // The thread that finishes the last chunk runs the callback.
    if (request.remaining.fetch_sub(1) == 1) {
        const std::scoped_lock lock(request.error_mutex);
        request.done(request.status);
    }
}

ReaderStats Reader::stats() const {
    const std::scoped_lock lock(mutex_);
    return stats_;
}

} // namespace macinfer::experts
