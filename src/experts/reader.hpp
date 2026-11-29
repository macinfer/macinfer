// Reader threads (design doc: Expert streaming, "I/O path", plan A).
//
// A few threads take read requests from a queue and run pread straight into the target
// memory, with F_NOCACHE so macOS keeps no second copy. An SSD reaches its full speed only
// with several reads in flight at once, which one thread with blocking reads cannot give.
// So each request is cut into chunks, and the threads read the chunks in parallel.
// The request's callback runs once, after its last chunk.
//
// Two priorities. A demand read is one that a step waits for; a prefetch read is a guess.
// Each has its own queue, and a thread takes a demand chunk whenever one is waiting, so a
// demand read never waits behind guesses that have not started. promote() moves a queued
// prefetch into the demand queue once a step needs it. (With one queue, decode on the
// M1 Pro was 30% slower with prefetch than without: bench/README.md, "CPU runner".)
// cancel() drops a queued prefetch that turned out wrong, so that its SSD time goes to
// reads that a step needs (ADR-008).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stop_token>
#include <thread>
#include <vector>

#include "core/error.hpp"
#include "core/file_io.hpp"

namespace macinfer::experts {

struct ReaderConfig {
    int threads = 4;
    std::size_t chunk_bytes = std::size_t{4} * 1024 * 1024; // 0 means one read per request
    bool no_cache = true;                                   // F_NOCACHE
    bool start_paused = false; // threads wait for resume(); for tests that need an order
};

struct ReaderStats {
    std::uint64_t requests = 0;
    std::uint64_t reads = 0; // pread calls, one per chunk
    std::uint64_t bytes = 0;
    double read_seconds = 0;     // summed over threads, so it can exceed wall time
    std::uint64_t promoted = 0;  // prefetch requests moved to the demand queue
    std::uint64_t cancelled = 0; // prefetch requests dropped before their reads ran
};

enum class ReadPriority { Demand, Prefetch };

class Reader {
public:
    using Done = std::function<void(const Status&)>;
    using RequestId = std::uint64_t;

    static Result<std::unique_ptr<Reader>> open(const std::filesystem::path& path,
                                                ReaderConfig config = {});
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    // Reads target.size() bytes at offset into target. done runs on a reader thread.
    // The caller keeps target alive until done runs.
    RequestId submit(std::uint64_t offset, std::span<std::byte> target, Done done,
                     ReadPriority priority = ReadPriority::Demand);

    // Moves the chunks of a prefetch request that have not started to the end of the demand
    // queue. Returns false when none was waiting: the request is running, done, or unknown.
    bool promote(RequestId id);

    // Drops a prefetch request when none of its chunks is running: every chunk that has not
    // finished still waits in the prefetch queue. Its callback then never runs, and the
    // caller may reuse the target memory at once. Returns false, and changes nothing, when
    // a chunk is running, the request is a demand read, or it is done or unknown.
    bool cancel(RequestId id);

    // Lets the threads start, after ReaderConfig::start_paused.
    void resume();

    ReaderStats stats() const;
    const ReaderConfig& config() const { return config_; }

private:
    struct Request; // one submit: shared by its chunks
    struct Chunk {
        std::shared_ptr<Request> request;
        std::uint64_t offset = 0;
        std::span<std::byte> target;
    };

    Reader(File file, ReaderConfig config)
        : file_(std::move(file)), config_(config), paused_(config.start_paused) {}
    void run(const std::stop_token& stop);
    void finish_chunk(const Chunk& chunk, const Status& status);

    File file_;
    ReaderConfig config_;
    mutable std::mutex mutex_;
    std::condition_variable_any ready_;
    std::deque<Chunk> demand_;
    std::deque<Chunk> prefetch_;
    bool paused_ = false;
    RequestId next_id_ = 1;
    ReaderStats stats_;
    std::vector<std::jthread> threads_; // last member: the threads stop and join first
};

} // namespace macinfer::experts
