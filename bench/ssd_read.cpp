// SSD read speed through the engine's own reader (design doc: Day one, the SSD test; Expert
// streaming, "I/O path"; Risks, "SSD speed of the chosen capacity is unknown").
//
//   bench_ssd_read <file> [--block <bytes>] [--depth <n>] [--threads <n>] [--chunk <bytes>]
//                         [--sequential] [--seconds <s>] [--cache] [--cold]
//
// It reads blocks of one expert record (13,254,656 bytes for gpt-oss-20b by default) at
// random 16 KiB-aligned offsets, through experts::Reader with F_NOCACHE, and keeps --depth
// requests in flight. The result is the SSD bandwidth that the expert store can reach.
//
// Bytes that macOS still holds in its file cache come back at RAM speed, F_NOCACHE or not.
// --cold drops the file from the cache first and prints how much of it was cached (ADR-015).
// Without it, the number is cold only for a file that has not been read since the last drop.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <print>
#include <random>
#include <string>
#include <vector>

#include "args.hpp"
#include "core/file_io.hpp"
#include "experts/expert_file.hpp"
#include "experts/reader.hpp"

namespace {

std::uint64_t parse_size(const char* text, const char* flag) {
    return static_cast<std::uint64_t>(bench::parse_int(text, flag));
}

} // namespace

int main(int argc, char** argv) {
    using namespace macinfer;
    if (argc < 2) {
        std::println(stderr, "usage: bench_ssd_read <file> [--block <bytes>] [--depth <n>] "
                             "[--threads <n>] [--chunk <bytes>] [--sequential] [--seconds <s>] "
                             "[--cache] [--cold]");
        return 2;
    }
    const std::string path = argv[1];
    std::uint64_t block = 13'254'656;
    int depth = 4;
    experts::ReaderConfig config;
    bool sequential = false;
    bool cold = false;
    double seconds = 5.0;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--block" && has_value) {
            block = parse_size(argv[++i], "--block");
        } else if (arg == "--depth" && has_value) {
            depth = static_cast<int>(bench::parse_int(argv[++i], "--depth"));
        } else if (arg == "--threads" && has_value) {
            config.threads = static_cast<int>(bench::parse_int(argv[++i], "--threads"));
        } else if (arg == "--chunk" && has_value) {
            config.chunk_bytes = parse_size(argv[++i], "--chunk");
        } else if (arg == "--sequential") {
            sequential = true;
        } else if (arg == "--seconds" && has_value) {
            seconds = bench::parse_double(argv[++i], "--seconds");
        } else if (arg == "--cache") {
            config.no_cache = false;
        } else if (arg == "--cold") {
            cold = true;
        } else {
            std::println(stderr, "unknown argument {}", arg);
            return 2;
        }
    }

    auto size_check = File::open_read(path);
    if (!size_check) {
        std::println(stderr, "error: {}", size_check.error().describe());
        return 1;
    }
    const std::uint64_t file_size = size_check->size().value_or(0);
    if (block == 0 || depth < 1 || file_size < block) {
        std::println(stderr, "error: the file ({} bytes) must hold at least one block ({} bytes)",
                     file_size, block);
        return 1;
    }
    if (cold) {
        const auto before = cached_fraction(path);
        if (auto ok = drop_cached_pages(path); !ok) {
            std::println(stderr, "error: {}", ok.error().describe());
            return 1;
        }
        const auto after = cached_fraction(path);
        std::println("file cache: {:.1f}% of the file before the drop, {:.1f}% after",
                     100.0 * before.value_or(0), 100.0 * after.value_or(0));
    }
    auto reader = experts::Reader::open(path, config);
    if (!reader) {
        std::println(stderr, "error: {}", reader.error().describe());
        return 1;
    }

    // One page-aligned buffer per request in flight, like the slots of the pool.
    const auto slot = experts::align_up(block, experts::kRecordAlignment);
    auto* buffer = static_cast<std::byte*>(
        std::aligned_alloc(experts::kRecordAlignment,
                           static_cast<std::size_t>(slot) * static_cast<std::size_t>(depth)));

    // A fixed seed on purpose: two runs read the same offsets, so they compare fairly.
    std::mt19937_64 rng(1); // NOLINT(bugprone-random-generator-seed)
    const std::uint64_t positions = (file_size - block) / experts::kRecordAlignment + 1;
    std::uint64_t next_sequential = 0;
    auto next_offset = [&]() {
        if (sequential) {
            const auto offset = next_sequential;
            next_sequential = offset + block + block > file_size ? 0 : offset + block;
            return offset;
        }
        return (rng() % positions) * experts::kRecordAlignment;
    };

    std::mutex mutex;
    std::condition_variable done_cv;
    std::vector<int> free_buffers;
    free_buffers.reserve(static_cast<std::size_t>(depth));
    for (int i = 0; i < depth; ++i) {
        free_buffers.push_back(i);
    }
    std::atomic<bool> failed{false};
    std::uint64_t completed = 0;

    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + std::chrono::duration<double>(seconds);
    std::unique_lock lock(mutex);
    while (std::chrono::steady_clock::now() < deadline && !failed) {
        done_cv.wait(lock, [&] { return !free_buffers.empty(); });
        const int index = free_buffers.back();
        free_buffers.pop_back();
        const std::span<std::byte> target(buffer + static_cast<std::size_t>(index) * slot,
                                          static_cast<std::size_t>(block));
        lock.unlock();
        (*reader)->submit(next_offset(), target, [&, index](const Status& status) {
            {
                const std::scoped_lock done_lock(mutex);
                if (!status) {
                    failed = true;
                }
                completed += 1;
                free_buffers.push_back(index);
            }
            done_cv.notify_one();
        });
        lock.lock();
    }
    done_cv.wait(lock, [&] { return static_cast<int>(free_buffers.size()) == depth; });
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    lock.unlock();
    std::free(buffer);
    if (failed) {
        std::println(stderr, "error: a read failed");
        return 1;
    }

    const auto stats = (*reader)->stats();
    const double gbs = static_cast<double>(stats.bytes) / 1e9 / elapsed.count();
    std::println("{} reads of {} bytes ({}) in {:.2f} s: {:.2f} GB/s", completed, block,
                 sequential ? "sequential" : "random offsets", elapsed.count(), gbs);
    std::println("depth {}, {} reader threads, chunks of {} bytes, F_NOCACHE {}", depth,
                 config.threads, config.chunk_bytes, config.no_cache ? "on" : "off");
    std::println("one {}-byte expert every {:.2f} ms", block,
                 elapsed.count() * 1e3 / static_cast<double>(completed));
    return 0;
}
