// bench_memory_load: an app that keeps using its memory, as a video call does, to test the
// engine on a busy Mac (ADR-056; design doc: Expert streaming).
//
//   bench_memory_load <GB> [--period S] [--seconds N] [--gpu]
//
// It allocates <GB> of ordinary memory and fills it with random bytes. Then it writes to each
// of its pages, one full sweep every --period seconds (default 2). macOS can move these pages
// to the swap file, but each sweep needs them back, so the program shows how an active app
// competes with the engine for RAM. Random bytes matter: macOS first compresses pages in RAM,
// and a page of zeros compresses to almost nothing, so it never reaches the swap file. Video
// frames and other real data compress far less. After each sweep the program prints the
// sweep's time and the swap traffic of the whole Mac. It stops after --seconds (default:
// never), or at Ctrl-C.
//
// With --gpu, the memory is Metal buffers in a residency set instead, as the video frames and
// textures of a video call are. After each sweep a command buffer copies a few bytes out of
// each buffer, so Metal keeps the whole set resident. macOS cannot swap resident GPU memory,
// so it competes with the engine's own residency sets.
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <print>
#include <string>
#include <thread>
#include <vector>

#include "args.hpp"
#include "core/memory_stats.hpp"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/foundation.hpp"
#include "metal/residency.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::println(stderr, "usage: bench_memory_load <GB> [--period S] [--seconds N] [--gpu]");
        return 2;
    }
    const double gb = bench::parse_double(argv[1], "<GB>");
    double period = 2.0;
    double run_seconds = 0.0;
    bool gpu = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--period" && has_value) {
            period = bench::parse_double(argv[++i], "--period");
        } else if (arg == "--seconds" && has_value) {
            run_seconds = bench::parse_double(argv[++i], "--seconds");
        } else if (arg == "--gpu") {
            gpu = true;
        } else {
            std::println(stderr, "error: unknown argument \"{}\"", arg);
            return 2;
        }
    }
    auto first = macinfer::read_memory_counters();
    if (!first || gb <= 0 || period <= 0) {
        std::println(stderr, "error: {}",
                     first ? "<GB> and --period must be above 0" : first.error().message);
        return 2;
    }
    const std::uint64_t page = first->page_size;
    const auto bytes = static_cast<std::uint64_t>(gb * 1e9) / page * page;
    // The memory in pieces of at most 1 GB: Metal buffers have a size limit.
    constexpr std::uint64_t kPiece = std::uint64_t{1} << 30;
    std::vector<std::uint8_t*> pieces;
    std::vector<std::uint64_t> piece_bytes;
    std::optional<macinfer::metal::Device> device;
    std::optional<macinfer::metal::ResidencySet> residency;
    std::optional<macinfer::metal::CommandQueue> queue;
    std::vector<NS::SharedPtr<MTL::Buffer>> buffers;
    NS::SharedPtr<MTL::Buffer> scratch;
    void* mapped = nullptr;
    if (gpu) {
        auto created = macinfer::metal::Device::create_default();
        auto set = created ? macinfer::metal::ResidencySet::create(*created, "memory load")
                           : std::unexpected(created.error());
        auto q = created ? macinfer::metal::CommandQueue::create(*created, "memory load")
                         : std::unexpected(created.error());
        if (!created || !set || !q) {
            std::println(stderr, "error: no Metal device");
            return 1;
        }
        device.emplace(std::move(*created));
        residency.emplace(std::move(*set));
        queue.emplace(std::move(*q));
        for (std::uint64_t at = 0; at < bytes; at += kPiece) {
            const std::uint64_t size = std::min(kPiece, bytes - at);
            auto buffer = device->new_shared_buffer(static_cast<std::size_t>(size), "load");
            if (!buffer) {
                std::println(stderr, "error: {}", buffer.error().message);
                return 1;
            }
            residency->add(buffer->get());
            pieces.push_back(static_cast<std::uint8_t*>((*buffer)->contents()));
            piece_bytes.push_back(size);
            buffers.push_back(std::move(*buffer));
        }
        auto small = device->new_shared_buffer(16 * buffers.size(), "load scratch");
        if (!small) {
            std::println(stderr, "error: {}", small.error().message);
            return 1;
        }
        scratch = std::move(*small);
        residency->add(scratch.get());
        residency->commit();
        residency->request_residency();
        queue->add_residency_set(*residency);
    } else {
        // Anonymous memory, as an app's heap: macOS can compress it or swap it out.
        mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (mapped == MAP_FAILED) {
            std::println(stderr, "error: cannot map {:.2f} GB", static_cast<double>(bytes) / 1e9);
            return 1;
        }
        for (std::uint64_t at = 0; at < bytes; at += kPiece) {
            pieces.push_back(static_cast<std::uint8_t*>(mapped) + at);
            piece_bytes.push_back(std::min(kPiece, bytes - at));
        }
    }
    // xorshift64: fast, and its bytes do not compress.
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    const auto next = [&state] {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    for (std::size_t p = 0; p < pieces.size(); ++p) {
        auto* words = reinterpret_cast<std::uint64_t*>(pieces[p]);
        for (std::uint64_t i = 0; i < piece_bytes[p] / 8; ++i) {
            words[i] = next();
        }
    }
    std::println("{:.2f} GB of {}, one sweep every {:.1f} s", static_cast<double>(bytes) / 1e9,
                 gpu ? "resident Metal buffers" : "ordinary memory", period);
    std::println("{:>8} {:>9} {:>12} {:>13} {:>8} {:>9} {:>8}", "time s", "sweep s", "swap in MB/s",
                 "swap out MB/s", "free GB", "wired GB", "level");

    const auto start = Clock::now();
    auto last = *first;
    auto last_time = start;
    std::uint8_t value = 0;
    while (run_seconds <= 0 || seconds_since(start) < run_seconds) {
        const auto sweep_start = Clock::now();
        value += 1;
        // One write per page makes macOS bring the page back if it was swapped out.
        for (std::size_t p = 0; p < pieces.size(); ++p) {
            volatile std::uint8_t* data = pieces[p];
            for (std::uint64_t offset = 0; offset < piece_bytes[p]; offset += page) {
                data[offset] = static_cast<std::uint8_t>(value + offset / page);
            }
        }
        if (gpu) {
            // A command buffer that reads each buffer makes Metal keep the whole set resident.
            const macinfer::metal::ScopedPool autorelease;
            auto list = queue->begin("memory load");
            if (!list) {
                std::println(stderr, "error: {}", list.error().message);
                return 1;
            }
            for (std::size_t b = 0; b < buffers.size(); ++b) {
                list->compute()->copyFromBuffer(buffers[b].get(), 0, scratch.get(), 16 * b, 16);
            }
            (void)queue->wait(queue->submit(*list), std::chrono::seconds(60));
        }
        const double sweep = seconds_since(sweep_start);
        std::this_thread::sleep_until(sweep_start + std::chrono::duration<double>(period));

        const auto now = macinfer::read_memory_counters();
        if (!now) {
            std::println(stderr, "error: {}", now.error().message);
            return 1;
        }
        const double dt = seconds_since(last_time);
        last_time = Clock::now();
        const auto rate = [&](std::uint64_t pages) {
            return static_cast<double>(now->bytes(pages)) / 1e6 / dt;
        };
        std::println("{:>8.1f} {:>9.3f} {:>12.0f} {:>13.0f} {:>8.2f} {:>9.2f} {:>8}",
                     seconds_since(start), sweep, rate(now->swapins - last.swapins),
                     rate(now->swapouts - last.swapouts),
                     static_cast<double>(now->bytes(now->free_pages)) / 1e9,
                     static_cast<double>(now->bytes(now->wired_pages)) / 1e9, now->pressure_level);
        std::fflush(stdout); // a log file sees each line, also when a kill ends the program
        last = *now;
    }
    if (mapped != nullptr) {
        munmap(mapped, bytes);
    }
    return 0;
}
