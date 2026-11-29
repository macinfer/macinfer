// Benchmark: decode speed of the GPU runner, and where each token's time goes (design doc:
// Benchmark against other engines, Metrics; Profiling, "Counters in the engine";
// milestones 4 and 5).
//
//   bench_decode <model_dir> [--tokens N] [--cache-gb GB] [--bandwidth GB/s] [--ssd GB/s]
//                [--reader-threads N] [--chunk-mb MB] [--no-prefetch] [--prefetch-guesses N]
//                [--kernels] [--trace FILE] [--hand-offs]
//
// It reads one token, then generates N more greedily (default 128), one pass each. The
// command queue's log splits the time of each token in two parts:
//   GPU busy   the time of the kernels
//   GPU idle   the gaps between command buffers: the hand-offs to the CPU, and the
//              sampling between tokens
// The decode ceiling is the weight bytes of one token at the RAM bandwidth. Give the
// calibrated limit with --bandwidth (bench_calibrate_ram). Without it, the program uses
// Apple's figure for the chip.
//
// With a cache that cannot hold every expert, the run reads the misses from the SSD, as a
// real run with that cache does. Then the program also prints the misses, the SSD bytes and
// the expert wait per token, and the read speed of the SSD over the run. --ssd gives the SSD
// speed of the day-one run (bench/day_one.sh) for comparison. --reader-threads and
// --chunk-mb set the reader of the expert store: how many threads read, and in how large
// pieces each read goes.
//
// Such a run prefetches by default (ADR-026): at each hand-off it guesses the next layer's
// experts and starts their reads. --prefetch-guesses sets the guesses per layer, and
// --no-prefetch turns prefetch off. Without prefetch the decode waits for every read, so
// the program also prints the read speed during the waits.
//
// --kernels adds the GPU time of each kind of step, from a timestamp after each kernel. The
// timestamps slow the run, so the other numbers of that run are too low.
//
// --hand-offs keeps the hand-off to the CPU at each router when the cache holds every
// expert, instead of the resident fast path (ADR-023). Then the run measures the gated
// segments of ADR-021 with no SSD reads in between.
//
// --trace writes the routing of every token, the first one too, as `macinfer generate
// --trace` does (ADR-025). bench_cache_hit_rate can replay it with the run's cache size, to
// compare the replay's misses with the run's. Give it --warmup 1, because the counters of
// this program leave out the first token.
//
// Run it with the release build, on the power adapter, with other apps closed.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <format>
#include <print>
#include <string>
#include <vector>

#include "args.hpp"
#include "core/chip_specs.hpp"
#include "metal/device.hpp"
#include "metal/foundation.hpp"
#include "model/gpt_oss/gpu_runner.hpp"

int main(int argc, char** argv) {
    using namespace macinfer;
    if (argc < 2) {
        std::println(stderr, "usage: bench_decode <model_dir> [--tokens N] [--cache-gb GB] "
                             "[--bandwidth GB/s] [--ssd GB/s] [--reader-threads N] "
                             "[--chunk-mb MB] [--no-prefetch] [--prefetch-guesses N] "
                             "[--kernels] [--trace FILE] [--hand-offs]");
        return 2;
    }
    const std::string model_dir = argv[1];
    int tokens = 128;
    double cache_gb = 0;
    double bandwidth = 0;
    double ssd = 0;
    // The GPU runner's default reader, until --reader-threads or --chunk-mb change it.
    experts::ReaderConfig reader = gpt_oss::GpuRunnerOptions{}.reader;
    bool kernels = false;
    bool hand_offs = false;
    bool prefetch = true;
    int prefetch_guesses = 0;
    std::string trace;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--tokens" && has_value) {
            tokens = static_cast<int>(bench::parse_int(argv[++i], "--tokens"));
        } else if (arg == "--cache-gb" && has_value) {
            cache_gb = bench::parse_double(argv[++i], "--cache-gb");
        } else if (arg == "--bandwidth" && has_value) {
            bandwidth = bench::parse_double(argv[++i], "--bandwidth");
        } else if (arg == "--ssd" && has_value) {
            ssd = bench::parse_double(argv[++i], "--ssd");
        } else if (arg == "--reader-threads" && has_value) {
            reader.threads = static_cast<int>(bench::parse_int(argv[++i], "--reader-threads"));
        } else if (arg == "--chunk-mb" && has_value) {
            reader.chunk_bytes = static_cast<std::size_t>(
                bench::parse_double(argv[++i], "--chunk-mb") * 1024 * 1024);
        } else if (arg == "--no-prefetch") {
            prefetch = false;
        } else if (arg == "--prefetch-guesses" && has_value) {
            prefetch_guesses = static_cast<int>(bench::parse_int(argv[++i], "--prefetch-guesses"));
        } else if (arg == "--kernels") {
            kernels = true;
        } else if (arg == "--hand-offs") {
            hand_offs = true;
        } else if (arg == "--trace" && has_value) {
            trace = argv[++i];
        } else {
            std::println(stderr, "error: unknown option {}", arg);
            return 2;
        }
    }
    if (tokens < 1) {
        std::println(stderr, "error: --tokens must be at least 1");
        return 2;
    }

    const metal::ScopedPool pool;
    auto device = metal::Device::create_default();
    if (!device) {
        std::println(stderr, "error: {}", device.error().describe());
        return 1;
    }
    auto runner =
        gpt_oss::GpuRunner::open(*device, model_dir,
                                 {.max_context = tokens + 16,
                                  .expert_cache_bytes = static_cast<std::uint64_t>(cache_gb * 1e9),
                                  .resident = !hand_offs,
                                  .kernel_times = kernels,
                                  .reader = reader,
                                  .prefetch = prefetch,
                                  .prefetch_guesses = prefetch_guesses,
                                  .trace = trace});
    if (!runner) {
        std::println(stderr, "error: {}", runner.error().describe());
        return 1;
    }
    auto& r = **runner;
    const auto info = device->info();
    if (bandwidth <= 0) {
        bandwidth = spec_ram_gb_per_s(info.name, info.gpu_cores).value_or(0);
    }

    // On the resident fast path, the runner loaded every expert at open, so the timed tokens
    // read nothing from the SSD. With --hand-offs the cache still holds every expert, and
    // preload() reads them all now for the same reason.
    if (hand_offs) {
        if (auto loaded = r.preload(); !loaded) {
            std::println(stderr, "error: --hand-offs needs a cache for every expert: {}",
                         loaded.error().describe());
            return 1;
        }
    }
    std::int32_t token = 1000;
    auto logits = r.step(std::span(&token, 1));
    if (!logits) {
        std::println(stderr, "error: {}", logits.error().describe());
        return 1;
    }
    const auto kernels_before = r.kernel_times();
    const auto guesses_before = r.prefetch_stats();
    const auto before = r.queue_stats();
    const auto times_before = r.segment_times();
    const auto experts_before = r.expert_stats();
    const auto start = std::chrono::steady_clock::now();
    for (int t = 0; t < tokens; ++t) {
        token = static_cast<std::int32_t>(std::ranges::max_element(*logits) - logits->begin());
        logits = r.step(std::span(&token, 1));
        if (!logits) {
            std::println(stderr, "error: {}", logits.error().describe());
            return 1;
        }
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto after = r.queue_stats();
    const auto times_after = r.segment_times();
    const auto experts_after = r.expert_stats();

    const double per_token_ms = 1000.0 * seconds / tokens;
    const double busy_ms = 1000.0 * (after.gpu_busy_s - before.gpu_busy_s) / tokens;
    const double idle_ms = 1000.0 * (after.gpu_idle_s - before.gpu_idle_s) / tokens;
    const double submits = static_cast<double>(after.submits - before.submits) / tokens;
    std::println("device: {}, {} GPU cores", info.name, info.gpu_cores);
    std::string path = "resident fast path: all experts loaded at open";
    if (hand_offs) {
        path = "hand-offs with every expert in RAM (--hand-offs)";
    } else if (!r.resident()) {
        path = r.prefetch_guesses() > 0
                   ? std::format("hand-offs: misses read from the SSD, {} guesses per layer "
                                 "prefetched",
                                 r.prefetch_guesses())
                   : "hand-offs: misses read from the SSD, no prefetch";
    }
    std::println("{:.2f} GB of expert cache, {} slots ({:.0f}% of the experts), {}",
                 static_cast<double>(r.expert_cache_bytes()) / 1e9, r.expert_slots(),
                 100.0 * static_cast<double>(r.expert_cache_bytes()) /
                     static_cast<double>(r.expert_total_bytes()),
                 path);
    std::println("decode: {} tokens, {:.1f} tokens/s, {:.2f} ms per token", tokens,
                 tokens / seconds, per_token_ms);
    std::println("GPU busy {:.2f} ms, idle {:.2f} ms per token, {:.0f} command buffers per "
                 "token, {:.1f} us idle per command buffer",
                 busy_ms, idle_ms, submits, 1000.0 * idle_ms / submits);
    // The SSD reads: of the misses, and of the guesses with prefetch.
    const auto read_bytes =
        static_cast<double>(experts_after.reader.bytes - experts_before.reader.bytes);
    if (read_bytes > 0) {
        const auto count = [&](std::uint64_t after_value, std::uint64_t before_value) {
            return static_cast<double>(after_value - before_value);
        };
        const double misses = count(experts_after.misses, experts_before.misses);
        const double lookups = misses + count(experts_after.hits, experts_before.hits);
        const double wait_s = experts_after.wait_seconds - experts_before.wait_seconds;
        const auto share = [&](double gbs) {
            return ssd > 0 ? std::format(", {:.0f}% of {:.1f} GB/s", 100.0 * gbs / ssd, ssd)
                           : std::string{};
        };
        const double run_gbs = read_bytes / seconds / 1e9;
        std::println("streaming: {:.2f} misses per token ({:.1f}% of the lookups), {:.3f} GB "
                     "from the SSD and {:.2f} ms of expert wait per token, the SSD read {:.2f} "
                     "GB/s over the run{}",
                     misses / tokens, 100.0 * misses / lookups, read_bytes / 1e9 / tokens,
                     1000.0 * wait_s / tokens, run_gbs, share(run_gbs));
        if (r.prefetch_guesses() > 0) {
            // The guesses: how many read, how many a step used, how many were wrong and
            // evicted unused, cancelled before their reads ran, or moved to the front.
            const auto guesses = r.prefetch_stats();
            const double reads = count(experts_after.prefetches, experts_before.prefetches);
            const double used = count(experts_after.prefetch_hits, experts_before.prefetch_hits);
            const double picked = count(guesses.picked, guesses_before.picked);
            const double correct = count(guesses.correct, guesses_before.correct);
            std::println(
                "prefetch: {} guesses per layer, {:.2f} guess reads per token ({:.0f}% used), "
                "per token {:.2f} evicted unused, {:.2f} cancelled, {:.2f} promoted; "
                "recall {:.1f}%",
                r.prefetch_guesses(), reads / tokens, reads > 0 ? 100.0 * used / reads : 0.0,
                count(experts_after.prefetch_waste, experts_before.prefetch_waste) / tokens,
                count(experts_after.prefetch_cancelled, experts_before.prefetch_cancelled) / tokens,
                count(experts_after.promotions, experts_before.promotions) / tokens,
                picked > 0 ? 100.0 * correct / picked : 0.0);
        } else {
            // Without prefetch the decode waits for every read, so the bytes divided by the
            // wait give the read speed that the decode gets (ADR-024).
            const double wait_gbs = read_bytes / wait_s / 1e9;
            std::println("reads at {:.2f} GB/s during the waits{}", wait_gbs, share(wait_gbs));
        }
    }
    // The idle time of one segment gap, in parts: the CPU encodes and submits the next
    // segment, the GPU starts it, ... the GPU ends it, the CPU wakes up and hands off.
    const auto segments = static_cast<double>(times_after.segments - times_before.segments);
    const auto us = [&](double after_s, double before_s) {
        return 1e6 * (after_s - before_s) / segments;
    };
    std::println("per segment: encode {:.1f} us, launch {:.1f} us, wake {:.1f} us, hand-off "
                 "{:.1f} us",
                 us(times_after.encode_s, times_before.encode_s),
                 us(times_after.launch_s, times_before.launch_s),
                 us(times_after.wake_s, times_before.wake_s),
                 us(times_after.handoff_s, times_before.handoff_s));
    if (bandwidth > 0) {
        // The weight bytes that one token reads, from the decode plan: the fixed weights,
        // the output head and the chosen experts of every layer. The KV cache is not
        // counted; at short contexts it is small.
        const auto bytes = static_cast<double>(r.plan().weight_bytes_per_token());
        std::println("ceiling at {:.1f} GB/s: {:.1f} tokens/s; this run reaches {:.0f}%, the "
                     "kernels alone {:.0f}% ({:.1f} GB/s while busy)",
                     bandwidth, bandwidth * 1e9 / bytes,
                     100.0 * (tokens / seconds) / (bandwidth * 1e9 / bytes),
                     100.0 * bytes / (busy_ms / 1000.0) / (bandwidth * 1e9),
                     bytes / (busy_ms / 1000.0) / 1e9);
    }
    if (kernels) {
        // GPU ms per token of each kind of step, largest first.
        std::vector<std::pair<double, std::string>> rows;
        double total = 0;
        for (const auto& [label, gpu_s] : r.kernel_times()) {
            const auto was = kernels_before.find(label);
            const double ms =
                1000.0 * (gpu_s - (was == kernels_before.end() ? 0.0 : was->second)) / tokens;
            rows.emplace_back(ms, label);
            total += ms;
        }
        std::ranges::sort(rows, std::greater<>());
        std::println("GPU time per token by kind of step (timestamps on: {:.2f} ms in all):",
                     total);
        for (const auto& [ms, label] : rows) {
            std::println("  {:<24} {:>7.3f} ms {:>5.1f}%", label, ms, 100.0 * ms / total);
        }
    }
    return 0;
}
