// Benchmark: the prompt speed of the GPU runner, and the exit of milestone 7 (design doc:
// Benchmark against other engines, Metrics; Milestones, milestone 7; ADR-031, ADR-032).
//
//   bench_prefill <model_dir> [--prompt-file FILE] [--tokens N] [--chunk N] [--runs N]
//                 [--cache-gb GB] [--modes mxfp4,baseline,token] [--kernels]
//
// The program tokenizes the prompt file as plain text, bench/prompts/p8192.txt by default,
// and takes its first --tokens tokens, 2048 by default, as one prompt. Each mode opens its own
// runner, one after the other, and reads the prompt --runs times from an empty KV cache,
// after one run that warms up. It prints the best and the median time, the tokens/s of the
// best run, and the GPU busy time of the best run.
//
//   mxfp4     prompt passes of up to --chunk tokens, the MXFP4 experts on TensorOps (ADR-031)
//   baseline  the same passes, with each expert dequantized to half weights first (ADR-032)
//   token     the prompt token by token, as on a GPU that cannot run a prompt pass
//
// The exit of milestone 7 asks that mxfp4 is faster than baseline on a 2,048-token prompt.
// --kernels adds the GPU time of each kind of step in one more pass of each mode, from a
// timestamp after each kernel. The timestamps make each kernel wait for the one before it,
// so the shares count, not the sum.
//
// When the cache holds every expert, the runner loads them all at open, so the timed runs
// read nothing from the SSD. Run it with the release build, on the power adapter.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <print>
#include <sstream>
#include <string>
#include <vector>

#include "args.hpp"
#include "core/file_io.hpp"
#include "metal/device.hpp"
#include "metal/foundation.hpp"
#include "model/gpt_oss/gpu_runner.hpp"
#include "tokenizer/bpe.hpp"

namespace {

using namespace macinfer;

struct Result {
    double best_s = 0;
    double median_s = 0;
    double busy_s = 0; // GPU busy time of the best run
};

// Reads the prompt runs + 1 times with one runner; the first run warms up.
Result measure(gpt_oss::GpuRunner& runner, std::span<const std::int32_t> prompt, int runs) {
    std::vector<std::pair<double, double>> times; // (seconds, GPU busy seconds)
    for (int r = 0; r <= runs; ++r) {
        runner.reset();
        const auto before = runner.queue_stats();
        const auto start = std::chrono::steady_clock::now();
        auto logits = runner.step(prompt);
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (!logits) {
            std::println(stderr, "error: {}", logits.error().describe());
            std::exit(1);
        }
        if (r > 0) {
            times.emplace_back(seconds, runner.queue_stats().gpu_busy_s - before.gpu_busy_s);
        }
    }
    std::ranges::sort(times);
    return {.best_s = times.front().first,
            .median_s = times[times.size() / 2].first,
            .busy_s = times.front().second};
}

// One more pass with a timestamp after each kernel, then the GPU time of each kind of step,
// largest first. A separate runner keeps the timestamps out of the timed runs.
void print_kernel_times(const metal::Device& device, const std::filesystem::path& model_dir,
                        std::span<const std::int32_t> prompt, std::int64_t chunk, bool baseline,
                        double cache_gb) {
    auto runner =
        gpt_oss::GpuRunner::open(device, model_dir,
                                 {.max_context = static_cast<std::int64_t>(prompt.size()) + 16,
                                  .expert_cache_bytes = static_cast<std::uint64_t>(cache_gb * 1e9),
                                  .kernel_times = true,
                                  .prefill_chunk = chunk,
                                  .prefill_baseline = baseline});
    if (!runner) {
        std::println(stderr, "error: {}", runner.error().describe());
        std::exit(1);
    }
    measure(**runner, prompt, 1); // a warm-up pass and a measured one
    std::vector<std::pair<std::string, double>> times((*runner)->kernel_times().begin(),
                                                      (*runner)->kernel_times().end());
    double total = 0;
    for (const auto& [label, seconds] : times) {
        total += seconds;
    }
    std::ranges::sort(times, std::greater{}, &std::pair<std::string, double>::second);
    std::println("  GPU time per kind of step, two passes with timestamps: {:.3f} s", total);
    for (const auto& [label, seconds] : times) {
        std::println("  {:<24} {:8.3f} s {:5.1f}%", label, seconds, 100.0 * seconds / total);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::println(stderr, "usage: bench_prefill <model_dir> [--prompt-file FILE] [--tokens N] "
                             "[--chunk N] [--runs N] [--cache-gb GB] [--modes "
                             "mxfp4,baseline,token] [--kernels]");
        return 2;
    }
    const std::filesystem::path model_dir = argv[1];
    std::filesystem::path prompt_file = "bench/prompts/p8192.txt";
    std::size_t tokens = 2048;
    std::int64_t chunk = gpt_oss::GpuRunnerOptions{}.prefill_chunk;
    int runs = 3;
    double cache_gb = 0;
    std::string modes = "mxfp4,baseline";
    bool kernels = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--prompt-file" && has_value) {
            prompt_file = argv[++i];
        } else if (arg == "--tokens" && has_value) {
            tokens = static_cast<std::size_t>(bench::parse_int(argv[++i], "--tokens"));
        } else if (arg == "--chunk" && has_value) {
            chunk = bench::parse_int(argv[++i], "--chunk");
        } else if (arg == "--runs" && has_value) {
            runs = static_cast<int>(bench::parse_int(argv[++i], "--runs"));
        } else if (arg == "--cache-gb" && has_value) {
            cache_gb = bench::parse_double(argv[++i], "--cache-gb");
        } else if (arg == "--modes" && has_value) {
            modes = argv[++i];
        } else if (arg == "--kernels") {
            kernels = true;
        } else {
            std::println(stderr, "error: unknown option {}", arg);
            return 2;
        }
    }
    if (tokens < 2 || runs < 1) {
        std::println(stderr, "error: --tokens must be at least 2 and --runs at least 1");
        return 2;
    }

    auto bpe = tokenizer::BpeTokenizer::load(model_dir / "tokenizer.json");
    auto text = read_text_file(prompt_file);
    if (!bpe || !text) {
        std::println(stderr, "error: {}", !bpe ? bpe.error().describe() : text.error().describe());
        return 1;
    }
    auto ids = bpe->encode(*text, /*allow_special=*/false);
    if (!ids) {
        std::println(stderr, "error: {}", ids.error().describe());
        return 1;
    }
    if (ids->size() < tokens) {
        std::println(stderr, "error: {} has {} tokens, fewer than {}", prompt_file.string(),
                     ids->size(), tokens);
        return 1;
    }
    const std::span<const std::int32_t> prompt(ids->data(), tokens);

    const metal::ScopedPool pool;
    auto device = metal::Device::create_default();
    if (!device) {
        std::println(stderr, "error: {}", device.error().describe());
        return 1;
    }
    std::println("device: {}; a prompt of {} tokens from {}, best and median of {} runs",
                 device->info().name, tokens, prompt_file.filename().string(), runs);
    std::vector<std::pair<std::string, double>> best;
    std::stringstream list(modes);
    for (std::string mode; std::getline(list, mode, ',');) {
        if (mode != "mxfp4" && mode != "baseline" && mode != "token") {
            std::println(stderr, "error: unknown mode {}", mode);
            return 2;
        }
        auto runner = gpt_oss::GpuRunner::open(
            *device, model_dir,
            {.max_context = static_cast<std::int64_t>(tokens) + 16,
             .expert_cache_bytes = static_cast<std::uint64_t>(cache_gb * 1e9),
             .prefill_chunk = mode == "token" ? 1 : chunk,
             .prefill_baseline = mode == "baseline"});
        if (!runner) {
            std::println(stderr, "error: {}", runner.error().describe());
            return 1;
        }
        if (mode != "token" && (*runner)->prefill_chunk() <= 1) {
            std::println(stderr, "error: this GPU or cache cannot run a prompt pass");
            return 1;
        }
        const auto r = measure(**runner, prompt, runs);
        std::println("{:<9} best {:7.3f} s ({:7.1f} tokens/s), median {:7.3f} s, GPU busy "
                     "{:7.3f} s, {}",
                     mode, r.best_s, static_cast<double>(tokens) / r.best_s, r.median_s, r.busy_s,
                     mode == "token"
                         ? std::string("token by token")
                         : std::format("passes of up to {} tokens", (*runner)->prefill_chunk()));
        best.emplace_back(mode, r.best_s);
        if (kernels) {
            print_kernel_times(*device, model_dir, prompt, mode == "token" ? 1 : chunk,
                               mode == "baseline", cache_gb);
        }
    }
    const auto find = [&](const std::string& mode) {
        const auto it = std::ranges::find(best, mode, &std::pair<std::string, double>::first);
        return it == best.end() ? 0.0 : it->second;
    };
    if (find("mxfp4") > 0 && find("baseline") > 0) {
        std::println("mxfp4 is {:.2f} times as fast as the dequantize-to-fp16 baseline",
                     find("baseline") / find("mxfp4"));
    }
    return 0;
}
