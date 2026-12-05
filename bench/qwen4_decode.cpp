// bench_qwen4_decode: the decode speed of Qwen4-35B-A3B on the GPU with streamed experts
// (milestone 11).
//
//   bench_qwen4_decode <model_dir> [--prompt N] [--tokens N] [--cache-gb GB] [--no-prefetch]
//                      [--guesses N] [--no-encode-ahead] [--gpu-may-sleep] [--parts] [--repeat N]
//                      [--prompt-pass [N]] [--prompt-float] [--fixed-cache]
//
// The model folder needs config.json and the repack in <model_dir>/macinfer. The prompt is
// the first --prompt tokens (default 64, at most 2,400) of
// tests/data/qwen4-35b-a3b-fp8/layers.safetensors, the start of docs/design.md, which
// make_qwen4_fixtures.py --real writes. The program reads the prompt one token at a time,
// then generates --tokens tokens (default 64) greedily, and reports the speed of the
// generated tokens and where their time went: the GPU's busy and idle time, the CPU's waits
// for the GPU and for expert reads, and the expert cache's misses. --cache-gb sets the expert
// cache (default 10; 0 takes the runner's default, which fills the GPU's working set).
//
// --no-prefetch turns the guessed reads off, --guesses N reads N guesses per layer instead of
// the runner's default, --no-encode-ahead turns encode ahead off, and --gpu-may-sleep sends no
// empty kernels during expert waits, for comparisons. With prefetch, the output also counts
// the guessed reads per token and how many the next layer used. --parts times the
// parts of each layer with GPU timestamps, which needs one command buffer at a time.
// --repeat N runs the whole measure N times in one process, so that a comparison sees the
// same Mac. --prompt-pass reads the prompt in prompt passes (of at most N tokens, default the
// runner's) instead of token by token, and --prompt-float runs the passes on float inputs. The
// program prints the time of the prompt either way. The memory watch gives cache blocks back
// to macOS when RAM is short, and the program prints each one; --fixed-cache turns it off. At the
// end, the program prints the generated ids' checksum: two builds that decode the same way give the
// same checksum.
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "args.hpp"
#include "core/safetensors.hpp"
#include "model/qwen4/gpu_runner.hpp"

using namespace macinfer;

namespace {

std::vector<std::int32_t> prompt_tokens(std::size_t count) {
    const auto path = std::filesystem::path(MACINFER_SOURCE_DIR) / "tests" / "data" /
                      "qwen4-35b-a3b-fp8" / "layers.safetensors";
    auto file = SafetensorsFile::open(path);
    if (!file) {
        std::println(stderr, "error: {}", file.error().describe());
        std::exit(1);
    }
    const TensorInfo* tensor = file->find("tokens");
    auto bytes = tensor != nullptr ? file->read_all(*tensor) : decltype(file->read_all(*tensor)){};
    if (tensor == nullptr || !bytes) {
        std::println(stderr, "error: {} has no tokens", path.string());
        std::exit(1);
    }
    std::vector<std::int32_t> tokens(bytes->size() / 4);
    std::memcpy(tokens.data(), bytes->data(), bytes->size());
    tokens.resize(std::min(tokens.size(), count));
    return tokens;
}

std::int32_t argmax(std::span<const float> logits) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return static_cast<std::int32_t>(best);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::println(stderr, "usage: bench_qwen4_decode <model_dir> [--prompt N] [--tokens N] "
                             "[--cache-gb GB] [--no-prefetch] [--guesses N] [--no-encode-ahead] "
                             "[--gpu-may-sleep] "
                             "[--parts] "
                             "[--repeat N]");
        return 2;
    }
    const std::filesystem::path model_dir = argv[1];
    std::size_t prompt = 64;
    int tokens = 64;
    double cache_gb = 10.0;
    int repeat = 1;
    bool use_passes = false;
    qwen4::GpuRunnerOptions options;
    options.max_context = 4096;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&](const char* flag) {
            if (i + 1 >= argc) {
                std::println(stderr, "error: {} needs a value", flag);
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--prompt") {
            prompt = static_cast<std::size_t>(bench::parse_int(value("--prompt"), "--prompt"));
        } else if (arg == "--tokens") {
            tokens = static_cast<int>(bench::parse_int(value("--tokens"), "--tokens"));
        } else if (arg == "--cache-gb") {
            cache_gb = bench::parse_double(value("--cache-gb"), "--cache-gb");
        } else if (arg == "--repeat") {
            repeat = static_cast<int>(bench::parse_int(value("--repeat"), "--repeat"));
        } else if (arg == "--no-prefetch") {
            options.prefetch = false;
        } else if (arg == "--guesses") {
            options.prefetch = true;
            options.prefetch_guesses =
                static_cast<int>(bench::parse_int(value("--guesses"), "--guesses"));
        } else if (arg == "--no-encode-ahead") {
            options.encode_ahead = false;
        } else if (arg == "--gpu-may-sleep") {
            options.keep_gpu_awake = false;
        } else if (arg == "--parts") {
            options.profile_parts = true;
        } else if (arg == "--prompt-pass") {
            use_passes = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                options.prompt_pass_tokens =
                    static_cast<int>(bench::parse_int(value("--prompt-pass"), "--prompt-pass"));
            }
        } else if (arg == "--prompt-float") {
            options.prompt_float_inputs = true;
        } else if (arg == "--fixed-cache") {
            options.shrink_cache = false;
        } else {
            std::println(stderr, "error: unknown argument {}", arg);
            return 2;
        }
    }
    options.cache_bytes = static_cast<std::uint64_t>(cache_gb * 1e9);
    const auto prompt_ids = prompt_tokens(prompt);

    auto runner = qwen4::GpuRunner::open(model_dir, options);
    if (!runner) {
        std::println(stderr, "error: {}", runner.error().describe());
        return 1;
    }
    qwen4::GpuRunner& r = **runner;
    std::println("fixed weights {:.2f} GB, expert cache {:.2f} GB, prefetch {}, encode ahead {}",
                 static_cast<double>(r.fixed_bytes()) / 1e9,
                 static_cast<double>(r.cache_bytes()) / 1e9, options.prefetch ? "on" : "off",
                 options.encode_ahead && !options.profile_parts ? "on" : "off");

    std::uint64_t checksum = 14695981039346656037ULL;
    for (int run = 0; run < repeat; ++run) {
        r.reset();
        std::int32_t token = 0;
        const auto prompt_start = std::chrono::steady_clock::now();
        const qwen4::PromptProfile before = r.prompt_profile();
        if (use_passes) {
            auto logits = r.prompt(prompt_ids);
            if (!logits) {
                std::println(stderr, "error: {}", logits.error().describe());
                return 1;
            }
            token = argmax(*logits);
        } else {
            for (const std::int32_t t : prompt_ids) {
                auto logits = r.decode(t);
                if (!logits) {
                    std::println(stderr, "error: {}", logits.error().describe());
                    return 1;
                }
                token = argmax(*logits);
            }
        }
        const double prompt_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - prompt_start).count();
        const qwen4::PromptProfile after = r.prompt_profile();
        std::println("run {}: prompt of {} tokens in {:.2f} s ({:.1f} tokens/s){}", run + 1,
                     prompt_ids.size(), prompt_seconds,
                     static_cast<double>(prompt_ids.size()) / prompt_seconds,
                     use_passes
                         ? std::format(", {} passes, CPU {:.2f} s reading rows, waits {:.2f} s "
                                       "for layers, {:.2f} s for chunks, {:.2f} s in prefetch, GPU "
                                       "{:.2f} s in layers and {:.2f} s in {} expert chunks, "
                                       "{:.2f} s waiting for experts, launches {:.2f} s, {:.2f} GB "
                                       "lent, first token {}",
                                       after.passes - before.passes,
                                       after.prepare_seconds - before.prepare_seconds,
                                       after.layer_wait_seconds - before.layer_wait_seconds,
                                       after.chunk_wait_seconds - before.chunk_wait_seconds,
                                       after.prefetch_seconds - before.prefetch_seconds,
                                       after.layer_gpu_seconds - before.layer_gpu_seconds,
                                       after.expert_gpu_seconds - before.expert_gpu_seconds,
                                       after.chunks - before.chunks,
                                       after.expert_wait_seconds - before.expert_wait_seconds,
                                       after.launch_seconds - before.launch_seconds,
                                       static_cast<double>(after.lent_bytes) / 1e9, token)
                         : std::format(", token by token, first token {}", token));
        r.reset_profile();
        const experts::StoreStats store_before = r.store_stats();
        const auto start = std::chrono::steady_clock::now();
        std::vector<std::int32_t> generated;
        for (int i = 0; i < tokens; ++i) {
            generated.push_back(token);
            auto logits = r.decode(token);
            if (!logits) {
                std::println(stderr, "error: {}", logits.error().describe());
                return 1;
            }
            token = argmax(*logits);
        }
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const qwen4::DecodeProfile p = r.profile();
        const double ms = 1000.0 / static_cast<double>(p.tokens);
        std::println("run {}: {:.2f} tokens/s after a {}-token prompt; per token: GPU busy {:.1f} "
                     "ms, idle {:.1f} ms; CPU waits for the GPU {:.1f} ms, for experts {:.1f} "
                     "ms; {:.1f} expert misses, {:.1f} empty kernels, launches {:.1f} ms, cache "
                     "{:.2f} GB",
                     run + 1, tokens / seconds, prompt_ids.size(), p.gpu_busy_seconds * ms,
                     p.gpu_idle_seconds * ms, p.gpu_wait_seconds * ms, p.expert_wait_seconds * ms,
                     static_cast<double>(p.expert_misses) / static_cast<double>(p.tokens),
                     static_cast<double>(p.awake_pings) / static_cast<double>(p.tokens),
                     p.launch_seconds * ms, static_cast<double>(r.cache_bytes()) / 1e9);
        for (const experts::CacheShrink& shrink : r.take_cache_shrinks()) {
            std::println("  the cache gave {:.2f} GB back at position {}{} and holds {:.2f} GB: "
                         "launch waits {:.0f}% of the time, {:.0f} MB of swap reads",
                         static_cast<double>(shrink.bytes) / 1e9, shrink.position,
                         shrink.prompt ? " (prompt)" : "",
                         static_cast<double>(shrink.cache_bytes) / 1e9, 100.0 * shrink.launch_share,
                         static_cast<double>(shrink.swapin_bytes) / 1e6);
        }
        if (options.prefetch) {
            const experts::StoreStats now = r.store_stats();
            const double n = static_cast<double>(p.tokens);
            std::println(
                "  per token: {:.1f} guessed reads, {:.1f} used, {:.1f} evicted unused, "
                "{:.1f} dropped before reading",
                static_cast<double>(now.prefetches - store_before.prefetches) / n,
                static_cast<double>(now.prefetch_hits - store_before.prefetch_hits) / n,
                static_cast<double>(now.prefetch_waste - store_before.prefetch_waste) / n,
                static_cast<double>(now.prefetch_cancelled - store_before.prefetch_cancelled) / n);
        }
        if (options.profile_parts) {
            std::print("  GPU ms per token:");
            for (std::size_t i = 0; i < p.part_seconds.size(); ++i) {
                std::print(" {} {:.2f}", qwen4::part_name(static_cast<qwen4::DecodePart>(i)),
                           p.part_seconds[i] * ms);
            }
            std::println("");
        }
        if (run == 0) {
            for (const std::int32_t id : generated) {
                checksum = (checksum ^ static_cast<std::uint32_t>(id)) * 1099511628211ULL;
            }
        }
    }
    std::println("checksum: {:016x}", checksum);
    return 0;
}
