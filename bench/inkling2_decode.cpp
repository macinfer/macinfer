// bench_inkling2_decode: the decode speed of Inkling-2-Mini on the GPU with streamed experts
// (milestone 10).
//
//   bench_inkling2_decode <model_dir> [--prompt N] [--tokens N] [--cache-gb GB]
//                         [--no-encode-ahead] [--gpu-may-sleep] [--no-warm-up]
//                         [--fixed-cache] [--cache-block-gb GB] [--no-prefetch]
//                         [--prefetch-guesses N] [--prompt-pass N] [--prompt-min N]
//                         [--prompt-float] [--one-slot-size] [--prompt-file PATH]
//                         [--time-attention] [--no-split-attention] [--attention-chunks N]
//
// The model folder needs config.json and the repack in <model_dir>/macinfer. The prompt is
// the first --prompt tokens (default 64, at most 1,304) of
// tests/data/inkling-2-mini/layers.safetensors, a part of docs/design.md. The program reads
// the prompt one token per pass, then generates --tokens tokens (default 64) greedily, and
// reports both parts. --cache-gb sets the expert cache (default 4, and 0 takes the
// runner's default, which fills the GPU's working set).
//
// For the generated tokens it also prints where the time went: the GPU's busy time, its
// idle time between a token's command buffers, the CPU's hand-offs, and the expert waits
// inside them. --no-encode-ahead encodes each command buffer after the hand-off instead of
// before it, and --gpu-may-sleep sends no empty kernels during the expert waits, for
// comparisons.
//
// A timeline prints every 32 generated tokens: the speed, the GPU's launch waits, macOS's
// swap reads and the cache's size. So a run on a busy Mac shows when it was slow and why
// (ADR-056). When RAM is short, the cache gives blocks back to macOS, and the program prints
// each shrink, also those between the layer runs of a prompt pass (ADR-078). For the prompt,
// it prints the passes' launch waits and macOS's swap reads. --fixed-cache keeps the cache's
// size, and --cache-block-gb sets the size of its blocks. At the end, the program prints the
// generated ids and their checksum. Two builds that decode the same way give the same checksum.
//
// Prefetch guesses the next run's experts and reads them early. The program prints how many
// of the real choices the guesses found, and how many guessed reads no step used.
// --no-prefetch turns it off, and --prefetch-guesses sets the guesses per run.
//
// The prompt goes in passes of up to --prompt-pass tokens (default 2,048, ADR-074), and 1
// reads it token by token. A piece shorter than --prompt-min tokens goes token by token.
// --prompt-float runs the passes' products on float inputs. For the passes, the program prints
// where their time went. --tokens 0 stops after the prompt.
//
// The runner keeps the NVFP4 and the MXFP8 experts in two stores, each with slots of its own
// record size (ADR-076). --one-slot-size keeps all experts in one store whose slots have the
// larger size, for comparisons. The load line prints each store.
//
// Long contexts. --prompt-file reads the prompt from a text file instead. The model folder's
// tokenizer.json turns the text into tokens, and the program keeps the first --prompt of
// them. So a run can start decoding at 31K positions. --time-attention writes GPU timestamps
// around the attention kernel of each run. Then the program splits the GPU time of a
// generated token into the command buffers of the global runs and of the window runs.
// It also gives the attention kernel's part of each. --no-split-attention runs the attention
// of decode with one threadgroup per query head instead of split over the positions
// (ADR-079), for comparisons. --attention-chunks sets the most chunks per key head.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "args.hpp"
#include "core/memory_stats.hpp"
#include "core/safetensors.hpp"
#include "model/inkling2/config.hpp"
#include "model/inkling2/gpu_runner.hpp"
#include "tokenizer/bpe.hpp"

namespace {

constexpr const char* kUsage =
    "usage: bench_inkling2_decode <model_dir> [--prompt N] [--tokens N] [--cache-gb GB] "
    "[--no-encode-ahead] [--gpu-may-sleep] [--no-warm-up] [--fixed-cache] [--cache-block-gb GB] "
    "[--no-prefetch] [--prefetch-guesses N] [--prompt-pass N] [--prompt-min N] [--prompt-float] "
    "[--one-slot-size] [--prompt-file PATH] [--time-attention] [--no-split-attention] "
    "[--attention-chunks N]";

// The flags after the model folder, with their defaults.
struct Flags {
    long long prompt = 64;   // --prompt N
    long long tokens = 64;   // --tokens N
    double cache_gb = 4;     // --cache-gb GB, 0 for the runner's default
    double block_gb = 0;     // --cache-block-gb GB, 0 for the runner's default
    std::string prompt_file; // --prompt-file PATH, empty for the test prompt
    // --no-encode-ahead, --gpu-may-sleep, --no-warm-up, --fixed-cache, --no-prefetch and
    // --one-slot-size turn off one option each. --prefetch-guesses N sets runner.prefetch_guesses.
    macinfer::inkling2::GpuRunnerOptions runner;
};

// Reads the flags. Each flag appears once in one of the two tables: a switch takes no value,
// and the other flags read the next argument. An unknown flag, a flag without its value, or a
// value out of range prints an error and gives nothing.
std::optional<Flags> parse_flags(std::span<char* const> args) {
    Flags flags;
    const std::map<std::string_view, std::function<void()>> switches{
        {"--no-encode-ahead", [&] { flags.runner.encode_ahead = false; }},
        {"--gpu-may-sleep", [&] { flags.runner.keep_gpu_awake = false; }},
        {"--no-warm-up", [&] { flags.runner.warm_up = false; }},
        {"--fixed-cache", [&] { flags.runner.shrink_cache = false; }},
        {"--no-prefetch", [&] { flags.runner.prefetch = false; }},
        {"--prompt-float", [&] { flags.runner.prompt_float_inputs = true; }},
        {"--one-slot-size", [&] { flags.runner.two_slot_sizes = false; }},
        {"--time-attention", [&] { flags.runner.time_attention = true; }},
        {"--no-split-attention", [&] { flags.runner.split_attention = false; }},
    };
    const std::map<std::string_view, std::function<void(const std::string&)>> with_value{
        {"--prompt", [&](const std::string& v) { flags.prompt = bench::parse_int(v, "--prompt"); }},
        {"--prompt-file", [&](const std::string& v) { flags.prompt_file = v; }},
        {"--attention-chunks",
         [&](const std::string& v) {
             flags.runner.attention_chunks =
                 static_cast<int>(bench::parse_int(v, "--attention-chunks"));
         }},
        {"--tokens", [&](const std::string& v) { flags.tokens = bench::parse_int(v, "--tokens"); }},
        {"--cache-gb",
         [&](const std::string& v) { flags.cache_gb = bench::parse_double(v, "--cache-gb"); }},
        {"--cache-block-gb",
         [&](const std::string& v) {
             flags.block_gb = bench::parse_double(v, "--cache-block-gb");
         }},
        {"--prefetch-guesses",
         [&](const std::string& v) {
             flags.runner.prefetch_guesses =
                 static_cast<int>(bench::parse_int(v, "--prefetch-guesses"));
         }},
        {"--prompt-min",
         [&](const std::string& v) {
             flags.runner.prompt_min_tokens = static_cast<int>(bench::parse_int(v, "--prompt-min"));
         }},
        {"--prompt-pass",
         [&](const std::string& v) {
             flags.runner.prompt_pass_tokens =
                 static_cast<int>(bench::parse_int(v, "--prompt-pass"));
         }},
    };

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view flag = args[i];
        if (const auto it = switches.find(flag); it != switches.end()) {
            it->second();
            continue;
        }
        const auto it = with_value.find(flag);
        if (it == with_value.end()) {
            std::println(stderr, "error: unknown argument {}\n{}", flag, kUsage);
            return std::nullopt;
        }
        if (i + 1 == args.size()) {
            std::println(stderr, "error: {} needs a value", flag);
            return std::nullopt;
        }
        i += 1;
        it->second(args[i]);
    }

    if (flags.prompt < 1 || flags.tokens < 0 || flags.cache_gb < 0 || flags.block_gb < 0 ||
        flags.runner.prefetch_guesses < 0 || flags.runner.prompt_pass_tokens < 1 ||
        flags.runner.attention_chunks < 0) {
        std::println(stderr, "error: needs --prompt >= 1, --tokens >= 0, --cache-gb >= 0, "
                             "--cache-block-gb >= 0, --prefetch-guesses >= 0, "
                             "--prompt-pass >= 1 and --attention-chunks >= 0");
        return std::nullopt;
    }
    return flags;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

int main(int argc, char** argv) {
    using namespace macinfer;
    if (argc < 2) {
        std::println(stderr, "{}", kUsage);
        return 2;
    }
    const std::filesystem::path model_dir = argv[1];
    auto flags = parse_flags(std::span(argv + 2, static_cast<std::size_t>(argc - 2)));
    if (!flags) {
        return 2;
    }
    long long prompt = flags->prompt;
    const long long tokens = flags->tokens;
    inkling2::GpuRunnerOptions options = flags->runner;
    options.expert_cache_bytes = static_cast<std::uint64_t>(flags->cache_gb * 1e9);
    options.cache_block_bytes = static_cast<std::uint64_t>(flags->block_gb * 1e9);
    options.max_context = prompt + tokens + 1;

    auto config = inkling2::Inkling2Config::load(model_dir / "config.json");
    if (!config) {
        std::println(stderr, "error: {}", config.error().describe());
        return 1;
    }
    std::vector<std::int32_t> ids;
    if (!flags->prompt_file.empty()) {
        auto tokenizer = tokenizer::BpeTokenizer::load(model_dir / "tokenizer.json");
        if (!tokenizer) {
            std::println(stderr, "error: {}", tokenizer.error().describe());
            return 1;
        }
        std::ifstream in(flags->prompt_file, std::ios::binary);
        if (!in) {
            std::println(stderr, "error: cannot read {}", flags->prompt_file);
            return 1;
        }
        const std::string text{std::istreambuf_iterator<char>(in), {}};
        auto encoded = tokenizer->encode(text, false);
        if (!encoded) {
            std::println(stderr, "error: {}", encoded.error().describe());
            return 1;
        }
        ids = std::move(*encoded);
        if (static_cast<long long>(ids.size()) < prompt) {
            std::println(stderr, "error: {} has {} tokens, fewer than --prompt {}",
                         flags->prompt_file, ids.size(), prompt);
            return 1;
        }
    } else {
        const auto ids_path = std::filesystem::path(MACINFER_SOURCE_DIR) / "tests" / "data" /
                              "inkling-2-mini" / "layers.safetensors";
        auto ids_file = SafetensorsFile::open(ids_path);
        if (!ids_file || ids_file->find("ids") == nullptr) {
            std::println(stderr, "error: no prompt ids in {}", ids_path.string());
            return 1;
        }
        auto bytes = ids_file->read_all(*ids_file->find("ids"));
        if (!bytes) {
            std::println(stderr, "error: {}", bytes.error().describe());
            return 1;
        }
        ids.resize(bytes->size() / 4);
        std::memcpy(ids.data(), bytes->data(), bytes->size());
    }
    prompt = std::min<long long>(prompt, static_cast<long long>(ids.size()));
    options.max_context = prompt + tokens + 1;
    ids.resize(static_cast<std::size_t>(prompt));

    auto start = std::chrono::steady_clock::now();
    auto runner = inkling2::GpuRunner::create(*config, model_dir / "macinfer", options);
    if (!runner) {
        std::println(stderr, "error: {}", runner.error().describe());
        return 1;
    }
    inkling2::GpuRunner& r = **runner;
    std::println("load: {:.2f} s; fixed weights {:.2f} GB, caches and buffers {:.2f} GB, expert "
                 "cache {:.2f} GB in {} slots",
                 seconds_since(start), static_cast<double>(r.fixed_bytes()) / 1e9,
                 static_cast<double>(r.state_bytes()) / 1e9,
                 static_cast<double>(r.expert_slot_bytes()) / 1e9, r.expert_slots());
    for (std::size_t i = 0; i < r.store_count(); ++i) {
        const auto& pool = r.store(i).pool();
        const auto layers = r.store(i).index().layers.size();
        std::uint64_t experts = 0;
        for (const auto& layer : r.store(i).index().layers) {
            experts += static_cast<std::uint64_t>(layer.num_experts);
        }
        std::println("  store {}: {} layers, {:.2f} GB in {} slots of {} bytes ({:.0f}% of its "
                     "experts), {} blocks of {} slots",
                     i, layers, static_cast<double>(pool.total_bytes()) / 1e9, pool.num_slots(),
                     pool.slot_size(),
                     100.0 * static_cast<double>(pool.num_slots()) / static_cast<double>(experts),
                     pool.buffer_count(), pool.slots_per_buffer());
    }

    // Each block that went back to macOS since the last call. During a prompt pass, the watch
    // sees each layer run as a token (ADR-078).
    const auto print_shrinks = [&] {
        for (const auto& shrink : r.take_cache_shrinks()) {
            std::println("cache shrink {} {} tokens: {:.2f} GB back to macOS, {:.2f} GB left; "
                         "launch waits {:.0f} ms per {}, {:.0f}% of the time, {:.0f} MB of swap "
                         "reads",
                         shrink.prompt ? "in a prompt pass after" : "at", shrink.position,
                         static_cast<double>(shrink.bytes) / 1e9,
                         static_cast<double>(shrink.cache_bytes) / 1e9, shrink.launch_seconds * 1e3,
                         shrink.prompt ? "layer run" : "token", 100.0 * shrink.launch_share,
                         static_cast<double>(shrink.swapin_bytes) / 1e6);
        }
    };

    const auto vocab = static_cast<std::size_t>(config->unpadded_vocab_size);
    std::vector<float> logits(vocab);
    const auto prompt_counters = read_memory_counters();
    start = std::chrono::steady_clock::now();
    if (auto done = (*runner)->prompt(ids, logits); !done) {
        std::println(stderr, "error: {}", done.error().describe());
        return 1;
    }
    const double prompt_seconds = seconds_since(start);
    const auto prompt_end_counters = read_memory_counters();
    const double prompt_swapin_mb =
        prompt_counters && prompt_end_counters
            ? static_cast<double>(prompt_end_counters->bytes(prompt_end_counters->swapins -
                                                             prompt_counters->swapins)) /
                  1e6
            : 0.0;
    const auto prompt_stats = r.expert_stats();
    const experts::PrefetchStats prompt_guesses =
        r.prefetch_stats().value_or(experts::PrefetchStats{});
    const auto& pp = (*runner)->prompt_profile();
    std::println("prompt: {} tokens in {:.2f} s, {:.2f} tokens/s, {} passes of {} tokens{}, {:.2f} "
                 "GB read from the SSD",
                 prompt, prompt_seconds, static_cast<double>(prompt) / prompt_seconds, pp.passes,
                 pp.tokens, flags->runner.prompt_float_inputs ? " (float inputs)" : "",
                 static_cast<double>(prompt_stats.reader.bytes) / 1e9);
    if (pp.passes > 0) {
        std::println(
            "  passes: GPU attention {:.2f} s, GPU experts {:.2f} s, expert waits {:.2f} s, "
            "chunk waits {:.2f} s, encoding {:.2f} s, launch waits {:.2f} s, buffers {:.2f} GB "
            "lent",
            pp.attention_gpu_seconds, pp.experts_gpu_seconds, pp.expert_wait_seconds,
            pp.chunk_wait_seconds, pp.encode_seconds, pp.launch_seconds,
            static_cast<double>(pp.lent_bytes) / 1e9);
    }
    std::println("  swap reads during the prompt: {:.0f} MB, cache after it {:.2f} GB",
                 prompt_swapin_mb, static_cast<double>(r.expert_cache_bytes()) / 1e9);
    print_shrinks();
    if (tokens == 0) {
        return 0;
    }

    (*runner)->reset_profile();
    std::vector<std::int32_t> generated;
    constexpr long long kTimelineTokens = 32;
    start = std::chrono::steady_clock::now();
    auto window_start = start;
    double window_launch = 0;
    auto window_counters = read_memory_counters();
    std::println("timeline per {} tokens:", kTimelineTokens);
    for (long long t = 0; t < tokens; ++t) {
        const auto next =
            static_cast<std::int32_t>(std::ranges::max_element(logits) - logits.begin());
        generated.push_back(next);
        if (auto done = (*runner)->forward(next, logits); !done) {
            std::println(stderr, "error: {}", done.error().describe());
            return 1;
        }
        if ((t + 1) % kTimelineTokens != 0 && t + 1 != tokens) {
            continue;
        }
        const auto now = std::chrono::steady_clock::now();
        const auto counters = read_memory_counters();
        const double count = static_cast<double>((t % kTimelineTokens) + 1);
        const double swapin_mb = counters && window_counters
                                     ? static_cast<double>(counters->bytes(
                                           counters->swapins - window_counters->swapins)) /
                                           1e6
                                     : 0.0;
        const double launch = (*runner)->profile().launch_seconds;
        std::println("  tokens {:>4} to {:>4}: {:5.2f} tokens/s, launch waits {:6.1f} ms per "
                     "token, swap reads {:6.0f} MB, cache {:.2f} GB",
                     t + 2 - static_cast<long long>(count), t + 1,
                     count / std::chrono::duration<double>(now - window_start).count(),
                     1e3 * (launch - window_launch) / count, swapin_mb,
                     static_cast<double>(r.expert_cache_bytes()) / 1e9);
        window_start = now;
        window_launch = launch;
        window_counters = counters;
    }
    const double decode_seconds = seconds_since(start);
    const auto stats = r.expert_stats();
    const auto guesses = r.prefetch_stats();
    const auto hits = stats.hits - prompt_stats.hits;
    const auto misses = stats.misses - prompt_stats.misses;
    const auto read = stats.reader.bytes - prompt_stats.reader.bytes;
    const double per_token = 1e3 / static_cast<double>(tokens);
    const auto& p = (*runner)->profile();
    std::println("decode: {} tokens in {:.2f} s, {:.2f} tokens/s", tokens, decode_seconds,
                 static_cast<double>(tokens) / decode_seconds);
    std::println("  experts: {} hits, {} misses ({:.1f}% missed), {:.0f} MB from the SSD per token",
                 hits, misses,
                 hits + misses > 0
                     ? 100.0 * static_cast<double>(misses) / static_cast<double>(hits + misses)
                     : 0.0,
                 static_cast<double>(read) / 1e6 / static_cast<double>(tokens));
    if (guesses) {
        // The decode's part of the counters: the guesses, how many of the real choices they
        // found, and what the store did with the guessed reads.
        const auto picked = guesses->picked - prompt_guesses.picked;
        const auto correct = guesses->correct - prompt_guesses.correct;
        std::println(
            "  prefetch: {:.1f} guesses per token, recall {:.1f}%; {:.1f} guessed reads, "
            "{:.1f} used, {:.1f} evicted unused, {:.1f} cancelled per token",
            static_cast<double>(guesses->guesses - prompt_guesses.guesses) /
                static_cast<double>(tokens),
            picked > 0 ? 100.0 * static_cast<double>(correct) / static_cast<double>(picked) : 0.0,
            static_cast<double>(stats.prefetches - prompt_stats.prefetches) /
                static_cast<double>(tokens),
            static_cast<double>(stats.prefetch_hits - prompt_stats.prefetch_hits) /
                static_cast<double>(tokens),
            static_cast<double>(stats.prefetch_waste - prompt_stats.prefetch_waste) /
                static_cast<double>(tokens),
            static_cast<double>(stats.prefetch_cancelled - prompt_stats.prefetch_cancelled) /
                static_cast<double>(tokens));
    }
    std::println("  per token: wall {:.2f} ms, GPU busy {:.2f} ms, GPU idle between command "
                 "buffers {:.2f} ms, hand-offs {:.2f} ms (expert waits {:.2f} ms), CPU wake-ups "
                 "{:.2f} ms, launches {:.2f} ms, encoding {:.2f} ms, {:.1f} command buffers, "
                 "{:.1f} wake-up kernels",
                 p.wall_seconds * per_token, p.gpu_busy_seconds * per_token,
                 p.gpu_idle_seconds * per_token, p.handoff_seconds * per_token,
                 p.expert_wait_seconds * per_token, p.wake_seconds * per_token,
                 p.launch_seconds * per_token, p.encode_seconds * per_token,
                 static_cast<double>(p.command_buffers) / static_cast<double>(tokens),
                 static_cast<double>(p.awake_pings) / static_cast<double>(tokens));
    {
        // Command buffer i < runs ends with the attention of run i, and it starts with the
        // experts of run i - 1. The last one holds the experts of the last run and the head.
        // The runs go in the order of a token: the layers before the loop, each pass of the
        // loop, and the layers after it.
        const inkling2::Inkling2Config& c = *config;
        std::vector<bool> global;
        const auto add = [&](int layer) {
            global.push_back(c.attention(layer) == inkling2::AttentionKind::Global);
        };
        for (int l = 0; l < c.loop.start; ++l) {
            add(l);
        }
        for (int pass = 0; pass < c.loop.passes; ++pass) {
            for (int l = c.loop.start; l < c.loop.end; ++l) {
                add(l);
            }
        }
        for (int l = c.loop.end; l < c.num_layers; ++l) {
            add(l);
        }
        const auto runs = global.size();
        double buffers[2] = {0, 0};
        double kernels[2] = {0, 0};
        int count[2] = {0, 0};
        for (std::size_t i = 0; i < runs; ++i) {
            const int kind = global[i] ? 1 : 0;
            count[kind] += 1;
            if (i < p.buffer_seconds.size()) {
                buffers[kind] += p.buffer_seconds[i];
            }
            if (i < p.run_attention_seconds.size()) {
                kernels[kind] += p.run_attention_seconds[i];
            }
        }
        const double last = runs < p.buffer_seconds.size() ? p.buffer_seconds[runs] : 0.0;
        std::println("  GPU per token: {} global runs' buffers {:.2f} ms (attention kernel {:.2f} "
                     "ms), {} window runs' buffers {:.2f} ms (attention kernel {:.2f} ms), last "
                     "buffer {:.2f} ms",
                     count[1], buffers[1] * per_token, kernels[1] * per_token, count[0],
                     buffers[0] * per_token, kernels[0] * per_token, last * per_token);
    }
    print_shrinks();
    std::println("expert cache at the end: {:.2f} GB{}",
                 static_cast<double>(r.expert_cache_bytes()) / 1e9,
                 flags->runner.shrink_cache ? "" : " (--fixed-cache)");
    // FNV-1a over the ids: one number to compare between builds.
    std::uint64_t checksum = 14695981039346656037ULL;
    std::print("generated ids:");
    for (const std::int32_t id : generated) {
        std::print(" {}", id);
        checksum = (checksum ^ static_cast<std::uint32_t>(id)) * 1099511628211ULL;
    }
    std::println("\nchecksum: {:016x}", checksum);
    return 0;
}
