// bench_v4_decode: the decode speed of DeepSeek-V4-Flash on the GPU with streamed experts
// (milestone 9), next to the performance model (design doc: Performance model).
//
//   bench_v4_decode <model_dir> [--prompt N] [--tokens N] [--cache-gb GB]
//                   [--bandwidth GB/s] [--ssd GB/s] [--kernel-times]
//                   [--no-prefetch] [--prefetch-guesses N] [--no-guess-predictor]
//                   [--plain-guesses] [--no-encode-ahead]
//                   [--gpu-may-sleep] [--layer-quotas] [--prompt-pass N]
//                   [--no-warm-up] [--fixed-cache] [--cache-block-gb GB]
//                   [--chat TEXT] [--reader-threads N] [--read-chunk-mb MB]
//                   [--cache-bonus B] [--compare-bonus B]
//
// The model folder needs config.json and the repack in <model_dir>/macinfer. The prompt is
// the first --prompt tokens (default 64, at most 2,310) of
// tests/data/deepseek-v4-flash/layers.safetensors: BOS and docs/design.md. With --chat, it is
// TEXT as one user message in DeepSeek's chat format instead, so the answer is the text of a
// real chat; the continuation of docs/design.md soon repeats itself, and repeated tokens hit
// the cache far more often. The program reads the prompt with GpuRunner::prompt(), then
// generates --tokens tokens (default 64, or 0 for none) greedily, and reports both parts.
// With --chat it stops early at the end token.
//
// --reader-threads and --read-chunk-mb set the SSD reader: its threads, and the pieces that
// they read of each expert (experts/reader.hpp).
//
// Cache-aware routing (ADR-057). --cache-bonus decodes with that bonus. --compare-bonus
// measures how much a bonus changes the answer: after the exact decode it runs the same
// prompt again with the bonus and feeds the exact tokens. At each position it compares the
// next-token probabilities with the exact ones: whether the top token agrees, the KL
// divergence, and the probability of the exact token. A third run decodes freely with the
// bonus and finds the first token where the answer differs. The second and third runs find a
// warm cache, so their speed is no result; time --cache-bonus in its own run.
// --prompt-pass sets the most tokens of one prompt pass (ADR-053); 1 reads the prompt token
// by token.
//
// The performance model for one token: the fixed weights and the cache hits come from RAM,
// the misses from the SSD, and the two terms add (no overlap):
//   t = (B_fixed + B_exp * (1 - m)) / BW_ram + B_exp * m / BW_ssd
// with B_exp = experts per token x layers x record size, and m the measured miss rate.
// --bandwidth (default 307, the M5 Pro's spec) and --ssd (default 13, the M5 Pro's day-one
// measurement) give BW_ram and BW_ssd in GB/s. --cache-gb 0 takes the runner's default.
//
// For the generated tokens it also prints where the time went: the GPU's busy time, its
// idle time between a token's command buffers, the CPU's hand-offs, and the expert waits
// inside them. It splits the rest of the GPU's idle time into the CPU's wake-up after a
// command buffer, the GPU's launch of the next one, and the encoding. --no-encode-ahead
// encodes each command buffer after the hand-off instead of before it (ADR-051), and
// --gpu-may-sleep sends no empty kernels during the expert waits, for comparisons.
// The expert cache keeps the experts of all layers in one pool (ADR-052). --layer-quotas
// gives each layer a quota of slots instead, as the gpt-oss runners do (ADR-012).
//
// Sharing the Mac (ADR-056). The program prints the time of the start, which ends with a
// warm-up command buffer, and each block of the expert cache that went back to macOS because
// RAM was short. --no-warm-up leaves the warm-up out, and --fixed-cache keeps the cache's
// size. --cache-block-gb sets the size of the cache's blocks; a large value gives the pool's
// buffers of before ADR-056. bench_memory_load next to it plays an app that keeps using its
// memory.
//
// --kernel-times adds the GPU time of each kernel. Its timestamps make each kernel wait for
// the one before it, so that run is slower: read its speed as no result.
//
// Prefetch is on by default (ADR-049): --no-prefetch turns it off, and --prefetch-guesses
// sets the guesses per scored layer (default: the runner's, 4 at most). The program prints the
// recall of the guesses and the store's prefetch counters per token. --no-guess-predictor
// ignores the repack's predictor.safetensors, and --plain-guesses ranks the guesses without
// the cache bonus, as before ADR-064.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include "args.hpp"
#include "core/memory_stats.hpp"
#include "core/safetensors.hpp"
#include "model/deepseek_v4/gpu_runner.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/deepseek_chat.hpp"

// The GPU time of each kernel label since reset_profile(), largest first, in ms per unit.
// --compare-bonus (ADR-057). The prompt again with the bonus, fed the exact tokens: at each
// position the next-token probabilities against the exact ones. Then a free greedy run with the
// bonus, up to the first token that differs from the exact answer.
macinfer::Status compare_cache_bonus(macinfer::deepseek_v4::GpuRunner& r,
                                     std::span<const std::int32_t> prompt,
                                     std::span<const std::int32_t> exact,
                                     const std::vector<std::vector<float>>& exact_logits,
                                     float bonus) {
    if (exact_logits.empty()) {
        return {};
    }
    const auto argmax = [](std::span<const float> x) {
        return static_cast<std::size_t>(std::max_element(x.begin(), x.end()) - x.begin());
    };
    const auto softmax = [](std::span<const float> x, std::vector<double>& p) {
        const double top = *std::max_element(x.begin(), x.end());
        double sum = 0;
        p.resize(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) {
            p[i] = std::exp(static_cast<double>(x[i]) - top);
            sum += p[i];
        }
        for (double& v : p) {
            v /= sum;
        }
    };
    std::vector<float> logits(exact_logits[0].size());
    r.reset();
    r.set_cache_bonus(bonus);
    if (auto status = r.prompt(prompt, logits); !status) {
        return status;
    }
    std::size_t agree = 0;
    double kl_sum = 0;
    double kl_max = 0;
    double p_exact = 0;
    double p_bonus = 0;
    std::vector<double> pe;
    std::vector<double> pb;
    const std::size_t n = exact_logits.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (auto status = r.forward(exact[i], logits); !status) {
            return status;
        }
        const std::size_t target = argmax(exact_logits[i]);
        agree += argmax(logits) == target ? 1 : 0;
        softmax(exact_logits[i], pe);
        softmax(logits, pb);
        double kl = 0;
        for (std::size_t v = 0; v < pe.size(); ++v) {
            if (pe[v] > 0) {
                kl += pe[v] * std::log(pe[v] / std::max(pb[v], 1e-300));
            }
        }
        kl_sum += kl;
        kl_max = std::max(kl_max, kl);
        p_exact += pe[target];
        p_bonus += pb[target];
    }
    const double count = static_cast<double>(n);
    std::println("bonus {}: the top token agrees at {:.1f}% of {} positions; KL {:.4f} nats on "
                 "average, {:.3f} at most; the exact token's probability {:.3f} -> {:.3f}",
                 bonus, 100.0 * static_cast<double>(agree) / count, n, kl_sum / count, kl_max,
                 p_exact / count, p_bonus / count);

    r.reset();
    if (auto status = r.prompt(prompt, logits); !status) {
        return status;
    }
    std::size_t same = 0;
    for (; same < n; ++same) {
        const auto next = static_cast<std::int32_t>(argmax(logits));
        if (next != exact[same]) {
            break;
        }
        if (auto status = r.forward(next, logits); !status) {
            return status;
        }
    }
    if (same == n) {
        std::println("bonus {}: the free greedy answer is the same for all {} tokens", bonus, n);
    } else {
        std::println("bonus {}: the free greedy answer differs from token {} on", bonus, same + 1);
    }
    r.set_cache_bonus(0.0f);
    return {};
}

void print_kernels(const macinfer::deepseek_v4::GpuRunner& r, double ms_per_second, double units,
                   std::string_view unit) {
    std::vector<std::pair<std::string, macinfer::deepseek_v4::KernelTime>> kernels(
        r.kernel_times().begin(), r.kernel_times().end());
    std::ranges::sort(
        kernels, [](const auto& a, const auto& b) { return a.second.seconds > b.second.seconds; });
    double total = 0;
    for (const auto& [name, k] : kernels) {
        total += k.seconds;
    }
    std::println("GPU time per kernel, {} ({:.1f} ms in all):", unit, total * ms_per_second);
    for (const auto& [name, k] : kernels) {
        std::println("  {:>8.2f} ms  {:5.1f}%  {:>6.0f} x  {}", k.seconds * ms_per_second,
                     100.0 * k.seconds / total, static_cast<double>(k.dispatches) / units, name);
    }
}

int main(int argc, char** argv) {
    using namespace macinfer;
    if (argc < 2) {
        std::println(
            stderr,
            "usage: bench_v4_decode <model_dir> [--prompt N] [--tokens N] "
            "[--cache-gb GB] [--bandwidth GB/s] [--ssd GB/s] [--kernel-times] "
            "[--no-prefetch] [--prefetch-guesses N] [--no-guess-predictor] [--plain-guesses] "
            "[--no-encode-ahead] "
            "[--gpu-may-sleep] [--layer-quotas] [--prompt-pass N] "
            "[--no-warm-up] [--fixed-cache] [--cache-block-gb GB] [--chat TEXT] "
            "[--reader-threads N] [--read-chunk-mb MB] [--cache-bonus B] "
            "[--compare-bonus B]");
        return 2;
    }
    const std::filesystem::path model_dir = argv[1];
    long long prompt = 64;
    long long tokens = 64;
    double cache_gb = 4;
    double bandwidth = 307;
    double ssd = 13;
    bool kernel_times = false;
    bool prefetch = true;
    bool encode_ahead = true;
    bool keep_awake = true;
    bool shared_pool = true;
    bool warm_up = true;
    bool shrink_cache = true;
    double block_gb = 0; // 0: the runner's default
    std::string chat;
    std::int32_t end_token = -1; // with --chat: DeepSeek's end token
    double cache_bonus = 0;
    double compare_bonus = 0;
    experts::ReaderConfig reader;
    long long guesses = 0;
    bool guess_predictor = true;
    bool bonus_guesses = true;
    long long prompt_pass = 0; // 0: the runner's default
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--prompt" && has_value) {
            prompt = bench::parse_int(argv[++i], "--prompt");
        } else if (arg == "--tokens" && has_value) {
            tokens = bench::parse_int(argv[++i], "--tokens");
        } else if (arg == "--cache-gb" && has_value) {
            cache_gb = bench::parse_double(argv[++i], "--cache-gb");
        } else if (arg == "--bandwidth" && has_value) {
            bandwidth = bench::parse_double(argv[++i], "--bandwidth");
        } else if (arg == "--ssd" && has_value) {
            ssd = bench::parse_double(argv[++i], "--ssd");
        } else if (arg == "--kernel-times") {
            kernel_times = true;
        } else if (arg == "--no-prefetch") {
            prefetch = false;
        } else if (arg == "--no-encode-ahead") {
            encode_ahead = false;
        } else if (arg == "--gpu-may-sleep") {
            keep_awake = false;
        } else if (arg == "--layer-quotas") {
            shared_pool = false;
        } else if (arg == "--no-warm-up") {
            warm_up = false;
        } else if (arg == "--fixed-cache") {
            shrink_cache = false;
        } else if (arg == "--cache-block-gb" && has_value) {
            block_gb = bench::parse_double(argv[++i], "--cache-block-gb");
        } else if (arg == "--chat" && has_value) {
            chat = argv[++i];
        } else if (arg == "--cache-bonus" && has_value) {
            cache_bonus = bench::parse_double(argv[++i], "--cache-bonus");
        } else if (arg == "--compare-bonus" && has_value) {
            compare_bonus = bench::parse_double(argv[++i], "--compare-bonus");
        } else if (arg == "--reader-threads" && has_value) {
            reader.threads = static_cast<int>(bench::parse_int(argv[++i], "--reader-threads"));
        } else if (arg == "--read-chunk-mb" && has_value) {
            reader.chunk_bytes = static_cast<std::size_t>(
                bench::parse_double(argv[++i], "--read-chunk-mb") * 1024 * 1024);
        } else if (arg == "--prompt-pass" && has_value) {
            prompt_pass = bench::parse_int(argv[++i], "--prompt-pass");
        } else if (arg == "--no-guess-predictor") {
            guess_predictor = false;
        } else if (arg == "--plain-guesses") {
            bonus_guesses = false;
        } else if (arg == "--prefetch-guesses" && has_value) {
            guesses = bench::parse_int(argv[++i], "--prefetch-guesses");
        } else {
            std::println(stderr, "error: unknown flag {}", arg);
            return 2;
        }
    }

    auto config = deepseek_v4::DeepseekV4Config::load(model_dir / "config.json");
    if (!config) {
        std::println(stderr, "error: {}", config.error().describe());
        return 1;
    }
    const auto ids_path = std::filesystem::path(MACINFER_SOURCE_DIR) / "tests" / "data" /
                          "deepseek-v4-flash" / "layers.safetensors";
    auto ids_file = SafetensorsFile::open(ids_path);
    if (!ids_file || ids_file->find("ids") == nullptr) {
        std::println(stderr, "error: no prompt ids in {}", ids_path.string());
        return 1;
    }
    auto bytes = ids_file->read_all(*ids_file->find("ids"));
    std::vector<std::int32_t> ids(bytes->size() / 4);
    std::memcpy(ids.data(), bytes->data(), bytes->size());
    prompt = std::min<long long>(prompt, static_cast<long long>(ids.size()));
    if (!chat.empty()) {
        auto tokenizer = tokenizer::BpeTokenizer::load(model_dir / "tokenizer.json");
        if (!tokenizer) {
            std::println(stderr, "error: {}", tokenizer.error().describe());
            return 1;
        }
        const std::vector<tokenizer::ChatMessage> messages{
            {tokenizer::ChatMessage::Role::User, chat, ""}};
        auto text = tokenizer::render_deepseek_v4(messages, {});
        auto encoded = text ? tokenizer->encode(*text, /*allow_special=*/true)
                            : Result<std::vector<std::int32_t>>(std::unexpected(text.error()));
        if (!encoded) {
            std::println(stderr, "error: {}", encoded.error().describe());
            return 1;
        }
        ids = std::move(*encoded);
        prompt = static_cast<long long>(ids.size());
        end_token = tokenizer->token_id(tokenizer::kDeepseekEos).value_or(-1);
    }

    deepseek_v4::GpuRunnerOptions options;
    options.max_context = prompt + tokens + 1;
    options.expert_cache_bytes = static_cast<std::uint64_t>(cache_gb * 1e9);
    options.kernel_times = kernel_times;
    options.prefetch = prefetch;
    options.prefetch_guesses = static_cast<int>(guesses);
    options.guess_predictor = guess_predictor;
    options.bonus_guesses = bonus_guesses;
    options.encode_ahead = encode_ahead;
    options.keep_gpu_awake = keep_awake;
    options.cache_policy.shared_pool = shared_pool;
    options.warm_up = warm_up;
    options.shrink_cache = shrink_cache;
    options.cache_block_bytes = static_cast<std::uint64_t>(block_gb * 1e9);
    options.reader = reader;
    options.cache_bonus = static_cast<float>(cache_bonus);
    if (prompt_pass > 0) {
        options.prompt_pass_tokens = static_cast<int>(prompt_pass);
    }
    const auto load_start = std::chrono::steady_clock::now();
    auto runner = deepseek_v4::GpuRunner::create(*config, model_dir / "macinfer", options);
    const double load_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - load_start).count();
    if (!runner) {
        std::println(stderr, "error: {}", runner.error().describe());
        return 1;
    }
    auto& r = **runner;
    const double record = static_cast<double>(r.store().pool().slot_size());
    const double expert_bytes =
        static_cast<double>(config->experts_per_token) * config->num_layers * record;
    std::println("start: {:.1f} s{}", load_s, warm_up ? ", with the warm-up" : ", no warm-up");
    std::println("guesses: {}, {}", r.has_guess_predictor() ? "guess predictor" : "the routers",
                 bonus_guesses && cache_bonus > 0 ? "ranked with the cache bonus" : "by score");
    std::println(
        "expert cache in {} blocks of up to {:.2f} GB", r.store().pool().buffer_count(),
        static_cast<double>(r.store().pool().slots_per_buffer() * r.store().pool().slot_size()) /
            1e9);
    std::println("fixed weights {:.2f} GB, caches and buffers {:.2f} GB, {} expert slots ({:.2f} "
                 "GB, {:.1f}% of the experts)",
                 static_cast<double>(r.fixed_bytes()) / 1e9,
                 static_cast<double>(r.state_bytes()) / 1e9, r.store().pool().num_slots(),
                 static_cast<double>(r.store().pool().total_bytes()) / 1e9,
                 100.0 * static_cast<double>(r.store().pool().num_slots()) /
                     (config->num_layers * config->num_experts));

    std::vector<float> logits(static_cast<std::size_t>(config->vocab_size));
    const auto start = std::chrono::steady_clock::now();
    if (auto status = r.prompt(std::span(ids).first(static_cast<std::size_t>(prompt)), logits);
        !status) {
        std::println(stderr, "error: {}", status.error().describe());
        return 1;
    }
    const auto prompt_end = std::chrono::steady_clock::now();
    const auto before = r.store().stats();
    const double prompt_s = std::chrono::duration<double>(prompt_end - start).count();
    std::println("prompt: {} tokens in {:.2f} s = {:.1f} tokens/s, {:.1f} GB read", prompt,
                 prompt_s, static_cast<double>(prompt) / prompt_s,
                 static_cast<double>(before.reader.bytes) / 1e9);
    if (const auto& pp = r.pass_profile(); pp.passes > 0 && kernel_times) {
        // Passes stamp their attention command buffers only, not the expert chunks.
        print_kernels(r, 1e3 / static_cast<double>(pp.passes), static_cast<double>(pp.passes),
                      "per pass, attention command buffers");
    }
    if (const auto& pp = r.pass_profile(); pp.passes > 0) {
        std::println("  {} passes with {:.2f} GB of cache slots lent for their buffers:", pp.passes,
                     static_cast<double>(pp.lent_bytes) / 1e9);
        std::println("  {} passes: {:.2f} s wall = attention on the GPU {:.2f} s, experts on the "
                     "GPU {:.2f} s, expert waits {:.2f} s, the rest {:.2f} s",
                     pp.passes, pp.wall_seconds, pp.attention_gpu_seconds, pp.experts_gpu_seconds,
                     pp.expert_wait_seconds,
                     pp.wall_seconds - pp.attention_gpu_seconds - pp.experts_gpu_seconds -
                         pp.expert_wait_seconds);
        std::println("  the CPU: {:.2f} s encoding, {:.2f} s ranking guesses, {:.2f} s waiting for "
                     "expert chunks on the GPU, which took {:.2f} s to start",
                     pp.encode_seconds, pp.guess_seconds, pp.chunk_wait_seconds,
                     pp.chunk_launch_seconds);
    }
    if (tokens == 0) {
        return 0;
    }
    const auto guesses_before =
        r.prefetch_stats() != nullptr ? *r.prefetch_stats() : experts::PrefetchStats{};
    r.reset_profile();
    std::vector<std::int32_t> generated;
    std::vector<std::vector<float>> exact_logits; // with --compare-bonus: after each token
    std::int32_t next =
        static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    // A timeline of every 32 tokens: the speed, the GPU's launch waits, macOS's swap reads and
    // the cache's size, so that a run on a busy Mac shows when it was slow and why (ADR-056).
    constexpr long long kTimelineTokens = 32;
    auto window_start = std::chrono::steady_clock::now();
    double window_launch = 0;
    auto window_counters = read_memory_counters();
    std::println("timeline per {} tokens:", kTimelineTokens);
    for (long long t = 0; t < tokens; ++t) {
        generated.push_back(next);
        if (auto status = r.forward(next, logits); !status) {
            std::println(stderr, "error: {}", status.error().describe());
            return 1;
        }
        next = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                         logits.begin());
        if (compare_bonus > 0) {
            exact_logits.push_back(logits);
        }
        const bool end = end_token >= 0 && next == end_token;
        if ((t + 1) % kTimelineTokens == 0 || t + 1 == tokens || end) {
            const auto now = std::chrono::steady_clock::now();
            const auto counters = read_memory_counters();
            const double count = static_cast<double>((t % kTimelineTokens) + 1);
            const double seconds = std::chrono::duration<double>(now - window_start).count();
            const double swapin_mb = counters && window_counters
                                         ? static_cast<double>(counters->bytes(
                                               counters->swapins - window_counters->swapins)) /
                                               1e6
                                         : 0.0;
            std::println("  tokens {:>4} to {:>4}: {:5.2f} tokens/s, launch waits {:6.1f} ms per "
                         "token, swap reads {:6.0f} MB, cache {:.2f} GB",
                         t + 2 - static_cast<long long>(count), t + 1, count / seconds,
                         1e3 * (r.profile().launch_seconds - window_launch) / count, swapin_mb,
                         static_cast<double>(r.expert_cache_bytes()) / 1e9);
            window_start = now;
            window_launch = r.profile().launch_seconds;
            window_counters = counters;
        }
        if (end) {
            tokens = t + 1;
            break;
        }
    }
    const auto end = std::chrono::steady_clock::now();
    const auto after = r.store().stats();

    const double decode_s = std::chrono::duration<double>(end - prompt_end).count();
    const double hits = static_cast<double>(after.hits - before.hits);
    const double misses = static_cast<double>(after.misses - before.misses);
    const double miss_rate = misses / (hits + misses);
    const double read_gb = static_cast<double>(after.reader.bytes - before.reader.bytes) / 1e9;
    const double wait_s = after.wait_seconds - before.wait_seconds;
    const double n = static_cast<double>(tokens);
    std::println("decode: {} tokens in {:.1f} s = {:.2f} tokens/s, {:.0f} ms per token", tokens,
                 decode_s, n / decode_s, 1e3 * decode_s / n);
    std::println("experts: {:.1f}% misses, {:.2f} GB read per token, {:.0f} ms waiting per "
                 "token, SSD {:.1f} GB/s during the waits",
                 100.0 * miss_rate, read_gb / n, 1e3 * wait_s / n,
                 wait_s > 0 ? read_gb / wait_s : 0.0);
    const double ram_s =
        (static_cast<double>(r.fixed_bytes()) + expert_bytes * (1 - miss_rate)) / (bandwidth * 1e9);
    const double ssd_s = expert_bytes * miss_rate / (ssd * 1e9);
    std::println("performance model at {:.1f}% misses: {:.0f} ms RAM + {:.0f} ms SSD = {:.2f} "
                 "tokens/s; measured {:.0f}% of it",
                 100.0 * miss_rate, 1e3 * ram_s, 1e3 * ssd_s, 1.0 / (ram_s + ssd_s),
                 100.0 * (n / decode_s) * (ram_s + ssd_s));
    if (const auto* p = r.prefetch_stats(); p != nullptr) {
        const double picked = static_cast<double>(p->picked - guesses_before.picked);
        const double correct = static_cast<double>(p->correct - guesses_before.correct);
        std::println("prefetch: recall {:.1f}% of the scored layers' experts; per token {:.1f} "
                     "reads started, {:.1f} used, {:.1f} evicted unused",
                     picked > 0 ? 100.0 * correct / picked : 0.0,
                     static_cast<double>(after.prefetches - before.prefetches) / n,
                     static_cast<double>(after.prefetch_hits - before.prefetch_hits) / n,
                     static_cast<double>(after.prefetch_waste - before.prefetch_waste) / n);
    } else {
        std::println("prefetch: off");
    }
    const auto& profile = r.profile();
    const double per = 1e3 / static_cast<double>(profile.tokens);
    std::println(
        "per token: {:.1f} ms wall = {:.1f} ms GPU busy + {:.1f} ms GPU idle between "
        "its {:.0f} command buffers + {:.1f} ms before and after them",
        profile.wall_seconds * per, profile.gpu_busy_seconds * per, profile.gpu_idle_seconds * per,
        static_cast<double>(profile.command_buffers) / static_cast<double>(profile.tokens),
        (profile.wall_seconds - profile.gpu_busy_seconds - profile.gpu_idle_seconds) * per);
    std::println("  hand-offs {:.1f} ms, of which expert waits {:.1f} ms",
                 profile.handoff_seconds * per, profile.expert_wait_seconds * per);
    std::println("  CPU wake-ups {:.1f} ms, GPU launches {:.1f} ms, encoding {:.1f} ms{}",
                 profile.wake_seconds * per, profile.launch_seconds * per,
                 profile.encode_seconds * per, encode_ahead ? " (ahead, off the GPU's path)" : "");
    std::println("  {:.1f} empty kernels kept the GPU awake during the expert waits",
                 static_cast<double>(profile.awake_pings) / static_cast<double>(profile.tokens));
    const auto shrinks = r.take_cache_shrinks();
    for (const auto& shrink : shrinks) {
        std::println("cache shrink at {} tokens: {:.2f} GB back to macOS, {:.2f} GB left; "
                     "launch waits {:.0f} ms per token, {:.0f}% of the time, {:.0f} MB of swap "
                     "reads",
                     shrink.position, static_cast<double>(shrink.bytes) / 1e9,
                     static_cast<double>(shrink.cache_bytes) / 1e9, shrink.launch_seconds * 1e3,
                     100.0 * shrink.launch_share, static_cast<double>(shrink.swapin_bytes) / 1e6);
    }
    std::println("expert cache at the end: {:.2f} GB{}",
                 static_cast<double>(r.expert_cache_bytes()) / 1e9,
                 shrink_cache ? "" : " (--fixed-cache)");
    if (kernel_times) {
        print_kernels(r, 1e3 / static_cast<double>(profile.tokens),
                      static_cast<double>(profile.tokens), "per token");
    }
    if (compare_bonus > 0) {
        if (auto compared =
                compare_cache_bonus(r, std::span(ids).first(static_cast<std::size_t>(prompt)),
                                    generated, exact_logits, static_cast<float>(compare_bonus));
            !compared) {
            std::println(stderr, "error: {}", compared.error().describe());
            return 1;
        }
    }
    std::print("generated ids:");
    for (const auto id : generated) {
        std::print(" {}", id);
    }
    std::println("");
    return 0;
}
