// Cache simulator (design doc: Expert streaming, "Cache policy" and "Prefetch"; Milestones,
// milestone 0; ADR-012).
//
// Replays routing through the engine's own cache policy and the expert store's prefetch
// and acquire rules (experts/cache_simulator.hpp), with no I/O. It prints the counters that
// `macinfer generate` prints, and the reads per token that set the SSD time.
//
//   bench_cache_hit_rate --trace <file.jsonl>[,<file.jsonl>...] --slots <n> [options]
//   bench_cache_hit_rate --zipf <s> --layers <L> --experts <E> --active <K> --tokens <T>
//                        --slots <n> [--seed <n>] [options]
//
// A trace comes from `macinfer generate --cpu --trace <file>` or from milestone 0
// (experts/routing_trace.hpp). Several traces replay one after the other, each from an
// empty cache, as separate runs do, and their counters add up. --zipf makes synthetic
// routing: in each layer, expert popularity falls as 1 / rank^s. Synthetic routing has no
// guesses, and its numbers only show the shape of a curve.
//
// Options:
//   --guesses <k>     guesses per layer (0: no prefetch). Needs a trace with guesses.
//   --depth <1|2>     guess one layer ahead, as the engine does, or two
//   --min-prob <p>    guess only experts with an early probability of at least p
//   --reserve <n>     slots that guesses leave free (default: the experts of one step)
//   --cancel          drop every wrong guess when its layer comes (default: read them all)
//   --acquire-first   the GPU runners' order: a layer takes its experts, then the guesses for
//                     the next layer start (default: the CPU runner's order, guesses first)
//   --halving <n>     tokens between two halvings of the scores (the engine's default, 8)
//   --rebalance <n>   tokens between two quota moves, 0 for none (the engine's default, 64)
//   --eviction <rule> scores (the engine's rule) or lru, a baseline that evicts the expert
//                     whose last use is the oldest (ADR-050)
//   --shared-pool     one pool for all layers with no quotas, a baseline (ADR-050). With
//                     --eviction lru it is the expert cache of FreeToken.
//   --warmup <n>      tokens at the start of each trace left out of the counters (0)
//   --expert-mb <MB>  bytes of one expert record (13.254656), for the GB per token
//   --ssd-gbs <GB/s>  SSD read speed for the SSD time per token (6.1, the M1 Pro, cold)
//   --per-layer       print the miss rate of each layer. In a trace replay, --layers does the
//                     same: it is the old name. With --zipf, --layers is the layer count.
//
// An unknown option, or an option without its value, stops the program. Without that check a
// typo such as --eviction=lru replays the engine's policy, and only the first line shows it.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <print>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "args.hpp"
#include "experts/cache_simulator.hpp"

namespace {

using namespace macinfer::experts;

std::vector<TokenRouting> zipf_trace(double s, int layers, int experts, int active, int count,
                                     std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    // Each layer gets its own order of favorites.
    std::vector<std::vector<int>> rank_to_expert(static_cast<std::size_t>(layers));
    for (auto& order : rank_to_expert) {
        order.resize(static_cast<std::size_t>(experts));
        std::ranges::iota(order, 0);
        std::ranges::shuffle(order, rng);
    }
    std::vector<double> weights(static_cast<std::size_t>(experts));
    for (int r = 0; r < experts; ++r) {
        weights[static_cast<std::size_t>(r)] = 1.0 / std::pow(r + 1.0, s);
    }
    std::discrete_distribution<int> pick(weights.begin(), weights.end());
    std::vector<TokenRouting> tokens(static_cast<std::size_t>(count));
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        auto& token = tokens[t];
        token.token = static_cast<std::int64_t>(t);
        token.experts.resize(static_cast<std::size_t>(layers));
        for (int l = 0; l < layers; ++l) {
            auto& chosen = token.experts[static_cast<std::size_t>(l)];
            while (static_cast<int>(chosen.size()) < active) {
                const int expert = rank_to_expert[static_cast<std::size_t>(l)]
                                                 [static_cast<std::size_t>(pick(rng))];
                if (std::ranges::find(chosen, expert) == chosen.end()) {
                    chosen.push_back(expert);
                }
            }
        }
    }
    return tokens;
}

std::string arg_value(int argc, char** argv, const std::string& name, const std::string& fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return argv[i + 1];
        }
    }
    return fallback;
}

bool has_arg(int argc, char** argv, const std::string& name) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == name) {
            return true;
        }
    }
    return false;
}

struct Option {
    const char* name;
    bool takes_value;
};

constexpr Option kOptions[] = {
    {"--trace", true},    {"--zipf", true},           {"--slots", true},    {"--layers", true},
    {"--experts", true},  {"--active", true},         {"--tokens", true},   {"--seed", true},
    {"--guesses", true},  {"--depth", true},          {"--min-prob", true}, {"--reserve", true},
    {"--cancel", false},  {"--acquire-first", false}, {"--halving", true},  {"--rebalance", true},
    {"--eviction", true}, {"--shared-pool", false},   {"--warmup", true},   {"--expert-mb", true},
    {"--ssd-gbs", true},  {"--per-layer", false},
};

// An error message, or an empty string when every argument is a known option with its value.
// --layers takes a value only with --zipf. In a trace replay it is the old name of --per-layer.
std::string check_args(int argc, char** argv) {
    const bool zipf = has_arg(argc, argv, "--zipf");
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto* option =
            std::ranges::find_if(kOptions, [&](const Option& o) { return arg == o.name; });
        if (option == std::ranges::end(kOptions)) {
            return "unknown option " + arg;
        }
        if (option->takes_value && (arg != "--layers" || zipf)) {
            if (i + 1 >= argc) {
                return arg + " needs a value";
            }
            ++i;
        }
    }
    return {};
}

// The layer count, expert count and experts per step that a set of traces uses.
struct Shape {
    int layers = 0;
    int experts = 0;
    int active = 0;
};

Shape shape_of(const std::vector<std::vector<TokenRouting>>& runs) {
    Shape shape;
    for (const auto& run : runs) {
        for (const auto& token : run) {
            shape.layers = std::max(shape.layers, static_cast<int>(token.experts.size()));
            for (const auto& chosen : token.experts) {
                shape.active = std::max(shape.active, static_cast<int>(chosen.size()));
                for (const int e : chosen) {
                    shape.experts = std::max(shape.experts, e + 1);
                }
            }
            for (const auto& guesses : {token.guess1, token.guess2}) {
                for (const auto& ranked : guesses) {
                    for (const int e : ranked) {
                        shape.experts = std::max(shape.experts, e + 1);
                    }
                }
            }
        }
    }
    return shape;
}

} // namespace

int main(int argc, char** argv) {
    if (const std::string error = check_args(argc, argv); !error.empty()) {
        std::println(stderr, "error: {}; see the comment at the top of bench/cache_hit_rate.cpp",
                     error);
        return 2;
    }
    const auto get = [&](const char* name, const char* fallback) {
        return arg_value(argc, argv, name, fallback);
    };
    const std::string trace_paths = get("--trace", "");
    const std::string zipf = get("--zipf", "");
    const auto slots = bench::parse_int(get("--slots", "0"), "--slots");
    if ((trace_paths.empty() == zipf.empty()) || slots <= 0) {
        std::println(stderr, "usage: bench_cache_hit_rate (--trace <file>[,<file>...] | --zipf "
                             "<s> --layers <L> --experts <E> --active <K> --tokens <T>) --slots "
                             "<n> [options]; see the comment at the top of "
                             "bench/cache_hit_rate.cpp");
        return 2;
    }

    std::vector<std::vector<TokenRouting>> runs;
    if (!trace_paths.empty()) {
        std::stringstream list(trace_paths);
        for (std::string path; std::getline(list, path, ',');) {
            auto tokens = read_trace(path);
            if (!tokens) {
                std::println(stderr, "error: {}", tokens.error().describe());
                return 1;
            }
            runs.push_back(std::move(*tokens));
        }
    } else {
        runs.push_back(
            zipf_trace(bench::parse_double(zipf, "--zipf"),
                       static_cast<int>(bench::parse_int(get("--layers", "24"), "--layers")),
                       static_cast<int>(bench::parse_int(get("--experts", "32"), "--experts")),
                       static_cast<int>(bench::parse_int(get("--active", "4"), "--active")),
                       static_cast<int>(bench::parse_int(get("--tokens", "2000"), "--tokens")),
                       static_cast<std::uint64_t>(bench::parse_int(get("--seed", "1"), "--seed"))));
    }
    const Shape shape = shape_of(runs);
    if (shape.layers == 0) {
        std::println(stderr, "error: the trace is empty");
        return 1;
    }

    SimConfig config;
    config.slots = static_cast<std::size_t>(slots);
    // The engine's own settings unless an option says otherwise: a replay must show what a
    // run does.
    const CachePolicyConfig engine;
    config.policy.halving_period = static_cast<std::uint32_t>(bench::parse_int(
        get("--halving", std::to_string(engine.halving_period).c_str()), "--halving"));
    config.policy.rebalance_period = static_cast<std::uint32_t>(bench::parse_int(
        get("--rebalance", std::to_string(engine.rebalance_period).c_str()), "--rebalance"));
    const std::string eviction = get("--eviction", "scores");
    if (eviction == "lru") {
        config.policy.eviction = Eviction::Lru;
    } else if (eviction != "scores") {
        std::println(stderr, "error: --eviction {}: use scores or lru", eviction);
        return 2;
    }
    config.policy.shared_pool = has_arg(argc, argv, "--shared-pool");
    config.guesses = static_cast<int>(bench::parse_int(get("--guesses", "0"), "--guesses"));
    config.depth = static_cast<int>(bench::parse_int(get("--depth", "1"), "--depth"));
    config.min_probability =
        static_cast<float>(bench::parse_double(get("--min-prob", "0"), "--min-prob"));
    config.prefetch_reserve = static_cast<int>(
        bench::parse_int(get("--reserve", std::to_string(shape.active).c_str()), "--reserve"));
    config.cancel_wrong = has_arg(argc, argv, "--cancel");
    config.acquire_first = has_arg(argc, argv, "--acquire-first");
    config.warmup = static_cast<int>(bench::parse_int(get("--warmup", "0"), "--warmup"));

    SimResult total;
    for (const auto& run : runs) {
        auto result = simulate(run, shape.layers, shape.experts, config);
        if (!result) {
            std::println(stderr, "error: {}", result.error().describe());
            return 1;
        }
        total += *result;
    }

    const auto lookups = total.hits + total.misses;
    const auto tokens = static_cast<double>(total.tokens);
    const double expert_bytes =
        bench::parse_double(get("--expert-mb", "13.254656"), "--expert-mb") * 1e6;
    const double ssd = bench::parse_double(get("--ssd-gbs", "6.1"), "--ssd-gbs") * 1e9;
    const double gb_per_token = static_cast<double>(total.reads()) * expert_bytes / tokens / 1e9;
    std::println("{} runs, {} tokens, {} layers, {} experts, {} per step, {} slots; {} eviction, "
                 "{}; {} guesses, depth {}, min p {}, {}, {}",
                 runs.size(), total.tokens, shape.layers, shape.experts, shape.active, slots,
                 eviction, config.policy.shared_pool ? "one pool" : "quotas per layer",
                 config.guesses, config.depth, config.min_probability,
                 config.cancel_wrong ? "wrong guesses cancelled" : "wrong guesses read",
                 config.acquire_first ? "GPU order" : "CPU order");
    std::println("experts: {} hits, {} misses, {} prefetch reads ({} used, {} evicted unused, {} "
                 "cancelled), {:.2f} GB read from the SSD",
                 total.hits, total.misses, total.prefetch_reads, total.prefetch_hits,
                 total.prefetch_waste, total.cancelled,
                 static_cast<double>(total.reads()) * expert_bytes / 1e9);
    std::println("per token: {:.2f} misses, {:.2f} reads, {:.3f} GB, {:.1f} ms of SSD at "
                 "{:.1f} GB/s; miss rate {:.1f}%",
                 static_cast<double>(total.misses) / tokens,
                 static_cast<double>(total.reads()) / tokens, gb_per_token,
                 gb_per_token * 1e9 / ssd * 1e3, ssd / 1e9,
                 100.0 * static_cast<double>(total.misses) / static_cast<double>(lookups));
    if (has_arg(argc, argv, "--per-layer") || (zipf.empty() && has_arg(argc, argv, "--layers"))) {
        std::println("layer  miss rate");
        for (std::size_t l = 0; l < total.layer_lookups.size(); ++l) {
            const auto n = total.layer_lookups[l];
            std::println("{:5}  {:8.1f}%", l,
                         n == 0 ? 0.0
                                : 100.0 * static_cast<double>(total.layer_misses[l]) /
                                      static_cast<double>(n));
        }
    }
    return 0;
}
