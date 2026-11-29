// CPU time of the cache policy on the engine's path (design doc: Expert streaming, "Cache
// policy"; ADR-012, ADR-050).
//
// The policy runs under the expert store's lock for every lookup, miss and guess, so a slower
// policy delays every hand-off a little. A decode run cannot show a change of a few percent
// here: the policy takes microseconds of a token that takes milliseconds. This program times
// the policy alone. It calls it as ExpertStore does: record_lookup() for each expert of a
// step, choose_slot() for each miss and each guess, end_token() after each token. The routing
// is fixed Zipf-like routing, made before the timed loop, so two builds time the same calls.
//
//   bench_cache_policy [--repeats <n>]
//
// Each line gives the fastest and the median time per token over the repeats, and a checksum
// of the misses, evictions, guesses and victims. Two builds that print the same checksum make
// the same choices. Only the engine's default settings run: scores and quotas per layer.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <print>
#include <random>
#include <string>
#include <vector>

#include "args.hpp"
#include "experts/cache_policy.hpp"
#include "experts/expert_file.hpp"
#include "experts/expert_table.hpp"

namespace {

using namespace macinfer::experts;

// A guess stays loading, so not evictable, until its layer comes (as in the simulator).
constexpr std::uint64_t kLoading = std::numeric_limits<std::uint64_t>::max();

struct Shape {
    const char* name;
    int layers;
    int experts;
    int active;        // experts per step
    std::size_t slots; // the cache size in slots
    int tokens;
    int guesses; // guesses per layer for the next layer; 0: no prefetch
};

ExpertIndex make_index(int layers, int experts) {
    ExpertIndex index;
    for (int l = 0; l < layers; ++l) {
        ExpertLayer layer;
        layer.layer = l;
        layer.num_experts = experts;
        layer.parts = {{"expert", macinfer::DType::U8, {1}, 0, 1}};
        index.layers.push_back(layer);
    }
    layout_experts(index.layers);
    return index;
}

struct Routing {
    std::vector<std::vector<std::vector<int>>> experts; // [token][layer] the experts of a step
    std::vector<std::vector<std::vector<int>>> guesses; // [token][layer] the guesses for it
};

// Each layer has its own order of favorites, and the favorites drift by one rank every 512
// tokens, so the cache keeps evicting. The guesses are the real experts, with the last one
// replaced by a random expert: about the recall of the real guesses.
Routing make_routing(const Shape& shape) {
    std::mt19937_64 rng(12345);
    const auto experts = static_cast<std::size_t>(shape.experts);
    std::vector<std::vector<int>> favorites(static_cast<std::size_t>(shape.layers));
    for (auto& order : favorites) {
        order.resize(experts);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
    }
    std::vector<double> weights(experts);
    for (std::size_t r = 0; r < experts; ++r) {
        weights[r] = 1.0 / std::pow(static_cast<double>(r + 1), 1.05);
    }
    std::discrete_distribution<int> pick(weights.begin(), weights.end());
    std::uniform_int_distribution<int> any(0, shape.experts - 1);
    Routing routing;
    routing.experts.resize(static_cast<std::size_t>(shape.tokens));
    routing.guesses.resize(static_cast<std::size_t>(shape.tokens));
    for (std::size_t t = 0; t < routing.experts.size(); ++t) {
        auto& token = routing.experts[t];
        auto& guesses = routing.guesses[t];
        token.resize(static_cast<std::size_t>(shape.layers));
        guesses.resize(static_cast<std::size_t>(shape.layers));
        const int drift = static_cast<int>(t / 512);
        for (std::size_t l = 0; l < token.size(); ++l) {
            auto& chosen = token[l];
            while (static_cast<int>(chosen.size()) < shape.active) {
                const auto r = static_cast<std::size_t>((pick(rng) + drift) % shape.experts);
                const int e = favorites[l][r];
                if (std::ranges::find(chosen, e) == chosen.end()) {
                    chosen.push_back(e);
                }
            }
            const int count = std::min(shape.guesses, shape.active);
            for (int i = 0; i < count; ++i) {
                guesses[l].push_back(i + 1 == count ? any(rng)
                                                    : chosen[static_cast<std::size_t>(i)]);
            }
        }
    }
    return routing;
}

struct Counts {
    std::uint64_t misses = 0;
    std::uint64_t evictions = 0;
    std::uint64_t guesses = 0;
    std::uint64_t victims = 0; // a sum over the evicted experts: equal sums, equal choices
};

// One replay from an empty cache. Returns the counts and the seconds of the timed loop.
Counts replay(const Shape& shape, const Routing& routing, double* seconds) {
    const ExpertIndex index = make_index(shape.layers, shape.experts);
    ExpertTable table(index, shape.slots);
    CachePolicy policy(shape.layers, shape.slots);
    std::vector<std::vector<char>> pending(
        static_cast<std::size_t>(shape.layers),
        std::vector<char>(static_cast<std::size_t>(shape.experts), 0));
    Counts counts;
    std::uint64_t step = 0;
    // ExpertStore::start_load with a read that ends at once.
    const auto load = [&](ExpertId id, bool guess, std::uint64_t completed) {
        const auto choice = policy.choose_slot(table, id.layer, completed);
        if (!choice) {
            return false;
        }
        if (choice->victim) {
            counts.evictions += 1;
            counts.victims += static_cast<std::uint64_t>(choice->victim->layer) * 1000u +
                              static_cast<std::uint64_t>(choice->victim->expert);
            table.release(choice->slot);
        }
        table.assign(choice->slot, id);
        table.at(id).in_use_until = guess ? kLoading : 0;
        return true;
    };
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t t = 0; t < routing.experts.size(); ++t) {
        for (int l = 0; l < shape.layers; ++l) {
            const auto li = static_cast<std::size_t>(l);
            if (shape.guesses > 0 && l + 1 < shape.layers) {
                for (const int e : routing.guesses[t][li + 1]) {
                    const ExpertId id{l + 1, e};
                    if (table.at(id).slot >= 0) {
                        continue;
                    }
                    if (!load(id, true, step)) {
                        break;
                    }
                    pending[li + 1][static_cast<std::size_t>(e)] = 1;
                    counts.guesses += 1;
                }
            }
            // ExpertStore::begin_acquire: the layer's guesses have arrived, then the hits are
            // marked in use, then the misses get slots.
            const std::uint64_t completed = step;
            step += 1;
            for (std::size_t e = 0; e < pending[li].size(); ++e) {
                if (pending[li][e] != 0) {
                    ExpertEntry& entry = table.at({l, static_cast<int>(e)});
                    if (entry.slot >= 0) {
                        entry.in_use_until = 0;
                    }
                    pending[li][e] = 0;
                }
            }
            const auto& chosen = routing.experts[t][li];
            for (const int e : chosen) {
                ExpertEntry& entry = table.at({l, e});
                const bool hit = entry.slot >= 0;
                policy.record_lookup(table, {l, e}, hit);
                if (hit) {
                    entry.in_use_until = std::max(entry.in_use_until, step);
                }
            }
            for (const int e : chosen) {
                if (table.at({l, e}).slot >= 0) {
                    continue;
                }
                if (!load({l, e}, false, completed)) {
                    std::println(stderr, "error: {}: no slot for a miss", shape.name);
                    std::exit(1);
                }
                table.at({l, e}).in_use_until = step;
                counts.misses += 1;
            }
        }
        policy.end_token(table);
    }
    *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return counts;
}

} // namespace

int main(int argc, char** argv) {
    int repeats = 9;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--repeats" && i + 1 < argc) {
            repeats = static_cast<int>(bench::parse_int(argv[++i], "--repeats"));
        } else {
            std::println(stderr, "usage: bench_cache_policy [--repeats <n>]");
            return 2;
        }
    }
    if (repeats < 1) {
        std::println(stderr, "error: --repeats needs at least 1");
        return 2;
    }
    // gpt-oss-20b has 24 layers of 32 experts and 4 per step. A 2 GB cache holds 150 records
    // of 13.25 MB. DeepSeek-V4-Flash has 43 layers of 256 experts, 6 per step, and records of
    // 13.37 MB.
    const Shape shapes[] = {
        {"gpt-oss-20b, 2 GB, no prefetch", 24, 32, 4, 150, 20000, 0},
        {"gpt-oss-20b, 2 GB, 4 guesses", 24, 32, 4, 150, 20000, 4},
        {"gpt-oss-20b, 4 GB, 4 guesses", 24, 32, 4, 301, 20000, 4},
        {"DeepSeek-V4-Flash, 4 GB, 4 guesses", 43, 256, 6, 299, 3000, 4},
        {"DeepSeek-V4-Flash, 8 GB, 4 guesses", 43, 256, 6, 598, 3000, 4},
    };
    std::println("{} repeats per shape; ns of policy time per token", repeats);
    for (const Shape& shape : shapes) {
        const Routing routing = make_routing(shape);
        std::vector<double> ns;
        Counts counts;
        for (int r = 0; r < repeats; ++r) {
            double seconds = 0;
            counts = replay(shape, routing, &seconds);
            ns.push_back(seconds * 1e9 / shape.tokens);
        }
        std::ranges::sort(ns);
        std::println("{:<36} fastest {:7.0f}, median {:7.0f} | checksum {} misses, {} evictions, "
                     "{} guesses, victims {}",
                     shape.name, ns.front(), ns[ns.size() / 2], counts.misses, counts.evictions,
                     counts.guesses, counts.victims);
    }
    return 0;
}
