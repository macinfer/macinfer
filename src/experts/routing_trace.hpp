// Routing traces (design doc: Milestones, milestone 0; Expert streaming, "Cache policy" and
// "Prefetch"; ADR-012).
//
// A trace is one JSON line per token. It holds the experts that each layer's router picked,
// and the guesses that an early router made for that layer, one and two layers ahead. The
// cache simulator (bench/cache_hit_rate.cpp) replays a trace through the real cache policy,
// so a cache size, a policy setting or a guess strategy can be tried in seconds instead of
// a full run. Only "experts" is required: milestone 0's V4-Flash traces from mini-infer
// carry no guesses.
//
//   {"token":12,"prefill":false,"experts":[[3,17,22,30],...],
//    "guess1":[[],[17,3,9,...],...],"guess1_p":[[],[0.31,0.22,...],...],
//    "guess2":[[],[],[...],...],"guess2_p":[[],[],[...],...]}
//
// guess1[l] ranks the experts of layer l by the router of layer l run on the hidden state of
// layer l - 1, highest first; guess1_p holds their softmax probabilities over all experts.
// guess2 is the same from layer l - 2. Layers with no earlier layer have empty lists.
// The DeepSeek-V4 runner writes its routers' own scores with the bias instead of softmax
// probabilities, and adds "router" and "router_s": the kTraceRouterCandidates experts with the
// highest selection scores of each layer's real router, and those scores. The first
// experts_per_token of them are the layer's choice. With them, a replay can try a router
// that prefers experts already in the cache (ADR-057). Hash layers have empty lists.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <vector>

#include "core/error.hpp"

namespace macinfer::experts {

// How many experts of each guess ranking a trace keeps.
inline constexpr int kTraceGuesses = 8;
// How many candidates of a real router a trace keeps.
inline constexpr int kTraceRouterCandidates = 16;

struct TokenRouting {
    std::int64_t token = 0; // position in the sequence
    bool prefill = false;   // a prompt token, not a generated one
    std::vector<std::vector<int>> experts{};
    std::vector<std::vector<int>> guess1{};
    std::vector<std::vector<float>> guess1_p{};
    std::vector<std::vector<int>> guess2{};
    std::vector<std::vector<float>> guess2_p{};
    std::vector<std::vector<int>> router{};     // optional: the real router's candidates
    std::vector<std::vector<float>> router_s{}; // their selection scores
};

// The kTraceGuesses highest scores of an early router, highest first (the lower index wins
// a tie), with their softmax probabilities over all scores.
void rank_guesses(std::span<const float> logits, std::vector<int>& ids,
                  std::vector<float>& probabilities);

class TraceWriter {
public:
    static Result<TraceWriter> create(const std::filesystem::path& path);
    Status write(const TokenRouting& token);

private:
    explicit TraceWriter(std::ofstream out) : out_(std::move(out)) {}
    std::ofstream out_;
};

Result<std::vector<TokenRouting>> read_trace(const std::filesystem::path& path);

} // namespace macinfer::experts
