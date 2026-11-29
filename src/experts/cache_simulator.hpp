// Cache simulator (design doc: Expert streaming, "Cache policy" and "Prefetch"; milestone 0;
// ADR-012).
//
// Replays a routing trace through the engine's own ExpertTable and CachePolicy, with no I/O,
// and follows the expert store's rules step by step, in the order the runner calls them:
//
//   at layer l    prefetch()  the guesses for layer l + depth start reading. They never take
//                             the last `prefetch_reserve` free or evictable slots.
//                 acquire()   hits first (a guessed expert that is used counts as a prefetch
//                             hit), then the layer's wrong guesses (dropped when
//                             cancel_wrong is set), then the misses.
//   after a token end_token() of the cache policy.
//
// That is the CPU runner's order: its early router runs in the segment before the hand-off.
// The GPU runners hand off first and guess after it (ADR-026). acquire_first replays their
// order, in which a guess cannot evict an expert that the layer just took. With quotas the
// two orders give almost the same counts, because a guess evicts within its own layer. In
// one pool they differ (ADR-050).
//
// There is no clock. A demand read ends inside its acquire(). A guess stays loading, and so
// cannot be evicted, until its layer's acquire(): in the engine it waits behind the reads
// that steps need. Then it may still be queued and be cancelled (ADR-008): cancel_wrong =
// false counts every wrong guess as read, cancel_wrong = true none, and a real run lies in
// between. The counters are those of `macinfer generate`, so a replay of a run's trace can
// be checked against it.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "experts/cache_policy.hpp"
#include "experts/routing_trace.hpp"

namespace macinfer::experts {

struct SimConfig {
    std::size_t slots = 0;
    CachePolicyConfig policy{};
    int guesses = 0;              // guesses per layer; 0: no prefetch
    int depth = 1;                // guess this many layers ahead: 1 or 2
    float min_probability = 0.0f; // guess only experts whose early probability reaches this
    int prefetch_reserve = 0;     // as StoreConfig::prefetch_reserve
    bool cancel_wrong = false;    // drop every wrong guess when its layer comes
    int warmup = 0;               // tokens at the start that the counters leave out
    bool acquire_first = false;   // the GPU runners' order: acquire, then the guesses
};

struct SimResult {
    std::uint64_t tokens = 0; // counted tokens
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;         // demand reads: a step waits for each of them
    std::uint64_t prefetch_reads = 0; // guesses started
    std::uint64_t prefetch_hits = 0;  // guesses that a step used
    std::uint64_t prefetch_waste = 0; // guesses evicted before any use
    std::uint64_t cancelled = 0;      // wrong guesses dropped (cancel_wrong only)
    std::vector<std::uint64_t> layer_lookups{};
    std::vector<std::uint64_t> layer_misses{};

    std::uint64_t reads() const { return misses + prefetch_reads - cancelled; }
    SimResult& operator+=(const SimResult& other);
};

// Replays the tokens from an empty cache. num_layers and num_experts describe the model;
// fails when the trace names a layer or an expert outside them, or when the slots cannot
// hold one step's experts.
Result<SimResult> simulate(std::span<const TokenRouting> tokens, int num_layers, int num_experts,
                           const SimConfig& config);

} // namespace macinfer::experts
