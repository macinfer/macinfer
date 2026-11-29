// The cache policy (design doc: Expert streaming, "Cache policy").
//
//   Scores     Each use adds 1 to the expert's score. Every halving_period tokens all scores
//              halve, so old use counts fade and the cache follows a change of topic.
//              Replays of real gpt-oss-20b routing (ADR-012) favor a short period: halving
//              every 8 tokens gave 20 to 27% fewer misses than every 1,000, so the score
//              mostly counts the uses of the last few dozen tokens.
//   Quotas     Each layer may hold a number of slots, equal at first. Every rebalance_period
//              tokens one slot moves from the layer with the lowest miss rate to the layer
//              with the highest, so the slots go where they save the most reads.
//   Eviction   On a miss the policy evicts the expert with the lowest score in that layer.
//              It never evicts an expert that is still loading, or whose slot a command
//              buffer may still read: in_use_until above the completed timeline value.
//              When the layer and the layers over quota have nothing to give, it takes the
//              weakest evictable expert of any layer: a quota never makes a read fail.
//   Baselines  Two settings let the cache simulator compare the policy with simpler ones
//              (ADR-050). They change only choose_slot(). Eviction::Lru evicts the expert
//              whose last lookup is the oldest (LRU, least recently used) instead of the
//              lowest score. shared_pool puts all layers in one pool: a miss takes a free
//              slot or the weakest expert of any layer, and the quotas play no part. The
//              scores, the quota moves and the warm start stay as they are. LRU in one pool
//              is the expert cache of FreeToken, an MoE engine for PCs. The engine itself
//              keeps the defaults.
//
// The policy is pure logic with no I/O. The expert store uses it with real reads, and the
// cache simulator (bench/cache_hit_rate.cpp) uses it to replay recorded routing.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

#include "core/error.hpp"
#include "experts/expert_table.hpp"

namespace macinfer::experts {

// The rule that picks the expert that leaves on a miss.
enum class Eviction : std::uint8_t {
    Scores, // the lowest score: the engine's policy
    Lru,    // the oldest last use: a baseline for the simulator (ADR-050)
};

struct CachePolicyConfig {
    std::uint32_t halving_period = 8;    // tokens between two halvings of all scores (ADR-012)
    std::uint32_t rebalance_period = 64; // tokens between two quota moves; 0 turns them off
    int min_quota = 1;                   // a layer never drops below this many slots
    Eviction eviction = Eviction::Scores;
    bool shared_pool = false; // one pool for all layers, no quotas (ADR-050)
};

struct LayerStats {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    double miss_rate() const {
        const auto total = hits + misses;
        return total == 0 ? 0.0 : static_cast<double>(misses) / static_cast<double>(total);
    }
};

class CachePolicy {
public:
    CachePolicy(int num_layers, std::size_t num_slots, CachePolicyConfig config = {});

    // Counts one lookup of an expert of this layer, and one use of the expert. The use also
    // becomes the expert's last use, which LRU eviction reads.
    void record_lookup(ExpertTable& table, ExpertId id, bool hit);

    // Call once per generated token, after its last layer.
    void end_token(ExpertTable& table);

    struct Choice {
        int slot = -1;
        std::optional<ExpertId> victim; // the expert that must leave the slot first
    };

    // Picks a slot for a missing expert of this layer. It does not change the table.
    // Returns nothing when every candidate slot is loading or still in use.
    std::optional<Choice> choose_slot(const ExpertTable& table, int layer,
                                      std::uint64_t completed_value) const;

    // True when the store may evict this expert now.
    static bool evictable(const ExpertEntry& entry, std::uint64_t completed_value) {
        return entry.slot >= 0 && !entry.loading && entry.in_use_until <= completed_value;
    }

    int quota(int layer) const { return quotas_[static_cast<std::size_t>(layer)]; }
    const LayerStats& stats(int layer) const { return totals_[static_cast<std::size_t>(layer)]; }
    std::uint64_t tokens() const { return tokens_; }

    // Warm start: the scores go to disk at exit and come back at the next start.
    Status save_scores(const ExpertTable& table, const std::filesystem::path& path) const;
    Status load_scores(ExpertTable& table, const std::filesystem::path& path) const;

    // The experts that a warm start should load first: per layer, the highest scores up to
    // the layer's quota, in a round-robin over layers so that every layer gets some early.
    std::vector<ExpertId> warm_start_order(const ExpertTable& table) const;

private:
    // The number of the expert's last lookup, or 0 when it has none. Only LRU reads it.
    std::uint64_t last_use(ExpertId id) const;
    // True when expert a leaves before expert b: the lower score, or for LRU the older last use.
    bool leaves_before(const ExpertTable& table, ExpertId a, ExpertId b) const;
    // The resident expert of `layer` that leaves first and can leave now.
    std::optional<ExpertId> lowest_evictable(const ExpertTable& table, int layer,
                                             std::uint64_t completed_value) const;
    // The same over every layer, or only over the layers that hold more than their quota.
    std::optional<ExpertId> lowest_evictable_of_layers(const ExpertTable& table, int skip_layer,
                                                       bool over_quota_only,
                                                       std::uint64_t completed_value) const;
    void rebalance();

    CachePolicyConfig config_;
    std::vector<int> quotas_;
    std::vector<LayerStats> totals_;
    std::vector<LayerStats> window_; // since the last rebalance
    std::uint64_t tokens_ = 0;
    // For Eviction::Lru only: the number of the last lookup of each expert, per layer, 0 for
    // never. The vectors grow at the first lookup of a layer, because the constructor does
    // not know the expert count.
    std::vector<std::vector<std::uint64_t>> last_use_;
    std::uint64_t lookups_ = 0;
};

} // namespace macinfer::experts
