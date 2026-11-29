#include "experts/cache_simulator.hpp"

#include <algorithm>
#include <limits>

#include "experts/expert_table.hpp"

namespace macinfer::experts {

SimResult& SimResult::operator+=(const SimResult& other) {
    tokens += other.tokens;
    hits += other.hits;
    misses += other.misses;
    prefetch_reads += other.prefetch_reads;
    prefetch_hits += other.prefetch_hits;
    prefetch_waste += other.prefetch_waste;
    cancelled += other.cancelled;
    layer_lookups.resize(std::max(layer_lookups.size(), other.layer_lookups.size()), 0);
    layer_misses.resize(layer_lookups.size(), 0);
    for (std::size_t l = 0; l < other.layer_lookups.size(); ++l) {
        layer_lookups[l] += other.layer_lookups[l];
        layer_misses[l] += other.layer_misses[l];
    }
    return *this;
}

namespace {

// in_use_until of a guess that is still loading: no timeline value reaches it.
constexpr std::uint64_t kLoading = std::numeric_limits<std::uint64_t>::max();

class Simulation {
public:
    Simulation(int num_layers, int num_experts, const SimConfig& config)
        : config_(config), num_experts_(num_experts), index_(make_index(num_layers, num_experts)),
          table_(index_, config.slots), policy_(num_layers, config.slots, config.policy),
          pending_(static_cast<std::size_t>(num_layers),
                   std::vector<bool>(static_cast<std::size_t>(num_experts), false)) {
        result_.layer_lookups.assign(static_cast<std::size_t>(num_layers), 0);
        result_.layer_misses.assign(static_cast<std::size_t>(num_layers), 0);
    }

    Status run(std::span<const TokenRouting> tokens) {
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            counted_ = static_cast<int>(t) >= config_.warmup;
            const auto& token = tokens[t];
            for (int l = 0; l < static_cast<int>(token.experts.size()); ++l) {
                if (config_.guesses > 0 && !config_.acquire_first) {
                    prefetch(token, l + config_.depth, step_);
                }
                if (auto ok = acquire(l, token.experts[static_cast<std::size_t>(l)]); !ok) {
                    return ok;
                }
                // The timeline has not passed this layer's step yet, so the guesses cannot
                // evict the experts that the layer just took.
                if (config_.guesses > 0 && config_.acquire_first) {
                    prefetch(token, l + config_.depth, step_ - 1);
                }
            }
            policy_.end_token(table_);
            result_.tokens += counted_ ? 1 : 0;
        }
        return {};
    }

    const SimResult& result() const { return result_; }

private:
    static ExpertIndex make_index(int num_layers, int num_experts) {
        // One small part per expert: the simulator never reads a file.
        ExpertIndex index;
        for (int l = 0; l < num_layers; ++l) {
            ExpertLayer layer;
            layer.layer = l;
            layer.num_experts = num_experts;
            layer.parts = {{"expert", DType::U8, {1}, 0, 1}};
            index.layers.push_back(layer);
        }
        layout_experts(index.layers);
        return index;
    }

    // ExpertStore::start_load, with a read that finishes at once.
    bool start_load(ExpertId id, bool is_prefetch, std::uint64_t completed) {
        const auto choice = policy_.choose_slot(table_, id.layer, completed);
        if (!choice) {
            return false;
        }
        if (choice->victim) {
            if (table_.at(*choice->victim).prefetched && counted_) {
                result_.prefetch_waste += 1;
            }
            table_.release(choice->slot);
        }
        table_.assign(choice->slot, id);
        ExpertEntry& entry = table_.at(id);
        entry.prefetched = is_prefetch;
        // A guess waits in the read queue behind the reads that steps need, so in the engine
        // it is still loading, and cannot be evicted, until its layer comes. A demand read
        // ends inside its own acquire().
        entry.in_use_until = is_prefetch ? kLoading : 0;
        return true;
    }

    // ExpertStore::prefetch for the guesses of layer `target`. `completed` is the timeline
    // value that the store sees: the steps up to it are complete.
    void prefetch(const TokenRouting& token, int target, std::uint64_t completed) {
        const auto& ranking = config_.depth == 1 ? token.guess1 : token.guess2;
        const auto& probability = config_.depth == 1 ? token.guess1_p : token.guess2_p;
        if (target >= static_cast<int>(ranking.size())) {
            return;
        }
        const auto& ids = ranking[static_cast<std::size_t>(target)];
        const auto& p = probability[static_cast<std::size_t>(target)];
        std::size_t available = 0;
        for (std::size_t slot = 0; slot < table_.num_slots(); ++slot) {
            const auto owner = table_.owner(static_cast<int>(slot));
            if (!owner || CachePolicy::evictable(table_.at(*owner), completed)) {
                ++available;
            }
        }
        const auto count =
            std::min<std::size_t>(static_cast<std::size_t>(config_.guesses), ids.size());
        for (std::size_t i = 0; i < count; ++i) {
            if (i < p.size() && p[i] < config_.min_probability) {
                break; // ranked highest first: the rest are less likely still
            }
            const ExpertId id{target, ids[i]};
            if (ids[i] < 0 || ids[i] >= num_experts_ || table_.at(id).slot >= 0) {
                continue;
            }
            if (available <= static_cast<std::size_t>(config_.prefetch_reserve)) {
                break;
            }
            if (start_load(id, true, completed)) {
                pending_[static_cast<std::size_t>(target)][static_cast<std::size_t>(ids[i])] = true;
                result_.prefetch_reads += counted_ ? 1 : 0;
                --available;
            }
        }
    }

    // ExpertStore::acquire.
    Status acquire(int layer, const std::vector<int>& experts) {
        const std::uint64_t completed = step_;
        step_ += 1;
        const auto l = static_cast<std::size_t>(layer);
        // The guesses for this layer finish loading now: acquire() waits for the ones it uses.
        for (int e = 0; e < num_experts_; ++e) {
            ExpertEntry& entry = table_.at({layer, e});
            if (pending_[l][static_cast<std::size_t>(e)] && entry.slot >= 0) {
                entry.in_use_until = 0;
            }
        }
        for (const int e : experts) {
            if (e < 0 || e >= num_experts_) {
                return fail(ErrorCode::InvalidArgument, "the trace names expert {} of layer {}", e,
                            layer);
            }
            ExpertEntry& entry = table_.at({layer, e});
            const bool hit = entry.slot >= 0;
            policy_.record_lookup(table_, {layer, e}, hit);
            if (hit) {
                if (counted_) {
                    result_.hits += 1;
                    result_.prefetch_hits += entry.prefetched ? 1 : 0;
                }
                entry.prefetched = false;
                entry.in_use_until = std::max(entry.in_use_until, step_);
            }
        }
        // The guesses for this layer that the step did not take.
        for (int e = 0; e < num_experts_; ++e) {
            const auto ei = static_cast<std::size_t>(e);
            if (!pending_[l][ei]) {
                continue;
            }
            pending_[l][ei] = false;
            ExpertEntry& entry = table_.at({layer, e});
            if (config_.cancel_wrong && entry.prefetched && entry.slot >= 0) {
                table_.release(entry.slot);
                result_.cancelled += counted_ ? 1 : 0;
            }
        }
        for (const int e : experts) {
            if (table_.at({layer, e}).slot >= 0) {
                continue;
            }
            if (!start_load({layer, e}, false, completed)) {
                return fail(ErrorCode::OutOfMemory,
                            "{} slots cannot hold one step's experts and the prefetch reserve",
                            table_.num_slots());
            }
            table_.at({layer, e}).in_use_until = step_;
            if (counted_) {
                result_.misses += 1;
                result_.layer_misses[l] += 1;
            }
        }
        if (counted_) {
            result_.layer_lookups[l] += experts.size();
        }
        return {};
    }

    SimConfig config_;
    int num_experts_;
    ExpertIndex index_;
    ExpertTable table_;
    CachePolicy policy_;
    std::vector<std::vector<bool>> pending_; // guessed for the layer, not yet acquired
    std::uint64_t step_ = 0;                 // the runner's timeline: one value per acquire()
    bool counted_ = true;
    SimResult result_;
};

} // namespace

Result<SimResult> simulate(std::span<const TokenRouting> tokens, int num_layers, int num_experts,
                           const SimConfig& config) {
    if (num_layers <= 0 || num_experts <= 0 || config.slots == 0) {
        return fail(ErrorCode::InvalidArgument, "the simulator needs layers, experts and slots");
    }
    if (config.depth != 1 && config.depth != 2) {
        return fail(ErrorCode::InvalidArgument, "guess depth {}: the trace holds 1 and 2",
                    config.depth);
    }
    for (const auto& token : tokens) {
        if (static_cast<int>(token.experts.size()) > num_layers) {
            return fail(ErrorCode::InvalidArgument, "token {} has {} layers, the model {}",
                        token.token, token.experts.size(), num_layers);
        }
    }
    Simulation simulation(num_layers, num_experts, config);
    if (auto ok = simulation.run(tokens); !ok) {
        return forward_error(ok);
    }
    return simulation.result();
}

} // namespace macinfer::experts
