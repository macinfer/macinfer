#include "experts/cache_policy.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>

#include "core/file_io.hpp"

namespace macinfer::experts {

CachePolicy::CachePolicy(int num_layers, std::size_t num_slots, CachePolicyConfig config)
    : config_(config), quotas_(static_cast<std::size_t>(num_layers), 0),
      totals_(static_cast<std::size_t>(num_layers)), window_(static_cast<std::size_t>(num_layers)),
      last_use_(static_cast<std::size_t>(num_layers)) {
    // Equal shares; the first layers get one more slot when the division leaves a remainder.
    const auto layers = static_cast<std::size_t>(num_layers);
    for (std::size_t l = 0; l < layers; ++l) {
        quotas_[l] = static_cast<int>(num_slots / layers + (l < num_slots % layers ? 1 : 0));
    }
}

void CachePolicy::record_lookup(ExpertTable& table, ExpertId id, bool hit) {
    auto& total = totals_[static_cast<std::size_t>(id.layer)];
    auto& window = window_[static_cast<std::size_t>(id.layer)];
    if (hit) {
        total.hits += 1;
        window.hits += 1;
    } else {
        total.misses += 1;
        window.misses += 1;
    }
    table.at(id).score += 1.0f;
    // The engine's default eviction never reads the last use, so it does not pay to keep it.
    if (config_.eviction == Eviction::Lru) {
        auto& uses = last_use_[static_cast<std::size_t>(id.layer)];
        const auto experts = static_cast<std::size_t>(table.num_experts(id.layer));
        if (uses.size() < experts) {
            uses.resize(experts, 0);
        }
        uses[static_cast<std::size_t>(id.expert)] = ++lookups_;
    }
}

void CachePolicy::end_token(ExpertTable& table) {
    tokens_ += 1;
    if (config_.halving_period > 0 && tokens_ % config_.halving_period == 0) {
        for (ExpertEntry& entry : table.entries()) {
            entry.score *= 0.5f;
        }
    }
    if (config_.rebalance_period > 0 && tokens_ % config_.rebalance_period == 0) {
        rebalance();
    }
}

void CachePolicy::rebalance() {
    int giver = -1;
    int taker = -1;
    for (int l = 0; l < static_cast<int>(quotas_.size()); ++l) {
        const double rate = window_[static_cast<std::size_t>(l)].miss_rate();
        if (taker < 0 || rate > window_[static_cast<std::size_t>(taker)].miss_rate()) {
            taker = l;
        }
        if (quotas_[static_cast<std::size_t>(l)] > config_.min_quota &&
            (giver < 0 || rate < window_[static_cast<std::size_t>(giver)].miss_rate())) {
            giver = l;
        }
    }
    if (giver >= 0 && taker >= 0 && giver != taker &&
        window_[static_cast<std::size_t>(taker)].miss_rate() >
            window_[static_cast<std::size_t>(giver)].miss_rate()) {
        quotas_[static_cast<std::size_t>(giver)] -= 1;
        quotas_[static_cast<std::size_t>(taker)] += 1;
    }
    std::ranges::fill(window_, LayerStats{});
}

std::uint64_t CachePolicy::last_use(ExpertId id) const {
    const auto& uses = last_use_[static_cast<std::size_t>(id.layer)];
    const auto e = static_cast<std::size_t>(id.expert);
    return e < uses.size() ? uses[e] : 0;
}

bool CachePolicy::leaves_before(const ExpertTable& table, ExpertId a, ExpertId b) const {
    if (config_.eviction == Eviction::Lru) {
        return last_use(a) < last_use(b);
    }
    return table.at(a).score < table.at(b).score;
}

std::optional<ExpertId> CachePolicy::lowest_evictable(const ExpertTable& table, int layer,
                                                      std::uint64_t completed_value) const {
    // Scan only resident experts of the layer. The resident list is unordered, so break ties
    // by lower expert id to keep replays identical on every run.
    const auto entries = table.layer_entries(layer);
    const auto resident = table.resident_experts(layer);
    if (config_.eviction == Eviction::Lru) {
        int best_expert = -1;
        std::uint64_t best_use = 0;
        for (const int e : resident) {
            const ExpertEntry& entry = entries[static_cast<std::size_t>(e)];
            if (evictable(entry, completed_value)) {
                const std::uint64_t used = last_use({layer, e});
                if (best_expert < 0 || used < best_use || (used == best_use && e < best_expert)) {
                    best_expert = e;
                    best_use = used;
                }
            }
        }
        return best_expert >= 0 ? std::optional<ExpertId>{{layer, best_expert}} : std::nullopt;
    }
    // The engine runs this loop for each miss and each guess. It compares the float scores
    // directly: a comparison through a shared helper made the policy 3 to 4% slower (ADR-050).
    int best_expert = -1;
    float best_score = 0.0f;
    for (const int e : resident) {
        const ExpertEntry& entry = entries[static_cast<std::size_t>(e)];
        if (evictable(entry, completed_value) && (best_expert < 0 || entry.score < best_score ||
                                                  (entry.score == best_score && e < best_expert))) {
            best_expert = e;
            best_score = entry.score;
        }
    }
    return best_expert >= 0 ? std::optional<ExpertId>{{layer, best_expert}} : std::nullopt;
}

std::optional<ExpertId>
CachePolicy::lowest_evictable_of_layers(const ExpertTable& table, int skip_layer,
                                        bool over_quota_only, std::uint64_t completed_value) const {
    // On a tie the expert of the lower layer leaves.
    std::optional<ExpertId> best;
    if (config_.eviction == Eviction::Scores) {
        float best_score = 0.0f;
        for (int l = 0; l < table.num_layers(); ++l) {
            if (l == skip_layer || (over_quota_only && table.resident_count(l) <= quota(l))) {
                continue;
            }
            const auto candidate = lowest_evictable(table, l, completed_value);
            if (candidate) {
                const float score = table.at(*candidate).score;
                if (!best || score < best_score) {
                    best = candidate;
                    best_score = score;
                }
            }
        }
        return best;
    }
    for (int l = 0; l < table.num_layers(); ++l) {
        if (l == skip_layer || (over_quota_only && table.resident_count(l) <= quota(l))) {
            continue;
        }
        const auto candidate = lowest_evictable(table, l, completed_value);
        if (candidate && (!best || leaves_before(table, *candidate, *best))) {
            best = candidate;
        }
    }
    return best;
}

std::optional<CachePolicy::Choice> CachePolicy::choose_slot(const ExpertTable& table, int layer,
                                                            std::uint64_t completed_value) const {
    // One pool for all layers (a baseline): a free slot, else the weakest expert anywhere.
    if (config_.shared_pool) {
        if (const auto free = table.free_slot()) {
            return Choice{*free, std::nullopt};
        }
        if (const auto victim = lowest_evictable_of_layers(table, -1, false, completed_value)) {
            return Choice{table.at(*victim).slot, victim};
        }
        return std::nullopt;
    }

    const bool under_quota = table.resident_count(layer) < quota(layer);

    // 1. Under quota and a slot is free: take it.
    if (under_quota) {
        if (const auto free = table.free_slot()) {
            return Choice{*free, std::nullopt};
        }
    }
    // 2. At or over quota: evict the weakest expert of this layer.
    if (!under_quota) {
        if (const auto victim = lowest_evictable(table, layer, completed_value)) {
            return Choice{table.at(*victim).slot, victim};
        }
    }
    // 3. Take a slot back from a layer that holds more than its quota. Quotas move during
    //    rebalancing, and the slots follow lazily, here.
    if (const auto victim = lowest_evictable_of_layers(table, layer, true, completed_value)) {
        return Choice{table.at(*victim).slot, victim};
    }
    // 4. A free slot even above the quota, then any evictable expert of this layer.
    if (const auto free = table.free_slot()) {
        return Choice{*free, std::nullopt};
    }
    if (const auto own = lowest_evictable(table, layer, completed_value)) {
        return Choice{table.at(*own).slot, own};
    }
    // 5. Last resort: the weakest evictable expert of any layer, even one within its quota.
    //    Quotas steer the cache; they must never make a read fail while a slot could be
    //    freed. In a tiny pool, slots still loading prefetches can leave only this choice.
    if (const auto victim = lowest_evictable_of_layers(table, -1, false, completed_value)) {
        return Choice{table.at(*victim).slot, victim};
    }
    return std::nullopt;
}

Status CachePolicy::save_scores(const ExpertTable& table, const std::filesystem::path& path) const {
    nlohmann::json root;
    root["format"] = "macinfer-expert-scores";
    root["tokens"] = tokens_;
    root["layers"] = nlohmann::json::array();
    for (int l = 0; l < table.num_layers(); ++l) {
        std::vector<float> scores;
        scores.reserve(static_cast<std::size_t>(table.num_experts(l)));
        for (int e = 0; e < table.num_experts(l); ++e) {
            scores.push_back(table.at({l, e}).score);
        }
        root["layers"].push_back(scores);
    }
    return write_text_file(path, root.dump() + "\n");
}

Status CachePolicy::load_scores(ExpertTable& table, const std::filesystem::path& path) const {
    auto text = read_text_file(path);
    if (!text) {
        return forward_error(text);
    }
    const auto root = nlohmann::json::parse(*text, nullptr, false);
    if (root.is_discarded() || root.value("format", "") != "macinfer-expert-scores" ||
        !root["layers"].is_array() ||
        static_cast<int>(root["layers"].size()) != table.num_layers()) {
        return fail(ErrorCode::Format, "{} does not match this model", path.string());
    }
    for (int l = 0; l < table.num_layers(); ++l) {
        const auto scores = root["layers"][static_cast<std::size_t>(l)].get<std::vector<float>>();
        if (static_cast<int>(scores.size()) != table.num_experts(l)) {
            return fail(ErrorCode::Format, "{}: layer {} has another expert count", path.string(),
                        l);
        }
        for (int e = 0; e < table.num_experts(l); ++e) {
            table.at({l, e}).score = scores[static_cast<std::size_t>(e)];
        }
    }
    return {};
}

std::vector<ExpertId> CachePolicy::warm_start_order(const ExpertTable& table) const {
    std::vector<std::vector<ExpertId>> per_layer(static_cast<std::size_t>(table.num_layers()));
    for (int l = 0; l < table.num_layers(); ++l) {
        auto& list = per_layer[static_cast<std::size_t>(l)];
        for (int e = 0; e < table.num_experts(l); ++e) {
            if (table.at({l, e}).score > 0.0f) {
                list.push_back({l, e});
            }
        }
        std::ranges::stable_sort(list, [&](const ExpertId& a, const ExpertId& b) {
            return table.at(a).score > table.at(b).score;
        });
        if (static_cast<int>(list.size()) > quota(l)) {
            list.resize(static_cast<std::size_t>(quota(l)));
        }
    }
    std::vector<ExpertId> order;
    for (std::size_t rank = 0;; ++rank) {
        bool any = false;
        for (const auto& list : per_layer) {
            if (rank < list.size()) {
                order.push_back(list[rank]);
                any = true;
            }
        }
        if (!any) {
            break;
        }
    }
    return order;
}

} // namespace macinfer::experts
