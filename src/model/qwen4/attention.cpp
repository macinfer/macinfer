// The Qwen Sparse Attention (QSA) of Qwen 4 on the CPU (model/qwen4/layer.hpp; design doc: Models
// and weight formats). Milestone 11 ports Qwen4MoeTextAttention and Qwen4MoeTextQSAIndexer of
// transformers 5.26.0.
//
// The attention is grouped-query attention, but each token reads only some past positions:
//   1. The indexer has index_heads query heads and one key head. The keys of each group of
//      compress_ratio tokens become one group key: their mean, a norm, and RoPE at the
//      group's first position. A group counts once all its tokens are there.
//   2. A token scores each finished group: the sum over its index heads of
//      relu(query . group key), divided by sqrt(index_head_dim). It keeps the best
//      index_budget / compress_ratio groups, and the tokens of the unfinished group, its own
//      token included.
//   3. The attention reads the keys and values of those positions only. The query
//      projection also gives a gate per value: the output is multiplied by sigmoid(gate)
//      before the output projection.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>

#include "model/qwen4/layer.hpp"

namespace macinfer::qwen4 {
namespace {

// The positions that the token at `position` reads, in the indexer's order: the picked
// groups' tokens by falling score, -1 for each pick without a group, then the unfinished
// group's tokens. index_budget + compress_ratio - 1 entries.
std::vector<std::int32_t> pick(const Qwen4Config& config, const AttentionState& state,
                               std::span<const float> index_q, std::int64_t position) {
    const auto ratio = static_cast<std::int64_t>(config.compress_ratio);
    const auto dim = static_cast<std::size_t>(config.index_head_dim);
    const auto heads = static_cast<std::size_t>(config.index_heads);
    const std::int64_t finished = (position + 1) / ratio;
    std::vector<float> scores(static_cast<std::size_t>(finished));
    for (std::int64_t g = 0; g < finished; ++g) {
        const float* key = state.group_keys.data() + static_cast<std::size_t>(g) * dim;
        float total = 0.0f;
        for (std::size_t h = 0; h < heads; ++h) {
            float dot = 0.0f;
            for (std::size_t i = 0; i < dim; ++i) {
                dot += index_q[h * dim + i] * key[i];
            }
            total += std::max(dot, 0.0f);
        }
        scores[static_cast<std::size_t>(g)] = total / std::sqrt(static_cast<float>(dim));
    }
    // Equal scores keep the lower group first, as the reference's deterministic mode does.
    // After the ReLU, several groups often score exactly 0, and torch.topk returns them in an
    // order that PyTorch does not define.
    std::vector<std::int64_t> order(scores.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
        return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
    });
    const auto groups = static_cast<std::size_t>(config.index_groups());
    std::vector<std::int32_t> picks;
    for (std::size_t i = 0; i < groups; ++i) {
        for (std::int64_t offset = 0; offset < ratio; ++offset) {
            picks.push_back(i < order.size() ? static_cast<std::int32_t>(order[i] * ratio + offset)
                                             : -1);
        }
    }
    for (std::int64_t offset = 0; offset + 1 < ratio; ++offset) {
        const std::int64_t tail = finished * ratio + offset;
        picks.push_back(tail <= position ? static_cast<std::int32_t>(tail) : -1);
    }
    return picks;
}

} // namespace

std::vector<float> sparse_attention(const AttentionWeights& w, const Qwen4Config& config,
                                    const Rope& rope, AttentionState& state,
                                    std::span<const float> x, std::vector<std::int32_t>* picks) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const std::size_t tokens = x.size() / hidden;
    const auto heads = static_cast<std::size_t>(config.num_heads);
    const auto kv_heads = static_cast<std::size_t>(config.num_kv_heads);
    const auto head_dim = static_cast<std::size_t>(config.head_dim);
    const auto index_heads = static_cast<std::size_t>(config.index_heads);
    const auto index_dim = static_cast<std::size_t>(config.index_head_dim);
    const auto ratio = static_cast<std::size_t>(config.compress_ratio);
    const std::size_t per_kv = heads / kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const auto q_all = linear(w.q, x);
    const auto k_all = linear(w.k, x);
    const auto v_all = linear(w.v, x);
    const auto index_all = linear(w.index_qk, x);
    if (picks != nullptr) {
        picks->clear();
    }

    std::vector<float> out(tokens * heads * head_dim);
    std::vector<float> query(heads * head_dim);
    std::vector<float> gate(heads * head_dim);
    for (std::size_t t = 0; t < tokens; ++t) {
        const std::int64_t position = state.length;
        // The query projection gives [query | gate] per head.
        const float* q_row = q_all.data() + t * heads * 2 * head_dim;
        for (std::size_t h = 0; h < heads; ++h) {
            std::copy_n(q_row + h * 2 * head_dim, head_dim, query.data() + h * head_dim);
            std::copy_n(q_row + h * 2 * head_dim + head_dim, head_dim, gate.data() + h * head_dim);
        }
        rms_norm(query, w.q_norm, config.rms_norm_eps);
        rope.apply(query, head_dim, position);
        std::vector<float> key(k_all.begin() + static_cast<std::ptrdiff_t>(t * kv_heads * head_dim),
                               k_all.begin() +
                                   static_cast<std::ptrdiff_t>((t + 1) * kv_heads * head_dim));
        rms_norm(key, w.k_norm, config.rms_norm_eps);
        rope.apply(key, head_dim, position);
        std::vector<float> value(
            v_all.begin() + static_cast<std::ptrdiff_t>(t * kv_heads * head_dim),
            v_all.begin() + static_cast<std::ptrdiff_t>((t + 1) * kv_heads * head_dim));
        if (config.bf16_kv_cache) {
            round_to_bf16(key);
            round_to_bf16(value);
        }
        state.keys.insert(state.keys.end(), key.begin(), key.end());
        state.values.insert(state.values.end(), value.begin(), value.end());

        // The indexer: its queries, and the group key when this token finishes a group.
        const float* index_row = index_all.data() + t * (index_heads + 1) * index_dim;
        std::vector<float> index_q(index_row, index_row + index_heads * index_dim);
        rms_norm(index_q, w.index_q_norm, config.rms_norm_eps);
        rope.apply(index_q, index_dim, position);
        // The cache keeps the unfinished group's keys and the group keys in the model's
        // dtype too, as it keeps the keys and values.
        std::vector<float> index_k(index_row + index_heads * index_dim,
                                   index_row + (index_heads + 1) * index_dim);
        if (config.bf16_kv_cache) {
            round_to_bf16(index_k);
        }
        state.open_group.insert(state.open_group.end(), index_k.begin(), index_k.end());
        if (state.open_group.size() == ratio * index_dim) {
            std::vector<float> group_key(index_dim, 0.0f);
            for (std::size_t r = 0; r < ratio; ++r) {
                for (std::size_t i = 0; i < index_dim; ++i) {
                    group_key[i] += state.open_group[r * index_dim + i];
                }
            }
            for (float& v : group_key) {
                v /= static_cast<float>(ratio);
            }
            rms_norm(group_key, w.index_k_norm, config.rms_norm_eps);
            rope.apply(group_key, index_dim, position + 1 - static_cast<std::int64_t>(ratio));
            if (config.bf16_kv_cache) {
                round_to_bf16(group_key);
            }
            state.group_keys.insert(state.group_keys.end(), group_key.begin(), group_key.end());
            state.open_group.clear();
        }
        const auto chosen = pick(config, state, index_q, position);
        if (picks != nullptr) {
            picks->insert(picks->end(), chosen.begin(), chosen.end());
        }

        // Attention over the chosen positions.
        for (std::size_t h = 0; h < heads; ++h) {
            const std::size_t kv = h / per_kv;
            const float* q = query.data() + h * head_dim;
            std::vector<float> weights;
            std::vector<std::int32_t> used;
            float top = -std::numeric_limits<float>::infinity();
            for (const std::int32_t p : chosen) {
                if (p < 0) {
                    continue;
                }
                const float* k =
                    state.keys.data() + (static_cast<std::size_t>(p) * kv_heads + kv) * head_dim;
                float dot = 0.0f;
                for (std::size_t i = 0; i < head_dim; ++i) {
                    dot += q[i] * k[i];
                }
                weights.push_back(dot * scale);
                used.push_back(p);
                top = std::max(top, dot * scale);
            }
            float sum = 0.0f;
            for (float& weight : weights) {
                weight = std::exp(weight - top);
                sum += weight;
            }
            float* o = out.data() + t * heads * head_dim + h * head_dim;
            for (std::size_t j = 0; j < used.size(); ++j) {
                const float* v = state.values.data() +
                                 (static_cast<std::size_t>(used[j]) * kv_heads + kv) * head_dim;
                const float p = weights[j] / sum;
                for (std::size_t i = 0; i < head_dim; ++i) {
                    o[i] += p * v[i];
                }
            }
            for (std::size_t i = 0; i < head_dim; ++i) {
                o[i] *= sigmoid(gate[h * head_dim + i]);
            }
        }
        ++state.length;
    }
    return linear(w.o, out);
}

} // namespace macinfer::qwen4
