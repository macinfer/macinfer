// DeepSeek Sparse Attention (DSA) with pooled-key indexer for GLM-5.3-Flash on the CPU
// (model/glm5_next/layer.hpp; design doc: Models and weight formats). Ports Glm5NextTextAttention
// and Glm5NextTextIndexer of transformers 5.26.0.
//
// GLM-5.3-Flash uses pure NoPE MLA (qk_rope_head_dim = 0). The indexer compresses every complete
// group of index_kpool (4) tokens into one key using a learned softmax over per-token gates plus
// positional biases, scores all complete groups with ReLU(q . k / sqrt(dim)) weighted by
// weights_proj(x) / sqrt(index_heads), and selects the top index_topk / index_kpool groups plus
// any unfinished tail tokens when index_kpool_always_select_tail is enabled.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

#include "model/glm5_next/layer.hpp"

namespace macinfer::glm5_next {
namespace {

std::vector<std::int32_t> pick_positions(const Glm5NextConfig& config, const DsaState& state,
                                         std::span<const float> idx_q, std::span<const float> idx_w,
                                         std::int64_t position) {
    const auto kpool = static_cast<std::int64_t>(config.index_kpool);
    const auto idx_heads = static_cast<std::size_t>(config.index_heads);
    const auto idx_dim = static_cast<std::size_t>(config.index_head_dim);
    const std::int64_t complete = (position + 1) / kpool;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(idx_dim));
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_heads));

    std::vector<float> scores(static_cast<std::size_t>(complete), 0.0f);
    for (std::int64_t g = 0; g < complete; ++g) {
        const float* key = state.group_keys.data() + static_cast<std::size_t>(g) * idx_dim;
        float total = 0.0f;
        for (std::size_t h = 0; h < idx_heads; ++h) {
            const float* qh = idx_q.data() + h * idx_dim;
            float dot = 0.0f;
            for (std::size_t d = 0; d < idx_dim; ++d) {
                dot += qh[d] * key[d];
            }
            const float relu_s = std::max(dot * q_scale, 0.0f);
            total += (idx_w[h] * w_scale) * relu_s;
        }
        scores[static_cast<std::size_t>(g)] = total;
    }

    // Stable descending sort keeps lower group index first on ties, matching deterministic topk.
    std::vector<std::int64_t> order(scores.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
        return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
    });

    const auto budget_groups = static_cast<std::size_t>(config.index_groups());
    std::vector<std::int32_t> picks;
    picks.reserve(static_cast<std::size_t>(config.index_pick_width()));
    for (std::size_t i = 0; i < budget_groups; ++i) {
        for (std::int64_t off = 0; off < kpool; ++off) {
            picks.push_back(i < order.size() ? static_cast<std::int32_t>(order[i] * kpool + off)
                                             : -1);
        }
    }
    if (config.index_kpool_always_select_tail) {
        for (std::int64_t off = 0; off + 1 < kpool; ++off) {
            const std::int64_t tail_pos = complete * kpool + off;
            picks.push_back(tail_pos <= position ? static_cast<std::int32_t>(tail_pos) : -1);
        }
    }
    return picks;
}

} // namespace

std::vector<float> dsa(const DsaWeights& w, const Glm5NextConfig& config, DsaState& state,
                       std::span<const float> x, std::vector<std::int32_t>* picks) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const std::size_t tokens = x.size() / hidden;
    const auto heads = static_cast<std::size_t>(config.num_heads);
    const auto qk_dim = static_cast<std::size_t>(config.qk_nope_head_dim);
    const auto v_dim = static_cast<std::size_t>(config.v_head_dim);
    const auto q_lora = static_cast<std::size_t>(config.q_lora_rank);
    const auto idx_heads = static_cast<std::size_t>(config.index_heads);
    const auto idx_dim = static_cast<std::size_t>(config.index_head_dim);
    const auto kpool = static_cast<std::size_t>(config.index_kpool);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(qk_dim));
    assert(x.size() == tokens * hidden);

    std::vector<float> q_resid = linear(w.q_a_proj, x);
    rms_norm(q_resid, w.q_a_layernorm, config.rms_norm_eps);
    const std::vector<float> q_all = linear(w.q_b_proj, q_resid);

    std::vector<float> kv_latent = linear(w.kv_a_proj, x);
    rms_norm(kv_latent, w.kv_a_layernorm, config.rms_norm_eps);
    const std::vector<float> kv_all = linear(w.kv_b_proj, kv_latent);

    const std::vector<float> idx_q_all = linear(w.indexer_wq_b, q_resid);
    std::vector<float> idx_k_all = linear(w.indexer_wk, x);
    layer_norm(idx_k_all, w.indexer_k_norm_weight, w.indexer_k_norm_bias, 1e-6f);
    const std::vector<float> idx_gate_all = linear(w.indexer_compress_gate, x);
    const std::vector<float> idx_w_all = linear(w.indexer_weights_proj, x);

    if (picks != nullptr) {
        picks->clear();
    }

    std::vector<float> out(tokens * heads * v_dim, 0.0f);
    const std::size_t kv_stride = heads * (qk_dim + v_dim);
    std::vector<float> score_buf;
    std::vector<std::int32_t> pos_buf;

    for (std::size_t t = 0; t < tokens; ++t) {
        const std::int64_t position = state.length;
        // Split expanded kv_b_proj output [heads][qk_dim + v_dim] into cached K and V.
        const float* kv_row = kv_all.data() + t * kv_stride;
        const std::size_t k_old = state.keys.size();
        const std::size_t v_old = state.values.size();
        state.keys.resize(k_old + heads * qk_dim);
        state.values.resize(v_old + heads * v_dim);
        for (std::size_t h = 0; h < heads; ++h) {
            const float* src = kv_row + h * (qk_dim + v_dim);
            std::copy_n(src, qk_dim, state.keys.data() + k_old + h * qk_dim);
            std::copy_n(src + qk_dim, v_dim, state.values.data() + v_old + h * v_dim);
        }

        // Accumulate indexer keys and gates into the current compression group.
        const float* ik = idx_k_all.data() + t * idx_dim;
        const float* ig = idx_gate_all.data() + t * idx_dim;
        state.open_keys.insert(state.open_keys.end(), ik, ik + idx_dim);
        state.open_gates.insert(state.open_gates.end(), ig, ig + idx_dim);
        if (state.open_keys.size() == kpool * idx_dim) {
            std::vector<float> group_key(idx_dim, 0.0f);
            for (std::size_t d = 0; d < idx_dim; ++d) {
                float best = -std::numeric_limits<float>::infinity();
                for (std::size_t r = 0; r < kpool; ++r) {
                    const float logit =
                        state.open_gates[r * idx_dim + d] + w.indexer_compress_ape[r * idx_dim + d];
                    best = std::max(best, logit);
                }
                float sum = 0.0f;
                float weighted = 0.0f;
                for (std::size_t r = 0; r < kpool; ++r) {
                    const float logit =
                        state.open_gates[r * idx_dim + d] + w.indexer_compress_ape[r * idx_dim + d];
                    const float weight = std::exp(logit - best);
                    sum += weight;
                    weighted += weight * state.open_keys[r * idx_dim + d];
                }
                group_key[d] = weighted / sum;
            }
            state.group_keys.insert(state.group_keys.end(), group_key.begin(), group_key.end());
            state.open_keys.clear();
            state.open_gates.clear();
        }

        const auto iq =
            std::span<const float>(idx_q_all).subspan(t * idx_heads * idx_dim, idx_heads * idx_dim);
        const auto iw = std::span<const float>(idx_w_all).subspan(t * idx_heads, idx_heads);
        const std::vector<std::int32_t> chosen = pick_positions(config, state, iq, iw, position);
        if (picks != nullptr) {
            picks->insert(picks->end(), chosen.begin(), chosen.end());
        }

        const float* q_tok = q_all.data() + t * heads * qk_dim;
        for (std::size_t h = 0; h < heads; ++h) {
            const float* qh = q_tok + h * qk_dim;
            score_buf.clear();
            pos_buf.clear();
            float top = -std::numeric_limits<float>::infinity();
            for (const std::int32_t p : chosen) {
                if (p < 0) {
                    continue;
                }
                const float* kh =
                    state.keys.data() + (static_cast<std::size_t>(p) * heads + h) * qk_dim;
                float dot = 0.0f;
                for (std::size_t d = 0; d < qk_dim; ++d) {
                    dot += qh[d] * kh[d];
                }
                const float s = dot * attn_scale;
                score_buf.push_back(s);
                pos_buf.push_back(p);
                top = std::max(top, s);
            }
            float sum = 0.0f;
            for (float& s : score_buf) {
                s = std::exp(s - top);
                sum += s;
            }
            float* oh = out.data() + (t * heads + h) * v_dim;
            for (std::size_t j = 0; j < pos_buf.size(); ++j) {
                const float* vh = state.values.data() +
                                  (static_cast<std::size_t>(pos_buf[j]) * heads + h) * v_dim;
                const float prob = score_buf[j] / sum;
                for (std::size_t d = 0; d < v_dim; ++d) {
                    oh[d] += prob * vh[d];
                }
            }
        }
        ++state.length;
    }

    (void)q_lora;
    return linear(w.o_proj, out);
}

} // namespace macinfer::glm5_next
