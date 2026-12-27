// NoPE Sparse Multi-Query Attention (MQA) with DSA lightning indexer for Mistral 5 on the CPU
// (model/mistral5/layer.hpp; design doc: Models and weight formats). Ports
// MistralSparseMQAAttention and MistralLarge5Indexer from mistral/Mistral5-NemoChonk-Preview.
//
// Each `*` block uses NoPE MQA with n_kv_heads = 1 and head_dim = 256. The lightning indexer
// scores causal positions j <= t with sum_h (w[h] * w_scale) * relu(dot(q_idx[h], k_idx[j])),
// where w_scale = (index_head_dim^-0.5) * (index_heads^-0.5), and selects the top index_topk
// positions for sparse softmax attention.
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "core/quant.hpp"
#include "model/mistral5/layer.hpp"

namespace macinfer::mistral5 {
namespace {

float round_to_bf16_float(float x) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        bits = (bits & 0x007fffffu) != 0 ? (bits | 0x00400000u) : bits;
    } else {
        bits += 0x7fffu + ((bits >> 16u) & 1u);
    }
    return bf16_to_float(static_cast<std::uint16_t>(bits >> 16u));
}

std::vector<std::int32_t> pick_positions(const Mistral5Config& config, const SparseMqaState& state,
                                         std::span<const float> idx_q, std::span<const float> idx_w,
                                         std::int64_t position) {
    const auto total = static_cast<std::size_t>(position + 1);
    const auto topk = static_cast<std::size_t>(config.index_topk);
    if (total <= topk) {
        std::vector<std::int32_t> all(total);
        for (std::size_t j = 0; j < total; ++j) {
            all[j] = static_cast<std::int32_t>(j);
        }
        return all;
    }

    const auto idx_heads = static_cast<std::size_t>(config.index_heads);
    const auto idx_dim = static_cast<std::size_t>(config.index_head_dim);
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_dim)) *
                          (1.0f / std::sqrt(static_cast<float>(idx_heads)));

    std::vector<float> scores(total, 0.0f);
    for (std::size_t j = 0; j < total; ++j) {
        const float* key = state.indexer_keys.data() + j * idx_dim;
        float sum = 0.0f;
        for (std::size_t h = 0; h < idx_heads; ++h) {
            const float* qh = idx_q.data() + h * idx_dim;
            float dot = 0.0f;
            for (std::size_t d = 0; d < idx_dim; ++d) {
                dot += qh[d] * key[d];
            }
            sum += (idx_w[h] * w_scale) * std::max(dot, 0.0f);
        }
        scores[j] = sum;
    }

    std::vector<std::int32_t> order(total);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
        return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
    });
    order.resize(topk);
    return order;
}

} // namespace

std::vector<float> sparse_mqa(const SparseMqaWeights& w, const Mistral5Config& config,
                              bool has_indexer, SparseMqaState& state, std::span<const float> x,
                              std::vector<std::int32_t>* picks) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const std::size_t tokens = x.size() / hidden;
    const auto heads = static_cast<std::size_t>(config.num_heads);
    const auto head_dim = static_cast<std::size_t>(config.head_dim);
    const auto idx_heads = static_cast<std::size_t>(config.index_heads);
    const auto idx_dim = static_cast<std::size_t>(config.index_head_dim);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    assert(x.size() == tokens * hidden);

    const std::vector<float> q_all = linear(w.wq, x);
    const std::vector<float> k_all = linear(w.wk, x);
    const std::vector<float> v_all = linear(w.wv, x);

    std::vector<float> idx_q_all;
    std::vector<float> idx_k_all;
    std::vector<float> idx_w_all;
    if (has_indexer) {
        std::vector<float> q_in(x.begin(), x.end());
        layer_norm(q_in, w.indexer_q_norm_weight, w.indexer_q_norm_bias, config.indexer_norm_eps);
        idx_q_all = linear(w.indexer_wq_b, q_in);

        idx_k_all = linear(w.indexer_wk, x);
        layer_norm(idx_k_all, w.indexer_k_norm_weight, w.indexer_k_norm_bias,
                   config.indexer_norm_eps);
        idx_w_all = linear(w.indexer_weights_proj, x);
    }

    if (picks != nullptr) {
        picks->clear();
    }

    std::vector<float> out(tokens * heads * head_dim, 0.0f);
    std::vector<float> score_buf;

    for (std::size_t t = 0; t < tokens; ++t) {
        const std::int64_t position = state.length;
        const float* kt = k_all.data() + t * head_dim;
        const float* vt = v_all.data() + t * head_dim;
        if (config.bf16_kv_cache) {
            for (std::size_t d = 0; d < head_dim; ++d) {
                state.keys.push_back(round_to_bf16_float(kt[d]));
                state.values.push_back(round_to_bf16_float(vt[d]));
            }
        } else {
            state.keys.insert(state.keys.end(), kt, kt + head_dim);
            state.values.insert(state.values.end(), vt, vt + head_dim);
        }

        std::vector<std::int32_t> chosen;
        if (has_indexer) {
            const float* ik = idx_k_all.data() + t * idx_dim;
            if (config.bf16_kv_cache) {
                for (std::size_t d = 0; d < idx_dim; ++d) {
                    state.indexer_keys.push_back(round_to_bf16_float(ik[d]));
                }
            } else {
                state.indexer_keys.insert(state.indexer_keys.end(), ik, ik + idx_dim);
            }
            const auto iq = std::span<const float>(idx_q_all).subspan(t * idx_heads * idx_dim,
                                                                      idx_heads * idx_dim);
            const auto iw = std::span<const float>(idx_w_all).subspan(t * idx_heads, idx_heads);
            chosen = pick_positions(config, state, iq, iw, position);
        } else {
            chosen.resize(static_cast<std::size_t>(position + 1));
            std::iota(chosen.begin(), chosen.end(), 0);
        }
        if (picks != nullptr) {
            picks->insert(picks->end(), chosen.begin(), chosen.end());
        }

        score_buf.resize(chosen.size());
        const float* q_tok = q_all.data() + t * heads * head_dim;
        float* out_tok = out.data() + t * heads * head_dim;

        for (std::size_t h = 0; h < heads; ++h) {
            const float* qh = q_tok + h * head_dim;
            float max_s = -std::numeric_limits<float>::infinity();
            for (std::size_t idx = 0; idx < chosen.size(); ++idx) {
                const auto p = static_cast<std::size_t>(chosen[idx]);
                const float* kh = state.keys.data() + p * head_dim;
                float dot = 0.0f;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dot += qh[d] * kh[d];
                }
                const float s = dot * attn_scale;
                score_buf[idx] = s;
                max_s = std::max(max_s, s);
            }

            float denom = 0.0f;
            for (float& s : score_buf) {
                s = std::exp(s - max_s);
                denom += s;
            }
            const float inv = 1.0f / denom;

            float* dst = out_tok + h * head_dim;
            for (std::size_t idx = 0; idx < chosen.size(); ++idx) {
                const float weight = score_buf[idx] * inv;
                const auto p = static_cast<std::size_t>(chosen[idx]);
                const float* vh = state.values.data() + p * head_dim;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dst[d] += weight * vh[d];
                }
            }
        }
        ++state.length;
    }

    return linear(w.wo, out);
}

} // namespace macinfer::mistral5
