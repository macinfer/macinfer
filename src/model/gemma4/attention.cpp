// The sliding-window and global attention of Gemma 4 on the CPU (model/gemma4/attention.hpp;
// design doc: Models and weight formats; ADR-099).
#include "model/gemma4/attention.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "model/gemma4/ops.hpp"

namespace macinfer::gemma4 {
namespace {

void round_to_bf16(std::span<float> values) {
    for (float& x : values) {
        std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
        // NaN stays NaN; finite values round to nearest even bfloat16.
        if ((bits & 0x7F800000u) != 0x7F800000u) {
            bits += 0x7FFFu + ((bits >> 16) & 1u);
        }
        x = std::bit_cast<float>(bits & 0xFFFF0000u);
    }
}

} // namespace

void attention(const Gemma4Config& config, int layer, const AttentionWeights& w,
               AttentionState& state, std::span<const float> x, std::span<float> out) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const std::size_t tokens = x.size() / hidden;
    assert(x.size() == tokens * hidden && out.size() == tokens * hidden);
    if (tokens == 0) {
        return;
    }

    const auto heads = static_cast<std::size_t>(config.num_heads);
    const auto kv_heads = static_cast<std::size_t>(config.kv_heads_of(layer));
    const auto head_dim = static_cast<std::size_t>(config.head_dim_of(layer));
    const std::size_t q_dim = heads * head_dim;
    const std::size_t kv_dim = kv_heads * head_dim;
    const std::size_t groups = heads / kv_heads;
    const bool is_full = config.is_full(layer);
    const bool k_eq_v = config.k_eq_v_of(layer);
    const long start_pos = state.length;
    if (!state.inv_freq_ready) {
        state.inv_freq = make_rope_inv_freq(config.head_dim_of(layer), config.rope_of(layer));
        state.inv_freq_ready = true;
    }

    std::vector<float> q(tokens * q_dim);
    std::vector<float> k(tokens * kv_dim);

    linear(w.wq, x, q);
    rms_norm(q, w.q_norm, config.rms_norm_eps);
    apply_rope(q, heads, head_dim, start_pos, state.inv_freq);

    linear(w.wk, x, k);
    // In attention_k_eq_v layers, values share the raw k_proj output before k_norm and RoPE.
    std::vector<float> v;
    if (k_eq_v) {
        v = k;
    } else {
        v.resize(tokens * kv_dim);
        linear(w.wv, x, v);
    }
    rms_norm(k, w.k_norm, config.rms_norm_eps);
    apply_rope(k, kv_heads, head_dim, start_pos, state.inv_freq);
    unit_rms_norm(v, head_dim, config.rms_norm_eps);
    if (config.bf16_kv_cache) {
        round_to_bf16(k);
        round_to_bf16(v);
    }

    state.keys.insert(state.keys.end(), k.begin(), k.end());
    state.values.insert(state.values.end(), v.begin(), v.end());
    state.length += static_cast<long>(tokens);

    std::vector<float> context(tokens * q_dim);
    std::vector<float> scores;
    for (std::size_t t = 0; t < tokens; ++t) {
        const long q_pos = start_pos + static_cast<long>(t);
        const long first =
            is_full ? 0L : std::max(0L, q_pos - static_cast<long>(config.sliding_window) + 1L);
        const auto span_len = static_cast<std::size_t>(q_pos - first + 1L);
        scores.resize(span_len);

        for (std::size_t h = 0; h < heads; ++h) {
            const std::size_t kv_h = h / groups;
            const float* q_ptr = q.data() + (t * heads + h) * head_dim;
            const std::size_t base = static_cast<std::size_t>(first) * kv_dim + kv_h * head_dim;
            const float* k_base = state.keys.data() + base;
            const float* v_base = state.values.data() + base;

            // Gemma 4 uses attention scaling 1.0 because q_norm and k_norm normalize heads.
            // Each key row for kv_h sits at stride kv_dim inside state.keys.
            cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<__LAPACK_int>(span_len),
                        static_cast<__LAPACK_int>(head_dim), 1.0f, k_base,
                        static_cast<__LAPACK_int>(kv_dim), q_ptr, 1, 0.0f, scores.data(), 1);

            float max_score = -std::numeric_limits<float>::infinity();
            for (std::size_t s = 0; s < span_len; ++s) {
                max_score = std::max(max_score, scores[s]);
            }
            double sum = 0.0;
            for (std::size_t s = 0; s < span_len; ++s) {
                scores[s] = std::exp(scores[s] - max_score);
                sum += scores[s];
            }
            const float inv_sum = static_cast<float>(1.0 / sum);
            for (std::size_t s = 0; s < span_len; ++s) {
                scores[s] *= inv_sum;
            }

            float* dst = context.data() + (t * heads + h) * head_dim;
            cblas_sgemv(CblasRowMajor, CblasTrans, static_cast<__LAPACK_int>(span_len),
                        static_cast<__LAPACK_int>(head_dim), 1.0f, v_base,
                        static_cast<__LAPACK_int>(kv_dim), scores.data(), 1, 0.0f, dst, 1);
        }
    }

    linear(w.wo, context, out);
}

} // namespace macinfer::gemma4
