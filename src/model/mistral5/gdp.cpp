// Gated DeltaProduct (GDP) linear attention for Mistral 5 on the CPU (model/mistral5/layer.hpp;
// design doc: Models and weight formats). Ports MistralGDPAttention from
// mistral/Mistral5-NemoChonk-Preview.
//
// Each head keeps a recurrent state S of [v_head_dim][qk_head_dim] float32 values. For each
// token, after a width-4 causal SiLU depthwise convolution on [q, k, v]:
//   1. Decay once: S *= exp(g), where g = -exp(A_log) * softplus(decay + dt_bias), optionally
//      clamped below at gdp_decay_lower_bound.
//   2. Apply num_householder (3) delta-rule updates:
//        k_p = l2_norm(k[h, p], 1e-6)
//        v_hat = S @ k_p
//        delta = sigmoid(beta_logits[h, p]) * (v[h, p] - v_hat)
//        S += outer(delta, k_p)
//   3. Readout: out = S @ (l2_norm(q[h], 1e-6) / sqrt(qk_head_dim))
//   4. Gate-first group RMSNorm: RMSNorm(out * silu(gate)) * o_norm, then wo projection.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

#include "model/mistral5/layer.hpp"

namespace macinfer::mistral5 {

GdpState::GdpState(const Mistral5Config& config)
    : conv(static_cast<std::size_t>(config.gdp_conv_channels()),
           static_cast<std::size_t>(config.gdp_conv_kernel)),
      state(static_cast<std::size_t>(config.gdp_num_v_heads) *
                static_cast<std::size_t>(config.gdp_v_head_dim) *
                static_cast<std::size_t>(config.gdp_qk_head_dim),
            0.0f) {}

std::vector<float> gdp(const GdpWeights& w, const Mistral5Config& config, GdpState& state,
                       std::span<const float> x) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const std::size_t tokens = x.size() / hidden;
    const auto heads = static_cast<std::size_t>(config.gdp_num_v_heads);
    const auto k_dim = static_cast<std::size_t>(config.gdp_qk_head_dim);
    const auto v_dim = static_cast<std::size_t>(config.gdp_v_head_dim);
    const auto hh = static_cast<std::size_t>(config.gdp_num_householder);
    const auto q_width = static_cast<std::size_t>(config.gdp_q_dim());
    const auto k_width = static_cast<std::size_t>(config.gdp_k_dim());
    const auto v_width = static_cast<std::size_t>(config.gdp_v_dim());
    const auto out_width = static_cast<std::size_t>(config.gdp_out_dim());
    const std::size_t channels = q_width + k_width + v_width;
    assert(x.size() == tokens * hidden);

    const std::vector<float> q_raw = linear(w.wq, x);
    const std::vector<float> k_raw = linear(w.wk, x);
    const std::vector<float> v_raw = linear(w.wv, x);
    const std::vector<float> gate = linear(w.wo_gate, x);
    const std::vector<float> decay_raw = linear(w.w_decay, x);
    const std::vector<float> beta_raw = linear(w.w_beta, x);

    std::vector<float> mixed(tokens * channels);
    for (std::size_t t = 0; t < tokens; ++t) {
        float* dst = mixed.data() + t * channels;
        std::copy_n(q_raw.data() + t * q_width, q_width, dst);
        std::copy_n(k_raw.data() + t * k_width, k_width, dst + q_width);
        std::copy_n(v_raw.data() + t * v_width, v_width, dst + q_width + k_width);
    }
    const std::vector<float> conv_out = state.conv.run(mixed, w.conv);

    std::vector<float> core(tokens * out_width, 0.0f);
    std::vector<float> q_buf(q_width);
    std::vector<float> k_buf(k_width);
    std::vector<float> delta(v_dim);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(k_dim));

    for (std::size_t t = 0; t < tokens; ++t) {
        const float* row = conv_out.data() + t * channels;
        std::copy_n(row, q_width, q_buf.data());
        std::copy_n(row + q_width, k_width, k_buf.data());
        const float* v_row = row + q_width + k_width;

        l2_norm(q_buf, k_dim, 1e-6f);
        l2_norm(k_buf, k_dim, 1e-6f);
        for (float& value : q_buf) {
            value *= q_scale;
        }

        for (std::size_t h = 0; h < heads; ++h) {
            float log_decay =
                -std::exp(w.a_log[h]) * softplus(decay_raw[t * heads + h] + w.dt_bias[h]);
            if (config.gdp_decay_lower_bound) {
                log_decay = std::max(log_decay, *config.gdp_decay_lower_bound);
            }
            const float decay = std::exp(log_decay);

            float* s = state.state.data() + h * v_dim * k_dim;
            for (std::size_t i = 0; i < v_dim * k_dim; ++i) {
                s[i] *= decay;
            }

            // Apply the num_householder delta-rule updates for this token.
            const float* beta_h = beta_raw.data() + t * heads * hh + h * hh;
            for (std::size_t p = 0; p < hh; ++p) {
                const float beta = sigmoid(beta_h[p]);
                const float* kh = k_buf.data() + (h * hh + p) * k_dim;
                const float* vh = v_row + (h * hh + p) * v_dim;

                for (std::size_t dv = 0; dv < v_dim; ++dv) {
                    const float* s_row = s + dv * k_dim;
                    float v_hat = 0.0f;
                    for (std::size_t dk = 0; dk < k_dim; ++dk) {
                        v_hat += s_row[dk] * kh[dk];
                    }
                    delta[dv] = (vh[dv] - v_hat) * beta;
                }
                for (std::size_t dv = 0; dv < v_dim; ++dv) {
                    float* s_row = s + dv * k_dim;
                    const float d = delta[dv];
                    for (std::size_t dk = 0; dk < k_dim; ++dk) {
                        s_row[dk] += d * kh[dk];
                    }
                }
            }

            const float* qh = q_buf.data() + h * k_dim;
            float* out_h = core.data() + t * out_width + h * v_dim;
            for (std::size_t dv = 0; dv < v_dim; ++dv) {
                const float* s_row = s + dv * k_dim;
                float sum = 0.0f;
                for (std::size_t dk = 0; dk < k_dim; ++dk) {
                    sum += s_row[dk] * qh[dk];
                }
                out_h[dv] = sum;
            }
        }
    }

    gated_group_rms_norm(core, gate, w.o_norm, v_dim, config.rms_norm_eps);
    return linear(w.wo, core);
}

} // namespace macinfer::mistral5
