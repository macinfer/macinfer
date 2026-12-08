// Kimi Delta Attention (KDA) for GLM-5.3-Flash on the CPU (model/glm5_next/layer.hpp; design doc:
// Models and weight formats). Ports Glm5NextTextLinearAttention, Glm5NextTextForgetGate, and
// recurrent_kimi_delta_attention of transformers 5.26.0.
//
// Each head keeps a recurrent state S of [head_dim][head_dim] float32 values. For each token:
//   S[k, v] *= exp(g[k])                 g = lower_bound * sigmoid(exp(A_log) * (f + dt_bias))
//   kv_mem[v] = sum_k S[k, v] * k[k]
//   delta[v] = (v[v] - kv_mem[v]) * beta beta = sigmoid(b_proj(x))
//   S[k, v] += k[k] * delta[v]
//   out[v] = sum_k S[k, v] * q[k]
// q and k use FLA-style L2 norm (dividing by sqrt(sum(x^2) + 1e-6)), and q scales by
// 1 / sqrt(head_dim). The output passes through sigmoid-gated FP32 RMSNorm and o_proj.
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

#include "model/glm5_next/layer.hpp"

namespace macinfer::glm5_next {

KdaState::KdaState(const Glm5NextConfig& config)
    : conv(static_cast<std::size_t>(config.conv_channels()),
           static_cast<std::size_t>(config.linear_conv_kernel)),
      state(static_cast<std::size_t>(config.linear_num_heads) *
                static_cast<std::size_t>(config.linear_head_dim) *
                static_cast<std::size_t>(config.linear_head_dim),
            0.0f) {}

std::vector<float> kda(const KdaWeights& w, const Glm5NextConfig& config, KdaState& state,
                       std::span<const float> x) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const std::size_t tokens = x.size() / hidden;
    const auto heads = static_cast<std::size_t>(config.linear_num_heads);
    const auto dim = static_cast<std::size_t>(config.linear_head_dim);
    const std::size_t qkv_dim = heads * dim;
    const std::size_t channels = 3 * qkv_dim;
    assert(x.size() == tokens * hidden);

    const std::vector<float> q_raw = linear(w.q_proj, x);
    const std::vector<float> k_raw = linear(w.k_proj, x);
    const std::vector<float> v_raw = linear(w.v_proj, x);

    // Pack [q, k, v] per token so one causal depthwise conv1d matches transformers' fused conv1d.
    std::vector<float> mixed(tokens * channels);
    for (std::size_t t = 0; t < tokens; ++t) {
        float* dst = mixed.data() + t * channels;
        std::copy_n(q_raw.data() + t * qkv_dim, qkv_dim, dst);
        std::copy_n(k_raw.data() + t * qkv_dim, qkv_dim, dst + qkv_dim);
        std::copy_n(v_raw.data() + t * qkv_dim, qkv_dim, dst + 2 * qkv_dim);
    }
    const std::vector<float> conv_out = state.conv.run(mixed, w.conv);

    const std::vector<float> f = linear(w.f_b_proj, linear(w.f_a_proj, x));
    const std::vector<float> b = linear(w.b_proj, x);
    const std::vector<float> gate = linear(w.g_b_proj, linear(w.g_a_proj, x));

    std::vector<float> core(tokens * qkv_dim, 0.0f);
    std::vector<float> q(qkv_dim);
    std::vector<float> k(qkv_dim);
    std::vector<float> kv_mem(dim);
    std::vector<float> delta(dim);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dim));

    for (std::size_t t = 0; t < tokens; ++t) {
        const float* row = conv_out.data() + t * channels;
        std::copy_n(row, qkv_dim, q.data());
        std::copy_n(row + qkv_dim, qkv_dim, k.data());
        const float* v = row + 2 * qkv_dim;

        l2_norm(q, dim, 1e-6f);
        l2_norm(k, dim, 1e-6f);
        for (float& value : q) {
            value *= q_scale;
        }

        for (std::size_t h = 0; h < heads; ++h) {
            const float beta = sigmoid(b[t * heads + h]);
            const float decay_rate = std::exp(w.a_log[h]);
            float* s = state.state.data() + h * dim * dim;
            const float* qh = q.data() + h * dim;
            const float* kh = k.data() + h * dim;
            const float* vh = v + h * dim;
            const float* fh = f.data() + t * qkv_dim + h * dim;
            const float* dt = w.dt_bias.data() + h * dim;

            // Per-channel forget gate decays each row i of S[i, j].
            for (std::size_t i = 0; i < dim; ++i) {
                const float g_in = fh[i] + dt[i];
                const float g_val = config.linear_lower_bound
                                        ? *config.linear_lower_bound * sigmoid(decay_rate * g_in)
                                        : -decay_rate * softplus(g_in);
                const float decay = std::exp(g_val);
                float* s_row = s + i * dim;
                for (std::size_t j = 0; j < dim; ++j) {
                    s_row[j] *= decay;
                }
            }
            for (std::size_t j = 0; j < dim; ++j) {
                float sum = 0.0f;
                for (std::size_t i = 0; i < dim; ++i) {
                    sum += s[i * dim + j] * kh[i];
                }
                kv_mem[j] = sum;
                delta[j] = (vh[j] - sum) * beta;
            }
            for (std::size_t i = 0; i < dim; ++i) {
                float* s_row = s + i * dim;
                const float ki = kh[i];
                for (std::size_t j = 0; j < dim; ++j) {
                    s_row[j] += ki * delta[j];
                }
            }
            float* out_h = core.data() + t * qkv_dim + h * dim;
            for (std::size_t j = 0; j < dim; ++j) {
                float sum = 0.0f;
                for (std::size_t i = 0; i < dim; ++i) {
                    sum += s[i * dim + j] * qh[i];
                }
                out_h[j] = sum;
            }
        }
    }

    gated_rms_norm(core, gate, w.o_norm, config.rms_norm_eps);
    return linear(w.o_proj, core);
}

} // namespace macinfer::glm5_next
