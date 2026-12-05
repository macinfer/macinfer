// The Gated DeltaNet of Qwen 4 on the CPU (model/qwen4/layer.hpp; design doc: Models and weight
// formats). Milestone 11 ports Qwen4MoeTextGatedDeltaNet of transformers 5.26.0, in its
// token-by-token form (torch_recurrent_gated_delta_rule).
//
// Each value head keeps a state S of [key dim][value dim] floats. For each token:
//   S = S * exp(g)                  g = -exp(A_log) * softplus(a + dt_bias) decays it
//   delta = (v - S^T k) * beta      beta = sigmoid(b): how much of the error to write
//   S = S + k delta^T
//   out = S^T q
// q and k have unit length (L2 norm), and q is divided by sqrt(key dim). Each query and key
// head serves value heads / key heads value heads. transformers runs a prompt in chunks
// with the same math, so its prompt values differ from these by float32 rounding only.
#include <cassert>
#include <cmath>
#include <cstddef>

#include "model/qwen4/layer.hpp"

namespace macinfer::qwen4 {

DeltaNetState::DeltaNetState(const Qwen4Config& config)
    : conv(static_cast<std::size_t>(config.linear_conv_channels()),
           static_cast<std::size_t>(config.linear_conv_kernel)),
      state(static_cast<std::size_t>(config.linear_value_heads * config.linear_key_dim *
                                     config.linear_value_dim),
            0.0f) {}

std::vector<float> deltanet(const DeltaNetWeights& w, const Qwen4Config& config,
                            DeltaNetState& state, std::span<const float> x) {
    const auto qkv = state.conv.run(linear(w.in_qkv, x), w.conv);
    const auto z = linear(w.in_z, x);
    const auto b = linear(w.in_b, x);
    const auto a = linear(w.in_a, x);
    return linear(w.out, deltanet_core(w, config, state, qkv, z, a, b));
}

std::vector<float> deltanet_core(const DeltaNetWeights& w, const Qwen4Config& config,
                                 DeltaNetState& state, std::span<const float> qkv,
                                 std::span<const float> z, std::span<const float> a,
                                 std::span<const float> b) {
    const auto key_heads = static_cast<std::size_t>(config.linear_key_heads);
    const auto value_heads = static_cast<std::size_t>(config.linear_value_heads);
    const auto key_dim = static_cast<std::size_t>(config.linear_key_dim);
    const auto value_dim = static_cast<std::size_t>(config.linear_value_dim);
    const std::size_t key_size = key_heads * key_dim;
    const std::size_t value_size = value_heads * value_dim;
    const std::size_t channels = 2 * key_size + value_size;
    const std::size_t per_key_head = value_heads / key_heads;
    const std::size_t tokens = qkv.size() / channels;

    std::vector<float> core(tokens * value_size);
    std::vector<float> q(key_size);
    std::vector<float> k(key_size);
    std::vector<float> kv(value_dim);
    for (std::size_t t = 0; t < tokens; ++t) {
        const float* row = qkv.data() + t * channels;
        q.assign(row, row + key_size);
        k.assign(row + key_size, row + 2 * key_size);
        const float* v = row + 2 * key_size;
        l2_norm(q, key_dim);
        l2_norm(k, key_dim);
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(key_dim));
        for (float& value : q) {
            value *= q_scale;
        }
        for (std::size_t h = 0; h < value_heads; ++h) {
            const std::size_t kh = h / per_key_head;
            const float beta = sigmoid(b[t * value_heads + h]);
            const float g = -std::exp(w.a_log[h]) * softplus(a[t * value_heads + h] + w.dt_bias[h]);
            const float decay = std::exp(g);
            float* s = state.state.data() + h * key_dim * value_dim;
            const float* kh_values = k.data() + kh * key_dim;
            const float* qh_values = q.data() + kh * key_dim;
            for (std::size_t i = 0; i < key_dim * value_dim; ++i) {
                s[i] *= decay;
            }
            for (std::size_t j = 0; j < value_dim; ++j) {
                float sum = 0.0f;
                for (std::size_t i = 0; i < key_dim; ++i) {
                    sum += s[i * value_dim + j] * kh_values[i];
                }
                kv[j] = (v[h * value_dim + j] - sum) * beta;
            }
            for (std::size_t i = 0; i < key_dim; ++i) {
                for (std::size_t j = 0; j < value_dim; ++j) {
                    s[i * value_dim + j] += kh_values[i] * kv[j];
                }
            }
            float* out = core.data() + t * value_size + h * value_dim;
            for (std::size_t j = 0; j < value_dim; ++j) {
                float sum = 0.0f;
                for (std::size_t i = 0; i < key_dim; ++i) {
                    sum += s[i * value_dim + j] * qh_values[i];
                }
                out[j] = sum;
            }
        }
    }
    gated_rms_norm(core, z, w.norm, config.rms_norm_eps);
    return core;
}

} // namespace macinfer::qwen4
