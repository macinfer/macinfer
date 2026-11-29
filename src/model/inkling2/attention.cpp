#include "model/inkling2/attention.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

namespace macinfer::inkling2 {
namespace {

// Multiplies each [heads][dim] row of x by scale [heads][dim].
void scale_heads(std::span<float> x, std::span<const float> scale) {
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] *= scale[i % scale.size()];
    }
}

// The log scaling of the global layers, on each token's row of `row` values.
void scale_by_position(std::span<float> x, std::size_t row, long first_position,
                       const Inkling2Config& config) {
    for (std::size_t t = 0; t < x.size() / row; ++t) {
        const float factor = log_scale(first_position + static_cast<long>(t),
                                       config.log_scaling_floor, config.log_scaling_alpha);
        for (std::size_t i = 0; i < row; ++i) {
            x[t * row + i] *= factor;
        }
    }
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

} // namespace

AttentionState::AttentionState(const Inkling2Config& config)
    : k_conv(static_cast<std::size_t>(config.num_kv_heads * config.head_dim),
             static_cast<std::size_t>(config.conv_kernel_size)),
      v_conv(static_cast<std::size_t>(config.num_kv_heads * config.head_dim),
             static_cast<std::size_t>(config.conv_kernel_size)) {}

void attention(const Inkling2Config& config, int layer, const AttentionWeights& w,
               AttentionState& state, std::span<const float> q_in, std::span<const float> k_in,
               std::span<const float> v_in, std::span<float> out, const AttentionTrace& trace) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const auto heads = static_cast<std::size_t>(config.num_heads);
    const auto kv_heads = static_cast<std::size_t>(config.num_kv_heads);
    const auto head_dim = static_cast<std::size_t>(config.head_dim);
    const auto rel_dim = static_cast<std::size_t>(config.rel_dim);
    const auto extent = static_cast<std::size_t>(config.rel_extent_of(layer));
    const bool global = config.attention(layer) == AttentionKind::Global;
    const std::size_t tokens = q_in.size() / hidden;
    const std::size_t q_size = heads * head_dim;
    const std::size_t kv_size = kv_heads * head_dim;
    const long first = state.length;
    assert(k_in.size() == q_in.size() && v_in.size() == q_in.size() && out.size() == q_in.size());

    // Queries: learned scale per value, the length limit, and the log scaling.
    std::vector<float> q(tokens * q_size);
    linear(w.wq, q_in, q);
    scale_heads(q, w.q_scale);
    l2_clip(q, head_dim, config.qk_clip);
    if (global) {
        scale_by_position(q, q_size, first, config);
    }

    // Keys and values: the projection, the convolution, then the limit or the norm.
    std::vector<float> k(tokens * kv_size);
    std::vector<float> v(tokens * kv_size);
    linear(w.wk, k_in, k);
    linear(w.wv, v_in, v);
    if (global) {
        dynamic_conv(state.k_conv, w.k_static, w.k_taps, kv_heads, k_in, k);
        dynamic_conv(state.v_conv, w.v_static, w.v_taps, kv_heads, v_in, v);
    } else {
        short_conv(state.k_conv, w.k_conv, k);
        short_conv(state.v_conv, w.v_conv, v);
    }
    l2_clip(k, head_dim, config.qk_clip);
    unit_rms_norm(v, head_dim, config.rms_norm_eps);
    // The cache keeps the model's dtype, as the reference's does (ADR-080).
    if (config.bf16_kv_cache) {
        round_to_bf16(k);
        round_to_bf16(v);
    }
    state.keys.insert(state.keys.end(), k.begin(), k.end());
    state.values.insert(state.values.end(), v.begin(), v.end());
    state.length += static_cast<long>(tokens);

    // The relative-position bias: [tokens][heads][extent].
    std::vector<float> rel(tokens * heads * rel_dim);
    linear(w.wr, q_in, rel);
    scale_heads(rel, w.rel_scale);
    l2_clip(rel, rel_dim, config.rel_clip);
    if (global) {
        scale_by_position(rel, heads * rel_dim, first, config);
    }
    std::vector<float> bias(tokens * heads * extent);
    for (std::size_t row = 0; row < tokens * heads; ++row) {
        for (std::size_t d = 0; d < extent; ++d) {
            float sum = 0.0f;
            for (std::size_t i = 0; i < rel_dim; ++i) {
                sum += rel[row * rel_dim + i] * w.rel_proj[i * extent + d];
            }
            bias[row * extent + d] = sum;
        }
    }

    std::vector<float> sinks(tokens * heads);
    linear(w.sink, q_in, sinks);

    // The scores, the softmax with the sink, and the mix of the values.
    const std::size_t group = heads / kv_heads;
    const float scaling = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const auto window = static_cast<long>(config.sliding_window);
    std::vector<float> mixed(tokens * q_size, 0.0f);
    std::vector<float> scores;
    for (std::size_t t = 0; t < tokens; ++t) {
        const long position = first + static_cast<long>(t);
        const long begin = global ? 0 : std::max(0L, position - window + 1);
        const auto count = static_cast<std::size_t>(position - begin + 1);
        scores.resize(count + 1);
        for (std::size_t h = 0; h < heads; ++h) {
            const float* query = q.data() + (t * heads + h) * head_dim;
            const std::size_t kv = h / group;
            float top = -std::numeric_limits<float>::infinity();
            for (std::size_t j = 0; j < count; ++j) {
                const auto key_position = static_cast<std::size_t>(begin) + j;
                const float* key = state.keys.data() + key_position * kv_size + kv * head_dim;
                float dot = 0.0f;
                for (std::size_t i = 0; i < head_dim; ++i) {
                    dot += query[i] * key[i];
                }
                const auto distance = static_cast<std::size_t>(position) - key_position;
                const float b =
                    distance < extent ? bias[(t * heads + h) * extent + distance] : 0.0f;
                scores[j] = dot * scaling + b;
                top = std::max(top, scores[j]);
            }
            scores[count] = sinks[t * heads + h];
            top = std::max(top, scores[count]);
            float total = 0.0f;
            for (float& s : scores) {
                s = std::exp(s - top);
                total += s;
            }
            float* dst = mixed.data() + (t * heads + h) * head_dim;
            for (std::size_t j = 0; j < count; ++j) {
                const float weight = scores[j] / total;
                const float* value = state.values.data() +
                                     (static_cast<std::size_t>(begin) + j) * kv_size +
                                     kv * head_dim;
                for (std::size_t i = 0; i < head_dim; ++i) {
                    dst[i] += weight * value[i];
                }
            }
        }
    }

    // The output gate, then the output projection.
    std::vector<float> gate(tokens * q_size);
    linear(w.gate, q_in, gate);
    for (std::size_t i = 0; i < mixed.size(); ++i) {
        mixed[i] *= sigmoid(gate[i]);
    }
    linear(w.wo, mixed, out);

    if (trace.q != nullptr) {
        *trace.q = q;
    }
    if (trace.k != nullptr) {
        *trace.k = k;
    }
    if (trace.v != nullptr) {
        *trace.v = v;
    }
}

} // namespace macinfer::inkling2
