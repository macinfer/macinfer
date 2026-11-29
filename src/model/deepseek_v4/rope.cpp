#include "model/deepseek_v4/rope.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numbers>

namespace macinfer::deepseek_v4 {

RopeTable::RopeTable(int dim, float base, int original_seq_len, float factor, float beta_fast,
                     float beta_slow) {
    const int pairs = dim / 2;
    inverse_frequencies_.resize(static_cast<std::size_t>(pairs));
    for (int i = 0; i < pairs; ++i) {
        // torch: 1.0 / (base ** (arange(0, dim, 2, float32) / dim)), all in float32.
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(dim);
        inverse_frequencies_[static_cast<std::size_t>(i)] = 1.0f / std::pow(base, exponent);
    }
    if (original_seq_len <= 0) {
        return;
    }
    // YaRN: pairs that turn fewer than beta_slow times in the training length are divided
    // by factor, pairs that turn more than beta_fast times stay, and a linear ramp joins
    // the two. The reference computes the ramp's ends in double with math.log.
    const auto correction_dim = [&](double rotations) {
        return dim * std::log(original_seq_len / (rotations * 2 * std::numbers::pi)) /
               (2 * std::log(static_cast<double>(base)));
    };
    const int low = std::max(static_cast<int>(std::floor(correction_dim(beta_fast))), 0);
    const int high = std::min(static_cast<int>(std::ceil(correction_dim(beta_slow))), dim - 1);
    const auto width = static_cast<float>(low == high ? high - low + 0.001 : high - low);
    for (int i = 0; i < pairs; ++i) {
        const float ramp =
            std::clamp((static_cast<float>(i) - static_cast<float>(low)) / width, 0.0f, 1.0f);
        const float smooth = 1.0f - ramp;
        float& frequency = inverse_frequencies_[static_cast<std::size_t>(i)];
        frequency = frequency / factor * (1.0f - smooth) + frequency * smooth;
    }
}

RopeTable RopeTable::window(const DeepseekV4Config& config) {
    const auto& yarn = config.rope_scaling;
    return {config.rope_head_dim, config.rope_theta, 0,
            yarn.factor,          yarn.beta_fast,    yarn.beta_slow};
}

RopeTable RopeTable::compressed(const DeepseekV4Config& config) {
    const auto& yarn = config.rope_scaling;
    return {config.rope_head_dim,
            config.compress_rope_theta,
            yarn.original_max_position,
            yarn.factor,
            yarn.beta_fast,
            yarn.beta_slow};
}

RopeTable RopeTable::for_layer(const DeepseekV4Config& config, int layer) {
    return config.attention(layer) == AttentionKind::Window ? window(config) : compressed(config);
}

void RopeTable::angles(std::int64_t position, std::span<float> cos, std::span<float> sin) const {
    assert(cos.size() == inverse_frequencies_.size() && sin.size() == cos.size());
    // torch.outer(arange(seqlen), freqs) multiplies in float32, then torch.polar takes
    // the cos and sin of that float32 angle.
    const auto t = static_cast<float>(position);
    for (std::size_t i = 0; i < inverse_frequencies_.size(); ++i) {
        const float angle = t * inverse_frequencies_[i];
        cos[i] = std::cos(angle);
        sin[i] = std::sin(angle);
    }
}

void RopeTable::rotate(std::span<float> x, std::int64_t position, bool inverse) const {
    const std::size_t pairs = inverse_frequencies_.size();
    assert(x.size() == 2 * pairs);
    const auto t = static_cast<float>(position);
    for (std::size_t i = 0; i < pairs; ++i) {
        const float angle = t * inverse_frequencies_[i];
        const float c = std::cos(angle);
        const float s = inverse ? -std::sin(angle) : std::sin(angle);
        // The complex product (a + bi)(c + si); the inverse uses the conjugate c - si.
        const float a = x[2 * i];
        const float b = x[2 * i + 1];
        x[2 * i] = a * c - b * s;
        x[2 * i + 1] = a * s + b * c;
    }
}

} // namespace macinfer::deepseek_v4
