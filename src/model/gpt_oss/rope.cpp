#include "model/gpt_oss/rope.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace macinfer::gpt_oss {
namespace {

// The dimension index at which a frequency makes num_rotations turns over the original
// context (the "inverse dimension formula" of the YaRN paper). Python floats, so double.
double correction_dim(double num_rotations, int dim, double base, int original_context) {
    return dim * std::log(original_context / (num_rotations * 2.0 * std::numbers::pi)) /
           (2.0 * std::log(base));
}

} // namespace

// The same steps as transformers' _compute_yarn_parameters, in the same float32 and double
// types. One difference: base^exponent is computed in double and rounded once, which gives
// the correctly rounded float32 value. transformers' float32 pow is one unit in the last
// place (ulp) away at 2 of the 32 gpt-oss frequencies (i = 6 and 10, on this Mac with
// torch 2.15). The angle position * inv_freq then differs by up to position * 1 ulp:
// about 1e-3 radians at the last position of the 131,072-token context.
Result<Rope> yarn_rope(const GptOssConfig& config) {
    const int dim = config.head_dim;
    if (dim <= 0 || dim % 2 != 0) {
        return fail(ErrorCode::InvalidArgument, "head_dim {} must be even and positive", dim);
    }
    if (config.rope_theta <= 0.0f) {
        return fail(ErrorCode::InvalidArgument, "rope_theta {} must be positive",
                    config.rope_theta);
    }
    const YarnScaling& yarn = config.rope_scaling;
    const double base = config.rope_theta;
    const double factor = yarn.factor;
    const int half = dim / 2;

    Rope rope;
    rope.attention_scaling =
        factor <= 1.0 ? 1.0f : static_cast<float>(0.1 * std::log(factor) + 1.0);

    // The ramp runs from dimension `low` (fully extrapolated) to `high` (fully interpolated).
    double low = correction_dim(yarn.beta_fast, dim, base, yarn.original_max_position);
    double high = correction_dim(yarn.beta_slow, dim, base, yarn.original_max_position);
    if (yarn.truncate) {
        low = std::floor(low);
        high = std::ceil(high);
    }
    low = std::max(low, 0.0);
    high = std::min(high, static_cast<double>(dim - 1));
    if (low == high) {
        high += 0.001; // no division by zero, as in transformers
    }

    rope.inv_freq.resize(static_cast<std::size_t>(half));
    for (int i = 0; i < half; ++i) {
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(dim);
        const auto pos_freq = static_cast<float>(std::pow(base, static_cast<double>(exponent)));
        const float extrapolation = 1.0f / pos_freq;
        const float interpolation = 1.0f / (static_cast<float>(factor) * pos_freq);
        const float ramp = std::clamp((static_cast<float>(i) - static_cast<float>(low)) /
                                          static_cast<float>(high - low),
                                      0.0f, 1.0f);
        const float extrapolation_weight = 1.0f - ramp;
        rope.inv_freq[static_cast<std::size_t>(i)] =
            interpolation * (1.0f - extrapolation_weight) + extrapolation * extrapolation_weight;
    }
    return rope;
}

void Rope::cos_sin(std::int64_t position, std::span<float> cos, std::span<float> sin) const {
    for (std::size_t i = 0; i < inv_freq.size(); ++i) {
        const float angle = static_cast<float>(position) * inv_freq[i];
        cos[i] = std::cos(angle) * attention_scaling;
        sin[i] = std::sin(angle) * attention_scaling;
    }
}

void Rope::rotate(std::span<float> head, std::span<const float> cos, std::span<const float> sin) {
    const std::size_t half = head.size() / 2;
    for (std::size_t i = 0; i < half; ++i) {
        const float first = head[i];
        const float second = head[half + i];
        head[i] = first * cos[i] - second * sin[i];
        head[half + i] = second * cos[i] + first * sin[i];
    }
}

} // namespace macinfer::gpt_oss
