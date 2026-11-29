#include "model/inkling2/ops.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>

namespace macinfer::inkling2 {

float inverse_rms(std::span<const float> x, float eps) {
    double sum = 0.0;
    for (const float value : x) {
        sum += static_cast<double>(value) * value;
    }
    const auto mean = static_cast<float>(sum / static_cast<double>(x.size()));
    return 1.0f / std::sqrt(mean + eps);
}

void rms_norm(std::span<float> x, std::span<const float> weight, float eps) {
    const std::size_t dim = weight.size();
    assert(dim > 0 && x.size() % dim == 0);
    for (std::size_t begin = 0; begin < x.size(); begin += dim) {
        auto row = x.subspan(begin, dim);
        const float scale = inverse_rms(row, eps);
        for (std::size_t i = 0; i < dim; ++i) {
            row[i] = weight[i] * (row[i] * scale);
        }
    }
}

void unit_rms_norm(std::span<float> x, std::size_t dim, float eps) {
    assert(dim > 0 && x.size() % dim == 0);
    for (std::size_t begin = 0; begin < x.size(); begin += dim) {
        auto row = x.subspan(begin, dim);
        const float scale = inverse_rms(row, eps);
        for (float& value : row) {
            value *= scale;
        }
    }
}

void l2_clip(std::span<float> x, std::size_t dim, float limit) {
    assert(dim > 0 && x.size() % dim == 0);
    for (std::size_t begin = 0; begin < x.size(); begin += dim) {
        auto row = x.subspan(begin, dim);
        double sum = 0.0;
        for (const float value : row) {
            sum += static_cast<double>(value) * value;
        }
        const auto norm = static_cast<float>(std::sqrt(sum));
        const float factor = std::min(limit / (norm + 1e-6f), 1.0f);
        for (float& value : row) {
            value *= factor;
        }
    }
}

void round_to_bf16(std::span<float> x) {
    for (float& value : x) {
        auto bits = std::bit_cast<std::uint32_t>(value);
        if ((bits & 0x7f800000U) == 0x7f800000U) {
            // Infinity stays. A NaN keeps a quiet NaN: rounding could carry it into infinity.
            bits = (bits & 0x007fffffU) != 0 ? (bits | 0x00400000U) : bits;
        } else {
            bits += 0x7fffU + ((bits >> 16) & 1U); // to nearest, ties to even
        }
        value = std::bit_cast<float>(bits & 0xffff0000U);
    }
}

float log_scale(long position, int floor, float alpha) {
    const float ratio = static_cast<float>(position + 1) / static_cast<float>(floor);
    return 1.0f + alpha * std::log(std::max(ratio, 1.0f));
}

float softcap(float x, float cap) {
    return std::tanh(x / cap) * cap;
}

ConvState::ConvState(std::size_t channels, std::size_t taps)
    : channels_(channels), taps_(taps), history_((taps - 1) * channels, 0.0f) {
    assert(taps >= 1);
}

std::vector<float> ConvState::context(std::span<const float> x) const {
    std::vector<float> context(history_.size() + x.size());
    std::ranges::copy(history_, context.begin());
    std::ranges::copy(x, context.begin() + static_cast<std::ptrdiff_t>(history_.size()));
    return context;
}

void ConvState::advance(std::span<const float> context) {
    assert(context.size() >= history_.size());
    std::copy(context.end() - static_cast<std::ptrdiff_t>(history_.size()), context.end(),
              history_.begin());
}

void short_conv(ConvState& state, std::span<const float> weight, std::span<float> x) {
    const std::size_t channels = state.channels();
    const std::size_t taps = state.taps();
    assert(weight.size() == channels * taps && x.size() % channels == 0);
    const std::size_t tokens = x.size() / channels;
    const auto context = state.context(x);
    const float norm = std::sqrt(static_cast<float>(taps + 1));
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t c = 0; c < channels; ++c) {
            // Context row t + j holds the input taps - 1 - j tokens back.
            float sum = 0.0f;
            for (std::size_t j = 0; j < taps; ++j) {
                sum += weight[c * taps + j] * context[(t + j) * channels + c];
            }
            const float input = x[t * channels + c];
            x[t * channels + c] = (sum + input) / norm;
        }
    }
    state.advance(context);
}

void dynamic_conv(ConvState& state, std::span<const float> static_weight,
                  const Bf16Matrix& weight_proj, std::size_t heads, std::span<const float> input,
                  std::span<float> x) {
    const std::size_t channels = state.channels();
    const std::size_t taps = state.taps();
    const std::size_t head_dim = channels / heads;
    assert(static_weight.size() == taps * channels && weight_proj.rows == heads * taps);
    const std::size_t tokens = x.size() / channels;
    std::vector<float> dynamic(tokens * heads * taps);
    linear(weight_proj, input, dynamic);
    const auto context = state.context(x);
    const float norm = std::sqrt(static_cast<float>(2 * taps + 1));
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t c = 0; c < channels; ++c) {
            const std::size_t head = c / head_dim;
            float sum = 0.0f;
            // Lag 0 is the current token: context row t + taps - 1.
            for (std::size_t lag = 0; lag < taps; ++lag) {
                const float tap =
                    static_weight[lag * channels + c] + dynamic[(t * heads + head) * taps + lag];
                sum += context[(t + taps - 1 - lag) * channels + c] * tap;
            }
            const float value = x[t * channels + c];
            x[t * channels + c] = (sum + value) / norm;
        }
    }
    state.advance(context);
}

void block_mix(std::span<const float> sources, std::size_t count, std::size_t dim,
               std::span<const float> queries, std::span<float> out) {
    assert(count > 0 && sources.size() % (count * dim) == 0 && queries.size() % dim == 0);
    const std::size_t tokens = sources.size() / (count * dim);
    const std::size_t query_count = queries.size() / dim;
    assert(out.size() == query_count * tokens * dim);
    std::vector<float> normed(sources.begin(), sources.end());
    unit_rms_norm(normed, dim, kResidualNormEps);
    const float scaling = 1.0f / std::sqrt(static_cast<float>(dim));
    std::vector<float> weights(count);
    for (std::size_t q = 0; q < query_count; ++q) {
        const float* query = queries.data() + q * dim;
        for (std::size_t t = 0; t < tokens; ++t) {
            float top = -std::numeric_limits<float>::infinity();
            for (std::size_t s = 0; s < count; ++s) {
                const float* source = normed.data() + (s * tokens + t) * dim;
                float dot = 0.0f;
                for (std::size_t i = 0; i < dim; ++i) {
                    dot += query[i] * source[i];
                }
                weights[s] = dot * scaling;
                top = std::max(top, weights[s]);
            }
            float total = 0.0f;
            for (float& w : weights) {
                w = std::exp(w - top);
                total += w;
            }
            float* dst = out.data() + (q * tokens + t) * dim;
            std::fill(dst, dst + dim, 0.0f);
            for (std::size_t s = 0; s < count; ++s) {
                const float w = weights[s] / total;
                const float* source = normed.data() + (s * tokens + t) * dim;
                for (std::size_t i = 0; i < dim; ++i) {
                    dst[i] += w * source[i];
                }
            }
        }
    }
}

void message_gate(const MessageGateWeights& w, std::span<float> x, std::span<const float> message,
                  std::size_t hidden) {
    const std::size_t tokens = x.size() / hidden;
    const std::size_t rank = w.down.rows;
    assert(message.size() == x.size() && w.down.cols == 2 * hidden && w.forget.cols == rank);
    // [unit_rms_norm(x), unit_rms_norm(message)] for each token.
    std::vector<float> both(tokens * 2 * hidden);
    for (std::size_t t = 0; t < tokens; ++t) {
        std::copy_n(x.data() + t * hidden, hidden, both.data() + t * 2 * hidden);
        std::copy_n(message.data() + t * hidden, hidden, both.data() + t * 2 * hidden + hidden);
    }
    unit_rms_norm(both, hidden, kResidualNormEps);
    std::vector<float> low(tokens * rank);
    linear(w.down, both, low);
    std::vector<float> forget(tokens * hidden);
    std::vector<float> gain(tokens * hidden);
    linear(w.forget, low, forget);
    linear(w.gain, low, gain);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = (1.0f - std::tanh(forget[i])) * x[i] + std::tanh(gain[i]) * message[i];
    }
}

} // namespace macinfer::inkling2
