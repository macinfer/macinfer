// Small operations for GLM-5.3-Flash on the CPU (model/glm5_next/ops.hpp; design doc: Models and
// weight formats).
#include "model/glm5_next/ops.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

namespace macinfer::glm5_next {

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

float softplus(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

void rms_norm(std::span<float> x, std::span<const float> weight, float eps) {
    const std::size_t size = weight.size();
    assert(size > 0 && x.size() % size == 0);
    for (std::size_t begin = 0; begin < x.size(); begin += size) {
        float sum = 0.0f;
        for (std::size_t i = 0; i < size; ++i) {
            sum += x[begin + i] * x[begin + i];
        }
        const float inv = 1.0f / std::sqrt(sum / static_cast<float>(size) + eps);
        for (std::size_t i = 0; i < size; ++i) {
            x[begin + i] = x[begin + i] * inv * weight[i];
        }
    }
}

void layer_norm(std::span<float> x, std::span<const float> weight, std::span<const float> bias,
                float eps) {
    const std::size_t size = weight.size();
    assert(size > 0 && bias.size() == size && x.size() % size == 0);
    for (std::size_t begin = 0; begin < x.size(); begin += size) {
        float mean = 0.0f;
        for (std::size_t i = 0; i < size; ++i) {
            mean += x[begin + i];
        }
        mean /= static_cast<float>(size);
        float var = 0.0f;
        for (std::size_t i = 0; i < size; ++i) {
            const float d = x[begin + i] - mean;
            var += d * d;
        }
        const float inv = 1.0f / std::sqrt(var / static_cast<float>(size) + eps);
        for (std::size_t i = 0; i < size; ++i) {
            x[begin + i] = (x[begin + i] - mean) * inv * weight[i] + bias[i];
        }
    }
}

void gated_rms_norm(std::span<float> x, std::span<const float> gate, std::span<const float> weight,
                    float eps) {
    const std::size_t size = weight.size();
    assert(size > 0 && x.size() % size == 0 && gate.size() == x.size());
    for (std::size_t begin = 0; begin < x.size(); begin += size) {
        float sum = 0.0f;
        for (std::size_t i = 0; i < size; ++i) {
            sum += x[begin + i] * x[begin + i];
        }
        const float inv = 1.0f / std::sqrt(sum / static_cast<float>(size) + eps);
        for (std::size_t i = 0; i < size; ++i) {
            x[begin + i] = weight[i] * (x[begin + i] * inv) * sigmoid(gate[begin + i]);
        }
    }
}

void l2_norm(std::span<float> x, std::size_t size, float eps) {
    assert(size > 0 && x.size() % size == 0);
    for (std::size_t begin = 0; begin < x.size(); begin += size) {
        float sum = 0.0f;
        for (std::size_t i = 0; i < size; ++i) {
            sum += x[begin + i] * x[begin + i];
        }
        const float inv = 1.0f / std::sqrt(sum + eps);
        for (std::size_t i = 0; i < size; ++i) {
            x[begin + i] *= inv;
        }
    }
}

void clamped_swiglu(std::span<float> gate, std::span<const float> up, float limit) {
    assert(gate.size() == up.size());
    for (std::size_t i = 0; i < gate.size(); ++i) {
        const float g = std::min(gate[i], limit);
        const float u = std::clamp(up[i], -limit, limit);
        gate[i] = silu(g) * u;
    }
}

CausalConv::CausalConv(std::size_t channels, std::size_t taps)
    : channels_(channels), taps_(taps), state_((taps - 1) * channels, 0.0f) {}

void CausalConv::reset() {
    std::fill(state_.begin(), state_.end(), 0.0f);
}

std::vector<float> CausalConv::run(std::span<const float> x, std::span<const float> weight) {
    assert(weight.size() == channels_ * taps_ && x.size() % channels_ == 0);
    const std::size_t tokens = x.size() / channels_;
    const std::size_t past = taps_ - 1;
    std::vector<float> all(state_);
    all.insert(all.end(), x.begin(), x.end());
    std::vector<float> y(x.size());
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t c = 0; c < channels_; ++c) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < taps_; ++k) {
                const std::size_t row = past + t - (taps_ - 1 - k);
                sum += weight[c * taps_ + k] * all[row * channels_ + c];
            }
            y[t * channels_ + c] = silu(sum);
        }
    }
    std::copy(all.end() - static_cast<std::ptrdiff_t>(state_.size()), all.end(), state_.begin());
    return y;
}

} // namespace macinfer::glm5_next
