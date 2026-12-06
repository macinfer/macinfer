// The small operations of Qwen 4 on the CPU (model/qwen4/ops.hpp; design doc: Models and weight
// formats).
#include "model/qwen4/ops.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>

namespace macinfer::qwen4 {

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

float softplus(float x) {
    // PyTorch returns x above 20, where log1p(exp(x)) equals x in float32.
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

void rms_norm(std::span<float> x, std::span<const float> weight, float eps, std::size_t group) {
    const std::size_t size = weight.size();
    const std::size_t step = group == 0 ? size : group;
    assert(size % step == 0 && x.size() % size == 0);
    for (std::size_t begin = 0; begin < x.size(); begin += step) {
        float sum = 0.0f;
        for (std::size_t i = 0; i < step; ++i) {
            sum += x[begin + i] * x[begin + i];
        }
        const float inv = 1.0f / std::sqrt(sum / static_cast<float>(step) + eps);
        const std::size_t w0 = begin % size;
        for (std::size_t i = 0; i < step; ++i) {
            x[begin + i] = x[begin + i] * inv * (1.0f + weight[w0 + i]);
        }
    }
}

void gated_rms_norm(std::span<float> x, std::span<const float> gate, std::span<const float> weight,
                    float eps) {
    const std::size_t size = weight.size();
    assert(x.size() % size == 0 && gate.size() == x.size());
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

// A copy of the Inkling-2-Mini helper (model/inkling2/ops.cpp): the model families keep
// their own code.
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

void l2_norm(std::span<float> x, std::size_t size, float eps) {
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

Rope::Rope(int rotary_dim, float theta) : rotary_dim_(rotary_dim) {
    // transformers: 1 / theta^(arange(0, dim, 2) / dim) in float32.
    for (int i = 0; i < rotary_dim / 2; ++i) {
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(rotary_dim);
        inv_freq_.push_back(1.0f / std::pow(theta, exponent));
    }
}

void Rope::apply(std::span<float> x, std::size_t head_dim, std::int64_t position) const {
    const std::size_t half = inv_freq_.size();
    for (std::size_t i = 0; i < half; ++i) {
        const float angle = static_cast<float>(position) * inv_freq_[i];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        for (std::size_t begin = 0; begin < x.size(); begin += head_dim) {
            const float a = x[begin + i];
            const float b = x[begin + i + half];
            x[begin + i] = a * c - b * s;
            x[begin + i + half] = b * c + a * s;
        }
    }
}

CausalConv::CausalConv(std::size_t channels, std::size_t taps, std::size_t dilation)
    : channels_(channels), taps_(taps), dilation_(dilation),
      state_((taps - 1) * dilation * channels, 0.0f) {}

void CausalConv::reset() {
    std::fill(state_.begin(), state_.end(), 0.0f);
}

std::vector<float> CausalConv::run(std::span<const float> x, std::span<const float> weight) {
    assert(weight.size() == channels_ * taps_ && x.size() % channels_ == 0);
    const std::size_t tokens = x.size() / channels_;
    const std::size_t past = (taps_ - 1) * dilation_;
    // The state, then the new inputs: row r of `all` is token r - past.
    std::vector<float> all(state_);
    all.insert(all.end(), x.begin(), x.end());
    std::vector<float> y(x.size());
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t c = 0; c < channels_; ++c) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < taps_; ++k) {
                // Tap k reads (taps - 1 - k) * dilation tokens back.
                const std::size_t row = past + t - (taps_ - 1 - k) * dilation_;
                sum += weight[c * taps_ + k] * all[row * channels_ + c];
            }
            y[t * channels_ + c] = silu(sum);
        }
    }
    std::copy(all.end() - static_cast<std::ptrdiff_t>(state_.size()), all.end(), state_.begin());
    return y;
}

} // namespace macinfer::qwen4
