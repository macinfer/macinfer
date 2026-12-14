// The elementwise, norm, and rotary operations of Gemma 4 on the CPU (model/gemma4/ops.hpp;
// design doc: Models and weight formats; ADR-099).
#include "model/gemma4/ops.hpp"

#include <cassert>
#include <cmath>

namespace macinfer::gemma4 {
namespace {

constexpr float kSqrt2OverPi = 0.7978845608028654f;

} // namespace

float inverse_rms(std::span<const float> x, float eps) {
    assert(!x.empty());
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
            row[i] = (row[i] * scale) * weight[i];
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

float gelu_pytorch_tanh(float x) {
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

float softcap(float x, float cap) {
    return std::tanh(x / cap) * cap;
}

std::vector<float> make_rope_inv_freq(int head_dim, const RopeConfig& rope) {
    assert(head_dim > 0 && head_dim % 2 == 0);
    const auto half = static_cast<std::size_t>(head_dim / 2);
    const std::size_t rotated =
        rope.proportional ? static_cast<std::size_t>(std::floor(
                                static_cast<double>(rope.partial_rotary_factor) * head_dim / 2.0))
                          : half;
    std::vector<float> inv_freq(rotated);
    for (std::size_t i = 0; i < rotated; ++i) {
        const double exponent = static_cast<double>(2 * i) / static_cast<double>(head_dim);
        inv_freq[i] = static_cast<float>(1.0 / std::pow(static_cast<double>(rope.theta), exponent) /
                                         static_cast<double>(rope.factor));
    }
    return inv_freq;
}

void apply_rope(std::span<float> x, std::size_t heads, std::size_t head_dim, long start_pos,
                std::span<const float> inv_freq) {
    const std::size_t half = head_dim / 2;
    const std::size_t rotated = inv_freq.size();
    assert(head_dim % 2 == 0 && rotated <= half);
    const std::size_t row_size = heads * head_dim;
    assert(x.size() % row_size == 0);
    if (rotated == 0) {
        return;
    }
    const std::size_t tokens = x.size() / row_size;
    // Stack buffers cover up to head_dim = 1024 without heap allocation.
    std::vector<float> cos_heap;
    std::vector<float> sin_heap;
    float cos_stack[512];
    float sin_stack[512];
    float* cos_v = cos_stack;
    float* sin_v = sin_stack;
    if (rotated > 512) {
        cos_heap.resize(rotated);
        sin_heap.resize(rotated);
        cos_v = cos_heap.data();
        sin_v = sin_heap.data();
    }
    for (std::size_t t = 0; t < tokens; ++t) {
        const float pos = static_cast<float>(start_pos + static_cast<long>(t));
        for (std::size_t i = 0; i < rotated; ++i) {
            const float angle = pos * inv_freq[i];
            cos_v[i] = std::cos(angle);
            sin_v[i] = std::sin(angle);
        }
        for (std::size_t h = 0; h < heads; ++h) {
            float* head = x.data() + (t * heads + h) * head_dim;
            for (std::size_t i = 0; i < rotated; ++i) {
                const float x1 = head[i];
                const float x2 = head[i + half];
                head[i] = x1 * cos_v[i] - x2 * sin_v[i];
                head[i + half] = x2 * cos_v[i] + x1 * sin_v[i];
            }
        }
    }
}

} // namespace macinfer::gemma4
