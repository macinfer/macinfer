// Elementwise, normalization, wide residual, and causal convolution operations for Mistral 5 on
// the CPU (model/mistral5/ops.hpp; design doc: Models and weight formats).
#include "model/mistral5/ops.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

namespace macinfer::mistral5 {

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

float softplus(float x) {
    // Matches PyTorch F.softplus default threshold (beta = 1, threshold = 20).
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

void rms_norm(std::span<float> x, std::span<const float> weight, float eps) {
    const std::size_t size = weight.size();
    assert(size > 0 && x.size() % size == 0);
    const std::size_t rows = x.size() / size;
    for (std::size_t r = 0; r < rows; ++r) {
        float* row = x.data() + r * size;
        float sum = 0.0f;
        for (std::size_t i = 0; i < size; ++i) {
            sum += row[i] * row[i];
        }
        const float inv = 1.0f / std::sqrt(sum / static_cast<float>(size) + eps);
        for (std::size_t i = 0; i < size; ++i) {
            row[i] = row[i] * inv * weight[i];
        }
    }
}

void layer_norm(std::span<float> x, std::span<const float> weight, std::span<const float> bias,
                float eps) {
    const std::size_t size = weight.size();
    assert(size > 0 && bias.size() == size && x.size() % size == 0);
    const std::size_t rows = x.size() / size;
    for (std::size_t r = 0; r < rows; ++r) {
        float* row = x.data() + r * size;
        float sum = 0.0f;
        for (std::size_t i = 0; i < size; ++i) {
            sum += row[i];
        }
        const float mean = sum / static_cast<float>(size);
        float var = 0.0f;
        for (std::size_t i = 0; i < size; ++i) {
            const float diff = row[i] - mean;
            var += diff * diff;
        }
        const float inv = 1.0f / std::sqrt(var / static_cast<float>(size) + eps);
        for (std::size_t i = 0; i < size; ++i) {
            row[i] = (row[i] - mean) * inv * weight[i] + bias[i];
        }
    }
}

void gated_group_rms_norm(std::span<float> x, std::span<const float> gate,
                          std::span<const float> weight, std::size_t group_size, float eps) {
    const std::size_t width = weight.size();
    assert(width > 0 && group_size > 0 && width % group_size == 0);
    assert(x.size() == gate.size() && x.size() % width == 0);
    const std::size_t rows = x.size() / width;
    const std::size_t groups = width / group_size;

    for (std::size_t r = 0; r < rows; ++r) {
        float* row = x.data() + r * width;
        const float* g_row = gate.data() + r * width;
        for (std::size_t g = 0; g < groups; ++g) {
            const std::size_t off = g * group_size;
            float sum = 0.0f;
            for (std::size_t i = 0; i < group_size; ++i) {
                const float gated = row[off + i] * silu(g_row[off + i]);
                row[off + i] = gated;
                sum += gated * gated;
            }
            const float inv = 1.0f / std::sqrt(sum / static_cast<float>(group_size) + eps);
            for (std::size_t i = 0; i < group_size; ++i) {
                row[off + i] = row[off + i] * inv * weight[off + i];
            }
        }
    }
}

void l2_norm(std::span<float> x, std::size_t size, float eps) {
    assert(size > 0 && x.size() % size == 0);
    const std::size_t rows = x.size() / size;
    for (std::size_t r = 0; r < rows; ++r) {
        float* row = x.data() + r * size;
        float sum = 0.0f;
        for (std::size_t i = 0; i < size; ++i) {
            sum += row[i] * row[i];
        }
        const float inv = 1.0f / std::sqrt(sum + eps);
        for (std::size_t i = 0; i < size; ++i) {
            row[i] *= inv;
        }
    }
}

void clamped_relu2(std::span<float> x, float clamp_scale) {
    const float inv_scale = 1.0f / clamp_scale;
    for (float& v : x) {
        const float clamped = clamp_scale * std::tanh(v * inv_scale);
        const float r = std::max(0.0f, clamped);
        v = r * r;
    }
}

std::vector<float> wide_residual_read(std::span<const float> streams,
                                      std::span<const float> read_logit, std::size_t num_streams,
                                      std::size_t hidden) {
    assert(read_logit.size() == num_streams);
    const std::size_t width = num_streams * hidden;
    assert(streams.size() % width == 0);
    const std::size_t tokens = streams.size() / width;

    std::vector<float> factors(num_streams);
    for (std::size_t s = 0; s < num_streams; ++s) {
        factors[s] = sigmoid(read_logit[s]);
    }

    std::vector<float> out(tokens * hidden, 0.0f);
    for (std::size_t t = 0; t < tokens; ++t) {
        const float* base = streams.data() + t * width;
        float* dst = out.data() + t * hidden;
        for (std::size_t s = 0; s < num_streams; ++s) {
            const float f = factors[s];
            const float* src = base + s * hidden;
            for (std::size_t d = 0; d < hidden; ++d) {
                dst[d] += f * src[d];
            }
        }
    }
    return out;
}

void wide_residual_write(std::span<float> streams, std::span<const float> update,
                         std::span<const float> write_logit, std::span<const float> retention_logit,
                         float max_forget, std::size_t num_streams, std::size_t hidden) {
    assert(write_logit.size() == num_streams && retention_logit.size() == num_streams);
    const std::size_t width = num_streams * hidden;
    assert(streams.size() % width == 0);
    const std::size_t tokens = streams.size() / width;
    assert(update.size() == tokens * hidden);

    std::vector<float> write_scale(num_streams);
    std::vector<float> retention(num_streams);
    for (std::size_t s = 0; s < num_streams; ++s) {
        write_scale[s] = 2.0f * sigmoid(write_logit[s]);
        retention[s] = 1.0f - max_forget * sigmoid(-retention_logit[s]);
    }

    for (std::size_t t = 0; t < tokens; ++t) {
        float* base = streams.data() + t * width;
        const float* upd = update.data() + t * hidden;
        for (std::size_t s = 0; s < num_streams; ++s) {
            const float w = write_scale[s];
            const float r = retention[s];
            float* dst = base + s * hidden;
            for (std::size_t d = 0; d < hidden; ++d) {
                dst[d] = dst[d] * r + upd[d] * w;
            }
        }
    }
}

CausalConv::CausalConv(std::size_t channels, std::size_t taps)
    : channels_(channels), taps_(taps), state_(taps > 1 ? (taps - 1) * channels : 0, 0.0f) {
    assert(taps >= 1);
}

void CausalConv::reset() {
    std::ranges::fill(state_, 0.0f);
}

std::vector<float> CausalConv::run(std::span<const float> x, std::span<const float> weight) {
    assert(x.size() % channels_ == 0);
    assert(weight.size() == channels_ * taps_);
    const std::size_t tokens = x.size() / channels_;
    const std::size_t history = taps_ - 1;
    std::vector<float> out(x.size());

    for (std::size_t t = 0; t < tokens; ++t) {
        const float* in = x.data() + t * channels_;
        float* dst = out.data() + t * channels_;
        for (std::size_t c = 0; c < channels_; ++c) {
            const float* w = weight.data() + c * taps_;
            float acc = 0.0f;
            for (std::size_t k = 0; k < history; ++k) {
                acc += state_[k * channels_ + c] * w[k];
            }
            acc += in[c] * w[history];
            dst[c] = silu(acc);
        }
        if (history > 0) {
            for (std::size_t k = 0; k + 1 < history; ++k) {
                std::copy_n(state_.data() + (k + 1) * channels_, channels_,
                            state_.data() + k * channels_);
            }
            std::copy_n(in, channels_, state_.data() + (history - 1) * channels_);
        }
    }
    return out;
}

} // namespace macinfer::mistral5
