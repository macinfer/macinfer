// Small elementwise, normalization, and causal convolution operations for GLM-5.3-Flash on the
// CPU (design doc: Models and weight formats).
//
// RMSNorm multiplies by weight directly (not by 1 + weight). The DSA indexer key norm uses
// standard LayerNorm with weight and bias (eps 1e-6). The KDA output norm uses FP32 RMSNorm
// multiplied by sigmoid(gate). Clamped SwiGLU limits gate <= swiglu_limit and
// -swiglu_limit <= up <= swiglu_limit.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace macinfer::glm5_next {

float silu(float x);
float sigmoid(float x);
float softplus(float x);

// x [rows][size] normed in place: x * rsqrt(mean(x^2) + eps) * weight.
void rms_norm(std::span<float> x, std::span<const float> weight, float eps);

// x [rows][size] normed in place with mean subtraction, variance, weight, and bias.
void layer_norm(std::span<float> x, std::span<const float> weight, std::span<const float> bias,
                float eps);

// x [rows][size] normed in place in float32, multiplied by weight and sigmoid(gate).
void gated_rms_norm(std::span<float> x, std::span<const float> gate, std::span<const float> weight,
                    float eps);

// x [rows][size] divided by sqrt(sum(x^2) + eps), per row (matches FLA l2norm).
void l2_norm(std::span<float> x, std::size_t size, float eps = 1e-6f);

// gate [n] overwritten with silu(min(gate, limit)) * clamp(up, -limit, limit).
void clamped_swiglu(std::span<float> gate, std::span<const float> up, float limit);

// Depthwise causal convolution with state and SiLU activation.
class CausalConv {
public:
    CausalConv(std::size_t channels, std::size_t taps);
    // x [tokens][channels] -> y [tokens][channels]. weight [channels][taps], last tap is current.
    std::vector<float> run(std::span<const float> x, std::span<const float> weight);
    void reset();
    std::size_t channels() const { return channels_; }

private:
    std::size_t channels_;
    std::size_t taps_;
    std::vector<float> state_; // [taps - 1][channels], oldest first
};

} // namespace macinfer::glm5_next
