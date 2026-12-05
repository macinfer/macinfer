// The small operations of Qwen 4 on the CPU (design doc: Models and weight formats).
// Milestone 11 ports them from the qwen4_moe code of transformers 5.26.0.
//
// The norms: Qwen 4's RMS norm multiplies by (1 + weight), not by weight, so a weight of 0
// keeps the normed values. A grouped norm normalizes each group of `group` values on its
// own: the gated residuals and the n-gram layer use it on the hc_count streams of a token.
// The gated norm of the DeltaNet output multiplies by its weight, then by sigmoid(gate).
//
// RoPE turns the first rotary_dim values of a head, in two halves: value i pairs with value
// i + rotary_dim / 2. The release gives multimodal sections, but for text all three
// position streams are equal, and the sections give this plain rotation.
//
// A causal convolution keeps the inputs of the last (taps - 1) * dilation tokens as its
// state, so the next call continues the sequence. Each channel has its own taps.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace macinfer::qwen4 {

float silu(float x);
float sigmoid(float x);
float softplus(float x);

// x [rows][size] normed in place: each group of `group` values times rsqrt(mean(x^2) + eps)
// times (1 + weight). weight has `size` values. group 0 means the whole row.
void rms_norm(std::span<float> x, std::span<const float> weight, float eps, std::size_t group = 0);

// x [rows][size] normed in place, then times weight and times sigmoid(gate) [rows][size].
void gated_rms_norm(std::span<float> x, std::span<const float> gate, std::span<const float> weight,
                    float eps);

// Rounds each value to the nearest bfloat16, ties to even, as PyTorch's .to(bfloat16).
void round_to_bf16(std::span<float> x);

// x [rows][size] divided by sqrt(sum(x^2) + eps), per row.
void l2_norm(std::span<float> x, std::size_t size, float eps = 1e-6f);

class Rope {
public:
    Rope(int rotary_dim, float theta);
    // Turns the first rotary_dim values of each head of x [heads][head_dim] for a position.
    void apply(std::span<float> x, std::size_t head_dim, std::int64_t position) const;
    int rotary_dim() const { return rotary_dim_; }
    // The rotary_dim / 2 frequencies, for the GPU kernels, which take them from the host.
    std::span<const float> inv_freq() const { return inv_freq_; }

private:
    int rotary_dim_;
    std::vector<float> inv_freq_; // rotary_dim / 2 frequencies
};

// A depthwise causal convolution with its state, and SiLU on its output.
class CausalConv {
public:
    CausalConv(std::size_t channels, std::size_t taps, std::size_t dilation = 1);
    // x [tokens][channels] -> y [tokens][channels]. weight [channels][taps], the last tap
    // for the current token.
    std::vector<float> run(std::span<const float> x, std::span<const float> weight);
    void reset();
    std::size_t channels() const { return channels_; }

private:
    std::size_t channels_;
    std::size_t taps_;
    std::size_t dilation_;
    std::vector<float> state_; // [(taps - 1) * dilation][channels], oldest first
};

} // namespace macinfer::qwen4
