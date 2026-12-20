// Elementwise, normalization, wide residual, and causal convolution operations for Mistral 5 on
// the CPU (design doc: Models and weight formats).
//
// Key formulas from mistral/Mistral5-NemoChonk-Preview:
//   - Wide residual read: sum_s sigmoid(read_logit[s]) * streams[s]
//   - Wide residual write: streams[s] = streams[s] * (1 - max_forget * sigmoid(-retention[s]))
//                                     + update * (2 * sigmoid(write_logit[s]))
//   - Clamped squared ReLU: relu(clamp_scale * tanh(x / clamp_scale))^2
//   - GDP output norm (mamba2): group RMSNorm(x * silu(gate)) * weight (gate before norm)
//   - DSA indexer norms: full LayerNorm with mean subtraction, weight, and bias
#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace macinfer::mistral5 {

float silu(float x);
float sigmoid(float x);
float softplus(float x);

// x [rows][size] normed in place: x * rsqrt(mean(x^2) + eps) * weight.
void rms_norm(std::span<float> x, std::span<const float> weight, float eps);

// x [rows][size] normed in place with mean subtraction, variance, weight, and bias.
void layer_norm(std::span<float> x, std::span<const float> weight, std::span<const float> bias,
                float eps);

// Mamba2 gated group RMSNorm (norm_before_gate = false):
// x [rows][num_groups * group_size] overwritten with RMSNorm_group(x * silu(gate)) * weight,
// where weight has length num_groups * group_size.
void gated_group_rms_norm(std::span<float> x, std::span<const float> gate,
                          std::span<const float> weight, std::size_t group_size, float eps);

// x [rows][size] divided by sqrt(sum(x^2) + eps), per row (matches FLA l2norm).
void l2_norm(std::span<float> x, std::size_t size, float eps = 1e-6f);

// x [n] overwritten with relu(clamp_scale * tanh(x / clamp_scale))^2.
void clamped_relu2(std::span<float> x, float clamp_scale);

// Reads wide residual streams [tokens][num_streams * hidden] into [tokens][hidden].
std::vector<float> wide_residual_read(std::span<const float> streams,
                                      std::span<const float> read_logit, std::size_t num_streams,
                                      std::size_t hidden);

// Writes update [tokens][hidden] into streams [tokens][num_streams * hidden] in place.
void wide_residual_write(std::span<float> streams, std::span<const float> update,
                         std::span<const float> write_logit, std::span<const float> retention_logit,
                         float max_forget, std::size_t num_streams, std::size_t hidden);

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

} // namespace macinfer::mistral5
