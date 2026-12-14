// The elementwise, norm, and rotary operations of Gemma 4 on the CPU (design doc: Models and
// weight formats; ADR-099).
//
// Ports Gemma4RMSNorm (plain weight, not 1 + weight), weightless RMSNorm (for v_norm and
// router.norm), gelu_pytorch_tanh, logit softcapping, and standard or proportional split-half
// RoPE from transformers v5.24.1 models/gemma4/modeling_gemma4.py.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "model/gemma4/config.hpp"

namespace macinfer::gemma4 {

// 1 / sqrt(mean(x^2) + eps), accumulated in double to avoid summation-order drift.
float inverse_rms(std::span<const float> x, float eps);

// x = (x * inverse_rms(x)) * weight for each row of weight.size() values, in place.
void rms_norm(std::span<float> x, std::span<const float> weight, float eps);

// x = x * inverse_rms(x) for each row of `dim` values, in place.
void unit_rms_norm(std::span<float> x, std::size_t dim, float eps);

// PyTorch tanh-approximated GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
float gelu_pytorch_tanh(float x);

// tanh(x / cap) * cap.
float softcap(float x, float cap);

// Inverse frequencies for the rotated pairs of standard or proportional RoPE.
// Standard RoPE returns head_dim / 2 values. Proportional RoPE returns only the
// floor(partial_rotary_factor * head_dim / 2) rotated pairs (with denominator head_dim),
// because the remaining pairs have inv_freq = 0 and stay unrotated.
std::vector<float> make_rope_inv_freq(int head_dim, const RopeConfig& rope);

// Split-half rotary position embedding (rotate_half) on x [tokens][heads][head_dim], in place.
// Rotates pairs (i, i + head_dim / 2) for i in [0, inv_freq.size()).
void apply_rope(std::span<float> x, std::size_t heads, std::size_t head_dim, long start_pos,
                std::span<const float> inv_freq);

} // namespace macinfer::gemma4
