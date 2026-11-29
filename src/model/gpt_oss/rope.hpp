// Rotary position embedding (RoPE) with YaRN scaling, for gpt-oss (design doc: Kernels,
// "Small ops": RoPE with YaRN; Models and weight formats: context 131,072, YaRN factor 32).
//
// RoPE marks the position of a token by rotating its query and key vectors. A head of 64
// values is cut into a first half and a second half, and value i of the first half turns
// with value i of the second half by the angle position * inv_freq[i]:
//
//     first'  = first * cos - second * sin
//     second' = second * cos + first * sin
//
// The inverse frequencies fall from 1 for i = 0 to about 3e-7 for i = 31, so the first
// pairs turn fast and the last ones barely move. A query and a key then meet with an angle
// that depends only on their distance.
//
// gpt-oss trained with a context of 4,096 tokens and runs up to 131,072. YaRN stretches the
// slow frequencies by the factor 32 (interpolation), keeps the fast ones (extrapolation),
// and blends the two over a ramp between two dimension indexes. It also multiplies cos and
// sin by an attention factor, 0.1 * ln(32) + 1 = 1.3466, which sharpens the attention.
//
// The host computes inv_freq once. The kernel computes cos and sin for each position in
// float32, from these same numbers. cos_sin() and rotate() here are the CPU reference for
// the kernel tests, and they follow transformers' GptOssRotaryEmbedding.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "model/gpt_oss/config.hpp"

namespace macinfer::gpt_oss {

struct Rope {
    std::vector<float> inv_freq; // head_dim / 2 values
    float attention_scaling = 1.0f;

    // cos and sin for one position: head_dim / 2 values each, with the attention factor
    // applied.
    void cos_sin(std::int64_t position, std::span<float> cos, std::span<float> sin) const;

    // Rotates one head in place.
    static void rotate(std::span<float> head, std::span<const float> cos,
                       std::span<const float> sin);
};

// The YaRN tables of a config. Fails when head_dim is odd or rope_theta is not positive.
Result<Rope> yarn_rope(const GptOssConfig& config);

} // namespace macinfer::gpt_oss
