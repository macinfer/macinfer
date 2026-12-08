// The low-precision steps of DeepSeek's V4 reference code, on the CPU (design doc: Models
// and weight formats). Milestone 8 copies each of them (ADR-042).
//
// V4 was trained with these steps in place, so the port must run them too, not skip them:
//   - Every FP8 or FP4 matrix product first rounds its input to FP8 E4M3, in blocks of 128
//     values with a power-of-two scale per block.
//   - The window KV cache goes through an FP8 round trip in blocks of 64.
//   - The Lightning Indexer applies a Hadamard transform, then an FP4 round trip in
//     blocks of 32.
//
// Each step mirrors a kernel of the reference's inference/kernel.py: act_quant,
// fp4_act_quant and fast_hadamard_transform. All scales are powers of two, so a scaled
// value times its scale is exact in float32. The functions work on float32 in place.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace macinfer::deepseek_v4 {

// 2^ceil(log2(x)) for a positive float, from the float's bits. This is the reference's
// fast_round_scale: the exponent field, plus 1 when any mantissa bit is set.
inline constexpr float pow2_ceil(float x) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    const auto exponent = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127;
    const bool exact = (bits & 0x7FFFFFU) == 0;
    const auto result = static_cast<std::uint32_t>(exponent + (exact ? 0 : 1) + 127) << 23U;
    return std::bit_cast<float>(result);
}

static_assert(pow2_ceil(1.0f) == 1.0f);
static_assert(pow2_ceil(1.5f) == 2.0f);
static_assert(pow2_ceil(0.25f) == 0.25f);
static_assert(pow2_ceil(0.3f) == 0.5f);

// The nearest FP8 E4M3 value, with ties to the even code. x must be in [-448, 448].
float round_to_e4m3(float x) noexcept;

// The nearest FP4 E2M1 value (0, 0.5, 1, 1.5, 2, 3, 4, 6 and the negatives), with ties to
// the even code. x must be in [-6, 6].
float round_to_e2m1(float x) noexcept;

// act_quant(x, block, "ue8m0", inplace=True). For each block of `block` values: the scale
// is pow2_ceil(max(amax, 1e-4) / 448), and each value becomes
// round_to_e4m3(clamp(value / scale, -448, 448)) * scale. x.size() must be a multiple of
// block.
void fp8_round_trip(std::span<float> x, std::size_t block);

// fp4_act_quant(x, 32, inplace=True). The same as fp8_round_trip with FP4 E2M1 values,
// blocks of 32 and the limit 6. The smallest amax is 6 * 2^-126.
void fp4_round_trip(std::span<float> x);

// Rounds each value to the nearest bfloat16 value, ties to even, and keeps it as float32:
// the cache format of the reference and of the GPU runner (ADR-082). The GPU's conversion
// rounds the same way.
void round_to_bf16(std::span<float> x);

// hadamard_transform(x, scale = n^-0.5) of the fast_hadamard_transform package: x times
// the n x n Hadamard matrix in Sylvester order, then times n^-0.5. n = x.size() must be a
// power of two. The transform is its own inverse.
void hadamard_transform(std::span<float> x);

} // namespace macinfer::deepseek_v4
