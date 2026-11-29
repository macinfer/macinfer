// CPU decoders for the number formats in the weight files (design doc: Models and weight
// formats, and the Dequantization level in Correctness and testing).
//
// The GPU kernels read these formats directly. These CPU versions exist to check the
// kernels: a kernel test compares its output with the output of these functions, and
// these functions are checked bit for bit against NumPy and ml_dtypes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "core/error.hpp"

namespace macinfer {

// bfloat16: the upper 16 bits of a float32.
float bf16_to_float(std::uint16_t bits) noexcept;

// IEEE half precision: 1 sign bit, 5 exponent bits (bias 15), 10 mantissa bits.
float f16_to_float(std::uint16_t bits) noexcept;

// OCP FP8 E4M3 ("E4M3FN"): bias 7, no infinity, 0x7F and 0xFF are NaN, maximum 448.
float fp8_e4m3_to_float(std::uint8_t bits) noexcept;

// OCP FP8 E5M2: bias 15, with infinity and NaN like IEEE half precision.
float fp8_e5m2_to_float(std::uint8_t bits) noexcept;

// E8M0, the MX block scale: the value is 2^(bits - 127). 0xFF is NaN.
float e8m0_to_float(std::uint8_t bits) noexcept;

// FP4 E2M1, one 4-bit code in the low bits of the argument. The 16 values are
// 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives.
float fp4_e2m1_to_float(std::uint8_t code) noexcept;

// MXFP4: a group of 32 values is 16 bytes of 4-bit codes plus one E8M0 scale byte.
// In byte i of a group, the low nibble is value 2i and the high nibble is value 2i+1.
// The decoded value is fp4 * 2^(scale - 127). This is the layout of the gpt-oss
// expert weights, decoded the same way as transformers' convert_moe_packed_tensors.
inline constexpr std::size_t kMxfp4GroupSize = 32;
inline constexpr std::size_t kMxfp4BytesPerGroup = 16;

// blocks has 16 bytes per group, scales has 1 byte per group, out has 32 floats per group.
Status dequant_mxfp4(std::span<const std::uint8_t> blocks, std::span<const std::uint8_t> scales,
                     std::span<float> out);

// Block-scaled FP8, as in the DeepSeek-V4 linear layers: a rows x cols matrix of E4M3
// values, and one E8M0 scale for each block x block tile. The scales form a
// ceil(rows / block) x ceil(cols / block) matrix in row-major order.
Status dequant_fp8_e4m3_blocked(std::span<const std::uint8_t> values, std::size_t rows,
                                std::size_t cols, std::span<const std::uint8_t> scales,
                                std::size_t block, std::span<float> out);

// A run of bfloat16 values, as stored in a file, to float32.
Status dequant_bf16(std::span<const std::byte> bytes, std::span<float> out);

} // namespace macinfer
