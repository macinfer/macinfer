// CPU decoders for the number formats in the weight files (design doc: Models and weight
// formats, and the Dequantization level in Correctness and testing).
//
// The GPU kernels read these formats directly. These CPU versions exist to check the
// kernels: a kernel test compares its output with the output of these functions, and
// these functions are checked bit for bit against NumPy and ml_dtypes.
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "core/error.hpp"

namespace macinfer {

// FP4 E2M1 values: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives.
inline constexpr std::array<float, 16> kFp4E2M1Table = {
    +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

namespace detail {

// Decodes a small IEEE-style float into float32 bits without runtime math calls.
consteval float decode_minifloat(std::uint32_t bits, int exponent_bits, int mantissa_bits,
                                 int bias) {
    const std::uint32_t sign = ((bits >> (exponent_bits + mantissa_bits)) & 1U) << 31U;
    const int exponent = static_cast<int>((bits >> mantissa_bits) & ((1U << exponent_bits) - 1U));
    std::uint32_t mantissa = bits & ((1U << mantissa_bits) - 1U);
    if (exponent == 0) {
        if (mantissa == 0) {
            return std::bit_cast<float>(sign);
        }
        int f32_exp = 1 - bias;
        const std::uint32_t hidden = 1U << static_cast<unsigned>(mantissa_bits);
        while ((mantissa & hidden) == 0) {
            mantissa <<= 1U;
            --f32_exp;
        }
        mantissa &= hidden - 1U;
        return std::bit_cast<float>(sign | (static_cast<std::uint32_t>(f32_exp + 127) << 23U) |
                                    (mantissa << static_cast<unsigned>(23 - mantissa_bits)));
    }
    const auto f32_exp = static_cast<std::uint32_t>(exponent - bias + 127);
    return std::bit_cast<float>(sign | (f32_exp << 23U) |
                                (mantissa << static_cast<unsigned>(23 - mantissa_bits)));
}

consteval std::array<float, 256> make_fp8_e4m3_table() {
    std::array<float, 256> table{};
    for (std::uint32_t bits = 0; bits < 256; ++bits) {
        // E4M3FN gives up infinity: only 0x7F and 0xFF are NaN, and the max finite value is 448.
        if ((bits & 0x7FU) == 0x7FU) {
            table[bits] = std::numeric_limits<float>::quiet_NaN();
        } else {
            table[bits] = decode_minifloat(bits, 4, 3, 7);
        }
    }
    return table;
}

consteval std::array<float, 256> make_fp8_e5m2_table() {
    std::array<float, 256> table{};
    for (std::uint32_t bits = 0; bits < 256; ++bits) {
        const std::uint32_t sign = (bits & 0x80U) << 24U;
        const std::uint32_t exponent = (bits >> 2U) & 0x1FU;
        const std::uint32_t mantissa = bits & 0x3U;
        if (exponent == 0x1FU) {
            table[bits] = mantissa != 0 ? std::numeric_limits<float>::quiet_NaN()
                                        : std::bit_cast<float>(sign | 0x7F800000U);
        } else {
            table[bits] = decode_minifloat(bits, 5, 2, 15);
        }
    }
    return table;
}

consteval std::array<float, 256> make_e8m0_table() {
    std::array<float, 256> table{};
    for (std::uint32_t bits = 0; bits < 256; ++bits) {
        if (bits == 0xFFU) {
            table[bits] = std::numeric_limits<float>::quiet_NaN();
        } else if (bits == 0U) {
            // 2^-127 is below the smallest normal float32 and fits as a float32 subnormal.
            table[bits] = std::bit_cast<float>(0x00400000U);
        } else {
            table[bits] = std::bit_cast<float>(bits << 23U);
        }
    }
    return table;
}

consteval std::array<std::array<float, 2>, 256> make_fp4_pair_table() {
    std::array<std::array<float, 2>, 256> pairs{};
    for (std::size_t byte = 0; byte < pairs.size(); ++byte) {
        pairs[byte] = {kFp4E2M1Table[byte & 0x0FU], kFp4E2M1Table[byte >> 4U]};
    }
    return pairs;
}

} // namespace detail

// Compile-time lookup tables in read-only memory.
inline constexpr std::array<float, 256> kFp8E4M3Table = detail::make_fp8_e4m3_table();
inline constexpr std::array<float, 256> kFp8E5M2Table = detail::make_fp8_e5m2_table();
inline constexpr std::array<float, 256> kE8M0Table = detail::make_e8m0_table();
// Two FP4 E2M1 values per packed byte, low nibble first.
inline constexpr std::array<std::array<float, 2>, 256> kFp4PairTable =
    detail::make_fp4_pair_table();

static_assert(kFp8E4M3Table[0x00] == 0.0f);
static_assert(std::bit_cast<std::uint32_t>(kFp8E4M3Table[0x80]) == 0x80000000U);
static_assert(kFp8E4M3Table[0x38] == 1.0f);
static_assert(kFp8E4M3Table[0x7E] == 448.0f);
static_assert(kFp8E4M3Table[0xFE] == -448.0f);
static_assert(kFp8E5M2Table[0x3C] == 1.0f);
static_assert(kFp8E5M2Table[0x7C] == std::numeric_limits<float>::infinity());
static_assert(kFp8E5M2Table[0xFC] == -std::numeric_limits<float>::infinity());
static_assert(kE8M0Table[127] == 1.0f);
static_assert(kE8M0Table[128] == 2.0f);
static_assert(kE8M0Table[126] == 0.5f);
static_assert(std::bit_cast<std::uint32_t>(kE8M0Table[0]) == 0x00400000U);
static_assert(kFp4E2M1Table[0x7] == 6.0f);
static_assert(kFp4E2M1Table[0xF] == -6.0f);
static_assert(std::bit_cast<std::uint32_t>(kFp4E2M1Table[0x8]) == 0x80000000U);

// bfloat16: the upper 16 bits of a float32.
inline constexpr float bf16_to_float(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

// IEEE half precision: 1 sign bit, 5 exponent bits (bias 15), 10 mantissa bits.
float f16_to_float(std::uint16_t bits) noexcept;

// OCP FP8 E4M3 ("E4M3FN"): bias 7, no infinity, 0x7F and 0xFF are NaN, maximum 448.
inline constexpr float fp8_e4m3_to_float(std::uint8_t bits) noexcept {
    return kFp8E4M3Table[bits];
}

// OCP FP8 E5M2: bias 15, with infinity and NaN like IEEE half precision.
inline constexpr float fp8_e5m2_to_float(std::uint8_t bits) noexcept {
    return kFp8E5M2Table[bits];
}

// E8M0, the MX block scale: the value is 2^(bits - 127). 0xFF is NaN.
inline constexpr float e8m0_to_float(std::uint8_t bits) noexcept {
    return kE8M0Table[bits];
}

// FP4 E2M1, one 4-bit code in the low bits of the argument. The 16 values are
// 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives.
inline constexpr float fp4_e2m1_to_float(std::uint8_t code) noexcept {
    return kFp4E2M1Table[code & 0x0FU];
}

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
