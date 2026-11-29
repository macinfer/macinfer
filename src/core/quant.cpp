#include "core/quant.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace macinfer {
namespace {

constexpr std::array<float, 16> kFp4Values{
    +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

float with_sign(bool negative, float magnitude) {
    return negative ? -magnitude : magnitude;
}

// Decodes a small float with the given field widths. It covers the formats that
// keep IEEE rules: an exponent field of all zeros means a subnormal number.
float decode_minifloat(std::uint32_t bits, int exponent_bits, int mantissa_bits, int bias) {
    const bool negative = ((bits >> (exponent_bits + mantissa_bits)) & 1u) != 0;
    const auto exponent = static_cast<int>((bits >> mantissa_bits) & ((1u << exponent_bits) - 1));
    const auto mantissa = static_cast<int>(bits & ((1u << mantissa_bits) - 1));
    // std::ldexp(m, e) computes m * 2^e exactly when the result fits in a float32,
    // and every value of these formats fits.
    if (exponent == 0) {
        return with_sign(negative,
                         std::ldexp(static_cast<float>(mantissa), 1 - bias - mantissa_bits));
    }
    const int significand = (1 << mantissa_bits) + mantissa;
    return with_sign(negative,
                     std::ldexp(static_cast<float>(significand), exponent - bias - mantissa_bits));
}

} // namespace

float bf16_to_float(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

float f16_to_float(std::uint16_t bits) noexcept {
    const bool negative = (bits & 0x8000u) != 0;
    const unsigned exponent = (bits >> 10) & 0x1Fu;
    const unsigned mantissa = bits & 0x3FFu;
    if (exponent == 0x1F) {
        if (mantissa != 0) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        return with_sign(negative, std::numeric_limits<float>::infinity());
    }
    return decode_minifloat(bits, 5, 10, 15);
}

float fp8_e4m3_to_float(std::uint8_t bits) noexcept {
    // E4M3FN gives up infinity: only the code with all exponent and mantissa bits set
    // is NaN, so the largest finite value is 1.75 * 2^8 = 448.
    if ((bits & 0x7Fu) == 0x7Fu) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return decode_minifloat(bits, 4, 3, 7);
}

float fp8_e5m2_to_float(std::uint8_t bits) noexcept {
    const bool negative = (bits & 0x80u) != 0;
    const unsigned exponent = (bits >> 2) & 0x1Fu;
    const unsigned mantissa = bits & 0x3u;
    if (exponent == 0x1F) {
        if (mantissa != 0) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        return with_sign(negative, std::numeric_limits<float>::infinity());
    }
    return decode_minifloat(bits, 5, 2, 15);
}

float e8m0_to_float(std::uint8_t bits) noexcept {
    if (bits == 0xFF) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    // 2^-127 is below the smallest normal float32, but ldexp returns the exact
    // subnormal value.
    return std::ldexp(1.0f, static_cast<int>(bits) - 127);
}

float fp4_e2m1_to_float(std::uint8_t code) noexcept {
    return kFp4Values[code & 0x0Fu];
}

Status dequant_mxfp4(std::span<const std::uint8_t> blocks, std::span<const std::uint8_t> scales,
                     std::span<float> out) {
    const std::size_t groups = scales.size();
    if (blocks.size() != groups * kMxfp4BytesPerGroup || out.size() != groups * kMxfp4GroupSize) {
        return fail(ErrorCode::InvalidArgument,
                    "mxfp4: {} groups need {} block bytes and {} outputs, got {} and {}", groups,
                    groups * kMxfp4BytesPerGroup, groups * kMxfp4GroupSize, blocks.size(),
                    out.size());
    }
    for (std::size_t g = 0; g < groups; ++g) {
        // Like transformers: the exponent is the scale byte minus 127, applied with ldexp.
        const int exponent = static_cast<int>(scales[g]) - 127;
        const std::uint8_t* group = blocks.data() + g * kMxfp4BytesPerGroup;
        float* dst = out.data() + g * kMxfp4GroupSize;
        for (std::size_t i = 0; i < kMxfp4BytesPerGroup; ++i) {
            dst[2 * i] = std::ldexp(kFp4Values[group[i] & 0x0Fu], exponent);
            dst[2 * i + 1] = std::ldexp(kFp4Values[group[i] >> 4], exponent);
        }
    }
    return {};
}

Status dequant_fp8_e4m3_blocked(std::span<const std::uint8_t> values, std::size_t rows,
                                std::size_t cols, std::span<const std::uint8_t> scales,
                                std::size_t block, std::span<float> out) {
    if (block == 0) {
        return fail(ErrorCode::InvalidArgument, "fp8 blocked: block size is 0");
    }
    const std::size_t block_rows = (rows + block - 1) / block;
    const std::size_t block_cols = (cols + block - 1) / block;
    if (values.size() != rows * cols || out.size() != rows * cols ||
        scales.size() != block_rows * block_cols) {
        return fail(ErrorCode::InvalidArgument,
                    "fp8 blocked: {}x{} with block {} needs {} values and {} scales, got {} and {}",
                    rows, cols, block, rows * cols, block_rows * block_cols, values.size(),
                    scales.size());
    }
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const float scale = e8m0_to_float(scales[(r / block) * block_cols + c / block]);
            out[r * cols + c] = fp8_e4m3_to_float(values[r * cols + c]) * scale;
        }
    }
    return {};
}

Status dequant_bf16(std::span<const std::byte> bytes, std::span<float> out) {
    if (bytes.size() != out.size() * 2) {
        return fail(ErrorCode::InvalidArgument, "bf16: {} bytes do not hold {} values",
                    bytes.size(), out.size());
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, bytes.data() + 2 * i, 2);
        out[i] = bf16_to_float(bits);
    }
    return {};
}

} // namespace macinfer
