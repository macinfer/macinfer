#include "core/quant.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace macinfer {
namespace {

float with_sign(bool negative, float magnitude) {
    return negative ? -magnitude : magnitude;
}

} // namespace

float f16_to_float(std::uint16_t bits) noexcept {
    const bool negative = (bits & 0x8000U) != 0;
    const unsigned exponent = (bits >> 10U) & 0x1FU;
    const unsigned mantissa = bits & 0x3FFU;
    if (exponent == 0x1F) {
        if (mantissa != 0) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        return with_sign(negative, std::numeric_limits<float>::infinity());
    }
    if (exponent == 0) {
        return with_sign(negative, std::ldexp(static_cast<float>(mantissa), 1 - 15 - 10));
    }
    const unsigned significand = (1U << 10U) + mantissa;
    return with_sign(negative, std::ldexp(static_cast<float>(significand),
                                          static_cast<int>(exponent) - 15 - 10));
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
        const float scale = kE8M0Table[scales[g]];
        const std::uint8_t* group = blocks.data() + g * kMxfp4BytesPerGroup;
        float* dst = out.data() + g * kMxfp4GroupSize;
        for (std::size_t i = 0; i < kMxfp4BytesPerGroup; ++i) {
            const auto& pair = kFp4PairTable[group[i]];
            dst[2 * i] = pair[0] * scale;
            dst[2 * i + 1] = pair[1] * scale;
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
            const float scale = kE8M0Table[scales[(r / block) * block_cols + c / block]];
            out[r * cols + c] = kFp8E4M3Table[values[r * cols + c]] * scale;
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
