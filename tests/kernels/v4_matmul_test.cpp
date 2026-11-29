// Tests for the prompt-pass matmuls of DeepSeek-V4 (kernels/v4_matmul.h) against the CPU
// reference (model/deepseek_v4/linear.hpp). The kernels add in another order than the CPU,
// so each value can differ by sum_tolerance() of the absolute terms of its sum.
//
// The token counts are not multiples of the 32-token tile, so the tiles at the edges are cut.
// The inputs keep each block of 128 values within a few powers of two, so that their FP8
// values are exact in half: the kernels take half inputs, and the test checks the kernels,
// not the range of half.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "core/quant.hpp"
#include "kernels/gpu_fixture.hpp"
#include "kernels/params.h"
#include "model/deepseek_v4/linear.hpp"
#include "model/deepseek_v4/quant.hpp"

namespace macinfer {
namespace {

using kernels::CountParams;
using kernels::RoundTripParams;
using kernels::V4MatmulParams;

constexpr std::size_t kThreads = 256;
constexpr std::size_t kMatmulThreads = std::size_t{32} * MACINFER_MATMUL_SIMDGROUPS;

MTL::Size tiles(std::size_t tokens, std::size_t outputs) {
    return {(outputs + MACINFER_MATMUL_TILE_OUTPUTS - 1) / MACINFER_MATMUL_TILE_OUTPUTS,
            (tokens + MACINFER_MATMUL_TILE_TOKENS - 1) / MACINFER_MATMUL_TILE_TOKENS, 1};
}

class V4Matmul : public test::GpuFixture {
protected:
    std::mt19937 random_{20261123};

    // Values with one magnitude per block of 128, from 2^-6 to 2^8.
    std::vector<float> block_values(std::size_t count) {
        std::vector<float> values(count);
        std::normal_distribution<float> normal;
        std::uniform_int_distribution<int> exponent(-6, 8);
        int e = 0;
        for (std::size_t i = 0; i < count; ++i) {
            if (i % 128 == 0) {
                e = exponent(random_);
            }
            values[i] = std::ldexp(normal(random_), e);
        }
        return values;
    }

    std::vector<std::uint8_t> fp8_codes(std::size_t count) {
        std::vector<std::uint8_t> codes(count);
        std::uniform_int_distribution<int> byte(0, 255);
        for (auto& c : codes) {
            c = static_cast<std::uint8_t>(byte(random_));
            if ((c & 0x7F) == 0x7F) {
                c &= 0xFE; // no NaN codes, as in the checkpoint
            }
        }
        return codes;
    }

    std::vector<std::uint8_t> e8m0_scales(std::size_t count) {
        std::vector<std::uint8_t> scales(count);
        std::uniform_int_distribution<int> scale(120, 130);
        for (auto& s : scales) {
            s = static_cast<std::uint8_t>(scale(random_));
        }
        return scales;
    }

    static std::vector<std::uint16_t> to_halves(std::span<const float> x) {
        std::vector<std::uint16_t> out(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) {
            out[i] = std::bit_cast<std::uint16_t>(static_cast<_Float16>(x[i]));
        }
        return out;
    }

    // Each row of y against expected, within sum_tolerance of the row's absolute terms.
    static void expect_rows(std::span<const float> y, std::size_t y_stride, std::size_t y_offset,
                            std::span<const float> expected, std::size_t tokens, std::size_t rows,
                            const std::vector<double>& magnitudes) {
        for (std::size_t t = 0; t < tokens; ++t) {
            for (std::size_t r = 0; r < rows; ++r) {
                ASSERT_NEAR(y[t * y_stride + y_offset + r], expected[t * rows + r],
                            test::sum_tolerance(magnitudes[t * rows + r]))
                    << "token " << t << ", row " << r;
            }
        }
    }
};

// 37 tokens through an FP8 matrix of 384 x 512: three tiles of outputs and two of tokens,
// each cut at the edge. The GPU rounds the input to FP8 (round_trip), copies it to half
// (to_half) and multiplies (matmul_fp8). The output rows lie 400 floats apart.
TEST_F(V4Matmul, Fp8MatchesTheCpu) {
    const std::size_t tokens = 37;
    const std::size_t rows = 384;
    const std::size_t cols = 512;
    const std::size_t y_stride = 400;
    const auto codes = fp8_codes(rows * cols);
    const auto scales = e8m0_scales((rows / 128) * (cols / 128));
    const deepseek_v4::Fp8Matrix w{.codes = codes, .scales = scales, .rows = rows, .cols = cols};
    const auto x = block_values(tokens * cols);
    std::vector<float> expected(tokens * rows);
    deepseek_v4::linear(w, x, expected);
    auto rounded = x;
    deepseek_v4::fp8_round_trip(rounded, 128);
    for (const float v : rounded) {
        ASSERT_EQ(static_cast<float>(static_cast<_Float16>(v)), v)
            << "an input is not exact in half";
    }
    std::vector<double> magnitudes(tokens * rows);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t r = 0; r < rows; ++r) {
            double m = 0.0;
            for (std::size_t c = 0; c < cols; ++c) {
                m += std::abs(double{fp8_e4m3_to_float(codes[r * cols + c])} *
                              e8m0_to_float(scales[(r / 128) * (cols / 128) + c / 128]) *
                              rounded[t * cols + c]);
            }
            magnitudes[t * rows + r] = m;
        }
    }

    auto* xb = upload(x);
    auto* hb = buffer(tokens * cols * 2);
    auto* cb = upload(codes);
    auto* sb = upload(scales);
    auto* yb = buffer(tokens * y_stride * 4);
    const auto n = static_cast<std::uint32_t>(tokens * cols);
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("round_trip"),
                        {xb->gpuAddress(), param(RoundTripParams{.rows = std::uint32_t(tokens),
                                                                 .row_stride = std::uint32_t(cols),
                                                                 .count = std::uint32_t(cols),
                                                                 .block = 128,
                                                                 .format = 0,
                                                                 .pad0 = 0,
                                                                 .pad1 = 0,
                                                                 .pad2 = 0})},
                        (tokens * cols / 128 + 7) / 8, kThreads);
        metal::barrier(encoder);
        metal::dispatch(
            encoder, table, pipeline("to_half"),
            {xb->gpuAddress(), hb->gpuAddress(), param(CountParams{.count = n, .pad = 0})},
            (n + kThreads - 1) / kThreads, kThreads);
        metal::barrier(encoder);
        metal::dispatch(encoder, table, pipeline("matmul_fp8"),
                        {hb->gpuAddress(), hb->gpuAddress(), cb->gpuAddress(), sb->gpuAddress(),
                         yb->gpuAddress(),
                         param(V4MatmulParams{.tokens = std::uint32_t(tokens),
                                              .rows = std::uint32_t(rows),
                                              .cols = std::uint32_t(cols),
                                              .x_stride = std::uint32_t(cols),
                                              .y_stride = std::uint32_t(y_stride),
                                              .has_low = 0,
                                              .pad0 = 0,
                                              .pad1 = 0})},
                        tiles(tokens, rows), kMatmulThreads);
    });
    expect_rows(view<float>(yb), y_stride, 0, expected, tokens, rows, magnitudes);
}

// The grouped wo_a: 2 groups of 128 rows, each with its own 512 inputs of a token's 1024, and
// no input rounding. split_half writes each float input as hi + lo, and one dispatch per
// group reads its columns (x_stride 1024) and writes its outputs (y_stride 256).
TEST_F(V4Matmul, GroupedFp8MatchesTheCpuWithFloatInputs) {
    const std::size_t tokens = 45;
    const std::size_t groups = 2;
    const std::size_t rows = 128; // per group
    const std::size_t cols = 512; // per group
    const auto codes = fp8_codes(groups * rows * cols);
    const auto scales = e8m0_scales(groups * (rows / 128) * (cols / 128));
    const deepseek_v4::Fp8Matrix w{
        .codes = codes, .scales = scales, .rows = groups * rows, .cols = cols};
    const auto x = block_values(tokens * groups * cols);

    std::vector<float> expected(tokens * groups * rows);
    std::vector<double> magnitudes(expected.size());
    for (std::size_t g = 0; g < groups; ++g) {
        std::vector<float> in(tokens * cols);
        for (std::size_t t = 0; t < tokens; ++t) {
            std::copy_n(x.begin() + static_cast<std::ptrdiff_t>((t * groups + g) * cols), cols,
                        in.begin() + static_cast<std::ptrdiff_t>(t * cols));
        }
        std::vector<float> out(tokens * rows);
        deepseek_v4::linear(w.row_slice(g * rows, rows), in, out, deepseek_v4::InputRounding::None);
        for (std::size_t t = 0; t < tokens; ++t) {
            for (std::size_t r = 0; r < rows; ++r) {
                const std::size_t row = g * rows + r;
                expected[t * groups * rows + row] = out[t * rows + r];
                double m = 0.0;
                for (std::size_t c = 0; c < cols; ++c) {
                    m += std::abs(double{fp8_e4m3_to_float(codes[row * cols + c])} *
                                  e8m0_to_float(scales[(row / 128) * (cols / 128) + c / 128]) *
                                  in[t * cols + c]);
                }
                magnitudes[t * groups * rows + row] = m;
            }
        }
    }

    auto* xb = upload(x);
    auto* hi = buffer(x.size() * 2);
    auto* lo = buffer(x.size() * 2);
    auto* cb = upload(codes);
    auto* sb = upload(scales);
    auto* yb = buffer(expected.size() * 4);
    const auto n = static_cast<std::uint32_t>(x.size());
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("split_half"),
                        {xb->gpuAddress(), hi->gpuAddress(), lo->gpuAddress(),
                         param(CountParams{.count = n, .pad = 0})},
                        (n + kThreads - 1) / kThreads, kThreads);
        metal::barrier(encoder);
        for (std::size_t g = 0; g < groups; ++g) {
            metal::dispatch(encoder, table, pipeline("matmul_fp8"),
                            {hi->gpuAddress() + g * cols * 2, lo->gpuAddress() + g * cols * 2,
                             cb->gpuAddress() + g * rows * cols,
                             sb->gpuAddress() + g * (cols / 128), yb->gpuAddress() + g * rows * 4,
                             param(V4MatmulParams{.tokens = std::uint32_t(tokens),
                                                  .rows = std::uint32_t(rows),
                                                  .cols = std::uint32_t(cols),
                                                  .x_stride = std::uint32_t(groups * cols),
                                                  .y_stride = std::uint32_t(groups * rows),
                                                  .has_low = 1,
                                                  .pad0 = 0,
                                                  .pad1 = 0})},
                            tiles(tokens, rows), kMatmulThreads);
        }
    });
    expect_rows(view<float>(yb), groups * rows, 0, expected, tokens, groups * rows, magnitudes);
}

// The router and the compressors: a BF16 matrix times float inputs, 300 x 512, 33 tokens.
TEST_F(V4Matmul, Bf16WithFloatInputsMatchesTheCpu) {
    const std::size_t tokens = 33;
    const std::size_t rows = 300;
    const std::size_t cols = 512;
    std::vector<std::uint8_t> bytes(rows * cols * 2);
    std::normal_distribution<float> normal;
    for (std::size_t i = 0; i < rows * cols; ++i) {
        const auto bits =
            static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(normal(random_)) >> 16U);
        bytes[2 * i] = static_cast<std::uint8_t>(bits & 0xFFU);
        bytes[2 * i + 1] = static_cast<std::uint8_t>(bits >> 8U);
    }
    const deepseek_v4::Bf16Matrix w{.bytes = bytes, .rows = rows, .cols = cols};
    const auto x = block_values(tokens * cols);
    std::vector<float> expected(tokens * rows);
    deepseek_v4::linear(w, x, expected);
    std::vector<double> magnitudes(expected.size());
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t r = 0; r < rows; ++r) {
            double m = 0.0;
            for (std::size_t c = 0; c < cols; ++c) {
                const auto i = r * cols + c;
                const auto bits =
                    static_cast<std::uint32_t>(bytes[2 * i] | (bytes[2 * i + 1] << 8U));
                m += std::abs(double{std::bit_cast<float>(bits << 16U)} * x[t * cols + c]);
            }
            magnitudes[t * rows + r] = m;
        }
    }

    auto* xb = upload(x);
    auto* wb = upload(bytes);
    auto* yb = buffer(expected.size() * 4);
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("matmul_bf16_f32"),
                        {xb->gpuAddress(), wb->gpuAddress(), yb->gpuAddress(),
                         param(V4MatmulParams{.tokens = std::uint32_t(tokens),
                                              .rows = std::uint32_t(rows),
                                              .cols = std::uint32_t(cols),
                                              .x_stride = std::uint32_t(cols),
                                              .y_stride = std::uint32_t(rows),
                                              .has_low = 0,
                                              .pad0 = 0,
                                              .pad1 = 0})},
                        tiles(tokens, rows), kMatmulThreads);
    });
    expect_rows(view<float>(yb), rows, 0, expected, tokens, rows, magnitudes);
}

// An expert's w1 or w3: FP4 E2M1 with one E8M0 scale per 32 values, 256 x 512, 37 tokens.
// The output goes into the second half of rows of 512 floats, as w3 writes [gate][up].
TEST_F(V4Matmul, Mxfp4MatchesTheCpu) {
    const std::size_t tokens = 37;
    const std::size_t rows = 256;
    const std::size_t cols = 512;
    std::vector<std::uint8_t> codes(rows * cols / 2);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& c : codes) {
        c = static_cast<std::uint8_t>(byte(random_));
    }
    const auto scales = e8m0_scales(rows * cols / 32);
    const deepseek_v4::Fp4Matrix w{.codes = codes, .scales = scales, .rows = rows, .cols = cols};
    const auto x = block_values(tokens * cols);
    std::vector<float> expected(tokens * rows);
    deepseek_v4::linear(w, x, expected);
    auto rounded = x;
    deepseek_v4::fp8_round_trip(rounded, 128);
    std::vector<double> magnitudes(expected.size());
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t r = 0; r < rows; ++r) {
            double m = 0.0;
            for (std::size_t c = 0; c < cols; ++c) {
                const std::uint8_t packed = codes[(r * cols + c) / 2];
                const auto code =
                    static_cast<std::uint8_t>(c % 2 == 0 ? packed & 15U : packed >> 4U);
                m += std::abs(double{fp4_e2m1_to_float(code)} *
                              e8m0_to_float(scales[(r * cols + c) / 32]) * rounded[t * cols + c]);
            }
            magnitudes[t * rows + r] = m;
        }
    }

    auto* hb = upload(to_halves(rounded));
    auto* cb = upload(codes);
    auto* sb = upload(scales);
    auto* yb = buffer(tokens * 2 * rows * 4);
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("v4_matmul_mxfp4"),
                        {hb->gpuAddress(), cb->gpuAddress(), sb->gpuAddress(),
                         yb->gpuAddress() + rows * 4,
                         param(V4MatmulParams{.tokens = std::uint32_t(tokens),
                                              .rows = std::uint32_t(rows),
                                              .cols = std::uint32_t(cols),
                                              .x_stride = std::uint32_t(cols),
                                              .y_stride = std::uint32_t(2 * rows),
                                              .has_low = 0,
                                              .pad0 = 0,
                                              .pad1 = 0})},
                        tiles(tokens, rows), kMatmulThreads);
    });
    expect_rows(view<float>(yb), 2 * rows, rows, expected, tokens, rows, magnitudes);
}

} // namespace
} // namespace macinfer
