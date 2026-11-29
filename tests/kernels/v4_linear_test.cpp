// Tests for the DeepSeek-V4 linear kernels (kernels/v4_linear.h) against the CPU reference
// of milestone 8 (model/deepseek_v4: quant.hpp, linear.hpp), which matches DeepSeek's code.
// The round trips and the Hadamard transform must give the same bits. The FP8 product adds
// in another order, so each row may differ by sum_tolerance() of its absolute terms.
#include <gtest/gtest.h>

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
#include "model/deepseek_v4_fixture.hpp"

namespace macinfer {
namespace {

using kernels::Fp8MatvecParams;
using kernels::HadamardParams;
using kernels::RoundTripParams;

constexpr std::size_t kThreads = 256;

std::size_t mismatches(std::span<const float> a, std::span<const float> b) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        count += std::bit_cast<std::uint32_t>(a[i]) == std::bit_cast<std::uint32_t>(b[i]) ? 0 : 1;
    }
    return count;
}

class V4Linear : public test::GpuFixture {
protected:
    std::mt19937 random_{20261122};

    // Values whose blocks span many magnitudes, with a few exact zeros.
    std::vector<float> wide_values(std::size_t count) {
        std::vector<float> values(count);
        std::normal_distribution<float> normal;
        std::uniform_int_distribution<int> exponent(-30, 20);
        for (std::size_t i = 0; i < count; ++i) {
            const int e = exponent(random_);
            values[i] = (i % 97 == 0) ? 0.0f : std::ldexp(normal(random_), i % 64 == 0 ? e : e / 4);
        }
        return values;
    }

    std::vector<float> gpu_round_trip(std::vector<float> x, std::uint32_t rows,
                                      std::uint32_t row_stride, std::uint32_t count,
                                      std::uint32_t block, std::uint32_t format) {
        auto* b = upload(x);
        const RoundTripParams p{.rows = rows,
                                .row_stride = row_stride,
                                .count = count,
                                .block = block,
                                .format = format,
                                .pad0 = 0,
                                .pad1 = 0,
                                .pad2 = 0};
        const std::size_t blocks = std::size_t{rows} * (count / block);
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("round_trip"), {b->gpuAddress(), param(p)},
                            (blocks + 7) / 8, kThreads);
        });
        auto out = view<float>(b);
        return {out.begin(), out.begin() + static_cast<std::ptrdiff_t>(x.size())};
    }
};

// FP8 in blocks of 128 for a product's input, and blocks of 64 on the first 448 values of
// each 512-value cache row, as the window KV uses it. The 64 values after them stay.
TEST_F(V4Linear, Fp8RoundTripIsTheSameBits) {
    const auto x = wide_values(8 * 512);
    auto expected = x;
    deepseek_v4::fp8_round_trip(expected, 128);
    EXPECT_EQ(mismatches(gpu_round_trip(x, 1, 4096, 4096, 128, 0), expected), 0U);

    expected = x;
    for (std::size_t row = 0; row < 8; ++row) {
        deepseek_v4::fp8_round_trip(std::span(expected).subspan(row * 512, 448), 64);
    }
    EXPECT_EQ(mismatches(gpu_round_trip(x, 8, 512, 448, 64, 0), expected), 0U);
}

TEST_F(V4Linear, Fp4RoundTripIsTheSameBits) {
    const auto x = wide_values(64 * 128);
    auto expected = x;
    deepseek_v4::fp4_round_trip(expected);
    EXPECT_EQ(mismatches(gpu_round_trip(x, 64, 128, 128, 32, 1), expected), 0U);
}

// The ties of the fixture: values halfway between two FP8 or FP4 values go to the even code.
TEST_F(V4Linear, RoundTripsMatchTheReferenceFixture) {
    const test::V4Fixture fixture("quant");
    const auto x = fixture.floats("x");
    const auto rows = static_cast<std::uint32_t>(x.size() / 512);
    EXPECT_EQ(mismatches(gpu_round_trip(x, rows, 512, 512, 128, 0), fixture.floats("fp8_128")), 0U);
    EXPECT_EQ(mismatches(gpu_round_trip(x, rows, 512, 512, 64, 0), fixture.floats("fp8_64")), 0U);
    EXPECT_EQ(mismatches(gpu_round_trip(fixture.floats("fp4_x"), rows, 512, 512, 32, 1),
                         fixture.floats("fp4")),
              0U);
}

TEST_F(V4Linear, HadamardIsTheSameBits) {
    const auto x = wide_values(10 * 128);
    auto* b = upload(x);
    const HadamardParams p{.rows = 10,
                           .row_stride = 128,
                           .scale = static_cast<float>(1.0 / std::sqrt(128.0)),
                           .pad = 0};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("hadamard"), {b->gpuAddress(), param(p)}, 2,
                        kThreads);
    });
    auto expected = x;
    for (std::size_t row = 0; row < 10; ++row) {
        deepseek_v4::hadamard_transform(std::span(expected).subspan(row * 128, 128));
    }
    EXPECT_EQ(mismatches(view<float>(b).first(x.size()), expected), 0U);
}

// The FP8 product on the GPU (round_trip, then fp8_matvec) against the CPU's linear(). 300
// rows: three tiles of scales, the last one partial, and a partial threadgroup. One input,
// and the grouped wo_a: two groups of 128 rows with their own inputs and no input rounding.
TEST_F(V4Linear, Fp8MatvecMatchesTheCpu) {
    for (const bool grouped : {false, true}) {
        SCOPED_TRACE(grouped ? "grouped" : "one input");
        const std::size_t rows = grouped ? 256 : 300;
        const std::size_t cols = 512;
        const std::size_t inputs = grouped ? 2 : 1;
        std::vector<std::uint8_t> codes(rows * cols);
        std::vector<std::uint8_t> scales(((rows + 127) / 128) * (cols / 128));
        std::uniform_int_distribution<int> byte(0, 255);
        for (auto& c : codes) {
            c = static_cast<std::uint8_t>(byte(random_));
            if ((c & 0x7F) == 0x7F) {
                c &= 0xFE; // no NaN codes, as in the checkpoint
            }
        }
        std::uniform_int_distribution<int> scale(120, 130);
        for (auto& s : scales) {
            s = static_cast<std::uint8_t>(scale(random_));
        }
        auto x = wide_values(inputs * cols);
        for (auto& v : x) {
            v = std::clamp(v, -1e6f, 1e6f);
        }
        const deepseek_v4::Fp8Matrix w{
            .codes = codes, .scales = scales, .rows = rows, .cols = cols};

        std::vector<float> expected(rows);
        std::vector<float> rounded = x;
        if (grouped) {
            for (std::size_t g = 0; g < 2; ++g) {
                deepseek_v4::linear(
                    w.row_slice(g * 128, 128), std::span<const float>(x).subspan(g * cols, cols),
                    std::span(expected).subspan(g * 128, 128), deepseek_v4::InputRounding::None);
            }
        } else {
            deepseek_v4::linear(w, x, expected);
            deepseek_v4::fp8_round_trip(rounded, 128);
        }

        auto* xb = upload(x);
        auto* yb = buffer(rows * 4);
        auto* cb = upload(codes);
        auto* sb = upload(scales);
        const RoundTripParams round{.rows = 1,
                                    .row_stride = static_cast<std::uint32_t>(cols),
                                    .count = static_cast<std::uint32_t>(cols),
                                    .block = 128,
                                    .format = 0,
                                    .pad0 = 0,
                                    .pad1 = 0,
                                    .pad2 = 0};
        const Fp8MatvecParams p{.rows = static_cast<std::uint32_t>(rows),
                                .cols = static_cast<std::uint32_t>(cols),
                                .rows_per_input = static_cast<std::uint32_t>(grouped ? 128 : rows),
                                .pad = 0};
        run([&](MTL4::ComputeCommandEncoder* encoder, auto* table) {
            if (!grouped) {
                metal::dispatch(encoder, table, pipeline("round_trip"),
                                {xb->gpuAddress(), param(round)}, 1, kThreads);
                metal::barrier(encoder);
            }
            metal::dispatch(
                encoder, table, pipeline("fp8_matvec"),
                {xb->gpuAddress(), yb->gpuAddress(), cb->gpuAddress(), sb->gpuAddress(), param(p)},
                (rows + 7) / 8, kThreads);
        });
        const auto y = view<float>(yb);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t input = grouped ? r / 128 : 0;
            double magnitude = 0.0;
            for (std::size_t c = 0; c < cols; ++c) {
                const float weight = fp8_e4m3_to_float(codes[r * cols + c]) *
                                     e8m0_to_float(scales[(r / 128) * (cols / 128) + c / 128]);
                magnitude += std::abs(double{weight} * rounded[input * cols + c]);
            }
            ASSERT_NEAR(y[r], expected[r], test::sum_tolerance(magnitude)) << "row " << r;
        }
    }
}

} // namespace
} // namespace macinfer
