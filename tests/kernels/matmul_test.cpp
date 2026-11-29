// Tests for the prefill matmuls (kernels/matmul.h, ADR-028, ADR-029) against a CPU reference.
//
// Each kernel computes Y = X W^T + bias for a pass of tokens. The shapes are not multiples
// of the 64 x 32 tile, so the tiles at the edges of Y are cut. The inputs are values that
// the kernel's types hold exactly: half for X, and BF16, half, or FP4 E2M1 with E8M0 scales
// for W. So the reference differs only in the order of its float sums, and each value may
// differ by sum_tolerance() of the absolute terms of its sum.
//
// The MXFP4 tests use rows of 2880 values, as in gpt-oss-20b: 1440 bytes of codes and 90
// bytes of scales, which are not multiples of 128 bytes. One test runs the kernel on the
// bytes of a real expert, when the repacked weights are in models/gpt-oss-20b.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <random>
#include <vector>

#include "core/file_io.hpp"
#include "core/quant.hpp"
#include "experts/expert_file.hpp"
#include "kernels/gpu_fixture.hpp"
#include "kernels/params.h"
#include "test_support.hpp"

namespace macinfer {
namespace {

using kernels::MatmulParams;

constexpr std::size_t kTileTokens = MACINFER_MATMUL_TILE_TOKENS;
constexpr std::size_t kTileOutputs = MACINFER_MATMUL_TILE_OUTPUTS;
constexpr std::size_t kThreads = std::size_t{32} * MACINFER_MATMUL_SIMDGROUPS;

float from_bf16(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16u);
}

std::uint16_t to_bf16(float value) {
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16u);
}

// An MXFP4 matrix in the checkpoint's layout (cpu::matvec_mxfp4), with its BF16 bias.
struct Mxfp4Matrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<std::uint8_t> blocks; // [rows][cols / 32][16], low nibble first
    std::vector<std::uint8_t> scales; // [rows][cols / 32]
    std::vector<std::uint16_t> bias;  // [rows], or empty

    float at(std::size_t r, std::size_t c) const {
        const std::uint8_t packed = blocks[(r * cols + c) / 2];
        const auto code = static_cast<std::uint8_t>(c % 2 == 0 ? packed & 15u : packed >> 4u);
        return fp4_e2m1_to_float(code) * e8m0_to_float(scales[(r * cols + c) / 32]);
    }
};

class Matmul : public test::GpuFixture {
protected:
    std::mt19937 random_{20261121}; // NOLINT(bugprone-random-generator-seed): a repeatable test

    // A random half value between 1/8 and 2 in size, as its 16 bits. Every such value is
    // exact in float32.
    std::uint16_t random_half() {
        const auto sign = std::uniform_int_distribution<std::uint32_t>(0, 1)(random_);
        const auto exponent = std::uniform_int_distribution<std::uint32_t>(12, 15)(random_);
        const auto mantissa = std::uniform_int_distribution<std::uint32_t>(0, 1023)(random_);
        return static_cast<std::uint16_t>(sign << 15u | exponent << 10u | mantissa);
    }

    std::vector<std::uint16_t> random_halves(std::size_t count) {
        std::vector<std::uint16_t> values(count);
        for (auto& v : values) {
            v = random_half();
        }
        return values;
    }

    std::vector<std::uint16_t> random_bf16s(std::size_t count) {
        std::uniform_real_distribution<float> value(-1.0f, 1.0f);
        std::vector<std::uint16_t> values(count);
        for (auto& v : values) {
            v = to_bf16(value(random_));
        }
        return values;
    }

    // Random codes, and scales from 2^low to 2^high (E8M0 bytes 127 + low to 127 + high).
    Mxfp4Matrix random_mxfp4(std::size_t rows, std::size_t cols, int low, int high) {
        Mxfp4Matrix w{.rows = rows, .cols = cols, .blocks = {}, .scales = {}, .bias = {}};
        w.blocks.resize(rows * cols / 2);
        w.scales.resize(rows * cols / 32);
        std::uniform_int_distribution<int> byte(0, 255);
        std::uniform_int_distribution<int> scale(127 + low, 127 + high);
        for (auto& b : w.blocks) {
            b = static_cast<std::uint8_t>(byte(random_));
        }
        for (auto& s : w.scales) {
            s = static_cast<std::uint8_t>(scale(random_));
        }
        w.bias = random_bf16s(rows);
        return w;
    }

    // Runs a matmul kernel over a grid of tiles and returns Y [tokens][rows]. weights are
    // the kernel's weight buffers, one for BF16 and half, codes then scales for MXFP4. With
    // an empty bias the kernel adds none.
    std::vector<float> run_matmul(const std::string& kernel, MTL::Buffer* x,
                                  std::initializer_list<MTL::GPUAddress> weights,
                                  const std::vector<std::uint16_t>& bias, std::size_t tokens,
                                  std::size_t rows, std::size_t cols) {
        auto* bias_buffer = upload(bias);
        auto* yb = buffer(tokens * rows * sizeof(float));
        const MatmulParams p{.tokens = static_cast<std::uint32_t>(tokens),
                             .rows = static_cast<std::uint32_t>(rows),
                             .cols = static_cast<std::uint32_t>(cols),
                             .has_bias = bias.empty() ? 0u : 1u};
        // The kernel's buffers: X, the weights, the bias, Y, then the parameters.
        std::vector<MTL::GPUAddress> args{x->gpuAddress()};
        args.insert(args.end(), weights);
        args.push_back(bias_buffer->gpuAddress());
        args.push_back(yb->gpuAddress());
        run([&](auto* encoder, auto* table) {
            args.push_back(param(p));
            const MTL::Size groups((rows + kTileOutputs - 1) / kTileOutputs,
                                   (tokens + kTileTokens - 1) / kTileTokens, 1);
            metal::dispatch(encoder, table, pipeline(kernel), args, groups, kThreads);
        });
        const auto y = view<float>(yb);
        return {y.begin(), y.end()};
    }

    // Checks Y [tokens][rows] against X [tokens][cols] W^T + bias, with x(t, c) and w(r, c)
    // the exact input values.
    template <class XAt, class WAt>
    void check(const std::vector<float>& y, std::size_t tokens, std::size_t rows, std::size_t cols,
               XAt x, WAt w, const std::vector<std::uint16_t>& bias) {
        for (std::size_t t = 0; t < tokens; ++t) {
            for (std::size_t r = 0; r < rows; ++r) {
                double sum = bias.empty() ? 0.0 : double{from_bf16(bias[r])};
                double magnitude = std::abs(sum);
                for (std::size_t c = 0; c < cols; ++c) {
                    const double term = double{x(t, c)} * double{w(r, c)};
                    sum += term;
                    magnitude += std::abs(term);
                }
                ASSERT_NEAR(y[t * rows + r], sum, test::sum_tolerance(magnitude))
                    << "token " << t << ", output " << r;
            }
        }
    }

    // Y = X W^T + bias through matmul_mxfp4, checked against the CPU.
    void check_mxfp4(const Mxfp4Matrix& w, std::size_t tokens) {
        const auto x = random_halves(tokens * w.cols);
        auto* blocks = upload(w.blocks);
        auto* scales = upload(w.scales);
        const auto y =
            run_matmul("matmul_mxfp4", upload(x), {blocks->gpuAddress(), scales->gpuAddress()},
                       w.bias, tokens, w.rows, w.cols);
        check(
            y, tokens, w.rows, w.cols,
            [&](std::size_t t, std::size_t c) { return f16_to_float(x[t * w.cols + c]); },
            [&](std::size_t r, std::size_t c) { return w.at(r, c); }, w.bias);
    }

    // dequantize_mxfp4: the matrix as half bits [rows][cols].
    std::vector<std::uint16_t> dequantize(const Mxfp4Matrix& w) {
        auto* blocks = upload(w.blocks);
        auto* scales = upload(w.scales);
        auto* out = buffer(w.rows * w.cols * 2);
        const MatmulParams p{.tokens = 0,
                             .rows = static_cast<std::uint32_t>(w.rows),
                             .cols = static_cast<std::uint32_t>(w.cols),
                             .has_bias = 0};
        run([&](auto* encoder, auto* table) {
            metal::dispatch(
                encoder, table, pipeline("dequantize_mxfp4"),
                {blocks->gpuAddress(), scales->gpuAddress(), out->gpuAddress(), param(p)},
                (w.rows * w.cols / 4 + 255) / 256, 256);
        });
        const auto halves = view<std::uint16_t>(out);
        return {halves.begin(), halves.end()};
    }
};

TEST_F(Matmul, HalfTimesHalf) {
    constexpr std::size_t kTokens = 100, kRows = 72, kCols = 96;
    const auto x = random_halves(kTokens * kCols);
    const auto w = random_halves(kRows * kCols);
    const auto bias = random_bf16s(kRows);
    const auto y =
        run_matmul("matmul_f16", upload(x), {upload(w)->gpuAddress()}, bias, kTokens, kRows, kCols);
    check(
        y, kTokens, kRows, kCols,
        [&](std::size_t t, std::size_t c) { return f16_to_float(x[t * kCols + c]); },
        [&](std::size_t r, std::size_t c) { return f16_to_float(w[r * kCols + c]); }, bias);
}

TEST_F(Matmul, HalfTimesBf16WithAndWithoutBias) {
    constexpr std::size_t kTokens = 70, kRows = 40, kCols = 128;
    const auto x = random_halves(kTokens * kCols);
    const auto w = random_bf16s(kRows * kCols);
    auto* xb = upload(x);
    auto* wb = upload(w);
    for (const auto& bias : {random_bf16s(kRows), std::vector<std::uint16_t>{}}) {
        const auto y =
            run_matmul("matmul_bf16", xb, {wb->gpuAddress()}, bias, kTokens, kRows, kCols);
        check(
            y, kTokens, kRows, kCols,
            [&](std::size_t t, std::size_t c) { return f16_to_float(x[t * kCols + c]); },
            [&](std::size_t r, std::size_t c) { return from_bf16(w[r * kCols + c]); }, bias);
    }
}

// Rows of 2880 values, as in gpt-oss-20b: the code and scale rows are not multiples of 128
// bytes.
TEST_F(Matmul, HalfTimesMxfp4WithTheCheckpointsRowLength) {
    check_mxfp4(random_mxfp4(72, 2880, -4, 2), 80);
}

// The bytes of a real expert: the first 256 rows of gate_up in layer 0, expert 0, with its
// bias.
TEST_F(Matmul, HalfTimesMxfp4OnARealExpert) {
    const auto dir = test::model_dir("gpt-oss-20b") / "macinfer";
    auto index = experts::read_expert_index(dir / "experts.json");
    if (!index) {
        GTEST_SKIP() << "needs the repacked weights in " << dir;
    }
    const auto& layer = index->layers.front();
    const auto* blocks = layer.find_part("gate_up_proj_blocks");
    const auto* scales = layer.find_part("gate_up_proj_scales");
    const auto* bias = layer.find_part("gate_up_proj_bias");
    ASSERT_TRUE(blocks && scales && bias);
    auto file = File::open_read(dir / index->data_file);
    ASSERT_TRUE(file) << file.error().describe();
    constexpr std::size_t kRows = 256, kCols = 2880;
    Mxfp4Matrix w{.rows = kRows, .cols = kCols, .blocks = {}, .scales = {}, .bias = {}};
    w.blocks.resize(kRows * kCols / 2);
    w.scales.resize(kRows * kCols / 32);
    w.bias.resize(kRows);
    const auto record = layer.offsets.front();
    ASSERT_TRUE(
        file->read_exact(record + blocks->offset, std::as_writable_bytes(std::span(w.blocks))));
    ASSERT_TRUE(
        file->read_exact(record + scales->offset, std::as_writable_bytes(std::span(w.scales))));
    ASSERT_TRUE(file->read_exact(record + bias->offset, std::as_writable_bytes(std::span(w.bias))));
    check_mxfp4(w, 64);
}

// Scales from 2^-10 to 2^5 keep every value inside the range of half, so each value must
// come out exact.
TEST_F(Matmul, DequantizeGivesTheExactValuesAsHalf) {
    const auto w = random_mxfp4(40, 2880, -10, 5);
    const auto halves = dequantize(w);
    for (std::size_t r = 0; r < w.rows; ++r) {
        for (std::size_t c = 0; c < w.cols; ++c) {
            ASSERT_EQ(f16_to_float(halves[r * w.cols + c]), w.at(r, c)) << r << ", " << c;
        }
    }
}

// The baseline of milestone 7: dequantize, then matmul_f16. With values that half holds, it
// gives the result of matmul_mxfp4, up to the order of the float sums.
TEST_F(Matmul, TheBaselineGivesTheMxfp4Result) {
    constexpr std::size_t kTokens = 96;
    const auto w = random_mxfp4(64, 2880, -4, 2);
    const auto x = random_halves(kTokens * w.cols);
    auto* xb = upload(x);
    const auto direct = run_matmul("matmul_mxfp4", xb,
                                   {upload(w.blocks)->gpuAddress(), upload(w.scales)->gpuAddress()},
                                   w.bias, kTokens, w.rows, w.cols);
    const auto baseline = run_matmul("matmul_f16", xb, {upload(dequantize(w))->gpuAddress()},
                                     w.bias, kTokens, w.rows, w.cols);
    for (std::size_t t = 0; t < kTokens; ++t) {
        for (std::size_t r = 0; r < w.rows; ++r) {
            double magnitude = std::abs(from_bf16(w.bias[r]));
            for (std::size_t c = 0; c < w.cols; ++c) {
                magnitude += std::abs(double{w.at(r, c)} * f16_to_float(x[t * w.cols + c]));
            }
            ASSERT_NEAR(baseline[t * w.rows + r], direct[t * w.rows + r],
                        2 * test::sum_tolerance(magnitude))
                << "token " << t << ", output " << r;
        }
    }
}

} // namespace
} // namespace macinfer
