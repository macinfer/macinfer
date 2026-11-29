// The expert block of one layer for a prefill pass, on the GPU, against the CPU (ADR-030).
//
// The GPU runs the chain that the prefill runs: gather_half puts each expert's token rows
// together as half, matmul_mxfp4 runs gate_up once per expert, swiglu and to_half run on all
// rows, matmul_mxfp4 runs down once per expert, and expert_combine adds each token's outputs
// in the router's order. The CPU computes the same with the decode path's functions, token
// by token, and rounds the same values to half.
//
// The GPU sums the gate_up products in another order. So a SwiGLU output can round to the
// next half value, one part in 2^11 of it. The tolerance allows twice that on every term of
// a token's sum.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "core/quant.hpp"
#include "cpu/ops.hpp"
#include "experts/token_groups.hpp"
#include "kernels/gpu_fixture.hpp"
#include "kernels/params.h"

namespace macinfer {
namespace {

using namespace kernels;

constexpr std::size_t kHidden = 192; // multiples of 32, but not of the 32 x 64 tiles
constexpr std::size_t kInter = 160;
constexpr int kExperts = 8;
constexpr std::size_t kK = 3;
constexpr std::size_t kTokens = 70;
constexpr float kAlpha = 1.702f;
constexpr float kLimit = 7.0f;
constexpr std::size_t kThreads = 256;
constexpr std::size_t kMatmulThreads = std::size_t{32} * MACINFER_MATMUL_SIMDGROUPS;

float to_half_value(float v) {
    return static_cast<float>(static_cast<_Float16>(v));
}

std::uint16_t to_bf16(float value) {
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16u);
}

// One MXFP4 matrix with its BF16 bias, in the checkpoint's layout.
struct Matrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<std::uint8_t> blocks;
    std::vector<std::uint8_t> scales;
    std::vector<std::uint16_t> bias;
};

class ExpertBlock : public test::GpuFixture {
protected:
    std::mt19937 random_{20261121}; // NOLINT(bugprone-random-generator-seed): a repeatable test

    Matrix random_matrix(std::size_t rows, std::size_t cols) {
        Matrix m{.rows = rows, .cols = cols, .blocks = {}, .scales = {}, .bias = {}};
        std::uniform_int_distribution<int> byte(0, 255);
        std::uniform_int_distribution<int> scale(122, 126); // 2^-5 to 2^-1
        std::uniform_real_distribution<float> bias(-0.5f, 0.5f);
        m.blocks.resize(rows * cols / 2);
        m.scales.resize(rows * cols / 32);
        for (auto& b : m.blocks) {
            b = static_cast<std::uint8_t>(byte(random_));
        }
        for (auto& s : m.scales) {
            s = static_cast<std::uint8_t>(scale(random_));
        }
        for (std::size_t r = 0; r < rows; ++r) {
            m.bias.push_back(to_bf16(bias(random_)));
        }
        return m;
    }

    // y = W x + bias on the CPU, as the decode path computes it.
    static std::vector<float> product(const Matrix& w, const std::vector<float>& x) {
        std::vector<float> y(w.rows);
        cpu::matvec_mxfp4(w.blocks.data(), w.scales.data(), w.rows, w.cols, x, w.bias, y);
        return y;
    }

    // The sum of |terms| of row r of W x + bias, for the tolerance.
    static double magnitude(const Matrix& w, std::size_t r, const std::vector<float>& x) {
        const auto bias = std::bit_cast<float>(static_cast<std::uint32_t>(w.bias[r]) << 16u);
        double sum = std::abs(bias);
        for (std::size_t c = 0; c < w.cols; ++c) {
            const std::uint8_t packed = w.blocks[(r * w.cols + c) / 2];
            const auto code = static_cast<std::uint8_t>(c % 2 == 0 ? packed & 15u : packed >> 4u);
            sum += std::abs(double{fp4_e2m1_to_float(code)} *
                            e8m0_to_float(w.scales[(r * w.cols + c) / 32]) * x[c]);
        }
        return sum;
    }
};

TEST_F(ExpertBlock, GroupedMatmulsGiveTheCpuResult) {
    std::vector<Matrix> gate_up;
    std::vector<Matrix> down;
    for (int e = 0; e < kExperts; ++e) {
        gate_up.push_back(random_matrix(2 * kInter, kHidden));
        down.push_back(random_matrix(kHidden, kInter));
    }
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::uniform_real_distribution<float> weight(0.1f, 1.0f);
    std::vector<float> x(kTokens * kHidden);
    for (auto& v : x) {
        v = value(random_);
    }
    // Each token picks kK different experts, with a router weight each.
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    for (std::size_t t = 0; t < kTokens; ++t) {
        std::vector<std::int32_t> all(kExperts);
        std::ranges::iota(all, 0);
        std::ranges::shuffle(all, random_);
        ids.insert(ids.end(), all.begin(), all.begin() + kK);
        for (std::size_t r = 0; r < kK; ++r) {
            weights.push_back(weight(random_));
        }
    }
    auto groups = experts::group_tokens(ids, kK, kExperts);
    ASSERT_TRUE(groups) << groups.error().describe();
    const std::size_t rows = kTokens * kK;

    // The GPU's buffers: the inputs, the grouping, and one buffer per pass step.
    auto* xb = upload(x);
    auto* tokens_b = upload(groups->tokens);
    auto* rows_b = upload(groups->rows);
    auto* weights_b = upload(weights);
    auto* gathered = buffer(rows * kHidden * 2);
    auto* gate_up_out = buffer(rows * 2 * kInter * 4);
    auto* act = buffer(rows * kInter * 4);
    auto* act_half = buffer(rows * kInter * 2);
    auto* down_out = buffer(rows * kHidden * 4);
    auto* out = buffer(kTokens * kHidden * 4);
    struct Parts {
        MTL::Buffer* blocks;
        MTL::Buffer* scales;
        MTL::Buffer* bias;
    };
    std::vector<Parts> gate_up_b;
    std::vector<Parts> down_b;
    for (int e = 0; e < kExperts; ++e) {
        const auto ei = static_cast<std::size_t>(e);
        gate_up_b.push_back(
            {upload(gate_up[ei].blocks), upload(gate_up[ei].scales), upload(gate_up[ei].bias)});
        down_b.push_back({upload(down[ei].blocks), upload(down[ei].scales), upload(down[ei].bias)});
    }

    run([&](auto* encoder, auto* table) {
        const auto groups_of = [](std::size_t values) {
            return (values + kThreads - 1) / kThreads;
        };
        // One matmul per expert on its rows: in from row `first` of `in`, out likewise.
        const auto per_expert = [&](const std::vector<Parts>& parts, MTL::Buffer* in,
                                    std::size_t in_cols, MTL::Buffer* result,
                                    std::size_t out_cols) {
            for (const auto& g : groups->groups) {
                const auto& part = parts[static_cast<std::size_t>(g.expert)];
                const MatmulParams p{.tokens = g.count,
                                     .rows = static_cast<std::uint32_t>(out_cols),
                                     .cols = static_cast<std::uint32_t>(in_cols),
                                     .has_bias = 1};
                const MTL::Size tiles(
                    (out_cols + MACINFER_MATMUL_TILE_OUTPUTS - 1) / MACINFER_MATMUL_TILE_OUTPUTS,
                    (g.count + MACINFER_MATMUL_TILE_TOKENS - 1) / MACINFER_MATMUL_TILE_TOKENS, 1);
                metal::dispatch(
                    encoder, table, pipeline("matmul_mxfp4"),
                    {in->gpuAddress() + std::size_t{g.first} * in_cols * 2,
                     part.blocks->gpuAddress(), part.scales->gpuAddress(), part.bias->gpuAddress(),
                     result->gpuAddress() + std::size_t{g.first} * out_cols * 4, param(p)},
                    tiles, kMatmulThreads);
            }
        };
        const GatherParams gather{.rows = static_cast<std::uint32_t>(rows),
                                  .cols = static_cast<std::uint32_t>(kHidden)};
        metal::dispatch(
            encoder, table, pipeline("gather_half"),
            {xb->gpuAddress(), tokens_b->gpuAddress(), gathered->gpuAddress(), param(gather)},
            groups_of(rows * kHidden), kThreads);
        metal::barrier(encoder);
        per_expert(gate_up_b, gathered, kHidden, gate_up_out, 2 * kInter);
        metal::barrier(encoder);
        const SwiGluParams swiglu{.inter = static_cast<std::uint32_t>(kInter),
                                  .rows = static_cast<std::uint32_t>(rows),
                                  .alpha = kAlpha,
                                  .limit = kLimit};
        metal::dispatch(encoder, table, pipeline("swiglu"),
                        {gate_up_out->gpuAddress(), act->gpuAddress(), param(swiglu)},
                        groups_of(rows * kInter), kThreads);
        metal::barrier(encoder);
        const CountParams count{.count = static_cast<std::uint32_t>(rows * kInter), .pad = 0};
        metal::dispatch(encoder, table, pipeline("to_half"),
                        {act->gpuAddress(), act_half->gpuAddress(), param(count)},
                        groups_of(rows * kInter), kThreads);
        metal::barrier(encoder);
        per_expert(down_b, act_half, kInter, down_out, kHidden);
        metal::barrier(encoder);
        const ExpertSumParams combine{.hidden = static_cast<std::uint32_t>(kHidden),
                                      .k = static_cast<std::uint32_t>(kK),
                                      .tokens = static_cast<std::uint32_t>(kTokens),
                                      .pad = 0};
        metal::dispatch(encoder, table, pipeline("expert_combine"),
                        {down_out->gpuAddress(), rows_b->gpuAddress(), weights_b->gpuAddress(),
                         out->gpuAddress(), param(combine)},
                        groups_of(kTokens * kHidden), kThreads);
    });

    const auto y = view<float>(out);
    for (std::size_t t = 0; t < kTokens; ++t) {
        std::vector<float> xh(kHidden);
        for (std::size_t c = 0; c < kHidden; ++c) {
            xh[c] = to_half_value(x[t * kHidden + c]);
        }
        std::vector<double> expected(kHidden, 0.0);
        std::vector<double> size(kHidden, 0.0);
        for (std::size_t r = 0; r < kK; ++r) {
            const auto e = static_cast<std::size_t>(ids[t * kK + r]);
            const float w = weights[t * kK + r];
            std::vector<float> a(kInter);
            cpu::swiglu(product(gate_up[e], xh), kAlpha, kLimit, a);
            for (auto& v : a) {
                v = to_half_value(v);
            }
            const auto d = product(down[e], a);
            for (std::size_t h = 0; h < kHidden; ++h) {
                expected[h] += double{w} * d[h];
                size[h] += double{w} * magnitude(down[e], h, a);
            }
        }
        for (std::size_t h = 0; h < kHidden; ++h) {
            ASSERT_NEAR(y[t * kHidden + h], expected[h], size[h] * std::ldexp(1.0, -10) + 1e-6)
                << "token " << t << ", value " << h;
        }
    }
}

} // namespace
} // namespace macinfer
