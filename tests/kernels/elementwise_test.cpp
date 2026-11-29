// Tests for the element-wise kernels (kernels/elementwise.h) and the RMS norm
// (kernels/norms.h) against the CPU reference. The embedding and the add are exact; the
// others use exp, a division or a sum in another order, so they get a small tolerance.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "cpu/ops.hpp"
#include "kernels/gpu_fixture.hpp"
#include "kernels/params.h"

namespace macinfer {
namespace {

using namespace kernels;

constexpr std::size_t kThreads = 256;

std::size_t groups_for(std::size_t values) {
    return (values + kThreads - 1) / kThreads;
}

std::uint16_t to_bf16(float value) {
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
}

class Elementwise : public test::GpuFixture {
protected:
    std::mt19937 random_{20261121};

    std::vector<float> uniform(std::size_t n, float low, float high) {
        std::uniform_real_distribution<float> dist(low, high);
        std::vector<float> v(n);
        for (auto& x : v) {
            x = dist(random_);
        }
        return v;
    }
};

TEST_F(Elementwise, EmbedCopiesTheTokensRows) {
    constexpr std::size_t kVocab = 50;
    constexpr std::size_t kCols = 2880;
    std::vector<std::uint16_t> table(kVocab * kCols);
    for (std::size_t i = 0; i < table.size(); ++i) {
        table[i] = static_cast<std::uint16_t>(i * 7919u);
    }
    const std::vector<std::int32_t> tokens = {3, 49, 0, 3};
    auto* tb = upload(table);
    auto* ib = upload(tokens);
    auto* ob = buffer(tokens.size() * kCols * 4);
    const EmbedParams p{.cols = kCols, .tokens = static_cast<std::uint32_t>(tokens.size())};
    run([&](auto* encoder, auto* table_args) {
        metal::dispatch(encoder, table_args, pipeline("embed"),
                        {tb->gpuAddress(), ib->gpuAddress(), ob->gpuAddress(), param(p)},
                        groups_for(tokens.size() * kCols), kThreads);
    });
    const auto out = view<float>(ob);
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        for (std::size_t c = 0; c < kCols; ++c) {
            const auto bits = table[static_cast<std::size_t>(tokens[t]) * kCols + c];
            ASSERT_EQ(std::bit_cast<std::uint32_t>(out[t * kCols + c]), std::uint32_t{bits} << 16)
                << "token " << t << ", value " << c;
        }
    }
}

TEST_F(Elementwise, AddIsExact) {
    const auto a = uniform(10'001, -3, 3);
    const auto b = uniform(10'001, -3, 3);
    auto* ab = upload(a);
    auto* bb = upload(b);
    const CountParams p{.count = static_cast<std::uint32_t>(a.size()), .pad = 0};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("add"),
                        {ab->gpuAddress(), bb->gpuAddress(), param(p)}, groups_for(a.size()),
                        kThreads);
    });
    const auto out = view<float>(ab);
    for (std::size_t i = 0; i < a.size(); ++i) {
        ASSERT_EQ(out[i], a[i] + b[i]) << "value " << i;
    }
}

// The conversion of activations to half rounds to the nearest half, ties to even, as the
// CPU's _Float16 does. The values include the edges of the half range: the largest half,
// values that round to it or past it, and values too small for a subnormal half.
TEST_F(Elementwise, ToHalfRoundsAsTheCpu) {
    auto x = uniform(10'000, -100, 100);
    x.insert(x.end(),
             {65504.0f, 65519.0f, 65520.0f, 1e5f, -1e5f, 6.0e-8f, 2.0e-8f, 1e-6f, 0.0f, -0.0f});
    auto* xb = upload(x);
    auto* ob = buffer(x.size() * 2);
    const CountParams p{.count = static_cast<std::uint32_t>(x.size()), .pad = 0};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("to_half"),
                        {xb->gpuAddress(), ob->gpuAddress(), param(p)}, groups_for(x.size()),
                        kThreads);
    });
    const auto out = view<std::uint16_t>(ob);
    for (std::size_t i = 0; i < x.size(); ++i) {
        ASSERT_EQ(out[i], std::bit_cast<std::uint16_t>(static_cast<_Float16>(x[i])))
            << "value " << i << ": " << x[i];
    }
}

TEST_F(Elementwise, SwiGluMatchesTheCpu) {
    constexpr std::size_t kInter = 2880;
    constexpr std::size_t kRows = 4; // the 4 experts of one token
    // Values past the clamp at 7 on both sides, so that both clamps take part.
    const auto gate_up = uniform(kRows * 2 * kInter, -10, 10);
    auto* gb = upload(gate_up);
    auto* ob = buffer(kRows * kInter * 4);
    const SwiGluParams p{.inter = kInter, .rows = kRows, .alpha = 1.702f, .limit = 7.0f};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("swiglu"),
                        {gb->gpuAddress(), ob->gpuAddress(), param(p)}, groups_for(kRows * kInter),
                        kThreads);
    });
    const auto out = view<float>(ob);
    for (std::size_t r = 0; r < kRows; ++r) {
        std::vector<float> expected(kInter);
        cpu::swiglu({gate_up.data() + r * 2 * kInter, 2 * kInter}, 1.702f, 7.0f, expected);
        for (std::size_t j = 0; j < kInter; ++j) {
            ASSERT_NEAR(out[r * kInter + j], expected[j], 1e-5 * std::abs(expected[j]) + 1e-6)
                << "row " << r << ", value " << j;
        }
    }
}

TEST_F(Elementwise, ExpertSumMatchesTheCpu) {
    constexpr std::size_t kHidden = 2880;
    constexpr std::size_t kK = 4;
    constexpr std::size_t kTokens = 3;
    const auto down = uniform(kTokens * kK * kHidden, -5, 5);
    const auto weights = uniform(kTokens * kK, 0, 1);
    auto* db = upload(down);
    auto* wb = upload(weights);
    auto* ob = buffer(kTokens * kHidden * 4);
    const ExpertSumParams p{.hidden = kHidden, .k = kK, .tokens = kTokens, .pad = 0};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("expert_sum"),
                        {db->gpuAddress(), wb->gpuAddress(), ob->gpuAddress(), param(p)},
                        groups_for(kTokens * kHidden), kThreads);
    });
    const auto out = view<float>(ob);
    for (std::size_t t = 0; t < kTokens; ++t) {
        for (std::size_t c = 0; c < kHidden; ++c) {
            float expected = 0.0f; // the CPU runner's sum_experts, in rank order
            double magnitude = 0.0;
            for (std::size_t r = 0; r < kK; ++r) {
                const float term = weights[t * kK + r] * down[(t * kK + r) * kHidden + c];
                expected += term;
                magnitude += std::abs(term);
            }
            ASSERT_NEAR(out[t * kHidden + c], expected, test::sum_tolerance(magnitude))
                << "token " << t << ", value " << c;
        }
    }
}

TEST_F(Elementwise, RmsNormMatchesTheCpu) {
    constexpr std::size_t kTokens = 3;
    for (const std::size_t cols : {std::size_t{2880}, std::size_t{100}}) {
        const auto x = uniform(kTokens * cols, -4, 4);
        std::vector<std::uint16_t> weight(cols);
        for (auto& w : weight) {
            w = to_bf16(uniform(1, 0.5f, 1.5f)[0]);
        }
        auto* xb = upload(x);
        auto* wb = upload(weight);
        auto* ob = buffer(kTokens * cols * 4);
        const RmsNormParams p{.cols = static_cast<std::uint32_t>(cols),
                              .tokens = kTokens,
                              .eps = 1e-5f,
                              .no_weight = 0};
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("rms_norm"),
                            {xb->gpuAddress(), wb->gpuAddress(), ob->gpuAddress(), param(p)},
                            kTokens, kThreads);
        });
        const auto out = view<float>(ob);
        for (std::size_t t = 0; t < kTokens; ++t) {
            std::vector<float> expected(cols);
            cpu::rms_norm({x.data() + t * cols, cols}, weight, 1e-5f, expected);
            for (std::size_t c = 0; c < cols; ++c) {
                ASSERT_NEAR(out[t * cols + c], expected[c], 1e-5 * std::abs(expected[c]) + 1e-7)
                    << cols << " columns, token " << t << ", value " << c;
            }
        }
    }
}

} // namespace
} // namespace macinfer
