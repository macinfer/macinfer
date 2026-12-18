// Unit tests for Mistral 5 BF16/MXFP4 linear layers and math ops.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/quant.hpp"
#include "model/mistral5/linear.hpp"
#include "model/mistral5/ops.hpp"

namespace macinfer::mistral5 {
namespace {

TEST(Mistral5LinearTest, Mxfp4MatchesNaiveDot) {
    constexpr std::size_t kRows = 4;
    constexpr std::size_t kCols = 64;
    std::vector<std::uint8_t> codes(kRows * (kCols / 2));
    std::vector<std::uint8_t> scales(kRows * (kCols / 32));
    for (std::size_t i = 0; i < codes.size(); ++i) {
        codes[i] = static_cast<std::uint8_t>((i * 37 + 13) & 0xFFU);
    }
    for (std::size_t i = 0; i < scales.size(); ++i) {
        scales[i] = static_cast<std::uint8_t>(125 + (i % 4));
    }
    const Mxfp4Matrix mat{.codes = codes, .scales = scales, .rows = kRows, .cols = kCols};

    std::vector<float> x(2 * kCols);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.17f);
    }
    const std::vector<float> y = linear(mat, x);
    const std::vector<float> dense = decode(mat);

    for (std::size_t t = 0; t < 2; ++t) {
        for (std::size_t r = 0; r < kRows; ++r) {
            float ref = 0.0f;
            for (std::size_t c = 0; c < kCols; ++c) {
                ref += x[t * kCols + c] * dense[r * kCols + c];
            }
            EXPECT_NEAR(y[t * kRows + r], ref, 1e-5f);
        }
    }
}

TEST(Mistral5OpsTest, ClampedReluSquaredAndGatedGroupRmsNorm) {
    std::vector<float> vals{-5.0f, 0.0f, 2.0f, 100.0f};
    clamped_relu2(vals, 16.0f);
    EXPECT_FLOAT_EQ(vals[0], 0.0f);
    EXPECT_FLOAT_EQ(vals[1], 0.0f);
    const float c2 = 16.0f * std::tanh(2.0f / 16.0f);
    EXPECT_NEAR(vals[2], c2 * c2, 1e-5f);
    const float c100 = 16.0f * std::tanh(100.0f / 16.0f);
    EXPECT_NEAR(vals[3], c100 * c100, 1e-4f);

    // Mamba2 gated group RMSNorm applies gate BEFORE RMSNorm per group.
    std::vector<float> x{1.0f, -2.0f, 3.0f, 4.0f};
    const std::vector<float> gate{0.5f, -0.5f, 1.0f, 0.2f};
    const std::vector<float> weight{1.2f, 0.8f, 1.1f, 0.9f};
    std::vector<float> got = x;
    gated_group_rms_norm(got, gate, weight, 2, 1e-5f);

    for (std::size_t g = 0; g < 2; ++g) {
        const float u0 = x[2 * g] * silu(gate[2 * g]);
        const float u1 = x[2 * g + 1] * silu(gate[2 * g + 1]);
        const float inv = 1.0f / std::sqrt(0.5f * (u0 * u0 + u1 * u1) + 1e-5f);
        EXPECT_NEAR(got[2 * g], u0 * inv * weight[2 * g], 1e-6f);
        EXPECT_NEAR(got[2 * g + 1], u1 * inv * weight[2 * g + 1], 1e-6f);
    }
}

TEST(Mistral5OpsTest, WideResidualReadWrite) {
    std::vector<float> streams{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}; // 1 token, 3 streams, hidden=2
    const std::vector<float> read_logit{0.0f, 1.0f, -1.0f};
    const std::vector<float> read = wide_residual_read(streams, read_logit, 3, 2);
    for (std::size_t d = 0; d < 2; ++d) {
        float ref = 0.0f;
        for (std::size_t s = 0; s < 3; ++s) {
            ref += sigmoid(read_logit[s]) * streams[s * 2 + d];
        }
        EXPECT_NEAR(read[d], ref, 1e-6f);
    }

    const std::vector<float> update{0.5f, -0.25f};
    const std::vector<float> write_logit{0.2f, -0.3f, 0.4f};
    const std::vector<float> ret_logit{1.5f, 2.0f, 0.5f};
    std::vector<float> after = streams;
    wide_residual_write(after, update, write_logit, ret_logit, 0.1f, 3, 2);
    for (std::size_t s = 0; s < 3; ++s) {
        const float r = 1.0f - 0.1f * sigmoid(-ret_logit[s]);
        const float w = 2.0f * sigmoid(write_logit[s]);
        for (std::size_t d = 0; d < 2; ++d) {
            EXPECT_NEAR(after[s * 2 + d], streams[s * 2 + d] * r + update[d] * w, 1e-6f);
        }
    }
}

} // namespace
} // namespace macinfer::mistral5
