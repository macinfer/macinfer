// Unit tests for GLM-5.3-Flash FP8 block decoding and clamped SwiGLU.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "model/glm5_next/linear.hpp"
#include "model/glm5_next/ops.hpp"

namespace macinfer::glm5_next {
namespace {

TEST(Glm5NextLinearTest, MultiBlockFp8DecodeAppliesPerBlockScales) {
    // 256 x 256 matrix = 2 x 2 blocks of 128 x 128. Code 0x38 is 1.0 in FP8 E4M3.
    constexpr std::size_t kRows = 256;
    constexpr std::size_t kCols = 256;
    std::vector<std::uint8_t> codes(kRows * kCols, 0x38U);
    const std::vector<float> scales{1.0f, 2.0f, 3.0f, 4.0f};
    const Fp8Matrix w{.codes = codes,
                      .scales = scales,
                      .rows = kRows,
                      .cols = kCols,
                      .scale_rows = 2,
                      .scale_cols = 2};

    const std::vector<float> decoded = decode(w);
    EXPECT_FLOAT_EQ(decoded[0 * kCols + 0], 1.0f);
    EXPECT_FLOAT_EQ(decoded[0 * kCols + 128], 2.0f);
    EXPECT_FLOAT_EQ(decoded[128 * kCols + 0], 3.0f);
    EXPECT_FLOAT_EQ(decoded[128 * kCols + 128], 4.0f);
}

TEST(Glm5NextLinearTest, Fp8DecodeKeepsBlocksOf128WhenTheLastBlockIsSmaller) {
    // 320 rows = blocks of 128, 128 and 64 rows. Rows 110 and 127 belong to the first block. A
    // block size from 320 rows / 3 scale rows gives blocks of 107 rows, which is wrong.
    constexpr std::size_t kRows = 320;
    constexpr std::size_t kCols = 8;
    std::vector<std::uint8_t> codes(kRows * kCols, 0x38U);
    const std::vector<float> scales{1.0f, 2.0f, 3.0f};
    const Fp8Matrix w{.codes = codes,
                      .scales = scales,
                      .rows = kRows,
                      .cols = kCols,
                      .scale_rows = 3,
                      .scale_cols = 1};

    const std::vector<float> decoded = decode(w);
    EXPECT_FLOAT_EQ(decoded[110 * kCols], 1.0f);
    EXPECT_FLOAT_EQ(decoded[127 * kCols], 1.0f);
    EXPECT_FLOAT_EQ(decoded[128 * kCols], 2.0f);
    EXPECT_FLOAT_EQ(decoded[255 * kCols], 2.0f);
    EXPECT_FLOAT_EQ(decoded[256 * kCols], 3.0f);
    EXPECT_FLOAT_EQ(decoded[319 * kCols], 3.0f);
}

TEST(Glm5NextOpsTest, ClampedSwigluCapsGateUpperAndUpBothSides) {
    std::vector<float> gate{-20.0f, 2.0f, 25.0f};
    const std::vector<float> up{-25.0f, 3.0f, 25.0f};
    clamped_swiglu(gate, up, 10.0f);
    // gate = -20 is NOT clamped below; up = -25 clamps to -10.
    EXPECT_NEAR(gate[0], silu(-20.0f) * (-10.0f), 1e-6f);
    // Inside bounds: unchanged.
    EXPECT_NEAR(gate[1], silu(2.0f) * 3.0f, 1e-6f);
    // gate = 25 clamps to 10; up = 25 clamps to 10.
    EXPECT_NEAR(gate[2], silu(10.0f) * 10.0f, 1e-5f);
}

} // namespace
} // namespace macinfer::glm5_next
