// Tests for the Qwen 4 FP8 formats on the CPU: a matrix with several 128 x 128 scale blocks,
// as in the release (the small fixture model has one block per matrix), and the rows of an
// n-gram table in shards.
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "core/quant.hpp"
#include "model/qwen4/layer.hpp"
#include "model/qwen4/linear.hpp"

namespace macinfer::qwen4 {
namespace {

TEST(Qwen4Linear, Fp8MatrixUsesTheScaleOfEachBlock) {
    constexpr std::size_t rows = 256;
    constexpr std::size_t cols = 384;
    std::vector<std::uint8_t> codes(rows * cols);
    for (std::size_t i = 0; i < codes.size(); ++i) {
        // Finite E4M3 codes only: 0x7f and 0xff are NaN.
        codes[i] = static_cast<std::uint8_t>((i * 37) % 0x7f);
    }
    const std::vector<float> scales{0.5f, 2.0f, 0.25f, 4.0f, 1.0f, 8.0f}; // [2][3]
    const Fp8Matrix w{.codes = codes,
                      .scales = scales,
                      .rows = rows,
                      .cols = cols,
                      .scale_rows = 2,
                      .scale_cols = 3};
    const auto decoded = decode(w);
    for (const std::size_t r : {0UL, 127UL, 128UL, 255UL}) {
        for (const std::size_t c : {0UL, 127UL, 128UL, 300UL, 383UL}) {
            const float expected =
                fp8_e4m3_to_float(codes[r * cols + c]) * scales[(r / 128) * 3 + c / 128];
            EXPECT_EQ(decoded[r * cols + c], expected) << r << ", " << c;
        }
    }
    // The product with a one-hot input picks a column.
    std::vector<float> x(cols, 0.0f);
    x[300] = 1.0f;
    const auto y = linear(w, x);
    for (std::size_t r = 0; r < rows; ++r) {
        EXPECT_FLOAT_EQ(y[r], decoded[r * cols + 300]) << r;
    }
}

TEST(Qwen4Linear, NgramTableFindsTheShardOfARow) {
    constexpr std::size_t head_dim = 4;
    std::vector<std::uint8_t> first(3 * head_dim, 0x38);  // 1.0 in E4M3
    std::vector<std::uint8_t> second(3 * head_dim, 0x40); // 2.0
    second[1 * head_dim + 2] = 0x44;                      // 3.0
    NgramTable table{
        .shards = {first, second}, .rows_per_shard = 3, .head_dim = head_dim, .scale = 0.5f};
    EXPECT_EQ(table.rows(), 6U);
    std::vector<float> row(head_dim);
    table.row(2, row);
    EXPECT_EQ(row, (std::vector<float>{0.5f, 0.5f, 0.5f, 0.5f}));
    table.row(4, row);
    EXPECT_EQ(row, (std::vector<float>{1.0f, 1.0f, 1.5f, 1.0f}));
}

} // namespace
} // namespace macinfer::qwen4
