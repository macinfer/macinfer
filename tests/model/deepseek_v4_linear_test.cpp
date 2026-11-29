// Tests for the FP8 and FP4 linear layers of DeepSeek-V4, against reference.linear() with
// the CPU versions of fp8_gemm and fp4_gemm (tests/fixtures/deepseek_v4/linear.safetensors).
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "core/quant.hpp"
#include "model/deepseek_v4/linear.hpp"
#include "model/deepseek_v4/quant.hpp"
#include "model/deepseek_v4_fixture.hpp"

namespace macinfer::deepseek_v4 {
namespace {

std::vector<std::uint8_t> bytes(const test::V4Fixture& fixture, const std::string& name) {
    return fixture.u8(name);
}

// The fixture's input: 5 tokens of 512 values, one token 1,000 times smaller and one with
// a block 100 times larger, so the FP8 rounding of the input works on each scale.
TEST(DeepseekV4Linear, Fp8MatchesTheReference) {
    const test::V4Fixture fixture("linear");
    const auto x = fixture.floats("x");
    const auto codes = bytes(fixture, "fp8.codes");
    const auto scales = bytes(fixture, "fp8.scales");
    const Fp8Matrix w{.codes = codes, .scales = scales, .rows = 384, .cols = 512};
    std::vector<float> y(5 * 384);
    linear(w, x, y);
    // The reference sums 4 tiles of 128 products; sgemm sums in another order.
    test::expect_close(y, fixture.floats("fp8.y"), 1e-6f, "fp8");
}

TEST(DeepseekV4Linear, Fp4MatchesTheReference) {
    const test::V4Fixture fixture("linear");
    const auto x = fixture.floats("x");
    const auto codes = bytes(fixture, "fp4.codes");
    const auto scales = bytes(fixture, "fp4.scales");
    const Fp4Matrix w{.codes = codes, .scales = scales, .rows = 256, .cols = 512};
    std::vector<float> y(5 * 256);
    linear(w, x, y);
    test::expect_close(y, fixture.floats("fp4.y"), 1e-6f, "fp4");
}

// Without the FP8 rounding of the input, the result is measurably different: the test
// above would notice a port that skipped act_quant.
TEST(DeepseekV4Linear, TheInputRoundingMatters) {
    const test::V4Fixture fixture("linear");
    const auto x = fixture.floats("x");
    const auto codes = bytes(fixture, "fp8.codes");
    const auto scales = bytes(fixture, "fp8.scales");
    std::vector<float> dense(384 * 512);
    const Fp8Matrix w{.codes = codes, .scales = scales, .rows = 384, .cols = 512};
    // The dense weights: the FP8 product of the identity matrix's rows.
    std::vector<float> identity(512 * 512, 0.0f);
    for (std::size_t i = 0; i < 512; ++i) {
        identity[i * 512 + i] = 1.0f;
    }
    std::vector<float> transposed(512 * 384);
    linear(w, identity, transposed); // [512][384] = W^T, exact
    for (std::size_t r = 0; r < 384; ++r) {
        for (std::size_t c = 0; c < 512; ++c) {
            dense[r * 512 + c] = transposed[c * 384 + r];
        }
    }
    std::vector<float> unrounded(5 * 384);
    linear(dense, 384, x, unrounded);
    const auto expected = fixture.floats("fp8.y");
    float largest = 0.0f;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        largest = std::max(largest,
                           std::fabs(unrounded[i] - expected[i]) / (1.0f + std::fabs(expected[i])));
    }
    EXPECT_GT(largest, 1e-4f);
}

// The output head is BF16. Its product decodes 128 rows at a time: the same values as a
// float32 product of the whole decoded matrix. 300 rows: two full blocks and a partial one.
TEST(DeepseekV4Linear, Bf16MatchesTheDecodedMatrix) {
    const std::size_t rows = 300;
    const std::size_t cols = 256;
    std::vector<std::uint8_t> bytes(rows * cols * 2);
    std::vector<float> decoded(rows * cols);
    std::uint32_t state = 12345;
    for (std::size_t i = 0; i < rows * cols; ++i) {
        state = state * 1664525U + 1013904223U;
        // A BF16 value of size about 1, with a random sign: exponent 126 or 127.
        const auto bits = static_cast<std::uint16_t>(((state >> 16U) & 0x807FU) | 0x3F00U);
        bytes[2 * i] = static_cast<std::uint8_t>(bits & 0xFFU);
        bytes[2 * i + 1] = static_cast<std::uint8_t>(bits >> 8U);
        decoded[i] = bf16_to_float(bits);
    }
    std::vector<float> x(2 * cols);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>(i % 7) - 3.0f;
    }
    std::vector<float> actual(2 * rows);
    std::vector<float> expected(2 * rows);
    linear(Bf16Matrix{.bytes = bytes, .rows = rows, .cols = cols}, x, actual);
    linear(decoded, rows, x, expected);
    test::expect_close(actual, expected, 1e-6f, "BF16 product");
}

} // namespace
} // namespace macinfer::deepseek_v4
