// Tests for the NVFP4 and MXFP8 expert decode of Inkling-2-Mini against transformers'
// Inkling2LoopDequantizeExperts. The fixture has every code byte, E4M3 scales with
// subnormals, zero and the maximum, and E8M0 scales from 2^-127 on. Every value must match
// bit for bit.
#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <vector>

#include "model/inkling2/linear.hpp"
#include "model/inkling2_fixture.hpp"

namespace macinfer::inkling2 {
namespace {

// The number of values whose bits differ.
std::size_t differing_bits(const std::vector<float>& actual, const std::vector<float>& expected) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        count +=
            std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(expected[i]);
    }
    return count;
}

TEST(Inkling2Quant, Nvfp4MatchesTransformers) {
    const test::Inkling2Fixture f("quant");
    const auto codes = f.raw("nvfp4.codes");
    const auto scales = f.raw("nvfp4.scale");
    const auto amax = f.floats("nvfp4.amax");
    const auto denominator = f.floats("nvfp4.denominator");
    const auto expected = f.floats("nvfp4.decoded");
    const auto& shape = f.shape("nvfp4.decoded"); // [experts][rows][cols]
    const auto experts = static_cast<std::size_t>(shape[0]);
    const auto rows = static_cast<std::size_t>(shape[1]);
    const auto cols = static_cast<std::size_t>(shape[2]);
    std::vector<float> decoded;
    for (std::size_t e = 0; e < experts; ++e) {
        const Nvfp4Matrix m{.codes = std::span(codes).subspan(e * rows * cols / 2, rows * cols / 2),
                            .scales =
                                std::span(scales).subspan(e * rows * cols / 16, rows * cols / 16),
                            .factor = amax[e] / denominator[0],
                            .rows = rows,
                            .cols = cols};
        const auto one = decode(m);
        decoded.insert(decoded.end(), one.begin(), one.end());
    }
    ASSERT_EQ(decoded.size(), expected.size());
    EXPECT_EQ(differing_bits(decoded, expected), 0u);
}

TEST(Inkling2Quant, Mxfp8MatchesTransformers) {
    const test::Inkling2Fixture f("quant");
    const auto values = f.raw("mxfp8.values");
    const auto scales = f.raw("mxfp8.scale");
    const auto expected = f.floats("mxfp8.decoded");
    const auto& shape = f.shape("mxfp8.decoded");
    const auto experts = static_cast<std::size_t>(shape[0]);
    const auto rows = static_cast<std::size_t>(shape[1]);
    const auto cols = static_cast<std::size_t>(shape[2]);
    std::vector<float> decoded;
    for (std::size_t e = 0; e < experts; ++e) {
        const Mxfp8Matrix m{.values = std::span(values).subspan(e * rows * cols, rows * cols),
                            .scales =
                                std::span(scales).subspan(e * rows * cols / 32, rows * cols / 32),
                            .rows = rows,
                            .cols = cols};
        const auto one = decode(m);
        decoded.insert(decoded.end(), one.begin(), one.end());
    }
    ASSERT_EQ(decoded.size(), expected.size());
    EXPECT_EQ(differing_bits(decoded, expected), 0u);
}

// The product of a decoded matrix equals linear() on the stored one.
TEST(Inkling2Quant, LinearUsesTheDecodedValues) {
    const test::Inkling2Fixture f("quant");
    const auto codes = f.raw("nvfp4.codes");
    const auto scales = f.raw("nvfp4.scale");
    const auto amax = f.floats("nvfp4.amax");
    const auto denominator = f.floats("nvfp4.denominator");
    const auto& shape = f.shape("nvfp4.decoded");
    const auto rows = static_cast<std::size_t>(shape[1]);
    const auto cols = static_cast<std::size_t>(shape[2]);
    const Nvfp4Matrix m{.codes = std::span(codes).first(rows * cols / 2),
                        .scales = std::span(scales).first(rows * cols / 16),
                        .factor = amax[0] / denominator[0],
                        .rows = rows,
                        .cols = cols};
    std::vector<float> x(3 * cols);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>(i % 7) - 3.0f;
    }
    std::vector<float> y(3 * rows);
    linear(m, x, y);
    std::vector<float> expected(3 * rows);
    linear(decode(m), rows, x, expected);
    EXPECT_EQ(differing_bits(y, expected), 0u);
}

} // namespace
} // namespace macinfer::inkling2
