// Tests for the FP8 and FP4 round trips and the Hadamard transform of DeepSeek-V4, against
// the reference kernels' outputs in tests/fixtures/deepseek_v4/quant.safetensors.
#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include "core/quant.hpp"
#include "model/deepseek_v4/quant.hpp"
#include "model/deepseek_v4_fixture.hpp"

namespace macinfer::deepseek_v4 {
namespace {

// Every value the same as the reference, bit for bit.
void expect_bits(std::span<const float> actual, std::span<const float> expected) {
    ASSERT_EQ(actual.size(), expected.size());
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(expected[i])) {
            if (++mismatches <= 5) {
                ADD_FAILURE() << "value " << i << " is " << actual[i] << ", the reference has "
                              << expected[i];
            }
        }
    }
    EXPECT_EQ(mismatches, 0u);
}

TEST(DeepseekV4Quant, Pow2Ceil) {
    EXPECT_EQ(pow2_ceil(1.0f), 1.0f);
    EXPECT_EQ(pow2_ceil(1.5f), 2.0f);
    EXPECT_EQ(pow2_ceil(0.75f), 1.0f);
    EXPECT_EQ(pow2_ceil(0x1.000002p-20f), 0x1p-19f);
    EXPECT_EQ(pow2_ceil(0x1p-20f), 0x1p-20f);
}

// Every E4M3 and E2M1 value rounds to itself, and halfway values go to the even code.
TEST(DeepseekV4Quant, RoundToGrids) {
    for (int code = 0; code < 256; ++code) {
        const float value = fp8_e4m3_to_float(static_cast<std::uint8_t>(code));
        if (std::isfinite(value)) {
            EXPECT_EQ(round_to_e4m3(value), value) << "code " << code;
        }
    }
    EXPECT_EQ(round_to_e4m3(1.0625f), 1.0f);  // between 1 (code 000) and 1.125 (001)
    EXPECT_EQ(round_to_e4m3(1.1875f), 1.25f); // between 1.125 (001) and 1.25 (010)
    EXPECT_EQ(round_to_e4m3(17.0f), 16.0f);
    EXPECT_EQ(round_to_e4m3(-19.0f), -20.0f);
    EXPECT_EQ(round_to_e4m3(3 * 0x1p-10f), 0x1p-8f); // subnormal: 1.5 steps of 2^-9
    EXPECT_EQ(round_to_e4m3(0x1p-10f), 0.0f);
    for (int code = 0; code < 16; ++code) {
        const float value = fp4_e2m1_to_float(static_cast<std::uint8_t>(code));
        EXPECT_EQ(round_to_e2m1(value), value) << "code " << code;
    }
    const float ties[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    const float even[] = {0.0f, 1.0f, 1.0f, 2.0f, 2.0f, 4.0f, 4.0f};
    for (std::size_t i = 0; i < std::size(ties); ++i) {
        EXPECT_EQ(round_to_e2m1(ties[i]), even[i]) << ties[i];
        EXPECT_EQ(round_to_e2m1(-ties[i]), -even[i]) << -ties[i];
    }
}

TEST(DeepseekV4Quant, Fp8RoundTripMatchesTheReference) {
    const test::V4Fixture fixture("quant");
    const auto x = fixture.floats("x");
    for (const std::size_t block : {128U, 64U}) {
        auto values = x;
        fp8_round_trip(values, block);
        SCOPED_TRACE(block);
        expect_bits(values, fixture.floats(block == 128 ? "fp8_128" : "fp8_64"));
    }
}

TEST(DeepseekV4Quant, Fp4RoundTripMatchesTheReference) {
    const test::V4Fixture fixture("quant");
    auto values = fixture.floats("fp4_x");
    fp4_round_trip(values);
    expect_bits(values, fixture.floats("fp4"));
}

// The fixture script runs the same butterflies in the same order as the port (the CUDA
// kernel has an order of its own), so the results are the same bits. The FP4 round trip
// after the transform then rounds the same values.
TEST(DeepseekV4Quant, HadamardMatchesTheReference) {
    const test::V4Fixture fixture("quant");
    const auto x = fixture.floats("hadamard_x");
    const auto expected = fixture.floats("hadamard");
    auto values = x;
    for (std::size_t row = 0; row < values.size(); row += 128) {
        hadamard_transform(std::span(values).subspan(row, 128));
    }
    expect_bits(values, expected);
    // The transform is its own inverse.
    for (std::size_t row = 0; row < values.size(); row += 128) {
        hadamard_transform(std::span(values).subspan(row, 128));
    }
    test::expect_close(values, x, 2e-6f, "hadamard twice");
}

} // namespace
} // namespace macinfer::deepseek_v4
