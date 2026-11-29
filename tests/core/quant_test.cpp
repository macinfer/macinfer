// Tests for core/quant. The FP8, E8M0, FP4 and MXFP4 references come from ml_dtypes and
// NumPy (tools/fixtures/make_quant_fixtures.py). The FP16 reference is the compiler's own
// _Float16 conversion. Every value must match bit for bit.
#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <nlohmann/json.hpp>
#include <vector>

#include "core/file_io.hpp"
#include "core/quant.hpp"
#include "test_support.hpp"

namespace macinfer {
namespace {

std::vector<std::uint8_t> read_u8(const std::string& name) {
    auto text = read_text_file(test::fixture("quant/" + name));
    EXPECT_TRUE(text) << name << " is missing: run uv run tools/fixtures/make_quant_fixtures.py";
    if (!text) {
        return {};
    }
    return {text->begin(), text->end()};
}

std::vector<float> read_f32(const std::string& name) {
    const auto bytes = read_u8(name);
    std::vector<float> values(bytes.size() / sizeof(float));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
    return values;
}

// Bit-exact float equality, with every NaN equal to every NaN.
::testing::AssertionResult same_float(float expected, float actual) {
    if (std::isnan(expected) && std::isnan(actual)) {
        return ::testing::AssertionSuccess();
    }
    if (std::bit_cast<std::uint32_t>(expected) == std::bit_cast<std::uint32_t>(actual)) {
        return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure() << "expected " << expected << ", got " << actual;
}

TEST(Quant, Bf16) {
    EXPECT_TRUE(same_float(1.0f, bf16_to_float(0x3F80)));
    EXPECT_TRUE(same_float(-2.0f, bf16_to_float(0xC000)));
    EXPECT_TRUE(same_float(0.0f, bf16_to_float(0x0000)));
    EXPECT_TRUE(std::isinf(bf16_to_float(0x7F80)));
    std::vector<std::byte> bytes{std::byte{0x80}, std::byte{0x3F}, std::byte{0x00},
                                 std::byte{0xC0}};
    std::vector<float> out(2);
    ASSERT_TRUE(dequant_bf16(bytes, out));
    EXPECT_TRUE(same_float(1.0f, out[0]));
    EXPECT_TRUE(same_float(-2.0f, out[1]));
}

TEST(Quant, F16AllCodes) {
    for (std::uint32_t code = 0; code < 65536; ++code) {
        const auto bits = static_cast<std::uint16_t>(code);
        const auto expected = static_cast<float>(std::bit_cast<_Float16>(bits));
        ASSERT_TRUE(same_float(expected, f16_to_float(bits))) << "code " << code;
    }
}

void check_all_codes(const std::string& file, float (*decode)(std::uint8_t), std::uint32_t count) {
    const auto expected = read_f32(file);
    ASSERT_EQ(expected.size(), count);
    for (std::uint32_t code = 0; code < count; ++code) {
        ASSERT_TRUE(same_float(expected[code], decode(static_cast<std::uint8_t>(code))))
            << file << " code " << code;
    }
}

TEST(Quant, Fp8E4m3AllCodes) {
    check_all_codes("fp8_e4m3.f32", fp8_e4m3_to_float, 256);
}

TEST(Quant, Fp8E5m2AllCodes) {
    check_all_codes("fp8_e5m2.f32", fp8_e5m2_to_float, 256);
}

TEST(Quant, E8m0AllCodes) {
    check_all_codes("e8m0.f32", e8m0_to_float, 256);
}

TEST(Quant, Fp4E2m1AllCodes) {
    check_all_codes("fp4_e2m1.f32", fp4_e2m1_to_float, 16);
}

TEST(Quant, Mxfp4MatchesTransformersLayout) {
    auto meta_text = read_text_file(test::fixture("quant/mxfp4_meta.json"));
    ASSERT_TRUE(meta_text);
    const auto meta = nlohmann::json::parse(*meta_text);
    const auto groups = meta["rows"].get<std::size_t>() * meta["groups"].get<std::size_t>();

    const auto blocks = read_u8("mxfp4_blocks.u8");
    const auto scales = read_u8("mxfp4_scales.u8");
    const auto expected = read_f32("mxfp4_expected.f32");
    ASSERT_EQ(blocks.size(), groups * kMxfp4BytesPerGroup);
    ASSERT_EQ(scales.size(), groups);
    ASSERT_EQ(expected.size(), groups * kMxfp4GroupSize);

    std::vector<float> out(expected.size());
    ASSERT_TRUE(dequant_mxfp4(blocks, scales, out));
    for (std::size_t i = 0; i < out.size(); ++i) {
        ASSERT_TRUE(same_float(expected[i], out[i])) << "value " << i;
    }
}

TEST(Quant, Mxfp4RejectsWrongSizes) {
    std::vector<std::uint8_t> blocks(16);
    std::vector<std::uint8_t> scales(2);
    std::vector<float> out(32);
    EXPECT_FALSE(dequant_mxfp4(blocks, scales, out));
}

TEST(Quant, Fp8BlockedUsesTheRightScale) {
    // A 3 x 5 matrix with 2 x 2 tiles gives a 2 x 3 scale matrix.
    const std::size_t rows = 3;
    const std::size_t cols = 5;
    const std::size_t block = 2;
    std::vector<std::uint8_t> values(rows * cols);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<std::uint8_t>(0x30 + i); // positive normal E4M3 codes
    }
    const std::vector<std::uint8_t> scales{127, 128, 126, 129, 125, 130};
    std::vector<float> out(rows * cols);
    ASSERT_TRUE(dequant_fp8_e4m3_blocked(values, rows, cols, scales, block, out));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const int exponent = static_cast<int>(scales[(r / block) * 3 + c / block]) - 127;
            const float expected = std::ldexp(fp8_e4m3_to_float(values[r * cols + c]), exponent);
            EXPECT_TRUE(same_float(expected, out[r * cols + c])) << r << "," << c;
        }
    }
    EXPECT_FALSE(
        dequant_fp8_e4m3_blocked(values, rows, cols, std::vector<std::uint8_t>(5), block, out));
}

} // namespace
} // namespace macinfer
