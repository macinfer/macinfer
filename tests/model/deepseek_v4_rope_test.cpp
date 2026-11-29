// Tests for the two RoPE tables of DeepSeek-V4, against precompute_freqs_cis and
// apply_rotary_emb of the reference (tests/fixtures/deepseek_v4/rope.safetensors).
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "model/deepseek_v4/rope.hpp"
#include "model/deepseek_v4_fixture.hpp"

namespace macinfer::deepseek_v4 {
namespace {

// The values of V4-Flash-0731 that the fixture script read from inference/config.json.
DeepseekV4Config flash_rope_config() {
    DeepseekV4Config config;
    config.rope_head_dim = 64;
    config.rope_theta = 10000.0f;
    config.compress_rope_theta = 160000.0f;
    config.rope_scaling = {
        .factor = 16.0f, .beta_fast = 32.0f, .beta_slow = 1.0f, .original_max_position = 65536};
    config.num_layers = 4;
    config.compress_ratios = {0, 0, 4, 128};
    return config;
}

class DeepseekV4Rope : public ::testing::TestWithParam<std::string> {
protected:
    RopeTable table() const {
        const auto config = flash_rope_config();
        return GetParam() == "window" ? RopeTable::window(config) : RopeTable::compressed(config);
    }
};

TEST_P(DeepseekV4Rope, AnglesMatchTheReferenceTable) {
    const test::V4Fixture fixture("rope");
    const auto positions = fixture.ints("positions");
    const auto expected_cos = fixture.floats(GetParam() + ".cos");
    const auto expected_sin = fixture.floats(GetParam() + ".sin");
    const auto rope = table();
    const std::size_t pairs = rope.inverse_frequencies().size();
    ASSERT_EQ(pairs, 32u);
    std::vector<float> cos(positions.size() * pairs);
    std::vector<float> sin(cos.size());
    for (std::size_t p = 0; p < positions.size(); ++p) {
        rope.angles(positions[p], std::span(cos).subspan(p * pairs, pairs),
                    std::span(sin).subspan(p * pairs, pairs));
    }
    // The angle at position 70,000 is up to 70,000 radians. One float32 step of such an
    // angle is 0.008, so a difference of one step in a frequency moves cos and sin by
    // about that much. The table matches within 1e-5 at every position of the fixture.
    test::expect_close(cos, expected_cos, 1e-5f, GetParam() + " cos");
    test::expect_close(sin, expected_sin, 1e-5f, GetParam() + " sin");
}

TEST_P(DeepseekV4Rope, RotationAndInverseMatchTheReference) {
    const test::V4Fixture fixture("rope");
    auto x = fixture.floats(GetParam() + ".x"); // [1][3 positions][2 heads][64]
    const auto expected = fixture.floats(GetParam() + ".rotated");
    const auto rope = table();
    auto rotated = x;
    for (std::size_t row = 0; row < 6; ++row) {
        rope.rotate(std::span(rotated).subspan(row * 64, 64), 4095 + static_cast<int>(row / 2));
    }
    test::expect_close(rotated, expected, 1e-6f, GetParam() + " rotated");
    auto restored = rotated;
    for (std::size_t row = 0; row < 6; ++row) {
        rope.rotate(std::span(restored).subspan(row * 64, 64), 4095 + static_cast<int>(row / 2),
                    true);
    }
    test::expect_close(restored, fixture.floats(GetParam() + ".restored"), 1e-6f,
                       GetParam() + " restored");
    test::expect_close(restored, x, 1e-6f, GetParam() + " back to x");
}

INSTANTIATE_TEST_SUITE_P(Tables, DeepseekV4Rope, ::testing::Values("window", "compressed"),
                         [](const auto& info) { return info.param; });

// Layers pick their table from the attention kind: window layers have no YaRN.
TEST(DeepseekV4RopeTables, LayersPickTheirTable) {
    const auto config = flash_rope_config();
    const auto window_table = RopeTable::window(config);
    const auto compressed_table = RopeTable::compressed(config);
    const auto window = window_table.inverse_frequencies();
    const auto compressed = compressed_table.inverse_frequencies();
    EXPECT_EQ(window[0], 1.0f);
    EXPECT_EQ(compressed[0], 1.0f); // the fastest pair keeps its frequency under YaRN
    // The slowest pair: 160000^(-62/64) / 16 under YaRN.
    EXPECT_NEAR(compressed[31], std::pow(160000.0, -62.0 / 64.0) / 16.0, 1e-9);
    EXPECT_EQ(RopeTable::for_layer(config, 1).inverse_frequencies()[31], window[31]);
    EXPECT_EQ(RopeTable::for_layer(config, 3).inverse_frequencies()[31], compressed[31]);
}

} // namespace
} // namespace macinfer::deepseek_v4
