// Tests for the YaRN RoPE tables against transformers' GptOssRotaryEmbedding (fixture
// written by tools/fixtures/make_gpt_oss_fixtures.py).
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>

#include "model/gpt_oss/rope.hpp"
#include "test_support.hpp"

namespace macinfer::gpt_oss {
namespace {

// The gpt-oss-20b values that matter for RoPE, so the test needs no models/ folder.
GptOssConfig rope_config(bool truncate) {
    GptOssConfig config;
    config.head_dim = 64;
    config.rope_theta = 150000.0f;
    config.rope_scaling.factor = 32.0f;
    config.rope_scaling.beta_fast = 32.0f;
    config.rope_scaling.beta_slow = 1.0f;
    config.rope_scaling.original_max_position = 4096;
    config.rope_scaling.truncate = truncate;
    return config;
}

nlohmann::json load_fixture() {
    std::ifstream in(test::fixture("gpt_oss/rope.json"));
    return nlohmann::json::parse(in);
}

class RopeAgainstTransformers : public ::testing::TestWithParam<bool> {};

TEST_P(RopeAgainstTransformers, InvFreqCosSinAndRotation) {
    const bool truncate = GetParam();
    const auto expected = load_fixture()[truncate ? "truncate_true" : "truncate_false"];
    auto rope = yarn_rope(rope_config(truncate));
    ASSERT_TRUE(rope) << rope.error().describe();

    // The frequencies: within one unit in the last place (ulp) of transformers, whose
    // float32 pow is not correctly rounded everywhere (see rope.cpp).
    const auto inv_freq = expected["inv_freq"].get<std::vector<float>>();
    ASSERT_EQ(rope->inv_freq.size(), inv_freq.size());
    int exact = 0;
    for (std::size_t i = 0; i < inv_freq.size(); ++i) {
        const float want = inv_freq[i];
        const float got = rope->inv_freq[i];
        EXPECT_TRUE(got == want || got == std::nextafter(want, 0.0f) ||
                    got == std::nextafter(want, 2.0f))
            << "inv_freq " << i << ": " << got << " against " << want;
        exact += got == want ? 1 : 0;
    }
    EXPECT_GE(exact, 28) << "of 32 inverse frequencies are bit-identical";
    EXPECT_FLOAT_EQ(rope->attention_scaling, expected["attention_scaling"].get<float>());

    // cos and sin, from transformers' own frequencies, so that this part is tested alone.
    Rope reference;
    reference.inv_freq = inv_freq;
    reference.attention_scaling = expected["attention_scaling"].get<float>();
    const auto positions = expected["positions"].get<std::vector<std::int64_t>>();
    std::vector<float> cos(32);
    std::vector<float> sin(32);
    for (std::size_t p = 0; p < positions.size(); ++p) {
        reference.cos_sin(positions[p], cos, sin);
        const auto want_cos = expected["cos"][p].get<std::vector<float>>();
        const auto want_sin = expected["sin"][p].get<std::vector<float>>();
        for (std::size_t i = 0; i < cos.size(); ++i) {
            ASSERT_NEAR(cos[i], want_cos[i], 3e-6) << "cos, position " << positions[p];
            ASSERT_NEAR(sin[i], want_sin[i], 3e-6) << "sin, position " << positions[p];
        }
    }

    auto head = expected["head"].get<std::vector<float>>();
    reference.cos_sin(expected["rotate_position"].get<std::int64_t>(), cos, sin);
    Rope::rotate(head, cos, sin);
    const auto rotated = expected["rotated"].get<std::vector<float>>();
    for (std::size_t i = 0; i < head.size(); ++i) {
        EXPECT_NEAR(head[i], rotated[i], 1e-5) << "rotated value " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Truncate, RopeAgainstTransformers, ::testing::Bool(),
                         [](const auto& info) { return info.param ? "True" : "False"; });

TEST(Rope, NoScalingIsPlainRope) {
    GptOssConfig config = rope_config(false);
    config.rope_scaling.factor = 1.0f;
    auto rope = yarn_rope(config);
    ASSERT_TRUE(rope);
    EXPECT_EQ(rope->attention_scaling, 1.0f);
    for (std::size_t i = 0; i < rope->inv_freq.size(); ++i) {
        const double plain = 1.0 / std::pow(150000.0, static_cast<double>(2 * i) / 64.0);
        EXPECT_NEAR(rope->inv_freq[i], plain, plain * 1e-6);
    }
}

TEST(Rope, RotationKeepsTheLengthAndPositionZeroOnlyScales) {
    auto rope = yarn_rope(rope_config(false));
    ASSERT_TRUE(rope);
    std::vector<float> cos(32);
    std::vector<float> sin(32);
    std::vector<float> head(64);
    for (std::size_t i = 0; i < head.size(); ++i) {
        head[i] = static_cast<float>(i % 7) - 3.0f;
    }
    const auto original = head;
    rope->cos_sin(0, cos, sin);
    Rope::rotate(head, cos, sin);
    for (std::size_t i = 0; i < head.size(); ++i) {
        EXPECT_FLOAT_EQ(head[i], original[i] * rope->attention_scaling) << "angle 0";
    }
    head = original;
    rope->cos_sin(12'345, cos, sin);
    Rope::rotate(head, cos, sin);
    double before = 0;
    double after = 0;
    for (std::size_t i = 0; i < head.size(); ++i) {
        before += static_cast<double>(original[i]) * original[i];
        after += static_cast<double>(head[i]) * head[i];
    }
    const double scale = static_cast<double>(rope->attention_scaling) * rope->attention_scaling;
    EXPECT_NEAR(after, before * scale, before * scale * 1e-5) << "a rotation keeps the length";
}

TEST(Rope, RejectsBadConfigs) {
    GptOssConfig config = rope_config(false);
    config.head_dim = 63;
    EXPECT_FALSE(yarn_rope(config));
    config = rope_config(false);
    config.rope_theta = 0.0f;
    EXPECT_FALSE(yarn_rope(config));
}

} // namespace
} // namespace macinfer::gpt_oss
