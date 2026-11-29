// Tests for the gpt-oss configuration: the real config.json and the error cases.
#include <gtest/gtest.h>

#include "model/gpt_oss/config.hpp"
#include "model/synthetic_gpt_oss.hpp"
#include "test_support.hpp"

namespace macinfer::gpt_oss {
namespace {

TEST(GptOssConfig, RealConfig) {
    const auto path = test::model_dir("gpt-oss-20b") / "config.json";
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "no " << path;
    }
    auto config = GptOssConfig::load(path);
    ASSERT_TRUE(config) << config.error().describe();
    EXPECT_EQ(config->num_layers, 24);
    EXPECT_EQ(config->hidden_size, 2880);
    EXPECT_EQ(config->q_dim(), 4096);
    EXPECT_EQ(config->kv_dim(), 512);
    EXPECT_EQ(config->num_experts, 32);
    EXPECT_EQ(config->experts_per_token, 4);
    EXPECT_EQ(config->sliding_window, 128);
    EXPECT_EQ(config->vocab_size, 201088);
    EXPECT_FLOAT_EQ(config->rope_theta, 150000.0f);
    EXPECT_FLOAT_EQ(config->rope_scaling.factor, 32.0f);
    EXPECT_EQ(config->rope_scaling.original_max_position, 4096);
    EXPECT_FLOAT_EQ(config->swiglu_limit, 7.0f);
    EXPECT_FLOAT_EQ(config->swiglu_alpha, 1.702f);
    EXPECT_FALSE(config->rope_scaling.truncate);
    EXPECT_EQ(config->quant_method, "mxfp4");
    ASSERT_EQ(config->sliding_layers.size(), 24u);
    EXPECT_TRUE(config->sliding_layers[0]);
    EXPECT_FALSE(config->sliding_layers[1]);
}

// A config.json with no "truncate" and no "swiglu_alpha" gets transformers' defaults.
TEST(GptOssConfig, DefaultsFollowTransformers) {
    const test::TempDir dir;
    test::write_synthetic_gpt_oss(dir.path());
    auto config = GptOssConfig::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    EXPECT_TRUE(config->rope_scaling.truncate);
    EXPECT_FLOAT_EQ(config->swiglu_alpha, 1.702f);
}

TEST(GptOssConfig, Errors) {
    EXPECT_FALSE(GptOssConfig::parse("not json"));
    auto wrong_type = GptOssConfig::parse(R"({"model_type": "llama"})");
    ASSERT_FALSE(wrong_type);
    EXPECT_EQ(wrong_type.error().code, ErrorCode::Unsupported);
    auto missing = GptOssConfig::parse(R"({"model_type": "gpt_oss"})");
    ASSERT_FALSE(missing);
    EXPECT_EQ(missing.error().code, ErrorCode::Format);
}

TEST(GptOssConfig, RepackSpecNames) {
    GptOssConfig config;
    config.num_layers = 24;
    config.num_experts = 32;
    const auto spec = repack_spec(config);
    EXPECT_EQ(spec.part_names.size(), 6u);
    EXPECT_EQ(spec.tensor_name(7, "down_proj_scales"),
              "model.layers.7.mlp.experts.down_proj_scales");
}

} // namespace
} // namespace macinfer::gpt_oss
