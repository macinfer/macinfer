// Tests for the Gemma 4 configuration parser (model/gemma4/config.hpp; ADR-099).
#include <gtest/gtest.h>

#include "model/gemma4/config.hpp"
#include "test_support.hpp"

namespace macinfer::gemma4 {
namespace {

TEST(Gemma4Config, ParsesSmallFixtureConfig) {
    const auto cfg = Gemma4Config::load(test::fixture("gemma4/small_config.json"));
    ASSERT_TRUE(cfg) << cfg.error().describe();
    EXPECT_EQ(cfg->hidden_size, 80);
    EXPECT_EQ(cfg->intermediate_size, 96);
    EXPECT_EQ(cfg->num_layers, 6);
    EXPECT_EQ(cfg->vocab_size, 160);
    EXPECT_EQ(cfg->max_position_embeddings, 4096);
    EXPECT_TRUE(cfg->tie_word_embeddings);
    EXPECT_FLOAT_EQ(cfg->final_logit_softcap, 30.0f);
    EXPECT_EQ(cfg->num_heads, 4);
    EXPECT_EQ(cfg->num_kv_heads, 2);
    EXPECT_EQ(cfg->head_dim, 16);
    EXPECT_EQ(cfg->global_head_dim, 32);
    EXPECT_EQ(cfg->num_global_kv_heads, 1);
    EXPECT_TRUE(cfg->attention_k_eq_v);
    EXPECT_EQ(cfg->sliding_window, 6);
    EXPECT_TRUE(cfg->enable_moe_block);
    EXPECT_EQ(cfg->num_experts, 8);
    EXPECT_EQ(cfg->top_k_experts, 2);
    EXPECT_EQ(cfg->moe_intermediate_size, 32);

    EXPECT_FALSE(cfg->is_full(0));
    EXPECT_EQ(cfg->head_dim_of(0), 16);
    EXPECT_EQ(cfg->kv_heads_of(0), 2);
    EXPECT_FALSE(cfg->k_eq_v_of(0));
    EXPECT_FALSE(cfg->rope_of(0).proportional);
    EXPECT_FLOAT_EQ(cfg->rope_of(0).theta, 10000.0f);

    EXPECT_TRUE(cfg->is_full(2));
    EXPECT_TRUE(cfg->is_full(5));
    EXPECT_EQ(cfg->head_dim_of(2), 32);
    EXPECT_EQ(cfg->kv_heads_of(2), 1);
    EXPECT_TRUE(cfg->k_eq_v_of(2));
    EXPECT_TRUE(cfg->rope_of(2).proportional);
    EXPECT_FLOAT_EQ(cfg->rope_of(2).partial_rotary_factor, 0.25f);
    EXPECT_FLOAT_EQ(cfg->rope_of(2).theta, 1000000.0f);
}

TEST(Gemma4Config, ParsesFull26BA4BDefaults) {
    constexpr std::string_view kConfig = R"({
      "model_type": "gemma4",
      "text_config": {
        "model_type": "gemma4_text",
        "hidden_size": 2816,
        "intermediate_size": 2112,
        "num_hidden_layers": 30,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 256,
        "global_head_dim": 512,
        "num_global_key_value_heads": 2,
        "attention_k_eq_v": true,
        "sliding_window": 1024,
        "vocab_size": 262144,
        "max_position_embeddings": 262144,
        "enable_moe_block": true,
        "num_experts": 128,
        "top_k_experts": 8,
        "moe_intermediate_size": 704,
        "hidden_size_per_layer_input": 0,
        "final_logit_softcapping": 30.0
      }
    })";
    const auto cfg = Gemma4Config::parse(kConfig);
    ASSERT_TRUE(cfg) << cfg.error().describe();
    EXPECT_EQ(cfg->num_layers, 30);
    // Default 5:1 pattern: layers 5, 11, 17, 23, 29 are full_attention.
    int full_count = 0;
    for (int i = 0; i < 30; ++i) {
        const bool expected = (i + 1) % 6 == 0;
        EXPECT_EQ(cfg->is_full(i), expected) << "layer " << i;
        full_count += cfg->is_full(i) ? 1 : 0;
    }
    EXPECT_EQ(full_count, 5);
    EXPECT_EQ(cfg->head_dim_of(0), 256);
    EXPECT_EQ(cfg->head_dim_of(5), 512);
    EXPECT_EQ(cfg->kv_heads_of(5), 2);
}

TEST(Gemma4Config, RejectsUnsupportedVariants) {
    // Per-layer embeddings (E2B / E4B) are not supported.
    const auto ple = Gemma4Config::parse(R"({
      "model_type": "gemma4_text",
      "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
      "vocab_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
      "head_dim": 16, "hidden_size_per_layer_input": 16
    })");
    EXPECT_FALSE(ple);

    // Cross-layer KV sharing is not supported.
    const auto kv_shared = Gemma4Config::parse(R"({
      "model_type": "gemma4_text",
      "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
      "vocab_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
      "head_dim": 16, "num_kv_shared_layers": 1
    })");
    EXPECT_FALSE(kv_shared);

    EXPECT_FALSE(Gemma4Config::parse(R"({"model_type": "llama"})"));
}

TEST(Gemma4Config, DefaultsGlobalHeadDimTo512AndForcesFinalFullLayer) {
    const auto cfg = Gemma4Config::parse(R"({
      "model_type": "gemma4_text",
      "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
      "vocab_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
      "head_dim": 16,
      "layer_types": ["sliding_attention", "sliding_attention"]
    })");
    ASSERT_TRUE(cfg) << cfg.error().describe();
    EXPECT_EQ(cfg->global_head_dim, 512);
    EXPECT_FALSE(cfg->is_full(0));
    EXPECT_TRUE(cfg->is_full(1));
    EXPECT_EQ(cfg->head_dim_of(1), 512);
}

TEST(Gemma4Config, RejectsNullAndMistypedJsonFieldsWithoutThrowing) {
    const auto null_text = Gemma4Config::parse(R"({"model_type": "gemma4", "text_config": null})");
    EXPECT_FALSE(null_text);

    const auto bad_hidden = Gemma4Config::parse(R"({
      "model_type": "gemma4_text",
      "hidden_size": "64", "intermediate_size": 64, "num_hidden_layers": 2,
      "vocab_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16
    })");
    EXPECT_FALSE(bad_hidden);

    const auto null_bool_uses_default = Gemma4Config::parse(R"({
      "model_type": "gemma4_text",
      "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
      "vocab_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
      "tie_word_embeddings": null
    })");
    EXPECT_TRUE(null_bool_uses_default);

    const auto bad_bool = Gemma4Config::parse(R"({
      "model_type": "gemma4_text",
      "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
      "vocab_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
      "tie_word_embeddings": "yes"
    })");
    EXPECT_FALSE(bad_bool);

    const auto bad_rope = Gemma4Config::parse(R"({
      "model_type": "gemma4_text",
      "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
      "vocab_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
      "rope_parameters": {"full_attention": {"rope_theta": "fast"}}
    })");
    EXPECT_FALSE(bad_rope);
}

} // namespace
} // namespace macinfer::gemma4
