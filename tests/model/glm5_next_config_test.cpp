// Tests for parsing GLM-5.3-Flash config.json files (small fixture config, release-shaped
// 45-layer config, and invalid configurations).
#include <gtest/gtest.h>

#include "model/glm5_next/config.hpp"
#include "model/glm5_next_fixture.hpp"

namespace macinfer::glm5_next {
namespace {

TEST(Glm5NextConfigTest, LoadsSmallFixtureConfig) {
    const Glm5NextConfig cfg = test::small_glm5_next_config();
    EXPECT_EQ(cfg.hidden_size, 64);
    EXPECT_EQ(cfg.num_layers, 6);
    EXPECT_EQ(cfg.vocab_size, 160);
    EXPECT_EQ(cfg.intermediate_size, 96);
    EXPECT_EQ(cfg.moe_intermediate_size, 32);
    EXPECT_FLOAT_EQ(cfg.swiglu_limit, 0.5f);
    EXPECT_EQ(cfg.hc_mult, 4);
    EXPECT_EQ(cfg.hc_sinkhorn_iters, 20);
    EXPECT_EQ(cfg.linear_num_heads, 4);
    EXPECT_EQ(cfg.linear_head_dim, 16);
    EXPECT_EQ(cfg.linear_conv_kernel, 4);
    ASSERT_TRUE(cfg.linear_lower_bound.has_value());
    EXPECT_FLOAT_EQ(*cfg.linear_lower_bound, -5.0f);
    EXPECT_EQ(cfg.index_kpool, 4);
    EXPECT_EQ(cfg.index_topk, 8);
    EXPECT_TRUE(cfg.index_kpool_always_select_tail);
    EXPECT_EQ(cfg.index_pick_width(), 11);
    EXPECT_TRUE(cfg.fp8);

    EXPECT_EQ(cfg.attention_kind(0), AttentionKind::Kda);
    EXPECT_EQ(cfg.attention_kind(3), AttentionKind::Dsa);
    EXPECT_EQ(cfg.attention_kind(5), AttentionKind::Dsa);
    EXPECT_FALSE(cfg.is_moe(0));
    EXPECT_FALSE(cfg.is_moe(1));
    EXPECT_TRUE(cfg.is_moe(2));
    EXPECT_TRUE(cfg.is_moe(5));
}

TEST(Glm5NextConfigTest, ParsesDefaultReleaseSchedule) {
    const std::string json = R"({
      "text_config": {
        "hidden_size": 4096,
        "num_hidden_layers": 45,
        "vocab_size": 154880,
        "max_position_embeddings": 1048576,
        "intermediate_size": 12288,
        "moe_intermediate_size": 2048,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 256,
        "qk_rope_head_dim": 0,
        "v_head_dim": 256,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_kpool": 4,
        "index_topk": 2048,
        "n_routed_experts": 288,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 3,
        "linear_attn_config": {
          "num_heads": 64,
          "head_dim": 128,
          "short_conv_kernel_size": 4,
          "gate_lower_bound": -5.0
        }
      },
      "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
    })";
    auto cfg = Glm5NextConfig::parse(json);
    ASSERT_TRUE(cfg) << cfg.error().describe();
    EXPECT_EQ(cfg->num_layers, 45);
    int kda_count = 0;
    int dsa_count = 0;
    int moe_count = 0;
    for (int i = 0; i < cfg->num_layers; ++i) {
        if (cfg->attention_kind(i) == AttentionKind::Kda) {
            ++kda_count;
        } else {
            ++dsa_count;
        }
        if (cfg->is_moe(i)) {
            ++moe_count;
        }
    }
    EXPECT_EQ(kda_count, 34);
    EXPECT_EQ(dsa_count, 11);
    EXPECT_EQ(moe_count, 42);
    EXPECT_TRUE(cfg->fp8);
}

TEST(Glm5NextConfigTest, RejectsInvalidFields) {
    const std::string rope_json = R"({
      "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 100,
      "max_position_embeddings": 128, "intermediate_size": 64, "moe_intermediate_size": 32,
      "num_attention_heads": 4, "q_lora_rank": 16, "kv_lora_rank": 16,
      "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
      "index_n_heads": 2, "index_head_dim": 16, "index_kpool": 4, "index_topk": 8,
      "n_routed_experts": 4, "num_experts_per_tok": 2
    })";
    auto bad_rope = Glm5NextConfig::parse(rope_json);
    ASSERT_FALSE(bad_rope);
    EXPECT_EQ(bad_rope.error().code, ErrorCode::Unsupported);

    const std::string bad_topk_json = R"({
      "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 100,
      "max_position_embeddings": 128, "intermediate_size": 64, "moe_intermediate_size": 32,
      "num_attention_heads": 4, "q_lora_rank": 16, "kv_lora_rank": 16,
      "qk_nope_head_dim": 16, "qk_rope_head_dim": 0, "v_head_dim": 16,
      "index_n_heads": 2, "index_head_dim": 16, "index_kpool": 4, "index_topk": 6,
      "n_routed_experts": 4, "num_experts_per_tok": 2
    })";
    auto bad_topk = Glm5NextConfig::parse(bad_topk_json);
    ASSERT_FALSE(bad_topk);
    EXPECT_EQ(bad_topk.error().code, ErrorCode::Format);

    // Both indexers always pool keys, so a config without pooling fails.
    const std::string no_pool_json = R"({
      "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 100,
      "max_position_embeddings": 128, "intermediate_size": 64, "moe_intermediate_size": 32,
      "num_attention_heads": 4, "q_lora_rank": 16, "kv_lora_rank": 16,
      "qk_nope_head_dim": 16, "qk_rope_head_dim": 0, "v_head_dim": 16,
      "index_n_heads": 2, "index_head_dim": 16, "index_kpool": 4, "index_topk": 8,
      "index_kpool_compress": false, "n_routed_experts": 4, "num_experts_per_tok": 2
    })";
    auto no_pool = Glm5NextConfig::parse(no_pool_json);
    ASSERT_FALSE(no_pool);
    EXPECT_EQ(no_pool.error().code, ErrorCode::Unsupported);
}

} // namespace
} // namespace macinfer::glm5_next
