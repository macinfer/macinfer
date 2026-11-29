// Tests for the DeepSeek-V4 configuration: the real config.json of V4-Flash-0731, a small
// config with every layer kind, and the files the engine must reject.
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <vector>

#include "model/deepseek_v4/config.hpp"
#include "test_support.hpp"

namespace macinfer::deepseek_v4 {
namespace {

// A small V4 config.json. Layer 0 is a window layer, layer 1 CSA, layer 2 HCA and layer 3
// CSA. The last ratio is for a DSpark stage, as in the real file.
nlohmann::json small_config() {
    return {
        {"model_type", "deepseek_v4"},
        {"hidden_size", 256},
        {"num_hidden_layers", 4},
        {"vocab_size", 512},
        {"max_position_embeddings", 4096},
        {"bos_token_id", 0},
        {"eos_token_id", 1},
        {"rms_norm_eps", 1e-6},
        {"num_attention_heads", 8},
        {"num_key_value_heads", 1},
        {"head_dim", 64},
        {"qk_rope_head_dim", 16},
        {"q_lora_rank", 32},
        {"o_groups", 2},
        {"o_lora_rank", 32},
        {"sliding_window", 8},
        {"compress_ratios", {0, 4, 16, 4, 0}},
        {"index_n_heads", 4},
        {"index_head_dim", 32},
        {"index_topk", 4},
        {"rope_theta", 10000},
        {"compress_rope_theta", 160000},
        {"rope_scaling",
         {{"type", "yarn"},
          {"factor", 16},
          {"original_max_position_embeddings", 1024},
          {"beta_fast", 32},
          {"beta_slow", 1}}},
        {"hc_mult", 4},
        {"hc_sinkhorn_iters", 20},
        {"hc_eps", 1e-6},
        {"n_routed_experts", 8},
        {"n_shared_experts", 1},
        {"num_experts_per_tok", 2},
        {"moe_intermediate_size", 128},
        {"num_hash_layers", 2},
        {"scoring_func", "sqrtsoftplus"},
        {"norm_topk_prob", true},
        {"routed_scaling_factor", 1.5},
        {"swiglu_limit", 10.0},
        {"expert_dtype", "fp4"},
        {"quantization_config",
         {{"quant_method", "fp8"},
          {"fmt", "e4m3"},
          {"scale_fmt", "ue8m0"},
          {"weight_block_size", {128, 128}}}},
    };
}

Result<DeepseekV4Config> parse(const nlohmann::json& json) {
    return DeepseekV4Config::parse(json.dump());
}

TEST(DeepseekV4Config, RealConfig) {
    const auto path = test::model_dir("deepseek-v4-flash-0731") / "config.json";
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "no " << path;
    }
    auto config = DeepseekV4Config::load(path);
    ASSERT_TRUE(config) << config.error().describe();
    EXPECT_EQ(config->num_layers, 43);
    EXPECT_EQ(config->hidden_size, 4096);
    EXPECT_EQ(config->vocab_size, 129280);
    EXPECT_EQ(config->eos_token_id, 1);
    EXPECT_EQ(config->num_heads, 64);
    EXPECT_EQ(config->head_dim, 512);
    EXPECT_EQ(config->rope_head_dim, 64);
    EXPECT_EQ(config->nope_head_dim(), 448);
    EXPECT_EQ(config->q_lora_rank, 1024);
    EXPECT_EQ(config->o_groups, 8);
    EXPECT_EQ(config->o_lora_rank, 1024);
    EXPECT_EQ(config->sliding_window, 128);
    EXPECT_EQ(config->index_heads, 64);
    EXPECT_EQ(config->index_head_dim, 128);
    EXPECT_EQ(config->index_topk, 512);
    EXPECT_FLOAT_EQ(config->rope_theta, 10000.0f);
    EXPECT_FLOAT_EQ(config->compress_rope_theta, 160000.0f);
    EXPECT_FLOAT_EQ(config->rope_scaling.factor, 16.0f);
    EXPECT_EQ(config->rope_scaling.original_max_position, 65536);
    EXPECT_FLOAT_EQ(config->rope_scaling.beta_fast, 32.0f);
    EXPECT_FLOAT_EQ(config->rope_scaling.beta_slow, 1.0f);
    EXPECT_EQ(config->hc_mult, 4);
    EXPECT_EQ(config->hc_sinkhorn_iters, 20);
    EXPECT_FLOAT_EQ(config->hc_eps, 1e-6f);
    EXPECT_EQ(config->num_experts, 256);
    EXPECT_EQ(config->num_shared_experts, 1);
    EXPECT_EQ(config->experts_per_token, 6);
    EXPECT_EQ(config->moe_intermediate_size, 2048);
    EXPECT_EQ(config->num_hash_layers, 3);
    EXPECT_EQ(config->score_function, ScoreFunction::SqrtSoftplus);
    EXPECT_FLOAT_EQ(config->routed_scaling_factor, 1.5f);
    EXPECT_FLOAT_EQ(config->swiglu_limit, 10.0f);

    // The four layer kinds of ADR-042, then the three DSpark stages (ADR-063).
    ASSERT_EQ(config->compress_ratios.size(), 46u);
    int window = 0;
    int csa = 0;
    int hca = 0;
    for (int layer = 0; layer < config->num_layers; ++layer) {
        switch (config->attention(layer)) {
        case AttentionKind::Window:
            ++window;
            break;
        case AttentionKind::Csa:
            ++csa;
            break;
        case AttentionKind::Hca:
            ++hca;
            break;
        }
    }
    EXPECT_EQ(window, 2);
    EXPECT_EQ(csa, 21);
    EXPECT_EQ(hca, 20);
    EXPECT_EQ(config->attention(1), AttentionKind::Window);
    EXPECT_TRUE(config->hash_routed(1));
    EXPECT_EQ(config->attention(2), AttentionKind::Csa);
    EXPECT_TRUE(config->hash_routed(2));
    EXPECT_EQ(config->attention(3), AttentionKind::Hca);
    EXPECT_FALSE(config->hash_routed(3));
    EXPECT_EQ(config->attention(42), AttentionKind::Csa);
    EXPECT_EQ(config->compress_ratios[41], 128);

    const DsparkConfig& dspark = config->dspark;
    EXPECT_EQ(dspark.stages, 3);
    EXPECT_EQ(config->all_layers(), 46);
    EXPECT_EQ(dspark.block_size, 5);
    EXPECT_EQ(dspark.noise_token, 128799);
    EXPECT_EQ(dspark.target_layers, (std::vector<int>{40, 41, 42}));
    EXPECT_EQ(dspark.markov_rank, 256);
    EXPECT_EQ(config->attention(43), AttentionKind::Window);
    EXPECT_FALSE(config->hash_routed(45));
}

TEST(DeepseekV4Config, SmallConfig) {
    auto config = parse(small_config());
    ASSERT_TRUE(config) << config.error().describe();
    // Without dspark_block_size, the last ratio belongs to no stage.
    ASSERT_EQ(config->compress_ratios.size(), 4u);
    EXPECT_EQ(config->dspark.stages, 0);
    EXPECT_EQ(config->attention(0), AttentionKind::Window);
    EXPECT_EQ(config->attention(1), AttentionKind::Csa);
    EXPECT_EQ(config->attention(2), AttentionKind::Hca);
    EXPECT_EQ(config->attention(3), AttentionKind::Csa);
    EXPECT_TRUE(config->hash_routed(1));
    EXPECT_FALSE(config->hash_routed(2));
    EXPECT_EQ(config->rope_scaling.original_max_position, 1024);
}

// The DSpark keys: each ratio after num_layers is one window stage.
TEST(DeepseekV4Config, DsparkKeys) {
    auto json = small_config();
    json["compress_ratios"] = {0, 4, 16, 4, 0, 0};
    json["dspark_block_size"] = 5;
    json["dspark_noise_token_id"] = 500;
    json["dspark_target_layer_ids"] = {1, 2, 3};
    json["dspark_markov_rank"] = 64;
    auto config = parse(json);
    ASSERT_TRUE(config) << config.error().describe();
    EXPECT_EQ(config->dspark.stages, 2);
    EXPECT_EQ(config->compress_ratios.size(), 6u);
    EXPECT_EQ(config->attention(5), AttentionKind::Window);

    auto compressed_stage = json;
    compressed_stage["compress_ratios"][5] = 4;
    EXPECT_EQ(parse(compressed_stage).error().code, ErrorCode::Format);
    auto no_stage = json;
    no_stage["compress_ratios"] = {0, 4, 16, 4};
    EXPECT_EQ(parse(no_stage).error().code, ErrorCode::Format);
    auto bad_target = json;
    bad_target["dspark_target_layer_ids"] = {1, 4};
    EXPECT_EQ(parse(bad_target).error().code, ErrorCode::Format);
    auto bad_noise = json;
    bad_noise["dspark_noise_token_id"] = 512;
    EXPECT_EQ(parse(bad_noise).error().code, ErrorCode::Format);
}

// transformers writes "rope_type", and the V4 file writes "type". Both work.
TEST(DeepseekV4Config, RopeTypeKey) {
    auto json = small_config();
    json["rope_scaling"].erase("type");
    json["rope_scaling"]["rope_type"] = "yarn";
    EXPECT_TRUE(parse(json));
    json["rope_scaling"]["rope_type"] = "linear";
    auto linear = parse(json);
    ASSERT_FALSE(linear);
    EXPECT_EQ(linear.error().code, ErrorCode::Unsupported);
}

TEST(DeepseekV4Config, ScoreFunctions) {
    auto json = small_config();
    json["scoring_func"] = "sigmoid";
    auto sigmoid = parse(json);
    ASSERT_TRUE(sigmoid) << sigmoid.error().describe();
    EXPECT_EQ(sigmoid->score_function, ScoreFunction::Sigmoid);
    // The reference never makes softmax weights sum to 1 after the top-k.
    json["scoring_func"] = "softmax";
    EXPECT_FALSE(parse(json));
    json["norm_topk_prob"] = false;
    auto softmax = parse(json);
    ASSERT_TRUE(softmax) << softmax.error().describe();
    EXPECT_EQ(softmax->score_function, ScoreFunction::Softmax);
}

TEST(DeepseekV4Config, FormatErrors) {
    EXPECT_FALSE(DeepseekV4Config::parse("not json"));

    auto missing = small_config();
    missing.erase("index_topk");
    auto missing_result = parse(missing);
    ASSERT_FALSE(missing_result);
    EXPECT_EQ(missing_result.error().code, ErrorCode::Format);

    auto short_ratios = small_config();
    short_ratios["compress_ratios"] = {0, 4, 16};
    EXPECT_EQ(parse(short_ratios).error().code, ErrorCode::Format);

    auto negative_ratio = small_config();
    negative_ratio["compress_ratios"][2] = -4;
    EXPECT_EQ(parse(negative_ratio).error().code, ErrorCode::Format);

    auto groups = small_config();
    groups["o_groups"] = 3;
    EXPECT_EQ(parse(groups).error().code, ErrorCode::Format);

    auto hash_layers = small_config();
    hash_layers["num_hash_layers"] = 5;
    EXPECT_EQ(parse(hash_layers).error().code, ErrorCode::Format);
}

TEST(DeepseekV4Config, UnsupportedFiles) {
    const auto expect_unsupported = [](const nlohmann::json& json) {
        auto result = parse(json);
        ASSERT_FALSE(result);
        EXPECT_EQ(result.error().code, ErrorCode::Unsupported);
    };
    auto other_model = small_config();
    other_model["model_type"] = "deepseek_v3";
    expect_unsupported(other_model);

    auto bf16 = small_config();
    bf16.erase("quantization_config");
    expect_unsupported(bf16);

    auto blocks = small_config();
    blocks["quantization_config"]["weight_block_size"] = {64, 64};
    expect_unsupported(blocks);

    auto experts = small_config();
    experts["expert_dtype"] = "fp8";
    expect_unsupported(experts);

    auto kv_heads = small_config();
    kv_heads["num_key_value_heads"] = 2;
    expect_unsupported(kv_heads);
}

} // namespace
} // namespace macinfer::deepseek_v4
