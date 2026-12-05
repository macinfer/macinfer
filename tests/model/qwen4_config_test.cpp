// Tests for the Qwen 4 configuration: a small file in the release's format, the release's
// config.json when it is there, and the files that the engine must reject.
#include <gtest/gtest.h>

#include <filesystem>
#include <nlohmann/json.hpp>

#include "model/qwen4/config.hpp"
#include "test_support.hpp"

namespace macinfer::qwen4 {
namespace {

// A small model in the format of the release's config.json: two DeltaNet layers, then one
// sparse attention layer, with PLE in layer 1.
nlohmann::json small_json() {
    return nlohmann::json::parse(R"({
      "architectures": ["Qwen4MoeForConditionalGeneration"],
      "model_type": "qwen4_moe",
      "text_config": {
        "attention_bias": false, "dtype": "bfloat16", "eos_token_id": 9,
        "head_dim": 16, "hidden_act": "silu", "hidden_size": 32,
        "hc_count": 4, "hc_lowrank": 8,
        "heads_per_ngram": 2, "ngram_size": 3, "ple_layer_ids": [2], "ple_embed_dim": 32,
        "ple_conv_kernel_size": 4,
        "indexer_budget": 8, "indexer_compress_ratio": 4, "indexer_head_dim": 16,
        "indexer_kv_heads": 1, "indexer_n_heads": 2,
        "layer_types": ["linear_attention", "linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_value_head_dim": 8,
        "max_position_embeddings": 4096, "moe_intermediate_size": 16,
        "mtp_num_hidden_layers": 1, "num_attention_heads": 4, "num_experts": 8,
        "num_experts_per_tok": 2, "num_hidden_layers": 3, "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"mrope_interleaved": true, "mrope_section": [2, 1, 1],
                            "partial_rotary_factor": 0.5, "rope_theta": 10000000,
                            "rope_type": "default"},
        "shared_expert_intermediate_size": 16, "tie_word_embeddings": false,
        "vocab_size": 64
      }
    })");
}

Result<Qwen4Config> parse(const nlohmann::json& json) {
    return Qwen4Config::parse(json.dump());
}

TEST(Qwen4Config, SmallConfig) {
    auto config = parse(small_json());
    ASSERT_TRUE(config) << config.error().describe();
    EXPECT_EQ(config->num_layers, 3);
    EXPECT_EQ(config->kind(0), LayerKind::DeltaNet);
    EXPECT_EQ(config->kind(2), LayerKind::SparseAttention);
    EXPECT_EQ(config->rotary_dim, 8);
    EXPECT_EQ(config->ple_layer, 1);
    EXPECT_EQ(config->ngram_heads(), 4);
    EXPECT_EQ(config->ngram_head_dim(), 8);
    EXPECT_EQ(config->linear_conv_channels(), 2 * 16 + 32);
    EXPECT_EQ(config->index_groups(), 2);
    EXPECT_EQ(config->eos_token_id, 9);
    EXPECT_TRUE(config->norm_topk_prob);
    EXPECT_TRUE(config->bf16_kv_cache);
    EXPECT_FALSE(config->fp8);
}

// The small model of tools/fixtures/make_qwen4_fixtures.py, in the FP8 release's format.
TEST(Qwen4Config, FixtureConfig) {
    auto config = Qwen4Config::load(test::fixture("qwen4/small_config.json"));
    ASSERT_TRUE(config) << config.error().describe();
    EXPECT_EQ(config->num_layers, 8);
    EXPECT_EQ(config->kind(3), LayerKind::SparseAttention);
    EXPECT_EQ(config->kind(7), LayerKind::SparseAttention);
    EXPECT_EQ(config->ple_layer, 1);
    EXPECT_EQ(config->index_groups(), 2);
    EXPECT_TRUE(config->fp8);
    EXPECT_FALSE(config->bf16_kv_cache);
}

TEST(Qwen4Config, RealConfig) {
    const auto path = test::model_dir("qwen4-35b-a3b-fp8") / "config.json";
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "no " << path;
    }
    auto config = Qwen4Config::load(path);
    ASSERT_TRUE(config) << config.error().describe();
    EXPECT_EQ(config->hidden_size, 2048);
    EXPECT_EQ(config->num_layers, 40);
    EXPECT_EQ(config->vocab_size, 248320);
    EXPECT_EQ(config->max_position_embeddings, 1048576);
    EXPECT_EQ(config->eos_token_id, 248044);
    EXPECT_EQ(config->num_heads, 16);
    EXPECT_EQ(config->num_kv_heads, 2);
    EXPECT_EQ(config->head_dim, 256);
    EXPECT_EQ(config->rotary_dim, 64);
    EXPECT_FLOAT_EQ(config->rope_theta, 1e7f);
    EXPECT_EQ(config->index_heads, 4);
    EXPECT_EQ(config->index_head_dim, 128);
    EXPECT_EQ(config->index_budget, 2048);
    EXPECT_EQ(config->compress_ratio, 4);
    EXPECT_EQ(config->linear_key_heads, 16);
    EXPECT_EQ(config->linear_value_heads, 32);
    EXPECT_EQ(config->linear_conv_channels(), 8192);
    EXPECT_EQ(config->num_experts, 256);
    EXPECT_EQ(config->experts_per_token, 8);
    EXPECT_EQ(config->moe_intermediate_size, 512);
    EXPECT_EQ(config->shared_intermediate_size, 512);
    EXPECT_EQ(config->hc_count, 4);
    EXPECT_EQ(config->hc_lowrank, 256);
    EXPECT_EQ(config->ple_layer, 1);
    EXPECT_EQ(config->ngram_heads(), 16);
    EXPECT_EQ(config->ngram_head_dim(), 128);
    EXPECT_EQ(config->mtp_layers, 1);
    EXPECT_TRUE(config->fp8);
    int attention_layers = 0;
    for (int layer = 0; layer < config->num_layers; ++layer) {
        attention_layers += config->kind(layer) == LayerKind::SparseAttention ? 1 : 0;
    }
    EXPECT_EQ(attention_layers, 10);
    EXPECT_EQ(config->kind(3), LayerKind::SparseAttention);
}

TEST(Qwen4Config, RejectsOtherVariants) {
    const auto rejects = [](auto change) {
        auto json = small_json();
        change(json);
        return !parse(json).has_value();
    };
    EXPECT_TRUE(rejects([](auto& j) { j["model_type"] = "qwen3_next"; }));
    EXPECT_TRUE(rejects([](auto& j) { j["text_config"]["attention_bias"] = true; }));
    EXPECT_TRUE(rejects([](auto& j) { j["text_config"]["output_gate_type"] = "silu"; }));
    EXPECT_TRUE(rejects([](auto& j) { j["text_config"]["indexer_kv_heads"] = 2; }));
    EXPECT_TRUE(rejects([](auto& j) { j["text_config"]["indexer_budget"] = 10; }));
    EXPECT_TRUE(rejects([](auto& j) { j["text_config"]["ple_layer_ids"] = {2, 3}; }));
    EXPECT_TRUE(rejects([](auto& j) { j["text_config"]["layer_types"][0] = "sliding"; }));
    EXPECT_TRUE(rejects([](auto& j) { j["text_config"]["layer_types"].erase(0); }));
    EXPECT_TRUE(
        rejects([](auto& j) { j["text_config"]["rope_parameters"]["rope_type"] = "yarn"; }));
    EXPECT_TRUE(
        rejects([](auto& j) { j["text_config"]["rope_parameters"]["mrope_section"] = {3}; }));
    EXPECT_TRUE(rejects([](auto& j) {
        j["quantization_config"] = {{"quant_method", "fp8"}, {"weight_block_size", {64, 64}}};
    }));
    // Keys of the wrong JSON type give an error, not an exception.
    EXPECT_TRUE(rejects([](auto& j) { j["quantization_config"] = "fp8"; }));
    EXPECT_TRUE(rejects([](auto& j) { j["model_type"] = nullptr; }));
    EXPECT_TRUE(rejects([](auto& j) { j["text_config"]["attention_bias"] = "no"; }));
    EXPECT_TRUE(rejects([](auto& j) { j["text_config"]["norm_topk_prob"] = 1; }));
    EXPECT_TRUE(rejects([](auto& j) { j["text_config"]["rope_parameters"]["rope_type"] = 3; }));
    // A null optional key counts as missing.
    auto nulls = small_json();
    nulls["quantization_config"] = nullptr;
    nulls["text_config"]["mtp_num_hidden_layers"] = nullptr;
    nulls["text_config"]["output_gate_type"] = nullptr;
    nulls["text_config"]["attention_bias"] = nullptr;
    auto with_nulls = parse(nulls);
    ASSERT_TRUE(with_nulls) << with_nulls.error().describe();
    EXPECT_FALSE(with_nulls->fp8);
    EXPECT_EQ(with_nulls->mtp_layers, 0);

    // The FP8 release: the same file with its quantization_config.
    auto fp8 = small_json();
    fp8["quantization_config"] = {{"quant_method", "fp8"},
                                  {"weight_block_size", {128, 128}},
                                  {"activation_scheme", "dynamic"}};
    auto config = parse(fp8);
    ASSERT_TRUE(config) << config.error().describe();
    EXPECT_TRUE(config->fp8);
}

} // namespace
} // namespace macinfer::qwen4
