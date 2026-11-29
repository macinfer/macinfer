// Tests for the Inkling-2-Mini configuration: the release's config.json, the small model of
// the fixture script, and the files that the engine must reject.
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include "core/file_io.hpp"
#include "model/inkling2/config.hpp"
#include "test_support.hpp"

namespace macinfer::inkling2 {
namespace {

nlohmann::json small_json() {
    auto text = read_text_file(test::fixture("inkling2/small_config.json"));
    EXPECT_TRUE(text);
    return nlohmann::json::parse(*text);
}

Result<Inkling2Config> parse(const nlohmann::json& json) {
    return Inkling2Config::parse(json.dump());
}

TEST(Inkling2Config, RealConfig) {
    const auto path = test::model_dir("inkling-2-mini") / "config.json";
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "no " << path;
    }
    auto config = Inkling2Config::load(path);
    ASSERT_TRUE(config) << config.error().describe();
    EXPECT_EQ(config->hidden_size, 2304);
    EXPECT_EQ(config->num_layers, 24);
    EXPECT_EQ(config->vocab_size, 201024);
    EXPECT_EQ(config->unpadded_vocab_size, 200058);
    EXPECT_EQ(config->max_position_embeddings, 1048576);
    EXPECT_EQ(config->eos_token_id, 200006);
    EXPECT_EQ(config->num_heads, 24);
    EXPECT_EQ(config->num_kv_heads, 8);
    EXPECT_EQ(config->head_dim, 128);
    EXPECT_EQ(config->sliding_window, 1024);
    EXPECT_EQ(config->rel_dim, 16);
    EXPECT_EQ(config->rel_extent, 1024);
    EXPECT_FLOAT_EQ(config->qk_clip, 22.627416997969522f);
    EXPECT_FLOAT_EQ(config->rel_clip, 8.0f);
    EXPECT_EQ(config->log_scaling_floor, 8192);
    EXPECT_FLOAT_EQ(config->log_scaling_alpha, 0.1f);
    EXPECT_EQ(config->conv_kernel_size, 4);
    EXPECT_EQ(config->layers_per_block, 6);
    EXPECT_EQ(config->num_experts, 128);
    EXPECT_EQ(config->experts_per_token, 8);
    EXPECT_EQ(config->moe_intermediate_size, 1152);
    EXPECT_FLOAT_EQ(config->gate_softcap, 4.0f);
    EXPECT_FLOAT_EQ(config->up_softcap, 25.0f);
    EXPECT_FLOAT_EQ(config->route_scale, 8.0f);
    EXPECT_FLOAT_EQ(config->final_logit_softcap, 30.0f);
    EXPECT_EQ(config->loop.start, 6);
    EXPECT_EQ(config->loop.end, 18);
    EXPECT_EQ(config->loop.passes, 3);
    EXPECT_EQ(config->loop.gate_rank, 64);
    EXPECT_EQ(config->layer_runs(), 48);

    // Layers 5, 11, 17 and 23 are global: the pattern of transformers' default layer_types.
    for (int layer = 0; layer < config->num_layers; ++layer) {
        const auto expected = (layer + 1) % 6 == 0 ? AttentionKind::Global : AttentionKind::Window;
        EXPECT_EQ(config->attention(layer), expected) << "layer " << layer;
    }
    EXPECT_EQ(config->rel_extent_of(0), 1024);
    EXPECT_TRUE(config->block_boundary(6));
    EXPECT_FALSE(config->block_boundary(7));
    EXPECT_TRUE(config->looped(6));
    EXPECT_TRUE(config->looped(17));
    EXPECT_FALSE(config->looped(18));
}

TEST(Inkling2Config, SmallConfig) {
    auto config = parse(small_json());
    ASSERT_TRUE(config) << config.error().describe();
    EXPECT_EQ(config->num_layers, 8);
    EXPECT_EQ(config->attention(1), AttentionKind::Global);
    EXPECT_EQ(config->attention(2), AttentionKind::Window);
    EXPECT_EQ(config->rel_extent_of(1), 8);
    EXPECT_EQ(config->rel_extent_of(2), 6);
    EXPECT_EQ(config->layer_runs(), 16);
}

TEST(Inkling2Config, Rejects) {
    auto wrong_type = small_json();
    wrong_type["model_type"] = "inkling2";
    EXPECT_EQ(parse(wrong_type).error().code, ErrorCode::Unsupported);

    auto varloop = small_json();
    varloop["text_config"]["loop_config"]["is_varloop"] = true;
    EXPECT_EQ(parse(varloop).error().code, ErrorCode::Unsupported);

    auto shared = small_json();
    shared["text_config"]["n_shared_experts"] = 1;
    EXPECT_EQ(parse(shared).error().code, ErrorCode::Unsupported);

    auto other_heads = small_json();
    other_heads["text_config"]["swa_num_key_value_heads"] = 4;
    EXPECT_EQ(parse(other_heads).error().code, ErrorCode::Unsupported);

    auto gamma = small_json();
    gamma["text_config"]["use_value_norm_no_gamma"] = false;
    EXPECT_EQ(parse(gamma).error().code, ErrorCode::Unsupported);

    auto quant = small_json();
    quant["quantization_config"]["quant_algo"] = "FP8";
    EXPECT_EQ(parse(quant).error().code, ErrorCode::Unsupported);

    // transformers needs the loop on block edges and after layer 0.
    auto edge = small_json();
    edge["text_config"]["loop_config"]["core_start"] = 1;
    EXPECT_EQ(parse(edge).error().code, ErrorCode::Format);
    auto first = small_json();
    first["text_config"]["loop_config"]["core_start"] = 0;
    EXPECT_EQ(parse(first).error().code, ErrorCode::Format);

    auto bad_layer = small_json();
    bad_layer["text_config"]["local_layer_ids"] = {0, 8};
    EXPECT_EQ(parse(bad_layer).error().code, ErrorCode::Format);

    auto no_loop = small_json();
    no_loop["text_config"].erase("loop_config");
    EXPECT_EQ(parse(no_loop).error().code, ErrorCode::Format);
}

} // namespace
} // namespace macinfer::inkling2
