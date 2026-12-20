// Unit tests for Mistral 5 configuration parsing (Nano and Flash params.json).
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <string>

#include "core/file_io.hpp"
#include "model/mistral5/config.hpp"
#include "model/mistral5_fixture.hpp"

namespace macinfer::mistral5 {
namespace {

TEST(Mistral5ConfigTest, ParsesSmallFixture) {
    const auto path = test::fixture_dir() / "small_params.json";
    auto cfg = Mistral5Config::load(path);
    ASSERT_TRUE(cfg.has_value()) << cfg.error().describe();

    EXPECT_EQ(cfg->hidden_size, 64);
    EXPECT_EQ(cfg->num_sublayers, 8);
    EXPECT_EQ(cfg->num_blocks, 5);
    EXPECT_EQ(cfg->num_gdp_blocks(), 4);
    EXPECT_EQ(cfg->num_attn_blocks(), 1);
    EXPECT_EQ(cfg->num_moe_blocks(), 2);
    EXPECT_EQ(cfg->moe_sublayers(), (std::vector<int>{3, 5}));
    EXPECT_EQ(cfg->router_bias_space, RouterBiasSpace::Score);
    EXPECT_FALSE(cfg->gdp_decay_lower_bound.has_value());

    // Block 0: M(0) + -(1)
    EXPECT_EQ(cfg->blocks[0].mixer, MixerKind::Gdp);
    EXPECT_EQ(cfg->blocks[0].ffn, FfnKind::Dense);
    EXPECT_EQ(cfg->blocks[0].mixer_sublayer, 0);
    EXPECT_EQ(cfg->blocks[0].ffn_sublayer, 1);

    // Block 1: M(2) standalone
    EXPECT_EQ(cfg->blocks[1].mixer, MixerKind::Gdp);
    EXPECT_EQ(cfg->blocks[1].ffn, FfnKind::None);
    EXPECT_EQ(cfg->blocks[1].ffn_sublayer, -1);

    // Block 2: *(3) + E(4) fused into checkpoint namespace layers.3.*
    EXPECT_EQ(cfg->blocks[2].mixer, MixerKind::SparseMqa);
    EXPECT_EQ(cfg->blocks[2].ffn, FfnKind::Moe);
    EXPECT_TRUE(cfg->blocks[2].has_indexer);
    EXPECT_EQ(cfg->blocks[2].mixer_sublayer, 3);
    EXPECT_EQ(cfg->blocks[2].ffn_sublayer, 3);
    EXPECT_EQ(cfg->blocks[2].moe_index, 0);
}

TEST(Mistral5ConfigTest, ParsesReleaseNanoAndFlashShapes) {
    const auto text = read_text_file(test::fixture_dir() / "small_params.json");
    ASSERT_TRUE(text.has_value());
    auto root = nlohmann::json::parse(*text);

    // Flash style: 92 sublayers, logit bias space, decay lower bound -20.0.
    const std::string flash_pat =
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-"
        "M-";
    std::string sharing;
    for (std::size_t i = 0; i < flash_pat.size(); ++i) {
        if (i > 0) {
            sharing += ',';
        }
        sharing += (flash_pat[i] == '*') ? "full" : "off";
    }
    root["dim"] = 5632;
    root["n_layers"] = static_cast<int>(flash_pat.size());
    root["head_dim"] = 256;
    root["hidden_dim"] = 22528;
    root["n_heads"] = 32;
    root["n_kv_heads"] = 1;
    root["vocab_size"] = 262144;
    root["max_position_embeddings"] = 1048576;
    root["hybrid_layer_pattern"] = flash_pat;
    root["dsa"]["sharing"] = sharing;
    root["dsa"]["n_heads"] = 8;
    root["dsa"]["head_dim"] = 128;
    root["dsa"]["topk"] = 2048;
    root["gdp"]["n_qk_heads"] = 40;
    root["gdp"]["n_v_heads"] = 40;
    root["gdp"]["qk_head_dim"] = 128;
    root["gdp"]["v_head_dim"] = 64;
    root["gdp"]["decay"]["lower_bound"] = -20.0;
    root["moe"]["num_experts"] = 512;
    root["moe"]["num_experts_per_tok"] = 10;
    root["moe"]["expert_hidden_dim"] = 7168;
    root["moe"]["expert_latent_dim"] = 1536;
    root["moe"]["router_bias_space"] = "logit";

    const std::string dumped = root.dump();
    EXPECT_TRUE(Mistral5Config::is_mistral5_json(dumped));
    auto cfg = Mistral5Config::parse(dumped);
    ASSERT_TRUE(cfg.has_value()) << cfg.error().describe();
    EXPECT_EQ(cfg->num_sublayers, 92);
    EXPECT_EQ(cfg->num_blocks, 52);
    EXPECT_EQ(cfg->num_gdp_blocks(), 40);
    EXPECT_EQ(cfg->num_attn_blocks(), 12);
    EXPECT_EQ(cfg->num_moe_blocks(), 36);
    EXPECT_EQ(cfg->router_bias_space, RouterBiasSpace::Logit);
    ASSERT_TRUE(cfg->gdp_decay_lower_bound.has_value());
    EXPECT_FLOAT_EQ(*cfg->gdp_decay_lower_bound, -20.0f);
}

TEST(Mistral5ConfigTest, RejectsUnsupportedFields) {
    const auto text = read_text_file(test::fixture_dir() / "small_params.json");
    ASSERT_TRUE(text.has_value());

    {
        auto root = nlohmann::json::parse(*text);
        root["n_kv_heads"] = 2;
        EXPECT_FALSE(Mistral5Config::parse(root.dump()).has_value());
    }
    {
        auto root = nlohmann::json::parse(*text);
        root["converted"]["PackMxfp4RoutedExperts"] = false;
        EXPECT_FALSE(Mistral5Config::parse(root.dump()).has_value());
    }
    {
        auto root = nlohmann::json::parse(*text);
        root["hybrid_layer_pattern"] = "M--M*EME";
        EXPECT_FALSE(Mistral5Config::parse(root.dump()).has_value());
    }
}

} // namespace
} // namespace macinfer::mistral5
