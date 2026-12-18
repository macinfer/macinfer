// Repack, verify_repack, leave_out, and repacked CPU parity tests for Mistral 5.
#include <gtest/gtest.h>

#include <filesystem>
#include <vector>

#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "model/mistral5/model.hpp"
#include "model/mistral5/weights.hpp"
#include "model/mistral5_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::mistral5 {
namespace {

TEST(Mistral5RepackTest, RepacksVerifiesLeavesOutAndMatchesCpu) {
    const auto f = test::load_fixture();
    macinfer::test::TempDir src;
    std::filesystem::copy_file(test::fixture_dir() / "small_params.json", src / "params.json");
    std::filesystem::copy_file(test::fixture_dir() / "small_model.safetensors",
                               src / "consolidated-00001-of-00001.safetensors");

    auto checkpoint = Checkpoint::open(src.path());
    ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().describe();

    const experts::RepackSpec spec = repack_spec(f.config);
    EXPECT_EQ(spec.expert_layers, (std::vector<int>{4, 6}));

    macinfer::test::TempDir out;
    auto stats = experts::repack(*checkpoint, spec, out.path());
    ASSERT_TRUE(stats.has_value()) << stats.error().describe();
    // Dummy vision_encoder.ln_pre.weight, mtp_norm.weight, and layers.0.attention.wq.qscale_weight.
    EXPECT_EQ(stats->left_out_tensors, 3u);
    EXPECT_GT(stats->expert_bytes, 0u);
    EXPECT_GT(stats->fixed_bytes, 0u);

    auto verified = experts::verify_repack(*checkpoint, spec, out.path());
    ASSERT_TRUE(verified.has_value()) << verified.error().describe();
    EXPECT_TRUE(experts::is_repacked(out.path()));

    // Fixed safetensors must not hold routed experts or left-out tensors.
    auto fixed = SafetensorsFile::open(out / "fixed.safetensors");
    ASSERT_TRUE(fixed.has_value()) << fixed.error().describe();
    EXPECT_EQ(fixed->find("vision_encoder.ln_pre.weight"), nullptr);
    EXPECT_EQ(fixed->find("mtp_norm.weight"), nullptr);
    EXPECT_EQ(fixed->find("layers.0.attention.wq.qscale_weight"), nullptr);
    EXPECT_EQ(fixed->find("layers.4.experts.0.w1.weight"), nullptr);
    EXPECT_NE(fixed->find("layers.1.ffn.ffn.w1.weight"), nullptr);

    // Run the full model from the repacked files and verify exact parity with reference logits.
    auto repacked_experts = RepackedExperts::open(out.path(), f.config);
    ASSERT_TRUE(repacked_experts.has_value()) << repacked_experts.error().describe();
    EXPECT_EQ(repacked_experts->expert_layer_index(1), -1);
    EXPECT_EQ(repacked_experts->expert_layer_index(4), 0);
    EXPECT_EQ(repacked_experts->expert_layer_index(6), 1);

    const auto lookup = lookup_in(*fixed);
    auto mw = ModelWeightStore::load(lookup, f.config);
    ASSERT_TRUE(mw.has_value()) << mw.error().describe();

    std::vector<BlockWeightStore> stores;
    std::vector<const BlockWeights*> ptrs;
    for (int b = 0; b < f.config.num_blocks; ++b) {
        auto bw = BlockWeightStore::load(lookup, f.config, b, nullptr, &*repacked_experts);
        ASSERT_TRUE(bw.has_value()) << bw.error().describe();
        stores.push_back(std::move(*bw));
    }
    for (const auto& s : stores) {
        ptrs.push_back(&s.weights());
    }

    const auto prompt_ids = f.run_i32("prompt_ids");
    const auto ref_prompt_logits = f.run_f32("prompt_logits");
    Model model(f.config, mw->weights(), ptrs);
    auto logits = model.forward(prompt_ids);
    ASSERT_TRUE(logits.has_value()) << logits.error().describe();
    EXPECT_LT(test::max_abs_diff(*logits, ref_prompt_logits), 5e-5f);
}

} // namespace
} // namespace macinfer::mistral5
