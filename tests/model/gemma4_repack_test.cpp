// Repack tests for Gemma 4 (model/gemma4/weights.hpp; ADR-099).
// Repacks the synthetic small_model.safetensors, verifies byte-for-byte parity via
// verify_repack, and runs gemma4::Model from the repacked experts.bin + fixed.safetensors
// to confirm bit-identical logits against loading directly from the checkpoint.
#include <gtest/gtest.h>

#include <filesystem>
#include <vector>

#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "model/gemma4/model.hpp"
#include "model/gemma4/weights.hpp"
#include "model/gemma4_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::gemma4 {
namespace {

TEST(Gemma4Repack, RepackVerifyAndRunGivesIdenticalLogits) {
    test::TempDir dir;
    const auto model_dir = dir / "model";
    const auto out_dir = dir / "macinfer";
    std::filesystem::create_directories(model_dir);
    std::filesystem::copy_file(test::fixture("gemma4/small_config.json"),
                               model_dir / "config.json");
    std::filesystem::copy_file(test::fixture("gemma4/small_model.safetensors"),
                               model_dir / "model.safetensors");

    const auto config = Gemma4Config::load(model_dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    const auto ckpt = Checkpoint::open(model_dir);
    ASSERT_TRUE(ckpt) << ckpt.error().describe();

    const auto spec = repack_spec(*config);
    const auto stats = experts::repack(*ckpt, spec, out_dir);
    ASSERT_TRUE(stats) << stats.error().describe();
    EXPECT_TRUE(experts::is_repacked(out_dir));
    EXPECT_EQ(stats->left_out_tensors, 0u);

    const auto verified = experts::verify_repack(*ckpt, spec, out_dir);
    ASSERT_TRUE(verified) << verified.error().describe();

    // Load from repack and run the same prompt as small_run.safetensors.
    auto repacked = RepackedExperts::open(out_dir, *config);
    ASSERT_TRUE(repacked) << repacked.error().describe();
    auto fixed = SafetensorsFile::open(out_dir / "fixed.safetensors");
    ASSERT_TRUE(fixed) << fixed.error().describe();
    FileMaps maps;
    const TensorLookup fixed_lookup = lookup_in(*fixed);
    auto model_store = ModelWeightStore::load(fixed_lookup, *config, &maps);
    ASSERT_TRUE(model_store) << model_store.error().describe();
    std::vector<LayerWeightStore> layer_stores;
    std::vector<const LayerWeights*> layer_ptrs;
    for (int i = 0; i < config->num_layers; ++i) {
        auto l = LayerWeightStore::load(fixed_lookup, *config, i, &maps, &(*repacked));
        ASSERT_TRUE(l) << l.error().describe();
        layer_stores.push_back(std::move(*l));
    }
    for (const auto& l : layer_stores) {
        layer_ptrs.push_back(&l.weights());
    }
    Model repacked_model(*config, model_store->weights(), layer_ptrs);

    // Compare bit-for-bit against direct checkpoint load.
    const test::SmallGemma4 direct;
    std::vector<const LayerWeights*> direct_ptrs;
    for (const auto& l : direct.layers) {
        direct_ptrs.push_back(&l.weights());
    }
    Model direct_model(direct.config, direct.model->weights(), direct_ptrs);

    const test::Gemma4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    const auto got = repacked_model.forward(tokens);
    const auto want = direct_model.forward(tokens);
    EXPECT_EQ(got, want);
}

} // namespace
} // namespace macinfer::gemma4
