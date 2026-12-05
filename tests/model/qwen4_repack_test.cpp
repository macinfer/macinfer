// Tests for the repack of Qwen 4: on the small 8-layer model, the repack and its byte check,
// the record layout, and the whole model run from the repack. The repack only moves bytes,
// so the model gives the same logits from the repack as from the checkpoint, bit for bit.
#include <gtest/gtest.h>

#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "core/file_io.hpp"
#include "core/safetensors.hpp"
#include "experts/expert_file.hpp"
#include "experts/repack.hpp"
#include "model/qwen4/model.hpp"
#include "model/qwen4/weights.hpp"
#include "model/qwen4_fixture.hpp"
#include "server/model_folders.hpp"
#include "test_support.hpp"

namespace macinfer::qwen4 {
namespace {

struct LoadedModel {
    std::vector<LayerWeightStore> layers;
    std::optional<ModelWeightStore> model;
};

LoadedModel load_model(const TensorLookup& lookup, const Qwen4Config& config,
                       const RepackedExperts* experts = nullptr) {
    LoadedModel loaded;
    for (int layer = 0; layer < config.num_layers; ++layer) {
        auto store = LayerWeightStore::load(lookup, config, layer, nullptr, experts);
        if (!store) {
            ADD_FAILURE() << "layer " << layer << ": " << store.error().describe();
            return loaded;
        }
        loaded.layers.push_back(std::move(*store));
    }
    auto model = ModelWeightStore::load(lookup, config);
    if (!model) {
        ADD_FAILURE() << model.error().describe();
        return loaded;
    }
    loaded.model.emplace(std::move(*model));
    return loaded;
}

// The logits of every call of the fixture's run: the prompt, then one call per token.
std::vector<float> run_model(const Qwen4Config& config, const LoadedModel& loaded,
                             std::span<const std::int32_t> tokens) {
    if (!loaded.model) {
        return {};
    }
    std::vector<const LayerWeights*> layers;
    for (const auto& store : loaded.layers) {
        layers.push_back(&store.weights());
    }
    Model model(config, loaded.model->weights(), layers);
    const std::size_t prompt = tokens.size() - 5;
    std::vector<float> logits;
    for (std::size_t first = 0; first < tokens.size();) {
        const std::size_t count = first == 0 ? prompt : 1;
        auto step = model.forward(tokens.subspan(first, count));
        if (!step) {
            ADD_FAILURE() << step.error().describe();
            return {};
        }
        logits.insert(logits.end(), step->begin(), step->end());
        first += count;
    }
    return logits;
}

TEST(Qwen4Repack, SmallModelRunsTheSameFromTheRepack) {
    const auto config = test::small_qwen4_config();
    test::TempDir dir;
    const auto source = dir / "checkpoint";
    std::filesystem::create_directories(source);
    std::filesystem::copy_file(test::fixture("qwen4/small_model.safetensors"),
                               source / "model.safetensors");
    auto checkpoint = Checkpoint::open(source);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    const auto spec = repack_spec(config);
    const auto out = dir / "macinfer";
    ASSERT_TRUE(write_ngram_table(*checkpoint, out));
    auto stats = experts::repack(*checkpoint, spec, out);
    ASSERT_TRUE(stats) << stats.error().describe();
    ASSERT_TRUE(experts::verify_repack(*checkpoint, spec, out));
    ASSERT_TRUE(verify_ngram_table(*checkpoint, out));
    EXPECT_TRUE(experts::is_repacked(out));

    auto index = experts::read_expert_index(out / "experts.json");
    ASSERT_TRUE(index) << index.error().describe();
    ASSERT_EQ(index->layers.size(), 8U);
    EXPECT_EQ(index->layers[0].num_experts, 8);
    EXPECT_EQ(index->layers[0].parts.size(), kExpertParts.size());
    // The dense tensors go into fixed.safetensors, the n-gram table into its own file, and
    // the experts into neither.
    const std::string shard =
        std::string(kTextPrefix) + "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    auto fixed = SafetensorsFile::open(out / "fixed.safetensors");
    ASSERT_TRUE(fixed) << fixed.error().describe();
    auto ngram = SafetensorsFile::open(out / kNgramFile);
    ASSERT_TRUE(ngram) << ngram.error().describe();
    EXPECT_EQ(fixed->find(shard), nullptr);
    EXPECT_NE(ngram->find(shard), nullptr);
    EXPECT_NE(fixed->find(std::string(kTextPrefix) + "layers.1.ple.key_proj.weight"), nullptr);
    EXPECT_EQ(fixed->find(std::string(kTextPrefix) + "layers.0.mlp.experts.0.up_proj.weight"),
              nullptr);

    auto repacked = RepackedExperts::open(out, config);
    ASSERT_TRUE(repacked) << repacked.error().describe();
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    const auto from_checkpoint = load_model(lookup_in(*checkpoint), config);
    const auto from_repack = load_model(repack_lookup(*fixed, *ngram), config, &*repacked);
    EXPECT_EQ(run_model(config, from_checkpoint, tokens), run_model(config, from_repack, tokens));

    // RepackedExperts finds a layer by its place in experts.json, so a list out of order is
    // an error, not the experts of another layer.
    auto text = read_text_file(out / "experts.json");
    ASSERT_TRUE(text) << text.error().describe();
    auto json = nlohmann::json::parse(*text);
    std::swap(json["layers"][0], json["layers"][1]);
    test::write_file(out / "experts.json", json.dump());
    EXPECT_FALSE(RepackedExperts::open(out, config));
}

} // namespace
} // namespace macinfer::qwen4
