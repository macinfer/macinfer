// Tests for the repack of GLM-5.3-Flash: on the small 6-layer model (2 dense layers + 4 MoE
// layers), the repack and its byte check, exclusion of vision and MTP extra-layer tensors, dense
// layers staying in fixed.safetensors, and the whole model run from the repack bit for bit.
#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "core/file_io.hpp"
#include "core/safetensors.hpp"
#include "experts/expert_file.hpp"
#include "experts/repack.hpp"
#include "model/glm5_next/model.hpp"
#include "model/glm5_next/weights.hpp"
#include "model/glm5_next_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::glm5_next {
namespace {

struct LoadedModel {
    std::vector<LayerWeightStore> layers;
    std::optional<ModelWeightStore> model;
};

LoadedModel load_model(const TensorLookup& lookup, const Glm5NextConfig& config,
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

std::vector<float> run_model(const Glm5NextConfig& config, const LoadedModel& loaded,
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

TEST(Glm5NextRepack, SmallModelRunsTheSameFromTheRepack) {
    const auto config = test::small_glm5_next_config();
    test::TempDir dir;
    const auto source = dir / "checkpoint";
    std::filesystem::create_directories(source);

    // Copy small_model.safetensors and add one vision tensor and one MTP extra layer (layer 6,
    // past num_layers = 6) so the repack proves both stay out of fixed.safetensors and experts.bin.
    auto base = SafetensorsFile::open(test::fixture("glm5_next/small_model.safetensors"));
    ASSERT_TRUE(base) << base.error().describe();
    std::vector<TensorSource> sources;
    for (const TensorInfo& info : base->tensors()) {
        sources.push_back(tensor_from_file(info.name, *base, info));
    }
    const std::vector<std::byte> dummy(16, std::byte{0x2a});
    sources.push_back(
        tensor_from_bytes("model.visual.patch_embed.weight", DType::BF16, {4, 2}, dummy));
    sources.push_back(tensor_from_bytes(std::string(kTextPrefix) + "layers.6.mlp.gate_proj.weight",
                                        DType::BF16, {4, 2}, dummy));
    ASSERT_TRUE(write_safetensors(source / "model.safetensors", sources));

    auto checkpoint = Checkpoint::open(source);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    const auto spec = repack_spec(config);
    ASSERT_EQ(spec.expert_layers, (std::vector<int>{2, 3, 4, 5}));
    const auto out = dir / "macinfer";
    auto stats = experts::repack(*checkpoint, spec, out);
    ASSERT_TRUE(stats) << stats.error().describe();
    EXPECT_EQ(stats->left_out_tensors, 2U);
    ASSERT_TRUE(experts::verify_repack(*checkpoint, spec, out));
    EXPECT_TRUE(experts::is_repacked(out));

    auto index = experts::read_expert_index(out / "experts.json");
    ASSERT_TRUE(index) << index.error().describe();
    ASSERT_EQ(index->layers.size(), 4U);
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(index->layers[i].layer, static_cast<int>(i + 2));
        EXPECT_EQ(index->layers[i].num_experts, config.num_experts);
        EXPECT_EQ(index->layers[i].parts.size(), kExpertParts.size());
    }

    auto fixed = SafetensorsFile::open(out / "fixed.safetensors");
    ASSERT_TRUE(fixed) << fixed.error().describe();
    // Dense layers (0 and 1) stay in fixed.safetensors; routed experts (layers 2 to 5), vision,
    // and MTP extra layer (layer 6) do not.
    EXPECT_NE(fixed->find(std::string(kTextPrefix) + "layers.0.mlp.gate_proj.weight"), nullptr);
    EXPECT_NE(fixed->find(std::string(kTextPrefix) + "layers.1.mlp.down_proj.weight"), nullptr);
    EXPECT_NE(
        fixed->find(std::string(kTextPrefix) + "layers.2.mlp.shared_experts.gate_proj.weight"),
        nullptr);
    EXPECT_EQ(fixed->find(std::string(kTextPrefix) + "layers.2.mlp.experts.0.gate_proj.weight"),
              nullptr);
    EXPECT_EQ(fixed->find("model.visual.patch_embed.weight"), nullptr);
    EXPECT_EQ(fixed->find(std::string(kTextPrefix) + "layers.6.mlp.gate_proj.weight"), nullptr);

    auto repacked = RepackedExperts::open(out, config);
    ASSERT_TRUE(repacked) << repacked.error().describe();
    EXPECT_EQ(repacked->expert_layer_index(0), -1);
    EXPECT_EQ(repacked->expert_layer_index(1), -1);
    EXPECT_EQ(repacked->expert_layer_index(2), 0);
    EXPECT_EQ(repacked->expert_layer_index(5), 3);

    const test::Glm5NextFixture run("small_run");
    const auto tokens = run.ints("tokens");
    const auto from_checkpoint = load_model(lookup_in(*checkpoint), config);
    const auto from_repack = load_model(lookup_in(*fixed), config, &*repacked);
    EXPECT_EQ(run_model(config, from_checkpoint, tokens), run_model(config, from_repack, tokens));

    // RepackedExperts checks the exact MoE layer order in experts.json.
    auto text = read_text_file(out / "experts.json");
    ASSERT_TRUE(text) << text.error().describe();
    auto json = nlohmann::json::parse(*text);
    std::swap(json["layers"][0], json["layers"][1]);
    ASSERT_TRUE(write_text_file(out / "experts.json", json.dump()));
    EXPECT_FALSE(RepackedExperts::open(out, config));
}

} // namespace
} // namespace macinfer::glm5_next
