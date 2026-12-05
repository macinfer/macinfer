// A smoke test of the whole Qwen4-35B-A3B model on the CPU, from its repack: short prompts
// with one clear next token. It runs the real FP8 weights through every part (the DeltaNet
// and sparse attention layers, the n-gram table and the experts), so a wrong format or a
// wrong part shows up as a wrong token. The layer tests check the math against
// transformers; this test checks the real weights.
//
// It needs the repack in models/qwen4-35b-a3b-fp8/macinfer (macinfer-repack), and it runs
// in the release build only: a debug build takes too long.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

#include "core/safetensors.hpp"
#include "model/qwen4/model.hpp"
#include "model/qwen4/weights.hpp"
#include "test_support.hpp"

namespace macinfer::qwen4 {
namespace {

// The token ids come from the release's tokenizer-compat/tokenizer.json.
struct Case {
    std::vector<std::int32_t> prompt;
    std::int32_t next;
};

TEST(Qwen4RealModel, PredictsTheObviousNextToken) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build: "
                    "ctest --preset release -R Qwen4RealModel";
#endif
    const auto dir = test::model_dir("qwen4-35b-a3b-fp8");
    const auto repack = dir / "macinfer";
    if (!std::filesystem::exists(dir / "config.json") || !experts::is_repacked(repack) ||
        !std::filesystem::exists(repack / kNgramFile)) {
        GTEST_SKIP() << "needs the repack in " << repack << "; run macinfer-repack " << dir;
    }
    auto config = Qwen4Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto fixed = SafetensorsFile::open(repack / "fixed.safetensors");
    ASSERT_TRUE(fixed) << fixed.error().describe();
    auto ngram = SafetensorsFile::open(repack / kNgramFile);
    ASSERT_TRUE(ngram) << ngram.error().describe();
    auto experts = RepackedExperts::open(repack, *config);
    ASSERT_TRUE(experts) << experts.error().describe();
    // The large tensors stay in the mapped files: only the pages that a token reads come in.
    FileMaps maps;
    const auto lookup = repack_lookup(*fixed, *ngram);
    std::vector<LayerWeightStore> layers;
    for (int layer = 0; layer < config->num_layers; ++layer) {
        auto store = LayerWeightStore::load(lookup, *config, layer, &maps, &*experts);
        ASSERT_TRUE(store) << "layer " << layer << ": " << store.error().describe();
        layers.push_back(std::move(*store));
    }
    auto model_weights = ModelWeightStore::load(lookup, *config, &maps);
    ASSERT_TRUE(model_weights) << model_weights.error().describe();
    std::vector<const LayerWeights*> pointers;
    for (const auto& store : layers) {
        pointers.push_back(&store.weights());
    }

    const Case cases[] = {
        {{760, 6511, 314, 9338, 369}, 11751},                                    // France, Paris
        {{760, 6511, 314, 14898, 369}, 21047},                                   // Italy, Rome
        {{16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11, 220}, 21}, // 1, ..., 5, 6
    };
    for (const Case& c : cases) {
        Model model(*config, model_weights->weights(), pointers);
        auto logits = model.forward(c.prompt);
        ASSERT_TRUE(logits) << logits.error().describe();
        const auto vocab = static_cast<std::size_t>(config->vocab_size);
        const auto last = std::span(*logits).last(vocab);
        const auto best = std::max_element(last.begin(), last.end()) - last.begin();
        EXPECT_EQ(best, c.next) << "prompt of " << c.prompt.size() << " tokens";
    }
}

} // namespace
} // namespace macinfer::qwen4
