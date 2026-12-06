// Tests for the whole Qwen 4 model on the CPU: the fixture script's small model reads the
// prompt, then decodes 5 tokens, and each call's logits match transformers. A token outside
// the vocabulary gives an error.
#include <gtest/gtest.h>

#include <format>
#include <vector>

#include "model/qwen4/model.hpp"
#include "model/qwen4_fixture.hpp"

namespace macinfer::qwen4 {
namespace {

std::vector<const LayerWeights*> layer_weights(const test::SmallQwen4& small) {
    std::vector<const LayerWeights*> layers;
    for (const auto& store : small.layers) {
        layers.push_back(&store.weights());
    }
    return layers;
}

TEST(Qwen4Model, SmallModelMatchesTheReference) {
    const test::SmallQwen4 small;
    const test::Qwen4Fixture run("small_run");
    Model model(small.config, small.model->weights(), layer_weights(small));
    const auto tokens = run.ints("tokens");
    const auto vocab = static_cast<std::size_t>(small.config.vocab_size);
    const auto hidden = static_cast<std::size_t>(small.config.hidden_size);

    const std::size_t prompt = tokens.size() - 5;
    std::size_t first = 0;
    for (int step = 0; step < 6; ++step) {
        const std::size_t count = step == 0 ? prompt : 1;
        auto logits = model.forward(std::span(tokens).subspan(first, count));
        ASSERT_TRUE(logits) << logits.error().describe();
        first += count;
        const std::string at = std::format("s{}.", step);
        test::expect_close_rows(model.last_mix(), run.floats(at + "final_mix.out0"), hidden, 1e-4f,
                                at + "final_mix");
        test::expect_close_rows(*logits, run.floats(at + "logits"), vocab, 1e-4f, at + "logits");
    }
    EXPECT_EQ(model.length(), static_cast<std::int64_t>(tokens.size()));
}

TEST(Qwen4Model, RefusesATokenOutsideTheVocabulary) {
    const test::SmallQwen4 small;
    Model model(small.config, small.model->weights(), layer_weights(small));
    const std::vector<std::int32_t> tokens{3, small.config.vocab_size};
    auto logits = model.forward(tokens);
    ASSERT_FALSE(logits);
    EXPECT_EQ(logits.error().code, ErrorCode::InvalidArgument);
    EXPECT_EQ(model.length(), 0);
    const std::vector<std::int32_t> negative{-1};
    EXPECT_FALSE(model.forward(negative));
}

} // namespace
} // namespace macinfer::qwen4
