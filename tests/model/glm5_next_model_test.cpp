// Tests for the whole GLM-5.3-Flash text model on the CPU: runs the 23-token prompt and 5 decode
// steps and compares hc_head, final_norm, and logits against transformers 5.26.0.
#include <gtest/gtest.h>

#include <format>
#include <vector>

#include "model/glm5_next/model.hpp"
#include "model/glm5_next_fixture.hpp"

namespace macinfer::glm5_next {
namespace {

std::vector<const LayerWeights*> layer_weights(const test::SmallGlm5Next& small) {
    std::vector<const LayerWeights*> layers;
    for (const auto& store : small.layers) {
        layers.push_back(&store.weights());
    }
    return layers;
}

TEST(Glm5NextModel, SmallModelMatchesTheReference) {
    const test::SmallGlm5Next small;
    const test::Glm5NextFixture run("small_run");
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
        test::expect_close_rows(model.last_hc_head(), run.floats(at + "hc_head.out0"), hidden,
                                1e-4f, at + "hc_head");
        test::expect_close_rows(model.last_hidden(), run.floats(at + "final_norm.out0"), hidden,
                                1e-4f, at + "final_norm");
        test::expect_close_rows(*logits, run.floats(at + "logits"), vocab, 1e-4f, at + "logits");
    }
    EXPECT_EQ(model.length(), static_cast<std::int64_t>(tokens.size()));
}

TEST(Glm5NextModel, RefusesATokenOutsideTheVocabulary) {
    const test::SmallGlm5Next small;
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
} // namespace macinfer::glm5_next
