// Full-model CPU reference tests for Gemma 4 against Gemma4ForCausalLM of transformers v5.24.1
// (ADR-099): a 12-token prompt followed by 5 decode steps, checking final hidden states,
// logits (with tied embeddings and final logit softcapping), and argmax token agreement.
#include <gtest/gtest.h>

#include <algorithm>
#include <format>
#include <iostream>
#include <vector>

#include "model/gemma4/model.hpp"
#include "model/gemma4_fixture.hpp"

namespace macinfer::gemma4 {
namespace {

constexpr std::size_t kPrompt = 12;
constexpr int kSteps = 5;
constexpr float kTolerance = 1e-4f;

std::size_t argmax_row(std::span<const float> row) {
    return static_cast<std::size_t>(std::distance(row.begin(), std::ranges::max_element(row)));
}

TEST(Gemma4Model, PromptAndDecodeMatchTransformers) {
    const test::SmallGemma4 small;
    const test::Gemma4Fixture run("small_run");
    std::vector<const LayerWeights*> layers;
    layers.reserve(small.layers.size());
    for (const auto& store : small.layers) {
        layers.push_back(&store.weights());
    }
    Model model(small.config, small.model->weights(), layers);

    const auto tokens = run.ints("tokens");
    const auto hidden = static_cast<std::size_t>(small.config.hidden_size);
    const auto vocab = static_cast<std::size_t>(small.config.vocab_size);

    std::size_t first = 0;
    for (int step = 0; step <= kSteps; ++step) {
        const std::size_t count = step == 0 ? kPrompt : 1;
        const auto logits = model.forward(std::span(tokens).subspan(first, count));
        const std::string what = std::format("step {}", step);
        const auto ref_final = run.floats(std::format("s{}.final", step));
        const auto ref_logits = run.floats(std::format("s{}.logits", step));

        ASSERT_EQ(logits.size(), count * vocab) << what;
        test::expect_close_rows(model.last_hidden(), ref_final, hidden, kTolerance,
                                what + " final norm");
        test::expect_close_rows(logits, ref_logits, vocab, kTolerance, what + " logits");

        for (std::size_t t = 0; t < count; ++t) {
            const auto got_top = argmax_row(std::span(logits).subspan(t * vocab, vocab));
            const auto ref_top = argmax_row(std::span(ref_logits).subspan(t * vocab, vocab));
            EXPECT_EQ(got_top, ref_top) << what << " token " << t;
        }
        std::cout << what << ": final "
                  << test::max_row_error(model.last_hidden(), ref_final, hidden) << ", logits "
                  << test::max_row_error(logits, ref_logits, vocab) << "\n";
        first += count;
    }
    EXPECT_EQ(model.length(), static_cast<long>(kPrompt + kSteps));
}

} // namespace
} // namespace macinfer::gemma4
