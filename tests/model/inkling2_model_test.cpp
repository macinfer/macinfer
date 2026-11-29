// Tests for the whole Inkling-2-Mini model on the CPU, against Inkling2LoopForCausalLM of
// transformers on the fixture script's small model: a 20-token prompt, then 5 decode steps.
// The model test covers what the layer test does not: the embedding, the block sums, the
// loop passes with their messages, the last block mix and the output head.
#include <gtest/gtest.h>

#include <format>
#include <iostream>
#include <vector>

#include "model/inkling2/model.hpp"
#include "model/inkling2_fixture.hpp"
#include "model/inkling2_small_model.hpp"

namespace macinfer::inkling2 {
namespace {

constexpr std::size_t kPrompt = 20;
constexpr int kSteps = 5;
// Each layer run matches the reference within 1e-5 (inkling2_layer_test.cpp). Over the 16
// layer runs, float32 noise grows. We moved the reference's embeddings by float32 noise
// (1 + 2^-23 n). Then the reference moved from itself by up to 6.6e-5 in the last block mix
// and 1.15e-4 in the logits, relative to the largest value of a row. The port stays within
// 4.9e-5 and 7.9e-5.
constexpr float kTolerance = 1.5e-4f;

TEST(Inkling2Model, PromptAndDecodeMatchTheReference) {
    test::SmallInkling2 small;
    const test::Inkling2Fixture run("small_run");
    std::vector<const LayerWeights*> layers;
    for (const auto& store : small.layers) {
        layers.push_back(&store.weights());
    }
    Model model(small.config, small.model->weights(), layers);
    const auto tokens = run.ints("tokens");
    const auto hidden = static_cast<std::size_t>(small.config.hidden_size);
    const auto vocab = static_cast<std::size_t>(small.config.unpadded_vocab_size);

    std::size_t first = 0;
    for (int step = 0; step <= kSteps; ++step) {
        const std::size_t count = step == 0 ? kPrompt : 1;
        const auto logits = model.forward(std::span(tokens).subspan(first, count));
        const std::string what = std::format("step {}", step);
        ASSERT_EQ(logits.size(), count * vocab) << what;
        test::expect_close_rows(model.last_mix(), run.floats(std::format("s{}.final", step)),
                                hidden, kTolerance, what + " last block mix");
        EXPECT_LE(test::max_row_error(logits, run.floats(std::format("s{}.logits", step)), vocab),
                  kTolerance)
            << what;
        EXPECT_EQ(model.last_mix().size(), count * hidden);
        std::cout << what << ": last mix "
                  << test::max_row_error(model.last_mix(),
                                         run.floats(std::format("s{}.final", step)), hidden)
                  << ", logits "
                  << test::max_row_error(logits, run.floats(std::format("s{}.logits", step)), vocab)
                  << "\n";
        first += count;
    }
    EXPECT_EQ(model.length(), static_cast<long>(kPrompt + kSteps));
}

} // namespace
} // namespace macinfer::inkling2
