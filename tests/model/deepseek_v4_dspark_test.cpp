// Tests for the DSpark drafter on the CPU (ADR-063), against forward_spec of the reference on
// a small model with 3 DSpark stages and random weights (dspark_model.safetensors). The
// reference run in dspark_run.safetensors read a 30-token prompt, then 6 decode steps, and
// drafted a block of 5 tokens after each step. The window holds 8 positions, so the prompt
// wraps the ring.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <format>
#include <iostream>
#include <span>
#include <vector>

#include "model/deepseek_v4/dspark.hpp"
#include "model/deepseek_v4_fixture.hpp"

namespace macinfer::deepseek_v4 {
namespace {

constexpr std::size_t kPrompt = 30;
constexpr std::size_t kSteps = 6;
constexpr std::size_t kBlock = 5;
constexpr std::size_t kWidth = 3 * 256; // three target layers of hidden size 256
constexpr std::size_t kVocab = 512;

// DSPARK_ARGS of the fixture script.
DeepseekV4Config dspark_config() {
    DeepseekV4Config config = test::small_v4_config();
    config.compress_ratios = {0, 4, 8, 4, 0, 0, 0};
    config.dspark = {.stages = 3,
                     .block_size = 5,
                     .noise_token = 500,
                     .target_layers = {1, 2, 3},
                     .markov_rank = 64};
    return config;
}

class DeepseekV4SmallDspark : public ::testing::Test {
protected:
    DeepseekV4SmallDspark()
        : model_("dspark_model"), run_("dspark_run"), config_(dspark_config()),
          lookup_(lookup_in(model_.file())) {}

    // Observes the prompt positions of the run.
    void observe_prompt(DsparkDrafter& drafter) const {
        for (std::size_t p = 0; p < kPrompt; ++p) {
            const auto status = drafter.observe(std::span(hidden_).subspan(p * kWidth, kWidth),
                                                static_cast<std::int64_t>(p));
            ASSERT_TRUE(status) << status.error().describe();
        }
    }

    test::V4Fixture model_;
    test::V4Fixture run_;
    DeepseekV4Config config_;
    TensorLookup lookup_;
    std::vector<float> hidden_ = run_.floats("main_hidden"); // [36][768]
};

// The drafter's input is the mean of the hc streams of layers 1, 2 and 3.
TEST_F(DeepseekV4SmallDspark, MainHiddenIsTheMeanOfTheTargetStreams) {
    const auto streams = run_.floats("last_streams"); // [4 layers][4][256], the last position
    std::vector<float> out(kWidth);
    dspark_main_hidden(config_, streams, out);
    test::expect_close(out, std::span(hidden_).subspan((kPrompt + kSteps - 1) * kWidth, kWidth),
                       1e-6f, "main_hidden");
}

// Each step's drafts, their logits with the Markov bias, the confidence values and the
// experts that each stage picked. The drafts must be the same tokens.
TEST_F(DeepseekV4SmallDspark, MatchesTheReference) {
    auto weights = DsparkWeightStore::load(lookup_, config_);
    ASSERT_TRUE(weights) << weights.error().describe();
    auto drafter = DsparkDrafter::create(config_, weights->weights(), lookup_);
    ASSERT_TRUE(drafter) << drafter.error().describe();
    observe_prompt(*drafter);

    const auto next = run_.ints("next");
    const auto drafts = run_.ints("drafts");
    const auto logits = run_.floats("logits");
    const auto confidence = run_.floats("confidence");
    for (std::size_t step = 0; step < kSteps; ++step) {
        const std::size_t position = kPrompt + step;
        ASSERT_TRUE(drafter->observe(std::span(hidden_).subspan(position * kWidth, kWidth),
                                     static_cast<std::int64_t>(position)));
        auto draft = drafter->draft(next[step]);
        ASSERT_TRUE(draft) << draft.error().describe();
        const std::string what = std::format("step {}", step);

        const auto expected_tokens = std::span(drafts).subspan(step * kBlock, kBlock);
        EXPECT_TRUE(std::ranges::equal(draft->tokens, expected_tokens)) << what;
        const auto expected = std::span(logits).subspan(step * kBlock * kVocab, kBlock * kVocab);
        const float error = test::max_row_error(drafter->last_logits(), expected, kVocab);
        std::cout << std::format("  {}: largest logit row error {:.1e}\n", what, error);
        EXPECT_LE(error, 2e-5f) << what;
        test::expect_close(draft->confidence, std::span(confidence).subspan(step * kBlock, kBlock),
                           2e-5f, what + " confidence");
        for (int stage = 0; stage < config_.dspark.stages; ++stage) {
            const auto chosen = run_.ints(std::format("stage{}.experts", stage));
            const std::size_t per_step = kBlock * 2;
            const auto actual = std::span(draft->experts)
                                    .subspan(static_cast<std::size_t>(stage) * per_step, per_step);
            EXPECT_TRUE(
                std::ranges::equal(actual, std::span(chosen).subspan(step * per_step, per_step)))
                << what << ", stage " << stage;
        }
    }
}

// After reset() the drafter starts at position 0 and drafts the same block again.
TEST_F(DeepseekV4SmallDspark, ResetStartsAgain) {
    auto weights = DsparkWeightStore::load(lookup_, config_);
    ASSERT_TRUE(weights) << weights.error().describe();
    auto drafter = DsparkDrafter::create(config_, weights->weights(), lookup_);
    ASSERT_TRUE(drafter) << drafter.error().describe();
    const auto next = run_.ints("next");
    const auto run_once = [&] {
        observe_prompt(*drafter);
        EXPECT_TRUE(drafter->observe(std::span(hidden_).subspan(kPrompt * kWidth, kWidth),
                                     static_cast<std::int64_t>(kPrompt)));
        auto draft = drafter->draft(next[0]);
        EXPECT_TRUE(draft);
        return draft ? draft->tokens : std::vector<std::int32_t>{};
    };
    const auto first = run_once();
    drafter->reset();
    EXPECT_EQ(drafter->observed(), 0);
    EXPECT_EQ(run_once(), first);
}

TEST_F(DeepseekV4SmallDspark, RejectsWrongInput) {
    auto weights = DsparkWeightStore::load(lookup_, config_);
    ASSERT_TRUE(weights) << weights.error().describe();
    auto drafter = DsparkDrafter::create(config_, weights->weights(), lookup_);
    ASSERT_TRUE(drafter) << drafter.error().describe();
    EXPECT_FALSE(drafter->draft(1)) << "nothing observed yet";
    const auto row = std::span(hidden_).first(kWidth);
    EXPECT_FALSE(drafter->observe(row, 1)) << "position 0 comes first";
    EXPECT_FALSE(drafter->observe(row.first(256), 0)) << "one target layer only";
    EXPECT_TRUE(drafter->observe(row, 0));
    EXPECT_FALSE(drafter->observe(row, 0)) << "position 0 again";

    // A config without DSpark stages has no drafter.
    EXPECT_FALSE(DsparkWeightStore::load(lookup_, test::small_v4_config()));
}

} // namespace
} // namespace macinfer::deepseek_v4
