// Tests for the whole DeepSeek-V4 model on the CPU, against Transformer.forward of the
// reference on the small 4-layer model with random weights (small_model.safetensors). The
// reference run in small_run.safetensors read a 30-token prompt, then 6 decode steps, and
// kept the last token's logits of each pass.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <vector>

#include "model/deepseek_v4/model.hpp"
#include "model/deepseek_v4_fixture.hpp"

namespace macinfer::deepseek_v4 {
namespace {

constexpr std::size_t kPrompt = 30;

// The logits of each pass: the prompt, then one pass per decode step.
std::vector<float> run_model(Model& model, std::span<const std::int32_t> ids) {
    const auto vocab = static_cast<std::size_t>(model.config().vocab_size);
    std::vector<float> logits;
    std::vector<float> pass(vocab);
    for (std::size_t first = 0; first < ids.size();) {
        const std::size_t count = first == 0 ? kPrompt : 1;
        const auto status =
            model.forward(ids.subspan(first, count), static_cast<std::int64_t>(first), pass);
        EXPECT_TRUE(status) << status.error().describe();
        logits.insert(logits.end(), pass.begin(), pass.end());
        first += count;
    }
    return logits;
}

std::size_t argmax(std::span<const float> values) {
    return static_cast<std::size_t>(std::max_element(values.begin(), values.end()) -
                                    values.begin());
}

class DeepseekV4SmallWholeModel : public ::testing::Test {
protected:
    DeepseekV4SmallWholeModel()
        : model_("small_model"), run_("small_run"), config_(test::small_v4_config()),
          lookup_(lookup_in(model_.file())) {}

    test::V4Fixture model_;
    test::V4Fixture run_;
    DeepseekV4Config config_;
    TensorLookup lookup_;
};

// The logits of every pass, and the last token's streams after each layer of the prompt
// pass. The streams of the random model grow to about 500, so both comparisons are
// relative to the largest value of a row, as in the layer tests.
TEST_F(DeepseekV4SmallWholeModel, MatchesTheReference) {
    auto model = Model::load(lookup_, config_);
    ASSERT_TRUE(model) << model.error().describe();
    const auto ids = run_.ints("ids");
    const auto vocab = static_cast<std::size_t>(config_.vocab_size);
    const std::size_t stream = 4 * 256;

    // The prompt pass alone, to see the streams after each layer.
    std::vector<float> logits(vocab);
    ASSERT_TRUE(model->forward(std::span(ids).first(kPrompt), 0, logits));
    for (int layer = 0; layer < config_.num_layers; ++layer) {
        const auto expected = run_.floats(std::format("layer{}.out", layer));
        const auto actual =
            model->last_token_streams().subspan(static_cast<std::size_t>(layer) * stream, stream);
        const float error = test::max_row_error(
            actual, std::span(expected).subspan((kPrompt - 1) * stream, stream), stream);
        std::cout << std::format("  after layer {}: largest row error {:.1e}\n", layer, error);
        EXPECT_LE(error, 5e-6f) << "after layer " << layer;
    }

    auto again = Model::load(lookup_, config_);
    ASSERT_TRUE(again);
    const auto all = run_model(*again, ids);
    const auto expected = run_.floats("logits");
    ASSERT_EQ(all.size(), expected.size());
    EXPECT_EQ(std::vector(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(vocab)), logits)
        << "the same prompt pass gives the same logits";
    const float error = test::max_row_error(all, expected, vocab);
    std::cout << std::format("  logits: largest row error {:.1e}\n", error);
    EXPECT_LE(error, 5e-6f);
    for (std::size_t pass = 0; pass < expected.size() / vocab; ++pass) {
        const auto row = [&](const std::vector<float>& v) {
            return std::span(v).subspan(pass * vocab, vocab);
        };
        EXPECT_EQ(argmax(row(all)), argmax(row(expected))) << "pass " << pass;
    }
}

// With FileMaps the FP8 and FP4 bytes stay in the mapped file. The values are the same, so
// the logits are the same bits.
TEST_F(DeepseekV4SmallWholeModel, MappedWeightsGiveTheSameLogits) {
    const auto ids = run_.ints("ids");
    auto copied = Model::load(lookup_, config_);
    ASSERT_TRUE(copied) << copied.error().describe();
    FileMaps maps;
    auto mapped = Model::load(lookup_, config_, &maps);
    ASSERT_TRUE(mapped) << mapped.error().describe();
    EXPECT_EQ(maps.file_count(), 1U);
    EXPECT_LT(mapped->size_bytes(), copied->size_bytes());
    EXPECT_EQ(run_model(*mapped, ids), run_model(*copied, ids));
}

TEST_F(DeepseekV4SmallWholeModel, RefusesAWrongPass) {
    auto model = Model::load(lookup_, config_);
    ASSERT_TRUE(model);
    std::vector<float> logits(10);
    const std::vector<std::int32_t> ids{1, 2};
    EXPECT_FALSE(model->forward(ids, 0, logits));
    std::vector<float> enough(static_cast<std::size_t>(config_.vocab_size));
    EXPECT_FALSE(model->forward({}, 0, enough));
    const std::vector<std::int32_t> outside{config_.vocab_size};
    EXPECT_FALSE(model->forward(outside, 0, enough));
}

} // namespace
} // namespace macinfer::deepseek_v4
