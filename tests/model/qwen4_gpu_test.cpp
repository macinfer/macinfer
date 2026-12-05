// Tests for the Qwen 4 GPU runner (model/qwen4/gpu_runner.hpp) on the fixture script's small
// model: the runner decodes the fixture's tokens one at a time from a repack, and the logits
// of every token match the CPU reference with bfloat16 caches. reset() starts over, and the
// runner refuses a token outside the vocabulary.
#include <gtest/gtest.h>

#include <filesystem>
#include <format>
#include <iostream>
#include <optional>
#include <vector>

#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "model/qwen4/gpu_runner.hpp"
#include "model/qwen4/model.hpp"
#include "model/qwen4/weights.hpp"
#include "model/qwen4_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::qwen4 {
namespace {

// A model folder with the small model's config.json and its repack.
void make_folder(const std::filesystem::path& dir) {
    const auto source = dir / "checkpoint";
    std::filesystem::create_directories(source);
    std::filesystem::copy_file(test::fixture("qwen4/small_model.safetensors"),
                               source / "model.safetensors");
    std::filesystem::copy_file(test::fixture("qwen4/small_config.json"), dir / "config.json");
    auto checkpoint = Checkpoint::open(source);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    const auto config = test::small_qwen4_config();
    ASSERT_TRUE(write_ngram_table(*checkpoint, dir / "macinfer"));
    auto stats = experts::repack(*checkpoint, repack_spec(config), dir / "macinfer");
    ASSERT_TRUE(stats) << stats.error().describe();
}

class Qwen4Gpu : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(MACINFER_METALLIB_PATH)) {
            GTEST_SKIP() << "no " << MACINFER_METALLIB_PATH
                         << ": the build found no Metal compiler";
        }
        make_folder(dir_.path());
        if (HasFatalFailure()) {
            return;
        }
        auto runner = GpuRunner::open(dir_.path(), {.metallib = MACINFER_METALLIB_PATH});
        ASSERT_TRUE(runner) << runner.error().describe();
        runner_ = std::move(*runner);
    }

    test::TempDir dir_;
    std::unique_ptr<GpuRunner> runner_;
};

TEST_F(Qwen4Gpu, MatchesTheCpuReferenceTokenByToken) {
    const test::SmallQwen4 small;
    auto config = small.config;
    config.bf16_kv_cache = true; // as the GPU keeps its caches
    std::vector<const LayerWeights*> layers;
    for (const auto& store : small.layers) {
        layers.push_back(&store.weights());
    }
    Model cpu(config, small.model->weights(), layers);
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    const auto vocab = static_cast<std::size_t>(config.vocab_size);
    float worst = 0.0f;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        auto expected = cpu.forward(std::span(tokens).subspan(t, 1));
        ASSERT_TRUE(expected) << expected.error().describe();
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        const std::vector<float> actual(logits->begin(), logits->end());
        worst = std::max(worst, test::max_row_error(actual, *expected, vocab));
        test::expect_close_rows(actual, *expected, vocab, 1e-4f, std::format("token {}", t));
    }
    std::cout << "largest row error of the logits: " << worst << "\n";
    EXPECT_EQ(runner_->position(), static_cast<std::int64_t>(tokens.size()));
    const auto stats = runner_->store_stats();
    EXPECT_GT(stats.hits + stats.misses, 0U);
}

TEST_F(Qwen4Gpu, ResetStartsOver) {
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    std::vector<std::vector<float>> first;
    for (std::size_t t = 0; t < 6; ++t) {
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        first.emplace_back(logits->begin(), logits->end());
    }
    runner_->reset();
    EXPECT_EQ(runner_->position(), 0);
    for (std::size_t t = 0; t < 6; ++t) {
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        EXPECT_EQ(std::vector<float>(logits->begin(), logits->end()), first[t]) << "token " << t;
    }
}

TEST_F(Qwen4Gpu, RefusesATokenOutsideTheVocabulary) {
    auto logits = runner_->decode(runner_->config().vocab_size);
    ASSERT_FALSE(logits);
    EXPECT_EQ(logits.error().code, ErrorCode::InvalidArgument);
    EXPECT_EQ(runner_->position(), 0);
}

} // namespace
} // namespace macinfer::qwen4
