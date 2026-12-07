// Tests for the GLM-5.3-Flash GPU runner (model/glm5_next/gpu_runner.hpp) on the small 6-layer
// model: token-by-token decode matches the CPU reference within 2e-4, reset() replays identically,
// out-of-range tokens fail, and rolling + entry state snapshots restore an earlier position with
// matching logits.
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <format>
#include <iostream>
#include <vector>

#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "model/glm5_next/gpu_runner.hpp"
#include "model/glm5_next/model.hpp"
#include "model/glm5_next/weights.hpp"
#include "model/glm5_next_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::glm5_next {
namespace {

void make_folder(const std::filesystem::path& dir) {
    const auto source = dir / "checkpoint";
    std::filesystem::create_directories(source);
    std::filesystem::copy_file(test::fixture("glm5_next/small_model.safetensors"),
                               source / "model.safetensors");
    std::filesystem::copy_file(test::fixture("glm5_next/small_config.json"), dir / "config.json");
    auto checkpoint = Checkpoint::open(source);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    const auto config = test::small_glm5_next_config();
    auto stats = experts::repack(*checkpoint, repack_spec(config), dir / "macinfer");
    ASSERT_TRUE(stats) << stats.error().describe();
}

class Glm5NextGpu : public ::testing::Test {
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

TEST_F(Glm5NextGpu, MatchesTheCpuReferenceTokenByToken) {
    const test::SmallGlm5Next small;
    std::vector<const LayerWeights*> layers;
    for (const auto& store : small.layers) {
        layers.push_back(&store.weights());
    }
    Model cpu(small.config, small.model->weights(), layers);
    const test::Glm5NextFixture run("small_run");
    const auto tokens = run.ints("tokens");
    const auto vocab = static_cast<std::size_t>(small.config.vocab_size);

    float worst = 0.0f;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        auto expected = cpu.forward(std::span(tokens).subspan(t, 1));
        ASSERT_TRUE(expected) << expected.error().describe();
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        const std::vector<float> actual(logits->begin(), logits->end());
        worst = std::max(worst, test::max_row_error(actual, *expected, vocab));
        test::expect_close_rows(actual, *expected, vocab, 2e-4f, std::format("token {}", t));
    }
    std::cout << "largest row error of the logits: " << worst << "\n";
    EXPECT_EQ(runner_->position(), static_cast<std::int64_t>(tokens.size()));
    const auto stats = runner_->store_stats();
    EXPECT_GT(stats.hits + stats.misses, 0U);
}

TEST_F(Glm5NextGpu, ResetStartsOverAndRejectsBadTokens) {
    const test::Glm5NextFixture run("small_run");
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
    EXPECT_FALSE(runner_->decode(-1));
    EXPECT_FALSE(runner_->decode(runner_->config().vocab_size));
}

TEST_F(Glm5NextGpu, RollingAndEntryStateRestoreEarlierPosition) {
    const test::Glm5NextFixture run("small_run");
    const auto tokens = run.ints("tokens");
    ASSERT_GE(tokens.size(), 16U);

    // Run 10 tokens (crossing 2 kpool=4 boundaries plus a 2-token tail), snapshot state.
    constexpr std::int64_t kSplit = 10;
    auto prefix = runner_->prompt(std::span(tokens).first(static_cast<std::size_t>(kSplit)));
    ASSERT_TRUE(prefix) << prefix.error().describe();
    const std::vector<std::byte> rolling = runner_->save_rolling();
    std::vector<std::byte> entries(static_cast<std::size_t>(runner_->entry_bytes(0, kSplit)));
    ASSERT_TRUE(runner_->save_entries(0, kSplit, entries));

    // Continue for 6 tokens and record reference logits.
    std::vector<std::vector<float>> expected;
    for (std::size_t t = static_cast<std::size_t>(kSplit); t < static_cast<std::size_t>(kSplit + 6);
         ++t) {
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        expected.emplace_back(logits->begin(), logits->end());
    }

    // Overwrite state with different tokens from position 0, then restore snapshot at kSplit.
    runner_->reset();
    for (std::size_t t = 0; t < 12; ++t) {
        ASSERT_TRUE(runner_->decode((tokens[t] + 7) % runner_->config().vocab_size));
    }
    ASSERT_TRUE(runner_->restore_entries(0, kSplit, entries));
    ASSERT_TRUE(runner_->restore_rolling(rolling, kSplit));
    EXPECT_EQ(runner_->position(), kSplit);

    for (std::size_t i = 0; i < 6; ++i) {
        auto logits = runner_->decode(tokens[static_cast<std::size_t>(kSplit) + i]);
        ASSERT_TRUE(logits) << logits.error().describe();
        EXPECT_EQ(std::vector<float>(logits->begin(), logits->end()), expected[i]) << "step " << i;
    }
}

TEST_F(Glm5NextGpu, SmallExpertCacheGivesTheSameLogits) {
    // 8 slots across 4 MoE layers (32 total experts) forces eviction and SSD re-reads on every
    // token while producing bit-identical logits.
    auto index = experts::read_expert_index(dir_.path() / "macinfer" / "experts.json");
    ASSERT_TRUE(index);
    const std::uint64_t tiny_budget = 8 * index->slot_size();
    auto streaming = GpuRunner::open(dir_.path(), {
                                                      .cache_bytes = tiny_budget,
                                                      .metallib = MACINFER_METALLIB_PATH,
                                                  });
    ASSERT_TRUE(streaming) << streaming.error().describe();

    const test::Glm5NextFixture run("small_run");
    const auto tokens = run.ints("tokens");
    for (std::size_t t = 0; t < 10; ++t) {
        auto expected = runner_->decode(tokens[t]);
        ASSERT_TRUE(expected) << expected.error().describe();
        auto actual = (*streaming)->decode(tokens[t]);
        ASSERT_TRUE(actual) << actual.error().describe();
        EXPECT_EQ(std::vector<float>(actual->begin(), actual->end()),
                  std::vector<float>(expected->begin(), expected->end()))
            << "token " << t;
    }
    EXPECT_GT((*streaming)->store_stats().evictions, 0U);
}

} // namespace
} // namespace macinfer::glm5_next
