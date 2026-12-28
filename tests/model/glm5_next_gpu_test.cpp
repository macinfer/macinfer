// Tests for the GLM-5.3-Flash GPU runner (model/glm5_next/gpu_runner.hpp) on the small 6-layer
// model: token-by-token decode matches the CPU reference within 2e-4, reset() replays identically,
// out-of-range tokens fail, and rolling + entry state snapshots restore an earlier position with
// matching logits. A config beyond the limits of the kernels fails before anything loads.
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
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

// open() checks the config before it needs the Metal kernels or the weights, so this test runs
// on every build.
TEST(Glm5NextGpuOpen, RefusesConfigsBeyondTheKernelLimits) {
    const auto open_with = [](const auto& edit) {
        const test::TempDir dir;
        std::ifstream in(test::fixture("glm5_next/small_config.json"));
        nlohmann::json config = nlohmann::json::parse(in);
        edit(config["text_config"]);
        std::ofstream(dir / "config.json") << config.dump();
        return GpuRunner::open(dir.path(), {});
    };
    // 130 experts in 65 groups is a valid config, but the router keeps 64 group scores.
    auto groups = open_with([](nlohmann::json& text) {
        text["n_routed_experts"] = 130;
        text["n_group"] = 65;
    });
    ASSERT_FALSE(groups);
    EXPECT_EQ(groups.error().code, ErrorCode::Unsupported);

    // A convolution of one tap keeps no state rows.
    auto conv = open_with(
        [](nlohmann::json& text) { text["linear_attn_config"]["short_conv_kernel_size"] = 1; });
    ASSERT_FALSE(conv);
    EXPECT_EQ(conv.error().code, ErrorCode::Unsupported);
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

TEST_F(Glm5NextGpu, PromptPassMatchesTokenByTokenDecode) {
    const test::Glm5NextFixture run("small_run");
    const auto tokens = run.ints("tokens");
    ASSERT_GE(tokens.size(), 16U);
    const std::size_t vocab = static_cast<std::size_t>(runner_->config().vocab_size);

    // Reference: token-by-token decode of the first 15 tokens, then token 15.
    std::vector<float> expected_prefix;
    for (std::size_t t = 0; t < 15; ++t) {
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        if (t == 14) {
            expected_prefix.assign(logits->begin(), logits->end());
        }
    }
    auto expected_next = runner_->decode(tokens[15]);
    ASSERT_TRUE(expected_next) << expected_next.error().describe();
    const std::vector<float> expected_follow(expected_next->begin(), expected_next->end());

    // Batched prompt pass with chunk size 7 (chunks of 7, 7, and 1) and small cache eviction.
    auto index = experts::read_expert_index(dir_.path() / "macinfer" / "experts.json");
    ASSERT_TRUE(index);
    auto batched = GpuRunner::open(dir_.path(), {
                                                    .cache_bytes = 9 * index->slot_size(),
                                                    .metallib = MACINFER_METALLIB_PATH,
                                                    .prompt_pass_tokens = 7,
                                                });
    ASSERT_TRUE(batched) << batched.error().describe();

    auto got_prefix = (*batched)->prompt(std::span(tokens).first(15));
    ASSERT_TRUE(got_prefix) << got_prefix.error().describe();
    EXPECT_EQ((*batched)->position(), 15);
    const std::vector<float> actual_prefix(got_prefix->begin(), got_prefix->end());
    test::expect_close_rows(actual_prefix, expected_prefix, vocab, 2e-5f, "prompt prefix");

    auto got_next = (*batched)->decode(tokens[15]);
    ASSERT_TRUE(got_next) << got_next.error().describe();
    const std::vector<float> actual_follow(got_next->begin(), got_next->end());
    test::expect_close_rows(actual_follow, expected_follow, vocab, 2e-5f, "post-prompt decode");

    // Also test a 15-token pass (>= 8) so the Metal 4 matmul2d dense, shared, router, and expert
    // paths all execute.
    auto matmul_runner = GpuRunner::open(dir_.path(), {
                                                          .cache_bytes = 9 * index->slot_size(),
                                                          .metallib = MACINFER_METALLIB_PATH,
                                                          .prompt_pass_tokens = 15,
                                                      });
    ASSERT_TRUE(matmul_runner) << matmul_runner.error().describe();
    auto matmul_prefix = (*matmul_runner)->prompt(std::span(tokens).first(15));
    ASSERT_TRUE(matmul_prefix) << matmul_prefix.error().describe();
    EXPECT_EQ((*matmul_runner)->position(), 15);
    test::expect_close_rows(std::vector<float>(matmul_prefix->begin(), matmul_prefix->end()),
                            expected_prefix, vocab, 2e-4f, "matmul2d prompt prefix");

    auto matmul_next = (*matmul_runner)->decode(tokens[15]);
    ASSERT_TRUE(matmul_next) << matmul_next.error().describe();
    test::expect_close_rows(std::vector<float>(matmul_next->begin(), matmul_next->end()),
                            expected_follow, vocab, 2e-4f, "matmul2d post-prompt decode");
}

} // namespace
} // namespace macinfer::glm5_next
