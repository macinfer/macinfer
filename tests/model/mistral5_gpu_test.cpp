// Tests for the Mistral 5 GPU runner (model/mistral5/gpu_runner.hpp) on the small 4-block model:
// token-by-token decode matches the CPU reference within 2e-4, reset() replays identically,
// out-of-range tokens fail, rolling + entry snapshots restore an earlier position, small expert
// caches stream from SSD with identical logits, and Flash logit-space router bias + GDP decay
// clamping match the CPU reference.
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
#include "model/mistral5/gpu_runner.hpp"
#include "model/mistral5/model.hpp"
#include "model/mistral5/weights.hpp"
#include "model/mistral5_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::mistral5 {
namespace {

namespace mtest = macinfer::mistral5::test;
namespace tsup = macinfer::test;

void make_folder(const std::filesystem::path& dir,
                 const nlohmann::json* override_params = nullptr) {
    const auto source = dir / "checkpoint";
    std::filesystem::create_directories(source);
    std::filesystem::copy_file(tsup::fixture("mistral5/small_model.safetensors"),
                               source / "model.safetensors");
    if (override_params != nullptr) {
        std::ofstream(dir / "params.json") << override_params->dump();
    } else {
        std::filesystem::copy_file(tsup::fixture("mistral5/small_params.json"),
                                   dir / "params.json");
    }
    auto checkpoint = Checkpoint::open(source);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    auto config = Mistral5Config::load(dir / "params.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto stats = experts::repack(*checkpoint, repack_spec(*config), dir / "macinfer");
    ASSERT_TRUE(stats) << stats.error().describe();
}

// open() checks the config before it needs the Metal kernels or the weights, so this test runs
// on every build.
TEST(Mistral5GpuOpen, RefusesConfigsBeyondTheKernelLimits) {
    const auto open_with = [](const auto& edit) {
        const tsup::TempDir dir;
        std::ifstream in(tsup::fixture("mistral5/small_params.json"));
        nlohmann::json params = nlohmann::json::parse(in);
        edit(params);
        std::ofstream(dir / "params.json") << params.dump();
        return GpuRunner::open(dir.path(), {});
    };

    // More than 8 residual streams exceeds MACINFER_MISTRAL5_MAX_STREAMS.
    auto streams =
        open_with([](nlohmann::json& p) { p["residual"]["wide_residual"]["num_residuals"] = 9; });
    ASSERT_FALSE(streams);
    EXPECT_EQ(streams.error().code, ErrorCode::Unsupported);

    // Conv kernel of 1 tap keeps no state rows.
    auto conv = open_with([](nlohmann::json& p) { p["gdp"]["conv_kernel_size"] = 1; });
    ASSERT_FALSE(conv);
    EXPECT_EQ(conv.error().code, ErrorCode::Unsupported);

    // Over 1024 experts exceeds MACINFER_MISTRAL5_MAX_EXPERTS.
    auto experts = open_with([](nlohmann::json& p) { p["moe"]["num_experts"] = 2048; });
    ASSERT_FALSE(experts);
    EXPECT_EQ(experts.error().code, ErrorCode::Unsupported);
}

class Mistral5Gpu : public ::testing::Test {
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

    tsup::TempDir dir_;
    std::unique_ptr<GpuRunner> runner_;
};

TEST_F(Mistral5Gpu, MatchesTheCpuReferenceTokenByToken) {
    const mtest::LoadedFixture small = mtest::load_fixture();
    Model cpu(small.config, small.model_weights->weights(), small.block_ptrs());
    std::vector<std::int32_t> all_tokens = small.run_i32("prompt_ids");
    const auto decode_tokens = small.run_i32("decode_ids");
    all_tokens.insert(all_tokens.end(), decode_tokens.begin(), decode_tokens.end());

    float worst = 0.0f;
    for (std::size_t t = 0; t < all_tokens.size(); ++t) {
        auto expected = cpu.forward(std::span(all_tokens).subspan(t, 1));
        ASSERT_TRUE(expected) << expected.error().describe();
        auto logits = runner_->decode(all_tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        const float err = mtest::max_abs_diff(*logits, *expected);
        worst = std::max(worst, err);
        EXPECT_LT(err, 2e-4f) << "token " << t;
    }
    std::cout << "largest error of Mistral 5 GPU logits: " << worst << "\n";
    EXPECT_EQ(runner_->position(), static_cast<std::int64_t>(all_tokens.size()));
    const auto stats = runner_->store_stats();
    EXPECT_GT(stats.hits + stats.misses, 0U);
}

TEST_F(Mistral5Gpu, ResetStartsOverAndRejectsBadTokens) {
    const mtest::LoadedFixture small = mtest::load_fixture();
    const auto tokens = small.run_i32("prompt_ids");
    std::vector<std::vector<float>> first;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        first.emplace_back(logits->begin(), logits->end());
    }
    runner_->reset();
    EXPECT_EQ(runner_->position(), 0);
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        EXPECT_EQ(std::vector<float>(logits->begin(), logits->end()), first[t]) << "token " << t;
    }
    EXPECT_FALSE(runner_->decode(-1));
    EXPECT_FALSE(runner_->decode(runner_->config().vocab_size));
}

TEST_F(Mistral5Gpu, RollingAndEntryStateRestoreEarlierPosition) {
    const mtest::LoadedFixture small = mtest::load_fixture();
    std::vector<std::int32_t> tokens = small.run_i32("prompt_ids");
    const auto extra = small.run_i32("decode_ids");
    tokens.insert(tokens.end(), extra.begin(), extra.end());
    ASSERT_GE(tokens.size(), 10U);

    // Run 6 tokens (past index_topk=4 and conv_kernel=4), snapshot state.
    constexpr std::int64_t kSplit = 6;
    auto prefix = runner_->prompt(std::span(tokens).first(static_cast<std::size_t>(kSplit)));
    ASSERT_TRUE(prefix) << prefix.error().describe();
    const std::vector<std::byte> rolling = runner_->save_rolling();
    std::vector<std::byte> entries(static_cast<std::size_t>(runner_->entry_bytes(0, kSplit)));
    ASSERT_TRUE(runner_->save_entries(0, kSplit, entries));

    // Continue for 4 tokens and record reference logits.
    std::vector<std::vector<float>> expected;
    for (std::size_t t = static_cast<std::size_t>(kSplit); t < static_cast<std::size_t>(kSplit + 4);
         ++t) {
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        expected.emplace_back(logits->begin(), logits->end());
    }

    // Overwrite state with different tokens from position 0, then restore snapshot at kSplit.
    runner_->reset();
    for (std::size_t t = 0; t < 8; ++t) {
        ASSERT_TRUE(runner_->decode((tokens[t] + 7) % runner_->config().vocab_size));
    }
    ASSERT_TRUE(runner_->restore_entries(0, kSplit, entries));
    ASSERT_TRUE(runner_->restore_rolling(rolling, kSplit));
    EXPECT_EQ(runner_->position(), kSplit);

    for (std::size_t i = 0; i < 4; ++i) {
        auto logits = runner_->decode(tokens[static_cast<std::size_t>(kSplit) + i]);
        ASSERT_TRUE(logits) << logits.error().describe();
        EXPECT_EQ(std::vector<float>(logits->begin(), logits->end()), expected[i]) << "step " << i;
    }
}

TEST_F(Mistral5Gpu, SmallExpertCacheGivesTheSameLogits) {
    // 6 slots across 2 MoE blocks (16 total experts) forces eviction and SSD re-reads on every
    // token while producing bit-identical logits.
    auto index = experts::read_expert_index(dir_.path() / "macinfer" / "experts.json");
    ASSERT_TRUE(index);
    const std::uint64_t tiny_budget = 6 * index->slot_size();
    auto streaming = GpuRunner::open(dir_.path(), {
                                                      .cache_bytes = tiny_budget,
                                                      .metallib = MACINFER_METALLIB_PATH,
                                                  });
    ASSERT_TRUE(streaming) << streaming.error().describe();

    const mtest::LoadedFixture small = mtest::load_fixture();
    const auto tokens = small.run_i32("prompt_ids");
    for (std::size_t t = 0; t < tokens.size(); ++t) {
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

TEST_F(Mistral5Gpu, FlashLogitBiasAndDecayLowerBoundMatchCpu) {
    const tsup::TempDir flash_dir;
    std::ifstream in(tsup::fixture("mistral5/small_params.json"));
    nlohmann::json params = nlohmann::json::parse(in);
    params["moe"]["router_bias_space"] = "logit";
    params["gdp"]["decay_lower_bound"] = -1.5;
    make_folder(flash_dir.path(), &params);

    auto flash_runner = GpuRunner::open(flash_dir.path(), {.metallib = MACINFER_METALLIB_PATH});
    ASSERT_TRUE(flash_runner) << flash_runner.error().describe();

    // Load CPU model with the exact same Flash-style config.
    const mtest::LoadedFixture small = mtest::load_fixture();
    Mistral5Config flash_cfg = small.config;
    flash_cfg.router_bias_space = RouterBiasSpace::Logit;
    flash_cfg.gdp_decay_lower_bound = -1.5f;
    Model cpu(flash_cfg, small.model_weights->weights(), small.block_ptrs());

    const auto tokens = small.run_i32("prompt_ids");
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        auto expected = cpu.forward(std::span(tokens).subspan(t, 1));
        ASSERT_TRUE(expected) << expected.error().describe();
        auto logits = (*flash_runner)->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        EXPECT_LT(mtest::max_abs_diff(*logits, *expected), 2e-4f) << "flash token " << t;
    }
}

} // namespace
} // namespace macinfer::mistral5
