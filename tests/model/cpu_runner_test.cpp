// Tests for the CPU runner on a small numeric synthetic model: finite and repeatable
// logits, one call equal to one token at a time, and the design doc's streaming
// invariant: a tiny expert cache gives the same logits as all experts in RAM, bit for bit.
// The comparison with transformers on real weights is in gpt_oss_layer_test.cpp.
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>

#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "experts/routing_trace.hpp"
#include "metal/foundation.hpp"
#include "model/gpt_oss/cpu_runner.hpp"
#include "model/synthetic_gpt_oss.hpp"
#include "profile/profile.hpp"
#include "test_support.hpp"

namespace macinfer::gpt_oss {
namespace {

class CpuRunnerTest : public ::testing::Test {
protected:
    void SetUp() override {
        test::write_synthetic_gpt_oss(model_.path(), {.layers = 3, .numeric = true});
        auto config = GptOssConfig::load(model_ / "config.json");
        auto checkpoint = Checkpoint::open(model_.path());
        ASSERT_TRUE(config && checkpoint);
        ASSERT_TRUE(experts::repack(*checkpoint, repack_spec(*config), model_ / "macinfer"));
        auto device = metal::Device::create_default();
        ASSERT_TRUE(device);
        device_.emplace(std::move(*device));
    }

    std::unique_ptr<CpuRunner> open(const CpuRunnerOptions& options = {}) {
        auto runner = CpuRunner::open(*device_, model_.path(), options);
        EXPECT_TRUE(runner) << runner.error().describe();
        return runner ? std::move(*runner) : nullptr;
    }

    test::TempDir model_;
    std::optional<metal::Device> device_;
};

using Logits = std::vector<float>;

Logits copy(const Result<std::span<const float>>& logits) {
    EXPECT_TRUE(logits) << logits.error().describe();
    return logits ? Logits(logits->begin(), logits->end()) : Logits{};
}

TEST_F(CpuRunnerTest, LogitsAreFiniteAndRepeatable) {
    const metal::ScopedPool pool;
    auto runner = open();
    ASSERT_TRUE(runner);
    const std::vector<std::int32_t> prompt{1, 2, 3};
    const auto first = copy(runner->step(prompt));
    ASSERT_EQ(first.size(), 64u);
    float lowest = first[0];
    float highest = first[0];
    for (const float value : first) {
        ASSERT_TRUE(std::isfinite(value));
        lowest = std::min(lowest, value);
        highest = std::max(highest, value);
    }
    EXPECT_LT(lowest, highest) << "the logits are not all the same";
    runner->reset();
    EXPECT_EQ(copy(runner->step(prompt)), first) << "the same tokens give the same logits";
}

TEST_F(CpuRunnerTest, OneCallEqualsOneTokenAtATime) {
    const metal::ScopedPool pool;
    auto together = open();
    auto apart = open();
    ASSERT_TRUE(together && apart);
    const auto all = copy(together->step(std::vector<std::int32_t>{5, 9, 2, 7, 11}));
    Logits last;
    for (const std::int32_t token : {5, 9, 2, 7, 11}) {
        last = copy(apart->step(std::vector<std::int32_t>{token}));
    }
    EXPECT_EQ(all, last);
}

TEST_F(CpuRunnerTest, ATinyExpertCacheGivesTheSameLogitsBitForBit) {
    // Two steps of experts (2 experts per token, 2 steps) against all 12 experts in RAM,
    // over 20 tokens: more than the sliding window of 8, so the KV ring wraps too.
    const metal::ScopedPool pool;
    auto all = open({.prefetch = false});
    ASSERT_TRUE(all);
    const std::uint64_t slot = all->expert_cache_bytes() / 12;
    auto tiny = open({.expert_cache_bytes = 4 * slot});
    ASSERT_TRUE(tiny);
    EXPECT_EQ(tiny->expert_cache_bytes(), 4 * slot);
    for (std::int32_t t = 0; t < 20; ++t) {
        const std::vector<std::int32_t> token{(t * 7) % 64};
        ASSERT_EQ(copy(tiny->step(token)), copy(all->step(token))) << "token " << t;
    }
    EXPECT_GT(tiny->expert_stats().evictions, 0u) << "the tiny cache had to stream";
    EXPECT_EQ(all->expert_stats().evictions, 0u);
}

// Prefill in chunks (ADR-016): a prompt of 21 tokens read in chunks of 4 (the last one
// short), of 21 and of 32 must give the same logits as one token per pass, bit for bit,
// and so must the decode steps after it, which read the KV rows that the chunks wrote. 21
// tokens pass the sliding window of 8, so a chunk's ring rows wrap.
TEST_F(CpuRunnerTest, ChunksGiveTheSameLogitsAsOneTokenPerPass) {
    const metal::ScopedPool pool;
    std::vector<std::int32_t> prompt(21);
    for (std::size_t t = 0; t < prompt.size(); ++t) {
        prompt[t] = static_cast<std::int32_t>((t * 11 + 3) % 64);
    }
    auto reference = open({.prefill_chunk = 1});
    ASSERT_TRUE(reference);
    const auto want = copy(reference->step(prompt));
    std::vector<Logits> want_decode;
    for (const std::int32_t token : {7, 40, 2}) {
        want_decode.push_back(copy(reference->step(std::vector<std::int32_t>{token})));
    }
    for (const std::int64_t chunk : {4, 21, 32}) {
        auto runner = open({.prefill_chunk = chunk});
        ASSERT_TRUE(runner);
        EXPECT_EQ(runner->prefill_chunk(), chunk);
        EXPECT_EQ(copy(runner->step(prompt)), want) << "chunks of " << chunk;
        std::size_t i = 0;
        for (const std::int32_t token : {7, 40, 2}) {
            EXPECT_EQ(copy(runner->step(std::vector<std::int32_t>{token})), want_decode[i++])
                << "chunks of " << chunk << ", decode step " << i;
        }
    }
}

// A chunk's tokens can choose more experts in a layer than a tiny cache holds at once. The
// runner then takes them in batches, and the logits stay the same bit for bit.
TEST_F(CpuRunnerTest, ChunksWithATinyExpertCacheTakeTheExpertsInBatches) {
    const metal::ScopedPool pool;
    auto all = open({.prefetch = false, .prefill_chunk = 1});
    ASSERT_TRUE(all);
    const std::uint64_t slot = all->expert_cache_bytes() / 12;
    // 4 slots minus the prefetch reserve of 2 leave 2 experts per acquisition, and 12
    // tokens choose all 4 experts of a layer.
    auto tiny = open({.expert_cache_bytes = 4 * slot, .prefill_chunk = 12});
    ASSERT_TRUE(tiny);
    std::vector<std::int32_t> prompt(12);
    for (std::size_t t = 0; t < prompt.size(); ++t) {
        prompt[t] = static_cast<std::int32_t>((t * 5 + 1) % 64);
    }
    EXPECT_EQ(copy(tiny->step(prompt)), copy(all->step(prompt)));
    for (const std::int32_t token : {9, 33}) {
        const std::vector<std::int32_t> one{token};
        EXPECT_EQ(copy(tiny->step(one)), copy(all->step(one))) << "decode token " << token;
    }
    EXPECT_GT(tiny->expert_stats().evictions, 0u) << "the batches had to evict";
}

TEST_F(CpuRunnerTest, ProfileRowsForEachDecodeSegment) {
    const metal::ScopedPool pool;
    {
        auto writer = profile::Writer::create(model_ / "profile.jsonl", {.model = "synthetic"});
        ASSERT_TRUE(writer);
        auto runner = open({.profile = &*writer});
        ASSERT_TRUE(runner);
        ASSERT_TRUE(runner->step(std::vector<std::int32_t>{1, 2, 3})) << "prefill: no rows";
        ASSERT_TRUE(runner->step(std::vector<std::int32_t>{4}));
        ASSERT_TRUE(runner->step(std::vector<std::int32_t>{5}));
    }
    auto read = profile::read_profile(model_ / "profile.jsonl");
    ASSERT_TRUE(read) << read.error().describe();
    ASSERT_EQ(read->segments.size(), 8u) << "2 decode steps x 4 segments (3 layers + output)";
    const auto& first = read->segments[0];
    EXPECT_EQ(first.token, 1);
    EXPECT_EQ(first.layer, 0);
    EXPECT_GT(first.gpu_s, 0.0);
    EXPECT_GT(first.weight_bytes, 0u);
    EXPECT_EQ(first.hits + first.misses, 2) << "2 experts per token in the synthetic model";
    EXPECT_EQ(read->segments[3].layer, -1) << "the last segment ends at the logits";
    EXPECT_EQ(read->segments[4].token, 2);
}

// A trace line per token (ADR-012): the experts that each layer picked, the guesses one
// layer ahead from the plan's RouterGuess steps, and two layers ahead from the trace's own
// router run. Layer 0 has no guess, and layer 1 no second guess.
TEST_F(CpuRunnerTest, TraceHasOneLinePerTokenWithChoicesAndGuesses) {
    const metal::ScopedPool pool;
    const test::TempDir dir;
    {
        auto runner = open({.trace = dir / "trace.jsonl"});
        ASSERT_TRUE(runner);
        ASSERT_TRUE(runner->step(std::vector<std::int32_t>{1, 2, 3}));
        ASSERT_TRUE(runner->step(std::vector<std::int32_t>{4}));
        auto tokens = experts::read_trace(dir / "trace.jsonl");
        ASSERT_TRUE(tokens) << tokens.error().describe();
        ASSERT_EQ(tokens->size(), 4u);
        EXPECT_TRUE((*tokens)[0].prefill);
        EXPECT_TRUE((*tokens)[2].prefill);
        EXPECT_FALSE((*tokens)[3].prefill);
        EXPECT_EQ((*tokens)[3].token, 3);
        for (const auto& token : *tokens) {
            ASSERT_EQ(token.experts.size(), 3u);
            for (const auto& chosen : token.experts) {
                EXPECT_EQ(chosen.size(), 2u) << "experts_per_token of the synthetic model";
            }
            EXPECT_TRUE(token.guess1[0].empty());
            EXPECT_EQ(token.guess1[1].size(), 4u) << "all 4 experts, ranked";
            EXPECT_EQ(token.guess1[2].size(), 4u);
            EXPECT_TRUE(token.guess2[0].empty());
            EXPECT_TRUE(token.guess2[1].empty());
            EXPECT_EQ(token.guess2[2].size(), 4u);
            EXPECT_GE(token.guess1_p[1][0], token.guess1_p[1][1]) << "highest first";
        }
        EXPECT_EQ(tokens->back().experts[2], runner->last_experts());
    }
}

TEST_F(CpuRunnerTest, ContextLimitAndBadInput) {
    const metal::ScopedPool pool;
    auto runner = open({.max_context = 4});
    ASSERT_TRUE(runner);
    EXPECT_TRUE(runner->step(std::vector<std::int32_t>{1, 2, 3, 4}));
    EXPECT_FALSE(runner->step(std::vector<std::int32_t>{5})) << "past the KV cache";
    runner->reset();
    EXPECT_FALSE(runner->step(std::vector<std::int32_t>{64})) << "outside the vocabulary";
    EXPECT_FALSE(runner->step(std::vector<std::int32_t>{}));
    std::vector<float> hidden(64, 0.0f);
    EXPECT_FALSE(runner->run_layer(0, hidden, 3)) << "position 3 is not the next position";
}

} // namespace
} // namespace macinfer::gpt_oss
