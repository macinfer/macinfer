// Tests for the GPU runner on a small numeric synthetic model: its logits against the CPU
// runner's for each token, the design doc's streaming invariant (a tiny expert cache gives
// the same logits as all experts in RAM, bit for bit), and the resident fast path, which
// must give the hand-off path's logits bit for bit. The routing trace must match the CPU
// runner's. The gates against transformers on the real weights are in
// gpt_oss_layer_test.cpp.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numeric>

#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "experts/routing_trace.hpp"
#include "metal/foundation.hpp"
#include "model/gpt_oss/cpu_runner.hpp"
#include "model/gpt_oss/gpu_runner.hpp"
#include "model/synthetic_gpt_oss.hpp"
#include "test_support.hpp"

namespace macinfer::gpt_oss {
namespace {

using Logits = std::vector<float>;

double cosine(std::span<const float> a, std::span<const float> b) {
    double dot = 0;
    double na = 0;
    double nb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += double{a[i]} * b[i];
        na += double{a[i]} * a[i];
        nb += double{b[i]} * b[i];
    }
    return dot / std::sqrt(na * nb);
}

std::size_t argmax(std::span<const float> values) {
    return static_cast<std::size_t>(std::ranges::max_element(values) - values.begin());
}

class GpuRunnerTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(MACINFER_METALLIB_PATH)) {
            GTEST_SKIP() << "no " << MACINFER_METALLIB_PATH
                         << ": the build found no Metal compiler";
        }
        // Heads of 32 values, the smallest that the attention kernel takes. The window of 8
        // makes the first layer slide within the 12 tokens below.
        test::write_synthetic_gpt_oss(model_.path(),
                                      {.layers = 3, .head_dim = 32, .numeric = true});
        auto config = GptOssConfig::load(model_ / "config.json");
        auto checkpoint = Checkpoint::open(model_.path());
        ASSERT_TRUE(config && checkpoint);
        ASSERT_TRUE(experts::repack(*checkpoint, repack_spec(*config), model_ / "macinfer"));
        auto device = metal::Device::create_default();
        ASSERT_TRUE(device);
        device_.emplace(std::move(*device));
    }

    std::unique_ptr<GpuRunner> open_gpu(const GpuRunnerOptions& options = {}) {
        auto runner = GpuRunner::open(*device_, model_.path(), options);
        EXPECT_TRUE(runner) << runner.error().describe();
        return runner ? std::move(*runner) : nullptr;
    }

    const metal::ScopedPool pool_;
    test::TempDir model_;
    std::optional<metal::Device> device_;
    const std::vector<std::int32_t> tokens_ = {5, 17, 3, 60, 42, 42, 9, 0, 33, 21, 7, 63};
};

TEST_F(GpuRunnerTest, MatchesTheCpuRunnerTokenByToken) {
    auto gpu = open_gpu();
    auto cpu = CpuRunner::open(*device_, model_.path(), {.prefetch = false, .prefill_chunk = 1});
    ASSERT_TRUE(gpu);
    ASSERT_TRUE(cpu) << cpu.error().describe();
    for (std::size_t t = 0; t < tokens_.size(); ++t) {
        const std::vector<std::int32_t> one = {tokens_[t]};
        auto got = gpu->step(one);
        ASSERT_TRUE(got) << got.error().describe();
        const Logits gpu_logits(got->begin(), got->end());
        auto want = (*cpu)->step(one);
        ASSERT_TRUE(want) << want.error().describe();
        EXPECT_GE(cosine(gpu_logits, *want), 0.99999) << "token " << t;
        EXPECT_EQ(argmax(gpu_logits), argmax(*want)) << "token " << t;
        EXPECT_EQ(gpu->last_experts(), (*cpu)->last_experts()) << "token " << t;
        for (std::size_t i = 0; i < gpu_logits.size(); ++i) {
            ASSERT_TRUE(std::isfinite(gpu_logits[i])) << "token " << t << ", logit " << i;
        }
    }
}

TEST_F(GpuRunnerTest, ATinyExpertCacheGivesTheSameLogitsBitForBit) {
    auto all = open_gpu();
    ASSERT_TRUE(all);
    const std::uint64_t slot = all->expert_cache_bytes() / 12; // 3 layers x 4 experts
    // 2 x experts_per_token slots, the least the store allows: most steps evict.
    auto tiny = open_gpu({.expert_cache_bytes = 2 * 2 * slot});
    ASSERT_TRUE(tiny);
    ASSERT_LT(tiny->expert_cache_bytes(), all->expert_cache_bytes());
    EXPECT_FALSE(tiny->resident()) << "a cache that cannot hold every expert needs hand-offs";
    for (std::size_t t = 0; t < tokens_.size(); ++t) {
        const std::vector<std::int32_t> one = {tokens_[t]};
        auto a = all->step(one);
        ASSERT_TRUE(a) << a.error().describe();
        const Logits expected(a->begin(), a->end());
        auto b = tiny->step(one);
        ASSERT_TRUE(b) << b.error().describe();
        EXPECT_TRUE(std::ranges::equal(*b, expected)) << "token " << t;
    }
    EXPECT_GT(tiny->expert_stats().evictions, 0u) << "the tiny cache must evict";
}

// Prefetch (ADR-026). With a cache for half of the experts, the runner guesses the next
// layer at each hand-off and reads the guesses early. A guess only moves bytes, so the
// logits stay the same bits as with every expert in RAM, with prefetch and without it.
TEST_F(GpuRunnerTest, PrefetchGivesTheSameLogitsBitForBit) {
    auto all = open_gpu();
    ASSERT_TRUE(all);
    const std::uint64_t slot = all->expert_cache_bytes() / 12; // 3 layers x 4 experts
    auto with = open_gpu({.expert_cache_bytes = 6 * slot});
    auto without = open_gpu({.expert_cache_bytes = 6 * slot, .prefetch = false});
    auto three = open_gpu({.expert_cache_bytes = 6 * slot, .prefetch_guesses = 3});
    ASSERT_TRUE(with && without && three);
    EXPECT_EQ(with->prefetch_guesses(), 2) << "the experts of one token";
    EXPECT_EQ(without->prefetch_guesses(), 0);
    EXPECT_EQ(three->prefetch_guesses(), 3);
    EXPECT_EQ(all->prefetch_guesses(), 0) << "with every expert in RAM, nothing to prefetch";
    for (std::size_t t = 0; t < tokens_.size(); ++t) {
        const std::vector<std::int32_t> one = {tokens_[t]};
        auto a = all->step(one);
        ASSERT_TRUE(a) << a.error().describe();
        const Logits expected(a->begin(), a->end());
        for (auto* runner : {with.get(), without.get(), three.get()}) {
            auto b = runner->step(one);
            ASSERT_TRUE(b) << b.error().describe();
            EXPECT_TRUE(std::ranges::equal(*b, expected))
                << "token " << t << ", " << runner->prefetch_guesses() << " guesses";
        }
    }
    const auto stats = with->expert_stats();
    EXPECT_GT(stats.prefetches, 0u);
    EXPECT_GT(stats.prefetch_hits, 0u) << "some guesses must be right";
    EXPECT_GT(with->prefetch_stats().picked, 0u);
    EXPECT_EQ(without->expert_stats().prefetches, 0u);
}

// The prompt pass (ADR-031) runs its products on TensorOps with half inputs, so its logits
// differ a little from the one-token path. They must stay close, with the same top token,
// for the prompt and for the tokens decoded after it from the KV cache that it wrote.
TEST_F(GpuRunnerTest, ThePromptPassStaysCloseToTheOneTokenPath) {
    auto passes = open_gpu({.prefill_chunk = 5});
    auto token_by_token = open_gpu({.prefill_chunk = 1});
    ASSERT_TRUE(passes && token_by_token);
    EXPECT_EQ(passes->prefill_chunk(), 5u);
    EXPECT_EQ(token_by_token->prefill_chunk(), 1u);
    // 12 tokens: passes of 5, 5 and 2 tokens.
    std::vector<std::vector<std::int32_t>> calls = {tokens_, {11}, {29}, {7}};
    for (std::size_t i = 0; i < calls.size(); ++i) {
        auto a = token_by_token->step(calls[i]);
        ASSERT_TRUE(a) << a.error().describe();
        const Logits expected(a->begin(), a->end());
        auto b = passes->step(calls[i]);
        ASSERT_TRUE(b) << b.error().describe();
        EXPECT_GE(cosine(*b, expected), 0.9999) << "call " << i;
        EXPECT_EQ(argmax(*b), argmax(expected)) << "call " << i;
        EXPECT_EQ(passes->last_experts(), token_by_token->last_experts()) << "call " << i;
    }
}

// The streaming invariant holds for the prompt pass too: a smaller cache moves bytes only,
// so the logits are the same bits as with every expert in RAM.
TEST_F(GpuRunnerTest, APromptPassWithASmallCacheGivesTheSameBits) {
    auto all = open_gpu();
    ASSERT_TRUE(all);
    const std::uint64_t slot = all->expert_cache_bytes() / 12; // 3 layers x 4 experts
    // One layer's 4 experts and 2 more: the least that a prompt pass takes.
    auto small = open_gpu({.expert_cache_bytes = 6 * slot});
    ASSERT_TRUE(small);
    EXPECT_GT(small->prefill_chunk(), 1u);
    EXPECT_FALSE(small->resident());
    for (const auto& call : std::vector<std::vector<std::int32_t>>{tokens_, {11}, {29}}) {
        auto a = all->step(call);
        ASSERT_TRUE(a) << a.error().describe();
        const Logits expected(a->begin(), a->end());
        auto b = small->step(call);
        ASSERT_TRUE(b) << b.error().describe();
        EXPECT_TRUE(std::ranges::equal(*b, expected));
    }
    EXPECT_GT(small->expert_stats().evictions, 0u);
}

// The baseline of bench_prefill (ADR-032) dequantizes the experts to half weights first. The
// synthetic weights fit in half, so it gives the logits of the MXFP4 prompt pass, up to the
// order of the float sums.
TEST_F(GpuRunnerTest, TheBaselinePromptPassGivesTheMxfp4Logits) {
    auto mxfp4 = open_gpu();
    auto baseline = open_gpu({.prefill_baseline = true});
    ASSERT_TRUE(mxfp4 && baseline);
    EXPECT_GT(baseline->prefill_chunk(), 1u);
    for (const auto& call : std::vector<std::vector<std::int32_t>>{tokens_, {11}}) {
        auto a = mxfp4->step(call);
        ASSERT_TRUE(a) << a.error().describe();
        const Logits expected(a->begin(), a->end());
        auto b = baseline->step(call);
        ASSERT_TRUE(b) << b.error().describe();
        EXPECT_GE(cosine(*b, expected), 0.999999);
        EXPECT_EQ(argmax(*b), argmax(expected));
    }
}

// A cache that cannot hold one layer's experts reads a prompt token by token.
TEST_F(GpuRunnerTest, ATooSmallCacheReadsThePromptTokenByToken) {
    auto all = open_gpu();
    ASSERT_TRUE(all);
    const std::uint64_t slot = all->expert_cache_bytes() / 12;
    auto tiny = open_gpu({.expert_cache_bytes = 4 * slot});
    ASSERT_TRUE(tiny);
    EXPECT_EQ(tiny->prefill_chunk(), 1u);
    auto logits = tiny->step(tokens_);
    ASSERT_TRUE(logits) << logits.error().describe();
}

// The resident path builds the expert tables on the GPU (ADR-023); the kernels and their
// inputs are the same as with the CPU's hand-offs, so the logits must be the same bits.
TEST_F(GpuRunnerTest, TheResidentPathGivesTheHandOffLogitsBitForBit) {
    auto resident = open_gpu();
    auto hand_offs = open_gpu({.resident = false});
    ASSERT_TRUE(resident && hand_offs);
    EXPECT_TRUE(resident->resident()) << "the synthetic model's experts all fit";
    EXPECT_FALSE(hand_offs->resident());
    for (std::size_t t = 0; t < tokens_.size(); ++t) {
        const std::vector<std::int32_t> one = {tokens_[t]};
        auto a = hand_offs->step(one);
        ASSERT_TRUE(a) << a.error().describe();
        const Logits expected(a->begin(), a->end());
        auto b = resident->step(one);
        ASSERT_TRUE(b) << b.error().describe();
        EXPECT_TRUE(std::ranges::equal(*b, expected)) << "token " << t;
        EXPECT_EQ(resident->last_experts(), hand_offs->last_experts()) << "token " << t;
    }
}

TEST_F(GpuRunnerTest, ResetStartsANewSequence) {
    auto gpu = open_gpu();
    ASSERT_TRUE(gpu);
    auto first = gpu->step(tokens_);
    ASSERT_TRUE(first);
    const Logits expected(first->begin(), first->end());
    gpu->reset();
    auto again = gpu->step(tokens_);
    ASSERT_TRUE(again);
    EXPECT_TRUE(std::ranges::equal(*again, expected));
    EXPECT_FALSE(gpu->step(std::vector<std::int32_t>{64})) << "outside the vocabulary of 64";
    EXPECT_FALSE(gpu->step(std::vector<std::int32_t>{}));
}

// The routing trace (ADR-025). The GPU runner writes the lines of the CPU runner, on the
// resident path and on the hand-off path. The early routers that the trace adds change no
// logit. The CPU computes its scores with other math, so their probabilities can differ in
// the last of their four digits.
TEST_F(GpuRunnerTest, TheTraceMatchesTheCpuRunnersTrace) {
    const test::TempDir dir;
    const std::vector<std::vector<std::int32_t>> calls = {{5, 17, 3}, {60}, {42}};
    {
        auto plain = open_gpu();
        auto resident = open_gpu({.trace = dir / "resident.jsonl"});
        auto hand_offs = open_gpu({.resident = false, .trace = dir / "hand_offs.jsonl"});
        auto cpu = CpuRunner::open(*device_, model_.path(),
                                   {.trace = dir / "cpu.jsonl", .prefill_chunk = 1});
        ASSERT_TRUE(plain && resident && hand_offs);
        ASSERT_TRUE(cpu) << cpu.error().describe();
        EXPECT_TRUE(resident->resident());
        for (const auto& tokens : calls) {
            auto a = plain->step(tokens);
            ASSERT_TRUE(a) << a.error().describe();
            const Logits expected(a->begin(), a->end());
            auto b = resident->step(tokens);
            ASSERT_TRUE(b) << b.error().describe();
            EXPECT_TRUE(std::ranges::equal(*b, expected)) << "the resident path, with a trace";
            auto c = hand_offs->step(tokens);
            ASSERT_TRUE(c) << c.error().describe();
            EXPECT_TRUE(std::ranges::equal(*c, expected)) << "the hand-off path, with a trace";
            ASSERT_TRUE((*cpu)->step(tokens));
        }
    }
    auto resident = experts::read_trace(dir / "resident.jsonl");
    auto hand_offs = experts::read_trace(dir / "hand_offs.jsonl");
    auto cpu = experts::read_trace(dir / "cpu.jsonl");
    ASSERT_TRUE(resident) << resident.error().describe();
    ASSERT_TRUE(hand_offs) << hand_offs.error().describe();
    ASSERT_TRUE(cpu) << cpu.error().describe();
    ASSERT_EQ(resident->size(), 5u) << "one line per token: 3 prompt tokens, 2 decoded";
    ASSERT_EQ(hand_offs->size(), resident->size());
    ASSERT_EQ(cpu->size(), resident->size());
    const auto near = [](const std::vector<std::vector<float>>& a,
                         const std::vector<std::vector<float>>& b, float tolerance) {
        if (a.size() != b.size()) {
            return false;
        }
        for (std::size_t l = 0; l < a.size(); ++l) {
            if (a[l].size() != b[l].size()) {
                return false;
            }
            for (std::size_t i = 0; i < a[l].size(); ++i) {
                if (std::abs(a[l][i] - b[l][i]) > tolerance) {
                    return false;
                }
            }
        }
        return true;
    };
    for (std::size_t t = 0; t < resident->size(); ++t) {
        const auto& r = (*resident)[t];
        const auto& h = (*hand_offs)[t];
        const auto& c = (*cpu)[t];
        EXPECT_EQ(r.token, static_cast<std::int64_t>(t));
        EXPECT_EQ(r.prefill, t < 3) << "token " << t;
        // The same kernels on the same inputs: the same bits, so the same lines.
        EXPECT_EQ(h.token, r.token);
        EXPECT_EQ(h.prefill, r.prefill);
        EXPECT_EQ(h.experts, r.experts) << "token " << t;
        EXPECT_EQ(h.guess1, r.guess1) << "token " << t;
        EXPECT_EQ(h.guess2, r.guess2) << "token " << t;
        EXPECT_TRUE(near(h.guess1_p, r.guess1_p, 0.0f)) << "token " << t;
        EXPECT_TRUE(near(h.guess2_p, r.guess2_p, 0.0f)) << "token " << t;
        // The CPU runner: the same choices and rankings.
        EXPECT_EQ(c.token, r.token);
        EXPECT_EQ(c.prefill, r.prefill);
        EXPECT_EQ(c.experts, r.experts) << "token " << t;
        EXPECT_EQ(c.guess1, r.guess1) << "token " << t;
        EXPECT_EQ(c.guess2, r.guess2) << "token " << t;
        EXPECT_TRUE(near(c.guess1_p, r.guess1_p, 1.5e-4f)) << "token " << t;
        EXPECT_TRUE(near(c.guess2_p, r.guess2_p, 1.5e-4f)) << "token " << t;
        // The shape of the synthetic model: 3 layers, 2 of 4 experts per token.
        ASSERT_EQ(r.experts.size(), 3u);
        EXPECT_EQ(r.experts[2].size(), 2u);
        EXPECT_TRUE(r.guess1[0].empty()) << "layer 0 has no layer before it";
        EXPECT_EQ(r.guess1[1].size(), 4u) << "all 4 experts, ranked";
        EXPECT_TRUE(r.guess2[1].empty()) << "layer 1 has no layer two before it";
        EXPECT_EQ(r.guess2[2].size(), 4u);
    }
}

} // namespace
} // namespace macinfer::gpt_oss
