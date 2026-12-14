// Tests for the sampler: greedy ties, seeds, the top-p cut and the sampled frequencies.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "sampler/sampler.hpp"

namespace macinfer::sampler {
namespace {

TEST(Sampler, ArgmaxTakesTheFirstOfEqualValuesAndSkipsNaN) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(argmax(std::vector<float>{1.0f, 3.0f, 3.0f, 2.0f}), 1);
    EXPECT_EQ(argmax(std::vector<float>{nan, -5.0f, nan}), 1);
    EXPECT_EQ(argmax(std::vector<float>{}), -1);
    EXPECT_EQ(argmax(std::vector<float>{nan}), -1);
}

TEST(Sampler, ArgmaxVectorizedEdgeCases) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    // All NaNs across multiple SIMD blocks and tail.
    EXPECT_EQ(argmax(std::vector<float>(37, nan)), -1);

    // Single -infinity surrounded by NaNs must win.
    for (std::size_t pos : {std::size_t{0}, std::size_t{15}, std::size_t{16}, std::size_t{36}}) {
        std::vector<float> v(37, nan);
        v[pos] = -inf;
        EXPECT_EQ(argmax(v), static_cast<std::int32_t>(pos));
    }

    // -0.0f before +0.0f keeps the earlier index because IEEE 754 treats them as equal.
    std::vector<float> zeros(40, -1.0f);
    zeros[17] = -0.0f;
    zeros[25] = +0.0f;
    EXPECT_EQ(argmax(zeros), 17);

    // Ties at every offset inside a 16-wide SIMD block and in the scalar tail.
    for (std::size_t n = 1; n <= 35; ++n) {
        for (std::size_t first = 0; first < n; ++first) {
            std::vector<float> v(n, -10.0f);
            v[first] = 4.25f;
            if (first + 1 < n) {
                v[n - 1] = 4.25f;
            }
            EXPECT_EQ(argmax(v), static_cast<std::int32_t>(first));
        }
    }

    // Full Qwen 4 vocabulary size (248,320 logits) with maximum near the end.
    std::vector<float> vocab(248320, -2.5f);
    vocab[12345] = nan;
    vocab[248317] = 19.75f;
    vocab[248319] = 19.75f;
    EXPECT_EQ(argmax(vocab), 248317);
}

TEST(Sampler, GreedyAtTemperatureZero) {
    Sampler sampler({.temperature = 0.0f});
    for (int i = 0; i < 10; ++i) {
        auto id = sampler.sample(std::vector<float>{0.1f, 2.0f, -1.0f});
        ASSERT_TRUE(id);
        EXPECT_EQ(*id, 1);
    }
}

TEST(Sampler, SameSeedGivesTheSameTokens) {
    const std::vector<float> logits{0.0f, 0.5f, 1.0f, 1.5f, 2.0f};
    Sampler a({.temperature = 1.0f, .seed = 7});
    Sampler b({.temperature = 1.0f, .seed = 7});
    for (int i = 0; i < 100; ++i) {
        EXPECT_EQ(*a.sample(logits), *b.sample(logits));
    }
}

TEST(Sampler, FrequenciesFollowTheSoftmax) {
    // log probabilities of 0.1, 0.2 and 0.7: at temperature 1 the draws follow them.
    const std::vector<float> logits{std::log(0.1f), std::log(0.2f), std::log(0.7f)};
    Sampler sampler({.temperature = 1.0f, .seed = 123});
    std::vector<int> counts(3, 0);
    constexpr int kDraws = 20000;
    for (int i = 0; i < kDraws; ++i) {
        counts[static_cast<std::size_t>(*sampler.sample(logits))] += 1;
    }
    EXPECT_NEAR(counts[0] / double(kDraws), 0.1, 0.015);
    EXPECT_NEAR(counts[1] / double(kDraws), 0.2, 0.015);
    EXPECT_NEAR(counts[2] / double(kDraws), 0.7, 0.015);
}

TEST(Sampler, TopPDropsTheUnlikelyTail) {
    // Sorted: 0.7, then 0.2 (sum 0.9 >= 0.75). The 0.1 token is outside the nucleus.
    const std::vector<float> logits{std::log(0.1f), std::log(0.2f), std::log(0.7f)};
    Sampler sampler({.temperature = 1.0f, .top_p = 0.75f, .seed = 5});
    for (int i = 0; i < 5000; ++i) {
        EXPECT_NE(*sampler.sample(logits), 0);
    }
    // A tiny top_p keeps only the most likely token.
    Sampler narrow({.temperature = 1.0f, .top_p = 1e-6f, .seed = 5});
    for (int i = 0; i < 100; ++i) {
        EXPECT_EQ(*narrow.sample(logits), 2);
    }
}

TEST(Sampler, TopPPartialSortAndFallbackMatchExactNucleus) {
    // Peaked 2048-token vocab: top 3 tokens hold >99% mass (exercises fast partial_sort path).
    std::vector<float> peaked(2048, -20.0f);
    peaked[500] = 2.0f;
    peaked[1000] = 1.0f;
    peaked[1500] = 0.0f;
    Sampler peaked_sampler({.temperature = 1.0f, .top_p = 0.9f, .seed = 19});
    for (int i = 0; i < 500; ++i) {
        const auto id = peaked_sampler.sample(peaked);
        ASSERT_TRUE(id);
        EXPECT_TRUE(*id == 500 || *id == 1000 || *id == 1500) << "unexpected id " << *id;
    }

    // Uniform 1024-token vocab with top_p = 0.5 needs 512 tokens (>256, exercises tail sort).
    // Equal weights break ties by lower token ID, so only IDs [0, 512) are in the nucleus.
    const std::vector<float> uniform(1024, 0.0f);
    Sampler flat_sampler({.temperature = 1.0f, .top_p = 0.5f, .seed = 23});
    bool saw_over_256 = false;
    for (int i = 0; i < 1000; ++i) {
        const auto id = flat_sampler.sample(uniform);
        ASSERT_TRUE(id);
        EXPECT_LT(*id, 512);
        if (*id >= 256) {
            saw_over_256 = true;
        }
    }
    EXPECT_TRUE(saw_over_256);
}

TEST(Sampler, RejectsBadInput) {
    Sampler sampler({.temperature = 1.0f});
    EXPECT_FALSE(sampler.sample(std::vector<float>{}));
    Sampler bad_p({.temperature = 1.0f, .top_p = 0.0f});
    EXPECT_FALSE(bad_p.sample(std::vector<float>{1.0f}));
    Sampler bad_t({.temperature = -1.0f});
    EXPECT_FALSE(bad_t.sample(std::vector<float>{1.0f}));
}

} // namespace
} // namespace macinfer::sampler
