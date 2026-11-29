// Tests for the cache simulator (ADR-012) on small hand-made traces: hits and misses with no
// prefetch, the LRU baseline, the CPU and GPU orders of acquire and guesses, a right and a
// wrong guess, the reserve that guesses leave, guesses two layers ahead, the probability
// floor, warmup, and bad input. The check against a real run is in
// bench/README.md, "Routing traces".
#include <gtest/gtest.h>

#include "experts/cache_simulator.hpp"

namespace macinfer::experts {
namespace {

// A token with the given choices per layer and no guesses.
TokenRouting token(std::vector<std::vector<int>> experts) {
    TokenRouting t;
    const auto layers = experts.size();
    t.experts = std::move(experts);
    t.guess1.resize(layers);
    t.guess1_p.resize(layers);
    t.guess2.resize(layers);
    t.guess2_p.resize(layers);
    return t;
}

TEST(CacheSimulator, HitsAndMissesWithoutPrefetch) {
    const std::vector<TokenRouting> tokens = {token({{0, 1}}), token({{0, 1}}), token({{2, 3}})};
    auto result = simulate(tokens, 1, 4, {.slots = 2});
    ASSERT_TRUE(result) << result.error().describe();
    EXPECT_EQ(result->tokens, 3u);
    EXPECT_EQ(result->hits, 2u);
    EXPECT_EQ(result->misses, 4u) << "token 3 evicts both experts of token 1";
    EXPECT_EQ(result->reads(), 4u);
    EXPECT_EQ(result->layer_lookups, (std::vector<std::uint64_t>{6}));
}

TEST(CacheSimulator, TheLruBaselineForgetsAFrequentExpert) {
    // Expert 0 has three uses, then experts 1 and 2 come once each, then expert 0 again.
    const std::vector<TokenRouting> tokens = {token({{0}}), token({{0}}), token({{0}}),
                                              token({{1}}), token({{2}}), token({{0}})};
    auto scores = simulate(tokens, 1, 4, {.slots = 2});
    auto lru = simulate(tokens, 1, 4, {.slots = 2, .policy = {.eviction = Eviction::Lru}});
    ASSERT_TRUE(scores) << scores.error().describe();
    ASSERT_TRUE(lru) << lru.error().describe();
    EXPECT_EQ(scores->misses, 3u) << "expert 2 evicts expert 1, so expert 0 hits at the end";
    EXPECT_EQ(lru->misses, 4u) << "expert 2 evicts expert 0, the oldest last use";
}

TEST(CacheSimulator, TheGpuOrderKeepsTheExpertsOfTheAcquiredLayer) {
    // Two layers, 2 slots, 1 guess. In token 1, the CPU runner's order places the guess for
    // layer 1 before layer 0 takes its expert. In one pool the guess evicts that expert, which
    // layer 0 then misses. In the GPU runners' order, layer 0 holds its expert first.
    auto first = token({{0}, {1}});
    first.guess1[1] = {1};
    auto second = token({{0}, {1}});
    second.guess1[1] = {2};
    const std::vector<TokenRouting> tokens = {first, second};
    const auto misses = [&](bool shared, bool acquire_first) {
        const auto result = simulate(tokens, 2, 4,
                                     {.slots = 2,
                                      .policy = {.shared_pool = shared},
                                      .guesses = 1,
                                      .acquire_first = acquire_first});
        EXPECT_TRUE(result) << result.error().describe();
        return result ? result->misses : 0u;
    };
    EXPECT_EQ(misses(true, false), 3u) << "one pool, CPU order";
    EXPECT_EQ(misses(true, true), 2u) << "one pool, GPU order";
    EXPECT_EQ(misses(false, false), 2u) << "quotas, CPU order";
    EXPECT_EQ(misses(false, true), 2u) << "quotas, GPU order";
}

TEST(CacheSimulator, ARightGuessIsAPrefetchHit) {
    auto t = token({{0}, {2}});
    t.guess1[1] = {2};
    t.guess1_p[1] = {0.9f};
    auto result = simulate(std::vector{t}, 2, 4,
                           {.slots = 4, .guesses = 1, .depth = 1, .prefetch_reserve = 1});
    ASSERT_TRUE(result) << result.error().describe();
    EXPECT_EQ(result->prefetch_reads, 1u);
    EXPECT_EQ(result->prefetch_hits, 1u);
    EXPECT_EQ(result->hits, 1u);
    EXPECT_EQ(result->misses, 1u) << "only layer 0, which no guess covers";
    EXPECT_EQ(result->reads(), 2u);
}

TEST(CacheSimulator, AWrongGuessIsReadOrCancelled) {
    auto t = token({{0}, {3}});
    t.guess1[1] = {2};
    t.guess1_p[1] = {0.9f};
    const SimConfig read_all{.slots = 4, .guesses = 1, .prefetch_reserve = 1};
    auto read = simulate(std::vector{t}, 2, 4, read_all);
    ASSERT_TRUE(read) << read.error().describe();
    EXPECT_EQ(read->prefetch_hits, 0u);
    EXPECT_EQ(read->misses, 2u);
    EXPECT_EQ(read->reads(), 3u) << "the wrong guess costs a read";

    SimConfig cancel = read_all;
    cancel.cancel_wrong = true;
    auto cancelled = simulate(std::vector{t}, 2, 4, cancel);
    ASSERT_TRUE(cancelled);
    EXPECT_EQ(cancelled->cancelled, 1u);
    EXPECT_EQ(cancelled->reads(), 2u);
}

TEST(CacheSimulator, GuessesLeaveTheReserveFree) {
    auto t = token({{0}, {2}});
    t.guess1[1] = {2};
    t.guess1_p[1] = {0.9f};
    auto result = simulate(std::vector{t}, 2, 4, {.slots = 4, .guesses = 1, .prefetch_reserve = 4});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->prefetch_reads, 0u) << "4 free slots, all of them reserved";
}

TEST(CacheSimulator, DepthTwoUsesTheSecondGuess) {
    auto t = token({{0}, {1}, {3}});
    t.guess2[2] = {3};
    t.guess2_p[2] = {0.8f};
    auto deep = simulate(std::vector{t}, 3, 4,
                         {.slots = 6, .guesses = 1, .depth = 2, .prefetch_reserve = 1});
    ASSERT_TRUE(deep) << deep.error().describe();
    EXPECT_EQ(deep->prefetch_hits, 1u);
    auto shallow = simulate(std::vector{t}, 3, 4,
                            {.slots = 6, .guesses = 1, .depth = 1, .prefetch_reserve = 1});
    ASSERT_TRUE(shallow);
    EXPECT_EQ(shallow->prefetch_reads, 0u) << "the trace has no guess one layer ahead";
}

TEST(CacheSimulator, TheProbabilityFloorStopsGuesses) {
    auto t = token({{0}, {2}});
    t.guess1[1] = {2, 1};
    t.guess1_p[1] = {0.6f, 0.1f};
    auto result =
        simulate(std::vector{t}, 2, 4,
                 {.slots = 6, .guesses = 2, .min_probability = 0.5f, .prefetch_reserve = 1});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->prefetch_reads, 1u) << "expert 1 is below the floor";
}

TEST(CacheSimulator, WarmupTokensAreNotCounted) {
    const std::vector<TokenRouting> tokens = {token({{0, 1}}), token({{0, 1}})};
    auto result = simulate(tokens, 1, 4, {.slots = 2, .warmup = 1});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->tokens, 1u);
    EXPECT_EQ(result->hits, 2u);
    EXPECT_EQ(result->misses, 0u);
}

TEST(CacheSimulator, BadInput) {
    const std::vector<TokenRouting> tokens = {token({{0, 9}})};
    EXPECT_FALSE(simulate(tokens, 1, 4, {.slots = 2})) << "expert 9 of 4";
    EXPECT_FALSE(simulate(tokens, 0, 4, {.slots = 2}));
    EXPECT_FALSE(simulate(std::vector{token({{0}})}, 1, 4, {.slots = 2, .depth = 3}));
    EXPECT_FALSE(simulate(std::vector{token({{0}, {1}})}, 1, 4, {.slots = 2}))
        << "the trace has more layers than the model";
    EXPECT_FALSE(simulate(std::vector{token({{0, 1, 2}})}, 1, 4, {.slots = 2}))
        << "two slots cannot hold three experts of one step";
}

} // namespace
} // namespace macinfer::experts
