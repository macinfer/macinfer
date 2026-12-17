// Tests for the expert table and the cache policy: quotas, eviction order, the in-use and
// loading rules, score halving, quota moves, saved scores, and the LRU and one-pool
// baselines of ADR-050. No I/O and no GPU.
#include <gtest/gtest.h>

#include "experts/cache_policy.hpp"
#include "experts/expert_table.hpp"
#include "test_support.hpp"

namespace macinfer::experts {
namespace {

ExpertIndex make_index(int layers, int experts) {
    ExpertIndex index;
    for (int l = 0; l < layers; ++l) {
        ExpertLayer layer;
        layer.layer = l;
        layer.num_experts = experts;
        layer.parts = {{"w", DType::U8, {100}, 0, 100}};
        index.layers.push_back(layer);
    }
    layout_experts(index.layers);
    return index;
}

// Puts an expert into a slot, as the store does after a read.
void place(ExpertTable& table, const CachePolicy& policy, ExpertId id, std::uint64_t completed) {
    const auto choice = policy.choose_slot(table, id.layer, completed);
    ASSERT_TRUE(choice);
    if (choice->victim) {
        table.release(choice->slot);
    }
    table.assign(choice->slot, id);
}

TEST(ExpertTable, AssignAndRelease) {
    ExpertTable table(make_index(2, 4), 3);
    EXPECT_EQ(table.free_count(), 3u);
    EXPECT_EQ(table.at({1, 2}).file_offset, (4 + 2) * kRecordAlignment);
    table.assign(0, {1, 2});
    EXPECT_EQ(table.at({1, 2}).slot, 0);
    EXPECT_EQ(table.owner(0), (ExpertId{1, 2}));
    EXPECT_EQ(table.resident_count(1), 1);
    EXPECT_EQ(table.free_count(), 2u);
    table.release(0);
    EXPECT_EQ(table.at({1, 2}).slot, -1);
    EXPECT_FALSE(table.owner(0));
    EXPECT_EQ(table.resident_count(1), 0);
    EXPECT_TRUE(table.resident_experts(1).empty());
}

TEST(ExpertTable, ResidentListAndFreeSlotsStayConsistentAcrossMutations) {
    ExpertTable table(make_index(2, 8), 5);
    // Assign out of order and remove middle slots from the free stack via lend/retire.
    table.assign(2, {0, 5});
    table.assign(0, {0, 1});
    table.assign(4, {0, 7});
    EXPECT_EQ(table.free_count(), 2u);
    EXPECT_EQ(table.resident_count(0), 3);

    table.lend(1);
    table.retire(3);
    EXPECT_EQ(table.free_count(), 0u);
    EXPECT_FALSE(table.free_slot());
    EXPECT_TRUE(table.lent(1));
    EXPECT_TRUE(table.retired(3));

    // Releasing an interior resident expert swaps the tail into its spot.
    table.release(0); // releases {0, 1}
    EXPECT_EQ(table.resident_count(0), 2);
    EXPECT_EQ(table.free_count(), 1u);
    EXPECT_EQ(table.free_slot(), 0);

    // Return the lent slot and confirm both free slots can be assigned again.
    table.take_back(1);
    EXPECT_FALSE(table.lent(1));
    EXPECT_EQ(table.free_count(), 2u);

    // Equal scores must still evict the lowest expert id even after resident swaps.
    CachePolicy policy(2, 5);
    table.assign(0, {0, 2});
    table.assign(1, {1, 0});
    table.at({0, 5}).score = 1.0f;
    table.at({0, 7}).score = 1.0f;
    table.at({0, 2}).score = 1.0f;
    const auto choice = policy.choose_slot(table, 0, 0);
    ASSERT_TRUE(choice);
    EXPECT_EQ(choice->victim, (ExpertId{0, 2}));
}

TEST(CachePolicy, EqualQuotasThatSumToTheSlots) {
    const CachePolicy policy(3, 10);
    EXPECT_EQ(policy.quota(0), 4);
    EXPECT_EQ(policy.quota(1), 3);
    EXPECT_EQ(policy.quota(2), 3);
}

TEST(CachePolicy, AQuotaNeverMakesAReadFail) {
    // 3 layers share 3 slots, one each. Layer 2's slot is loading and layer 1's is in use,
    // so the only slot that a read can take is layer 0's, which is within its quota.
    ExpertTable table(make_index(3, 4), 3);
    CachePolicy policy(3, 3);
    place(table, policy, {0, 0}, 0);
    place(table, policy, {1, 0}, 0);
    place(table, policy, {2, 0}, 0);
    table.at({1, 0}).in_use_until = 5;
    table.at({2, 0}).loading = true;
    const auto choice = policy.choose_slot(table, 1, 0);
    ASSERT_TRUE(choice);
    EXPECT_EQ(choice->victim, (ExpertId{0, 0}));
    table.at({0, 0}).in_use_until = 5;
    EXPECT_FALSE(policy.choose_slot(table, 1, 0)) << "now every slot is loading or in use";
}

TEST(CachePolicy, EvictsTheLowestScoreOfTheLayer) {
    ExpertTable table(make_index(1, 8), 3);
    CachePolicy policy(1, 3);
    for (int e = 0; e < 3; ++e) {
        place(table, policy, {0, e}, 0);
    }
    table.at({0, 0}).score = 5;
    table.at({0, 1}).score = 1; // lowest
    table.at({0, 2}).score = 3;
    const auto choice = policy.choose_slot(table, 0, 0);
    ASSERT_TRUE(choice);
    EXPECT_EQ(choice->victim, (ExpertId{0, 1}));
    EXPECT_EQ(choice->slot, table.at({0, 1}).slot);
}

TEST(CachePolicy, LruEvictsTheOldestLastUse) {
    // Expert 0 has the most uses, but its last use is the oldest.
    const auto victim = [](Eviction eviction) {
        ExpertTable table(make_index(1, 8), 3);
        CachePolicy policy(1, 3, {.eviction = eviction});
        for (int e = 0; e < 3; ++e) {
            place(table, policy, {0, e}, 0);
        }
        for (const int e : {0, 0, 0, 1, 2}) {
            policy.record_lookup(table, {0, e}, true);
        }
        const auto choice = policy.choose_slot(table, 0, 0);
        return choice ? choice->victim : std::nullopt;
    };
    EXPECT_EQ(victim(Eviction::Scores), (ExpertId{0, 1})) << "the lowest score, lower id on a tie";
    EXPECT_EQ(victim(Eviction::Lru), (ExpertId{0, 0})) << "the oldest last use, whatever the score";
}

TEST(CachePolicy, LruEvictsAnExpertWithNoLookupFirst) {
    // An expert that was never looked up, such as a first-time guess that its layer did not
    // take, has last use 0, so it leaves before any used expert. A guess that comes back after
    // an eviction keeps the number of its old lookup (ADR-050).
    ExpertTable table(make_index(1, 8), 2);
    CachePolicy policy(1, 2, {.eviction = Eviction::Lru});
    place(table, policy, {0, 0}, 0);
    place(table, policy, {0, 1}, 0);
    policy.record_lookup(table, {0, 0}, true);
    const auto choice = policy.choose_slot(table, 0, 0);
    ASSERT_TRUE(choice);
    EXPECT_EQ(choice->victim, (ExpertId{0, 1}));
}

TEST(CachePolicy, LruEvictsTheLeastRecentUseNotTheFirst) {
    // Expert 0 comes first, but its second use is newer than the use of expert 1. LRU evicts
    // expert 1. An eviction by first use (FIFO) would evict expert 0.
    ExpertTable table(make_index(1, 8), 2);
    CachePolicy policy(1, 2, {.eviction = Eviction::Lru});
    place(table, policy, {0, 0}, 0);
    place(table, policy, {0, 1}, 0);
    for (const int e : {0, 1, 0}) {
        policy.record_lookup(table, {0, e}, true);
    }
    const auto choice = policy.choose_slot(table, 0, 0);
    ASSERT_TRUE(choice);
    EXPECT_EQ(choice->victim, (ExpertId{0, 1}));
}

TEST(CachePolicy, LruComparesLastUsesAcrossLayers) {
    // In one pool, layer 1's expert has the older last use, so it leaves. On a tie the expert
    // of the lower layer would leave: one lookup counter for all layers prevents that tie.
    ExpertTable table(make_index(2, 4), 2);
    CachePolicy policy(2, 2, {.eviction = Eviction::Lru, .shared_pool = true});
    place(table, policy, {1, 0}, 0);
    place(table, policy, {0, 0}, 0);
    policy.record_lookup(table, {1, 0}, true);
    policy.record_lookup(table, {0, 0}, true);
    const auto choice = policy.choose_slot(table, 0, 0);
    ASSERT_TRUE(choice);
    EXPECT_EQ(choice->victim, (ExpertId{1, 0}));
}

TEST(CachePolicy, ASharedPoolEvictsTheWeakestExpertOfAnyLayer) {
    // Two layers with one slot each. With quotas, layer 0 must evict its own expert. In one
    // pool, it evicts layer 1's expert, which has the lower score.
    const auto victim = [](bool shared) {
        ExpertTable table(make_index(2, 4), 2);
        CachePolicy policy(2, 2, {.shared_pool = shared});
        place(table, policy, {0, 0}, 0);
        place(table, policy, {1, 0}, 0);
        table.at({0, 0}).score = 5;
        table.at({1, 0}).score = 1;
        const auto choice = policy.choose_slot(table, 0, 0);
        return choice ? choice->victim : std::nullopt;
    };
    EXPECT_EQ(victim(false), (ExpertId{0, 0}));
    EXPECT_EQ(victim(true), (ExpertId{1, 0}));
}

TEST(CachePolicy, ASharedPoolTakesAFreeSlotAboveTheQuota) {
    // Layer 0 holds its quota of 2 of 4 slots, and 2 slots are free.
    for (const bool shared : {false, true}) {
        ExpertTable table(make_index(2, 4), 4);
        CachePolicy policy(2, 4, {.shared_pool = shared});
        place(table, policy, {0, 0}, 0);
        place(table, policy, {0, 1}, 0);
        const auto choice = policy.choose_slot(table, 0, 0);
        ASSERT_TRUE(choice);
        if (shared) {
            EXPECT_FALSE(choice->victim) << "one pool: the free slot";
        } else {
            EXPECT_TRUE(choice->victim) << "quotas: the layer evicts its own expert";
        }
    }
}

TEST(CachePolicy, ASharedPoolEvictsFromTheAskingLayerOrFails) {
    // Layer 1's expert is in use until timeline value 5. One pool must then evict layer 0's
    // own expert, and it must fail when that expert is in use too.
    ExpertTable table(make_index(2, 4), 2);
    CachePolicy policy(2, 2, {.shared_pool = true});
    place(table, policy, {0, 0}, 0);
    place(table, policy, {1, 0}, 0);
    table.at({1, 0}).in_use_until = 5;
    const auto choice = policy.choose_slot(table, 0, 0);
    ASSERT_TRUE(choice);
    EXPECT_EQ(choice->victim, (ExpertId{0, 0}));
    table.at({0, 0}).in_use_until = 5;
    EXPECT_FALSE(policy.choose_slot(table, 0, 0)) << "every slot is in use";
}

TEST(CachePolicy, NeverEvictsInUseOrLoading) {
    ExpertTable table(make_index(1, 8), 2);
    CachePolicy policy(1, 2);
    place(table, policy, {0, 0}, 0);
    place(table, policy, {0, 1}, 0);
    table.at({0, 0}).in_use_until = 10; // a command buffer up to 10 reads it
    table.at({0, 1}).loading = true;
    EXPECT_FALSE(policy.choose_slot(table, 0, 9)) << "nothing can leave yet";

    table.at({0, 1}).loading = false;
    table.at({0, 1}).in_use_until = 12;
    const auto choice = policy.choose_slot(table, 0, 10);
    ASSERT_TRUE(choice) << "the timeline reached 10, so expert 0 can leave";
    EXPECT_EQ(choice->victim, (ExpertId{0, 0}));
}

TEST(CachePolicy, ScoresHalveEveryPeriod) {
    ExpertTable table(make_index(1, 2), 2);
    CachePolicy policy(1, 2, {.halving_period = 4, .rebalance_period = 0});
    policy.record_lookup(table, {0, 0}, false);
    policy.record_lookup(table, {0, 0}, true);
    EXPECT_FLOAT_EQ(table.at({0, 0}).score, 2.0f);
    for (int t = 0; t < 3; ++t) {
        policy.end_token(table);
    }
    EXPECT_FLOAT_EQ(table.at({0, 0}).score, 2.0f);
    policy.end_token(table);
    EXPECT_FLOAT_EQ(table.at({0, 0}).score, 1.0f);
    EXPECT_EQ(policy.stats(0).hits, 1u);
    EXPECT_EQ(policy.stats(0).misses, 1u);
}

TEST(CachePolicy, QuotaMovesToTheLayerWithMoreMisses) {
    ExpertTable table(make_index(2, 8), 8);
    CachePolicy policy(2, 8, {.halving_period = 0, .rebalance_period = 2});
    EXPECT_EQ(policy.quota(0), 4);
    // Layer 0 always hits, layer 1 always misses.
    for (int t = 0; t < 2; ++t) {
        policy.record_lookup(table, {0, 0}, true);
        policy.record_lookup(table, {1, 0}, false);
        policy.end_token(table);
    }
    EXPECT_EQ(policy.quota(0), 3);
    EXPECT_EQ(policy.quota(1), 5);
}

TEST(CachePolicy, SlotsFollowAQuotaMoveLazily) {
    ExpertTable table(make_index(2, 8), 4);
    CachePolicy policy(2, 4, {.halving_period = 0, .rebalance_period = 1});
    for (int e = 0; e < 2; ++e) {
        place(table, policy, {0, e}, 0);
        place(table, policy, {1, e}, 0);
    }
    // Layer 1 misses, so it takes one slot of quota from layer 0.
    policy.record_lookup(table, {1, 0}, false);
    policy.record_lookup(table, {0, 0}, true);
    policy.end_token(table);
    ASSERT_EQ(policy.quota(1), 3);
    // Layer 1 is under quota and no slot is free: the slot comes from layer 0.
    const auto choice = policy.choose_slot(table, 1, 0);
    ASSERT_TRUE(choice);
    ASSERT_TRUE(choice->victim);
    EXPECT_EQ(choice->victim->layer, 0);
}

TEST(CachePolicy, SavedScoresComeBack) {
    test::TempDir dir;
    ExpertTable table(make_index(2, 3), 6);
    CachePolicy policy(2, 6);
    table.at({0, 1}).score = 7.5f;
    table.at({1, 2}).score = 3.0f;
    ASSERT_TRUE(policy.save_scores(table, dir / "scores.json"));

    ExpertTable fresh(make_index(2, 3), 6);
    ASSERT_TRUE(policy.load_scores(fresh, dir / "scores.json"));
    EXPECT_FLOAT_EQ(fresh.at({0, 1}).score, 7.5f);
    EXPECT_FLOAT_EQ(fresh.at({1, 2}).score, 3.0f);

    const auto order = policy.warm_start_order(fresh);
    ASSERT_EQ(order.size(), 2u);
    EXPECT_EQ(order[0], (ExpertId{0, 1}));

    ExpertTable other_model(make_index(3, 3), 6);
    EXPECT_FALSE(policy.load_scores(other_model, dir / "scores.json"));
}

} // namespace
} // namespace macinfer::experts
