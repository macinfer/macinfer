// Tests for the expert store on a real repacked file, real reader threads and real GPU
// memory. The main invariant: after acquire(), each slot holds exactly the bytes of its
// expert's record, whatever the cache budget (design doc: Correctness and testing,
// "Streaming" level).
#include <gtest/gtest.h>

#include <algorithm>
#include <thread>

#include <cstring>
#include <random>

#include "core/safetensors.hpp"
#include "core/trace.hpp"
#include "experts/expert_store.hpp"
#include "experts/prefetcher.hpp"
#include "experts/repack.hpp"
#include "metal/command_queue.hpp"
#include "metal/foundation.hpp"
#include "model/gpt_oss/config.hpp"
#include "model/synthetic_gpt_oss.hpp"
#include "test_support.hpp"

namespace macinfer::experts {
namespace {

class ExpertStoreTest : public ::testing::Test {
protected:
    void SetUp() override {
        test::write_synthetic_gpt_oss(model_.path(), {.layers = 3, .experts = 8});
        auto config = gpt_oss::GptOssConfig::load(model_ / "config.json");
        ASSERT_TRUE(config);
        auto checkpoint = Checkpoint::open(model_.path());
        ASSERT_TRUE(checkpoint);
        ASSERT_TRUE(repack(*checkpoint, gpt_oss::repack_spec(*config), repacked_.path()));
        auto index = read_expert_index(repacked_ / "experts.json");
        ASSERT_TRUE(index);
        index_ = *index;
        auto data = read_text_file(repacked_ / "experts.bin");
        ASSERT_TRUE(data);
        file_bytes_ = std::move(*data);
        auto device = metal::Device::create_default();
        ASSERT_TRUE(device);
        device_.emplace(std::move(*device));
    }

    std::unique_ptr<ExpertStore> open_store(std::size_t slots, ReaderConfig reader = {},
                                            int prefetch_reserve = 0) {
        StoreConfig config;
        config.pool_bytes = slots * index_.slot_size();
        config.reader = reader;
        config.prefetch_reserve = prefetch_reserve;
        config.policy.rebalance_period = 0;
        auto store = ExpertStore::open(*device_, repacked_.path(), config);
        EXPECT_TRUE(store) << store.error().describe();
        return store ? std::move(*store) : nullptr;
    }

    // True when the slot holds exactly the record of (layer, expert).
    bool slot_matches(const ExpertStore& store, int slot, int layer, int expert) const {
        const ExpertLayer& info = index_.layers[static_cast<std::size_t>(layer)];
        const auto offset = info.offsets[static_cast<std::size_t>(expert)];
        return std::memcmp(store.pool().data(slot), file_bytes_.data() + offset,
                           info.record_size) == 0;
    }

    test::TempDir model_;
    test::TempDir repacked_;
    ExpertIndex index_;
    std::string file_bytes_;
    std::optional<metal::Device> device_;
};

TEST_F(ExpertStoreTest, AcquireLoadsTheRightBytes) {
    const metal::ScopedPool pool;
    auto store = open_store(6);
    ASSERT_TRUE(store);
    EXPECT_EQ(store->pool().num_slots(), 6u);
    const std::vector<int> experts{5, 2};
    const auto before = trace::totals();
    AcquireInfo info;
    auto slots = store->acquire(1, experts, 1, 0, &info);
    ASSERT_TRUE(slots) << slots.error().describe();
    EXPECT_EQ(info.misses, 2);
    EXPECT_EQ(info.hits, 0);
    EXPECT_EQ(info.read_bytes, 2u * store->index().layers[1].record_size);
    EXPECT_GE(info.wait_seconds, 0.0);
    ASSERT_EQ(slots->size(), 2u);
    EXPECT_TRUE(slot_matches(*store, (*slots)[0], 1, 5));
    EXPECT_TRUE(slot_matches(*store, (*slots)[1], 1, 2));
    EXPECT_EQ(store->stats().misses, 2u);

    // The same experts again: hits, same slots, no new reads.
    auto again = store->acquire(1, experts, 2, 1, &info);
    ASSERT_TRUE(again);
    EXPECT_EQ(info.hits, 2);
    EXPECT_EQ(info.misses, 0);
    EXPECT_EQ(info.read_bytes, 0u);
    EXPECT_EQ(*again, *slots);
    EXPECT_EQ(store->stats().hits, 2u);
    EXPECT_EQ(store->stats().reader.requests, 2u);

    // Each acquire() is one cache-policy interval. A wait interval is one real wait: the
    // first call waits for its two reads once or twice, the second, all hits, never.
    const auto phases = trace::totals() - before;
    EXPECT_EQ(phases.count_of(trace::Phase::CachePolicy), 2u);
    EXPECT_GE(phases.count_of(trace::Phase::ExpertWait), 1u);
    EXPECT_LE(phases.count_of(trace::Phase::ExpertWait), 2u);
}

// The design doc's streaming invariant, under a budget of 2 slots per layer and random
// routing: every acquired slot holds its expert's exact bytes, at every step.
TEST_F(ExpertStoreTest, BitIdenticalUnderARandomWorkload) {
    const metal::ScopedPool pool;
    auto store = open_store(6, {.threads = 3, .chunk_bytes = 8192});
    ASSERT_TRUE(store);
    std::mt19937 rng(42); // NOLINT(bugprone-random-generator-seed): repeatable failures
    std::uniform_int_distribution<int> pick(0, 7);
    std::uint64_t timeline = 0;
    for (int token = 0; token < 200; ++token) {
        for (int layer = 0; layer < 3; ++layer) {
            int a = pick(rng);
            int b = pick(rng);
            while (b == a) {
                b = pick(rng);
            }
            const std::vector<int> experts{a, b};
            // The GPU finished everything before this step.
            auto slots = store->acquire(layer, experts, timeline + 1, timeline);
            ASSERT_TRUE(slots) << "token " << token << ": " << slots.error().describe();
            ASSERT_NE((*slots)[0], (*slots)[1]);
            ASSERT_TRUE(slot_matches(*store, (*slots)[0], layer, a)) << "token " << token;
            ASSERT_TRUE(slot_matches(*store, (*slots)[1], layer, b)) << "token " << token;
            timeline += 1;
        }
        store->end_token();
    }
    const auto stats = store->stats();
    EXPECT_EQ(stats.hits + stats.misses, 200u * 3 * 2);
    EXPECT_GT(stats.hits, 0u);
    EXPECT_GT(stats.evictions, 0u);
    EXPECT_EQ(stats.reader.bytes, stats.misses * index_.slot_size());
}

TEST_F(ExpertStoreTest, SlotsInUseByTheGpuAreNotEvicted) {
    const metal::ScopedPool pool;
    auto store = open_store(3); // one slot per layer
    ASSERT_TRUE(store);
    // Fill all three slots with experts that command buffers up to 5 will read.
    for (int layer = 0; layer < 3; ++layer) {
        ASSERT_TRUE(
            store->acquire(layer, std::vector<int>{1}, /*use_until=*/5, /*completed_value=*/0));
    }
    // The GPU has not reached 5, so no slot can be reused.
    auto blocked = store->acquire(0, std::vector<int>{2}, 6, 4);
    ASSERT_FALSE(blocked);
    EXPECT_EQ(blocked.error().code, ErrorCode::OutOfMemory);
    // Once the timeline reaches 5 the slot is free to reuse.
    auto ok = store->acquire(0, std::vector<int>{2}, 6, 5);
    ASSERT_TRUE(ok) << ok.error().describe();
    EXPECT_TRUE(slot_matches(*store, (*ok)[0], 0, 2));
}

TEST_F(ExpertStoreTest, PrefetchTurnsAMissIntoAHit) {
    const metal::ScopedPool pool;
    auto store = open_store(6);
    ASSERT_TRUE(store);
    Prefetcher prefetcher(*store, 3, 2);
    // Early router scores for layer 2: experts 6 and 3 are the top guesses.
    const std::vector<float> scores{0.1f, 0.0f, 0.2f, 0.8f, 0.3f, 0.0f, 0.9f, 0.4f};
    prefetcher.on_early_scores(2, scores, 0);
    auto slots = store->acquire(2, std::vector<int>{6, 3}, 1, 0);
    ASSERT_TRUE(slots);
    prefetcher.on_real_choice(2, std::vector<int>{6, 3});
    const auto stats = store->stats();
    EXPECT_EQ(stats.prefetches, 2u);
    EXPECT_EQ(stats.prefetch_hits, 2u);
    EXPECT_EQ(stats.misses, 0u);
    EXPECT_DOUBLE_EQ(prefetcher.stats().recall(), 1.0);
    EXPECT_TRUE(slot_matches(*store, (*slots)[0], 2, 6));
}

// A call can ask for another number of guesses than the constructor's (ADR-064).
TEST_F(ExpertStoreTest, AGuessCanTakeItsOwnCount) {
    const metal::ScopedPool pool;
    auto store = open_store(6);
    ASSERT_TRUE(store);
    Prefetcher prefetcher(*store, 3, 2);
    const std::vector<float> scores{0.1f, 0.0f, 0.2f, 0.8f, 0.3f, 0.0f, 0.9f, 0.4f};
    prefetcher.on_early_scores(2, scores, 0, 3);
    EXPECT_EQ(prefetcher.stats().guesses, 3u);
    auto slots = store->acquire(2, std::vector<int>{6, 3, 7}, 1, 0);
    ASSERT_TRUE(slots) << slots.error().describe();
    EXPECT_EQ(store->stats().prefetches, 3u);
    EXPECT_EQ(store->stats().misses, 0u);
}

// With 3 slots, prefetch guesses that are still loading could fill the whole pool, and the
// next acquire() would find no slot to take. The reserve keeps 2 slots for it.
TEST_F(ExpertStoreTest, PrefetchLeavesTheReserveForTheNextAcquire) {
    const metal::ScopedPool pool;
    {
        auto greedy = open_store(3);
        ASSERT_TRUE(greedy);
        greedy->prefetch(1, std::vector<int>{0, 1, 2, 3}, 0);
        EXPECT_EQ(greedy->stats().prefetches, 3u) << "without a reserve the guesses take all";
        // Wait for the reads to end before the store closes. The libc++ of Xcode 27.3 marks
        // expected::value() [[nodiscard]], so the result is checked instead of thrown away.
        auto waited = greedy->acquire(1, std::vector<int>{0}, 1, 0);
        ASSERT_TRUE(waited) << waited.error().describe();
    }
    auto store = open_store(3, {}, 2);
    ASSERT_TRUE(store);
    store->prefetch(1, std::vector<int>{0, 1, 2, 3}, 0);
    EXPECT_EQ(store->stats().prefetches, 1u) << "3 slots, 2 kept back: one guess";
    auto slots = store->acquire(0, std::vector<int>{5, 6}, 1, 0);
    ASSERT_TRUE(slots) << slots.error().describe();
    EXPECT_TRUE(slot_matches(*store, (*slots)[0], 0, 5));
    EXPECT_TRUE(slot_matches(*store, (*slots)[1], 0, 6));
}

// A step that needs an expert whose prefetch is still queued moves that read to the front.
TEST_F(ExpertStoreTest, AcquirePromotesAQueuedPrefetch) {
    const metal::ScopedPool pool;
    auto store = open_store(6, {.threads = 1, .start_paused = true});
    ASSERT_TRUE(store);
    store->prefetch(1, std::vector<int>{0, 1, 2}, 0);
    EXPECT_EQ(store->stats().prefetches, 3u);
    // acquire() blocks until the read ends, and the reader is paused: run it on a thread.
    Result<std::vector<int>> slots = fail(ErrorCode::Timeout, "acquire() did not return");
    std::jthread step([&] { slots = store->acquire(1, std::vector<int>{2}, 1, 0); });
    for (int i = 0; i < 1000 && store->stats().promotions == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(store->stats().promotions, 1u);
    store->reader().resume();
    step.join();
    ASSERT_TRUE(slots) << slots.error().describe();
    EXPECT_TRUE(slot_matches(*store, (*slots)[0], 1, 2));
    EXPECT_EQ(store->stats().prefetch_hits, 1u);
    EXPECT_EQ(store->reader().stats().promoted, 1u);
}

// When a step learns its layer's real experts, the layer's other guesses are wrong. Those
// whose reads have not started are cancelled: no read happens, and their slots are free.
TEST_F(ExpertStoreTest, AcquireCancelsQueuedWrongGuesses) {
    const metal::ScopedPool pool;
    auto store = open_store(6, {.threads = 1, .start_paused = true});
    ASSERT_TRUE(store);
    store->prefetch(1, std::vector<int>{0, 1, 2}, 0);
    store->prefetch(2, std::vector<int>{4}, 0); // another layer's guess stays
    ASSERT_EQ(store->stats().prefetches, 4u);
    Result<std::vector<int>> slots = fail(ErrorCode::Timeout, "acquire() did not return");
    std::jthread step([&] { slots = store->acquire(1, std::vector<int>{2, 5}, 1, 0); });
    for (int i = 0; i < 1000 && store->stats().prefetch_cancelled < 2; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(store->stats().prefetch_cancelled, 2u) << "guesses 0 and 1 of layer 1";
    store->reader().resume();
    step.join();
    ASSERT_TRUE(slots) << slots.error().describe();
    EXPECT_TRUE(slot_matches(*store, (*slots)[0], 1, 2));
    EXPECT_TRUE(slot_matches(*store, (*slots)[1], 1, 5));

    // Layer 2's guess still loads, and the cancelled experts are misses again.
    AcquireInfo info;
    ASSERT_TRUE(store->acquire(2, std::vector<int>{4}, 2, 0, &info));
    EXPECT_EQ(info.prefetch_hits, 1);
    ASSERT_TRUE(store->acquire(1, std::vector<int>{0, 1}, 3, 0, &info));
    EXPECT_EQ(info.misses, 2);
    const auto stats = store->stats();
    EXPECT_EQ(stats.reader.cancelled, 2u);
    EXPECT_EQ(stats.prefetch_waste, 0u) << "a cancelled guess is not an evicted one";
    const auto record = index_.layers[1].record_size;
    EXPECT_EQ(stats.reader.bytes, 5 * record) << "layer 1: 2, 5, 0, 1; layer 2: 4";
}

// A prompt pass borrows slots from the cache for its work buffers (ADR-054). The lent slots
// hold no expert: the store loads into the other slots only, so a step that needs more
// experts than those fails. take_back() makes the slots usable again.
TEST_F(ExpertStoreTest, LentSlotsLeaveTheCacheUntilTakenBack) {
    const metal::ScopedPool pool;
    auto store = open_store(6);
    ASSERT_TRUE(store);
    ASSERT_TRUE(store->acquire(0, std::vector<int>{0, 1, 2}, 1, 1));
    auto loan = store->lend(3, 1);
    ASSERT_TRUE(loan);
    EXPECT_EQ(loan->count, 3U);
    EXPECT_EQ(store->lent_count(), 3U);
    EXPECT_EQ(loan->data, store->pool().data(loan->first));
    EXPECT_EQ(loan->gpu_address, store->pool().gpu_address(loan->first));
    const auto lent = [&](int slot) { return slot >= loan->first && slot < loan->first + 3; };
    // The loan prefers free slots, so the three experts stay, and the CPU can write the lent
    // bytes.
    std::memset(loan->data, 0x5A, 3 * store->pool().slot_size());
    AcquireInfo info;
    auto again = store->acquire(0, std::vector<int>{0, 1, 2}, 2, 2, &info);
    ASSERT_TRUE(again) << again.error().describe();
    EXPECT_EQ(info.hits, 3);
    // Three usable slots: three new experts evict the old ones, never into a lent slot, and a
    // step of four experts does not fit.
    auto moved = store->acquire(1, std::vector<int>{3, 4, 5}, 3, 3);
    ASSERT_TRUE(moved) << moved.error().describe();
    for (const int slot : *moved) {
        EXPECT_FALSE(lent(slot)) << slot;
    }
    // Before the timeline passes 3, no slot outside the loan is free or evictable.
    store->prefetch(2, std::vector<int>{6}, 2);
    EXPECT_EQ(store->stats().prefetches, 0U);
    auto too_big = store->acquire(2, std::vector<int>{0, 1, 2, 3}, 4, 3);
    ASSERT_FALSE(too_big);
    EXPECT_EQ(too_big.error().code, ErrorCode::OutOfMemory);
    store->take_back(*loan);
    EXPECT_EQ(store->lent_count(), 0U);
    auto fits = store->acquire(2, std::vector<int>{0, 1, 2, 3}, 4, 3);
    ASSERT_TRUE(fits) << fits.error().describe();
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_TRUE(slot_matches(*store, (*fits)[i], 2, static_cast<int>(i)));
    }
}

// When guesses fill every slot and their reads still run, a step's miss waits for one of them
// to end and then evicts it, instead of failing (ADR-054). Six guesses in a paused reader
// fill the six slots; the step's acquire() returns once the reader runs.
TEST_F(ExpertStoreTest, AMissWaitsForAGuessToLoad) {
    const metal::ScopedPool pool;
    auto store = open_store(6, {.threads = 1, .start_paused = true});
    ASSERT_TRUE(store);
    store->prefetch(0, std::vector<int>{0, 1, 2, 3, 4, 5}, 0);
    ASSERT_EQ(store->stats().prefetches, 6U);
    Result<std::vector<int>> slots = fail(ErrorCode::Timeout, "acquire() did not return");
    std::jthread step([&] { slots = store->acquire(1, std::vector<int>{0}, 1, 0); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    store->reader().resume();
    step.join();
    ASSERT_TRUE(slots) << slots.error().describe();
    EXPECT_TRUE(slot_matches(*store, (*slots)[0], 1, 0));
    EXPECT_EQ(store->stats().prefetch_waste, 1U) << "one guess left for the miss";
}

// Only slots that no read fills and no command buffer reads can be lent, and a loan never
// crosses two buffers of the pool.
TEST_F(ExpertStoreTest, LoansSkipSlotsInUseAndStayInOneBuffer) {
    const metal::ScopedPool pool;
    StoreConfig config;
    config.pool_bytes = 6 * index_.slot_size();
    config.max_buffer_bytes = 2 * index_.slot_size(); // three buffers of two slots
    config.policy.rebalance_period = 0;
    auto opened = ExpertStore::open(*device_, repacked_.path(), config);
    ASSERT_TRUE(opened) << opened.error().describe();
    auto& store = *opened;
    ASSERT_EQ(store->pool().buffer_count(), 3U);
    EXPECT_FALSE(store->lend(3, 0)) << "no buffer holds three slots";
    // Four experts that command buffers up to 5 read: two slots stay free.
    auto used = store->acquire(0, std::vector<int>{0, 1, 2, 3}, 5, 0);
    ASSERT_TRUE(used) << used.error().describe();
    EXPECT_FALSE(store->lend(3, 4));
    auto pair = store->lend(2, 4);
    ASSERT_TRUE(pair);
    for (int slot = pair->first; slot < pair->first + 2; ++slot) {
        EXPECT_EQ(std::ranges::count(*used, slot), 0) << slot;
    }
    EXPECT_EQ(pair->first % 2, 0) << "the pair starts a buffer";
    store->take_back(*pair);
    // Once the timeline passes 5, every slot can be lent, the experts' too.
    auto all = store->lend(2, 5);
    ASSERT_TRUE(all);
    store->take_back(*all);
}

// A prompt pass acquires a layer's experts in chunks and guesses the later chunks while the
// first one loads (ADR-053). With cancel_guesses false, the first chunk's acquisition keeps
// those guesses: their reads run, and the next chunk finds them.
TEST_F(ExpertStoreTest, AChunkKeepsTheLayersOtherGuesses) {
    const metal::ScopedPool pool;
    auto store = open_store(6, {.threads = 1, .start_paused = true});
    ASSERT_TRUE(store);
    store->prefetch(1, std::vector<int>{3, 4}, 0); // the guesses for the second chunk
    auto first = store->begin_acquire(1, std::vector<int>{0, 1}, 1, 0, nullptr, false);
    ASSERT_TRUE(first) << first.error().describe();
    EXPECT_EQ(store->stats().prefetch_cancelled, 0u);
    store->reader().resume();
    while (!first->done()) {
        ASSERT_TRUE(store->wait_any(*first));
    }
    AcquireInfo info;
    auto second = store->acquire(1, std::vector<int>{3, 4}, 2, 0, &info);
    ASSERT_TRUE(second) << second.error().describe();
    EXPECT_EQ(info.prefetch_hits, 2);
    EXPECT_EQ(info.misses, 0);
    EXPECT_TRUE(slot_matches(*store, (*second)[0], 1, 3));
    EXPECT_TRUE(slot_matches(*store, (*second)[1], 1, 4));
}

// acquire() in two halves (ADR-013): begin_acquire() returns at once with the misses still
// loading, and wait_any() hands out each expert as its read ends. A guess can start while
// they load. A later begin_acquire() of the same experts finds them ready.
TEST_F(ExpertStoreTest, BeginAcquireThenWaitAny) {
    const metal::ScopedPool pool;
    auto store = open_store(6, {.threads = 1, .start_paused = true});
    ASSERT_TRUE(store);
    AcquireInfo info;
    auto acquisition = store->begin_acquire(1, std::vector<int>{2, 5}, 1, 0, &info);
    ASSERT_TRUE(acquisition) << acquisition.error().describe();
    EXPECT_EQ(info.misses, 2);
    EXPECT_EQ(acquisition->loading, (std::vector<bool>{true, true}));
    EXPECT_FALSE(acquisition->done());
    EXPECT_FALSE(store->begin_acquire(2, std::vector<int>{0}, 2, 0)) << "one acquisition at a time";
    store->prefetch(2, std::vector<int>{1}, 0);
    EXPECT_EQ(store->stats().prefetches, 1u) << "a guess can read while the step's experts load";

    store->reader().resume();
    std::vector<std::size_t> arrived;
    while (!acquisition->done()) {
        double waited = -1;
        auto ready = store->wait_any(*acquisition, &waited);
        ASSERT_TRUE(ready) << ready.error().describe();
        ASSERT_FALSE(ready->empty());
        EXPECT_GE(waited, 0.0);
        arrived.insert(arrived.end(), ready->begin(), ready->end());
    }
    std::ranges::sort(arrived);
    EXPECT_EQ(arrived, (std::vector<std::size_t>{0, 1}));
    EXPECT_TRUE(slot_matches(*store, acquisition->slots[0], 1, 2));
    EXPECT_TRUE(slot_matches(*store, acquisition->slots[1], 1, 5));
    auto empty = store->wait_any(*acquisition);
    ASSERT_TRUE(empty);
    EXPECT_TRUE(empty->empty()) << "nothing left to wait for";

    auto again = store->begin_acquire(1, std::vector<int>{5, 2}, 2, 1, &info);
    ASSERT_TRUE(again);
    EXPECT_EQ(info.hits, 2);
    EXPECT_TRUE(again->done());
    EXPECT_EQ(again->slots, (std::vector<int>{acquisition->slots[1], acquisition->slots[0]}));
    ASSERT_TRUE(store->acquire(2, std::vector<int>{1}, 3, 2, &info));
    EXPECT_EQ(info.prefetch_hits, 1) << "the guess of layer 2";
}

// The GPU runner guesses the next layer while the reads of this layer still run. A read can
// end before wait_any() takes its expert, and a guess must not evict that expert then. The
// step marked it in use at begin_acquire(), and the end of the read keeps the mark.
TEST_F(ExpertStoreTest, AGuessNeverEvictsAnExpertThatAnOpenStepNeeds) {
    const metal::ScopedPool pool;
    auto store = open_store(3, {.threads = 1, .start_paused = true});
    ASSERT_TRUE(store);
    // The step takes guess 2 while it still loads, and misses 5: 2 of the 3 slots.
    store->prefetch(1, std::vector<int>{2}, 0);
    auto acquisition = store->begin_acquire(1, std::vector<int>{2, 5}, 1, 0);
    ASSERT_TRUE(acquisition) << acquisition.error().describe();
    EXPECT_EQ(acquisition->loading, (std::vector<bool>{true, true}));
    store->reader().resume();
    for (int i = 0; i < 5000 && (store->is_loading({1, 2}) || store->is_loading({1, 5})); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_FALSE(store->is_loading({1, 2}));
    ASSERT_FALSE(store->is_loading({1, 5}));

    // Both reads ended, and wait_any() did not take the experts yet. Command buffer 1 reads
    // them, and the GPU is at 0. So the guesses of layer 0 get only the free slot.
    store->prefetch(0, std::vector<int>{3, 4}, 0);
    EXPECT_EQ(store->stats().prefetches, 2u) << "guess 2 of layer 1, then guess 3 of layer 0";
    EXPECT_EQ(store->stats().evictions, 0u);
    while (!acquisition->done()) {
        auto ready = store->wait_any(*acquisition);
        ASSERT_TRUE(ready) << ready.error().describe();
    }
    EXPECT_TRUE(slot_matches(*store, acquisition->slots[0], 1, 2));
    EXPECT_TRUE(slot_matches(*store, acquisition->slots[1], 1, 5));

    // When the GPU passes command buffer 1, a guess can evict them.
    store->prefetch(0, std::vector<int>{4}, 1);
    EXPECT_EQ(store->stats().prefetches, 3u);
    EXPECT_EQ(store->stats().evictions, 1u);
    AcquireInfo info;
    auto slots = store->acquire(0, std::vector<int>{4}, 2, 1, &info);
    ASSERT_TRUE(slots) << slots.error().describe();
    EXPECT_EQ(info.prefetch_hits, 1);
    EXPECT_TRUE(slot_matches(*store, (*slots)[0], 0, 4));
}

TEST_F(ExpertStoreTest, WarmStartLoadsTheSavedFavorites) {
    const metal::ScopedPool pool;
    {
        auto store = open_store(6);
        ASSERT_TRUE(store);
        for (int i = 0; i < 5; ++i) {
            ASSERT_TRUE(store->acquire(0, std::vector<int>{4}, 1, 0));
        }
        ASSERT_TRUE(store->save_scores(repacked_ / "scores.json"));
    }
    auto store = open_store(6);
    ASSERT_TRUE(store);
    ASSERT_TRUE(store->warm_start(repacked_ / "scores.json", 0));
    auto slots = store->acquire(0, std::vector<int>{4}, 1, 0);
    ASSERT_TRUE(slots);
    EXPECT_EQ(store->stats().misses, 0u) << "the warm start loaded expert 4 of layer 0";
    EXPECT_TRUE(slot_matches(*store, (*slots)[0], 0, 4));
}

// The GPU reads a slot through its residency set and GPU-visible buffer.
TEST_F(ExpertStoreTest, TheGpuSeesTheSlotBytes) {
    const metal::ScopedPool pool;
    auto store = open_store(3);
    ASSERT_TRUE(store);
    auto slots = store->acquire(1, std::vector<int>{7}, 1, 0);
    ASSERT_TRUE(slots);
    const int slot = (*slots)[0];
    const auto size = index_.slot_size();

    auto copy = device_->new_shared_buffer(size, "slot copy");
    ASSERT_TRUE(copy);
    auto residency = metal::ResidencySet::create(*device_, "copy target");
    ASSERT_TRUE(residency);
    residency->add(copy->get());
    residency->commit();
    auto queue = metal::CommandQueue::create(*device_, "slot reader");
    ASSERT_TRUE(queue);
    queue->add_residency_set(store->pool().residency());
    queue->add_residency_set(*residency);
    auto list = queue->begin("copy slot");
    ASSERT_TRUE(list);
    list->compute()->copyFromBuffer(store->pool().buffer(slot),
                                    store->pool().offset_in_buffer(slot), copy->get(), 0, size);
    ASSERT_TRUE(queue->wait(queue->submit(*list)));
    EXPECT_EQ(std::memcmp((*copy)->contents(), store->pool().data(slot), size), 0);
}

// The store gives one block of the pool back to macOS when RAM is short (ADR-056). It
// takes the block whose experts have the lowest scores, frees its memory, and never uses its
// slots again. block_bytes rounds up to whole slots.
TEST_F(ExpertStoreTest, ShrinkGivesTheColdestBlockBack) {
    const metal::ScopedPool pool;
    StoreConfig config;
    config.pool_bytes = 6 * index_.slot_size();
    config.block_bytes = index_.slot_size() + 1; // two slots per block, three blocks
    config.policy.rebalance_period = 0;
    auto opened = ExpertStore::open(*device_, repacked_.path(), config);
    ASSERT_TRUE(opened) << opened.error().describe();
    auto& store = *opened;
    ASSERT_EQ(store->pool().buffer_count(), 3U);
    EXPECT_EQ(store->pool().residency().allocation_count(), 3U);
    // Six experts fill the six slots, then four of them are used again: the block of the two
    // others is the coldest.
    auto all = store->acquire(0, std::vector<int>{0, 1, 2, 3, 4, 5}, 1, 1);
    ASSERT_TRUE(all) << all.error().describe();
    auto hot = store->acquire(0, std::vector<int>{0, 1, 2, 3}, 2, 2);
    ASSERT_TRUE(hot) << hot.error().describe();
    const std::size_t cold = store->pool().buffer_of((*all)[4]);
    ASSERT_EQ(store->pool().buffer_of((*all)[5]), cold);

    const auto freed = store->shrink(2, 0);
    ASSERT_TRUE(freed);
    EXPECT_EQ(*freed, 2 * index_.slot_size());
    EXPECT_FALSE(store->pool().live(cold));
    EXPECT_EQ(store->pool().live_slots(), 4U);
    EXPECT_EQ(store->pool().live_bytes(), 4 * index_.slot_size());
    EXPECT_EQ(store->pool().num_slots(), 6U) << "the slot indexes stay";
    EXPECT_EQ(store->pool().residency().allocation_count(), 2U);
    EXPECT_EQ(store->stats().shrinks, 1U);

    // Experts 4 and 5 left the cache. They load again into the live slots, evicting others,
    // and the bytes are right.
    AcquireInfo info;
    auto back = store->acquire(0, std::vector<int>{4, 5}, 3, 3, &info);
    ASSERT_TRUE(back) << back.error().describe();
    EXPECT_EQ(info.misses, 2);
    for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_NE(store->pool().buffer_of((*back)[i]), cold);
        EXPECT_TRUE(slot_matches(*store, (*back)[i], 0, static_cast<int>(4 + i)));
    }
    // Guesses never go into the retired slots either, and the pool still holds four experts.
    store->prefetch(1, std::vector<int>{0, 1, 2, 3, 4, 5}, 3);
    std::vector<int> layer1{0, 1, 2, 3};
    auto guessed = store->acquire(1, layer1, 4, 3);
    ASSERT_TRUE(guessed) << guessed.error().describe();
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_NE(store->pool().buffer_of((*guessed)[i]), cold);
        EXPECT_TRUE(slot_matches(*store, (*guessed)[i], 1, layer1[i]));
    }
    auto too_many = store->acquire(2, std::vector<int>{0, 1, 2, 3, 4}, 5, 4);
    ASSERT_FALSE(too_many);
    EXPECT_EQ(too_many.error().code, ErrorCode::OutOfMemory);
}

// A block qualifies only when no command buffer still reads its slots, no read fills them and
// no loan holds them. The pool also keeps min_slots live slots.
TEST_F(ExpertStoreTest, ShrinkSkipsBlocksInUseLoadingOrLent) {
    const metal::ScopedPool pool;
    StoreConfig config;
    config.pool_bytes = 6 * index_.slot_size();
    config.block_bytes = 2 * index_.slot_size();
    config.policy.rebalance_period = 0;
    config.reader = {.threads = 1, .start_paused = true};
    auto opened = ExpertStore::open(*device_, repacked_.path(), config);
    ASSERT_TRUE(opened) << opened.error().describe();
    auto& store = *opened;
    ASSERT_EQ(store->pool().buffer_count(), 3U);

    // Reads that have not run yet fill all six slots: no block qualifies.
    store->prefetch(0, std::vector<int>{0, 1, 2, 3, 4, 5}, 0);
    EXPECT_FALSE(store->shrink(0, 0));
    store->reader().resume();
    auto loaded = store->acquire(0, std::vector<int>{0, 1, 2, 3, 4, 5}, 7, 0);
    ASSERT_TRUE(loaded) << loaded.error().describe();
    // Command buffers up to 7 read the six experts.
    EXPECT_FALSE(store->shrink(6, 0));
    // A loan of two slots holds one block. The two others qualify once the timeline passes 7,
    // but with min_slots 4 only one of them goes.
    auto loan = store->lend(2, 7);
    ASSERT_TRUE(loan);
    const std::size_t lent = store->pool().buffer_of(loan->first);
    ASSERT_TRUE(store->shrink(7, 4));
    EXPECT_EQ(store->pool().live_slots(), 4U);
    EXPECT_FALSE(store->shrink(7, 4)) << "one more would leave two slots";
    ASSERT_TRUE(store->shrink(7, 2));
    EXPECT_TRUE(store->pool().live(lent)) << "the lent block stays";
    EXPECT_EQ(store->pool().live_slots(), 2U);
    EXPECT_FALSE(store->shrink(7, 0)) << "only the lent block is left";
    store->take_back(*loan);
    EXPECT_FALSE(store->shrink(7, 2)) << "the pool keeps min_slots";
}

TEST(TopK, HighestFirstLowerIndexOnTies) {
    EXPECT_EQ(top_k(std::vector<float>{0.5f, 0.9f, 0.5f, 0.1f}, 3), (std::vector<int>{1, 0, 2}));
    EXPECT_EQ(top_k(std::vector<float>{1.0f}, 4), (std::vector<int>{0}));
    EXPECT_TRUE(top_k(std::vector<float>{}, 2).empty());
}

} // namespace
} // namespace macinfer::experts
