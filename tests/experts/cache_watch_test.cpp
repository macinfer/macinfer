// Tests for the shared step of the memory watch (experts/cache_watch.hpp): a scripted swap
// counter and a scripted shrink function stand in for macOS and the expert store.
#include <gtest/gtest.h>

#include <cstdint>
#include <optional>

#include "experts/cache_watch.hpp"

namespace macinfer::experts {
namespace {

constexpr double kToken = 0.040;
constexpr std::uint64_t kSwap = 8u << 20; // swap reads per token under pressure

class CacheWatchTest : public ::testing::Test {
protected:
    MemoryWatchConfig config{
        .window = 4, .launch_share = 0.30, .min_swapin_bytes = 1u << 20, .settle = 2};
    std::uint64_t reads = 1000; // the counter since boot
    bool readable = true;
    int shrinks = 0;
    bool can_shrink = true;

    CacheWatch make() {
        return CacheWatch(config, [this]() -> std::optional<std::uint64_t> {
            if (!readable) {
                return std::nullopt;
            }
            return reads;
        });
    }
    CacheWatch::Shrink shrink() {
        return [this]() -> std::optional<CacheWatch::Freed> {
            if (!can_shrink) {
                return std::nullopt;
            }
            ++shrinks;
            return CacheWatch::Freed{.bytes = 1u << 30, .cache_bytes = 9u << 30};
        };
    }
    // A token that waits `launch` seconds to start, while macOS reads `swap` bytes back.
    bool token(CacheWatch& w, double launch, std::uint64_t swap, std::int64_t position = 0,
               bool prompt = false) {
        reads += swap;
        return w.observe(kToken + launch, launch, position, prompt, shrink());
    }
};

TEST_F(CacheWatchTest, GivesABlockBackWhenLaunchWaitsAndSwapReadsAreHigh) {
    auto w = make();
    ASSERT_TRUE(w.active());
    for (int i = 0; i < 3; ++i) {
        EXPECT_FALSE(token(w, 0.080, kSwap)) << "the window is not full yet";
    }
    EXPECT_TRUE(token(w, 0.080, kSwap, 77, true));
    EXPECT_EQ(shrinks, 1);
    const auto records = w.take_shrinks();
    ASSERT_EQ(records.size(), 1U);
    EXPECT_EQ(records[0].bytes, 1u << 30);
    EXPECT_EQ(records[0].cache_bytes, 9u << 30);
    EXPECT_EQ(records[0].position, 77);
    EXPECT_TRUE(records[0].prompt);
    EXPECT_EQ(records[0].swapin_bytes, 4 * kSwap);
    EXPECT_NEAR(records[0].launch_share, 0.080 / (kToken + 0.080), 1e-9);
    EXPECT_TRUE(w.take_shrinks().empty());
}

TEST_F(CacheWatchTest, CountsOnlyTheSwapReadsSinceTheLastToken) {
    reads = std::uint64_t{50} << 30; // much swapping before the run
    auto w = make();
    // Long launch waits, but no new swap reads: another app keeps the GPU busy.
    for (int i = 0; i < 8; ++i) {
        EXPECT_FALSE(token(w, 0.080, 0));
    }
    EXPECT_EQ(shrinks, 0);
}

TEST_F(CacheWatchTest, AsksAgainWhenNoBlockQualifies) {
    auto w = make();
    can_shrink = false;
    for (int i = 0; i < 4; ++i) {
        EXPECT_FALSE(token(w, 0.080, kSwap));
    }
    can_shrink = true;
    EXPECT_TRUE(token(w, 0.080, kSwap)) << "the watch still asks at the next token";
    // After a shrink, `settle` tokens do not count, then a full window must fill again.
    for (int i = 0; i < 2 + 3; ++i) {
        EXPECT_FALSE(token(w, 0.080, kSwap));
    }
    EXPECT_TRUE(token(w, 0.080, kSwap));
    EXPECT_EQ(shrinks, 2);
}

TEST_F(CacheWatchTest, StaysOffWithoutTheCounter) {
    readable = false;
    auto w = make();
    EXPECT_FALSE(w.active());
    for (int i = 0; i < 8; ++i) {
        EXPECT_FALSE(token(w, 0.080, kSwap));
    }
    EXPECT_EQ(shrinks, 0);
    // The real counter of this Mac can be read.
    EXPECT_TRUE(macos_swap_reads().has_value());
}

} // namespace
} // namespace macinfer::experts
