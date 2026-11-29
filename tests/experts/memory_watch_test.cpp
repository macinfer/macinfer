// Tests for the memory watch (ADR-056): when the expert cache gives memory back to macOS.
// The watch is pure logic, so scripted token times, launch waits and swap reads drive it.
#include <gtest/gtest.h>

#include "experts/memory_watch.hpp"

namespace macinfer::experts {
namespace {

constexpr double kToken = 0.130;      // a decode token on an idle M5 Pro
constexpr double kFastLaunch = 0.004; // its launch waits
constexpr std::uint64_t kSwap = 40u << 20;

MemoryWatch watch() {
    return MemoryWatch(
        {.window = 4, .launch_share = 0.30, .min_swapin_bytes = 1u << 20, .settle = 3});
}

// A token whose launch waits take `share` of its time.
void slow(MemoryWatch& w, double share, std::uint64_t swap, bool expected) {
    const double launch = kToken * share / (1.0 - share);
    EXPECT_EQ(w.record(kToken + launch, launch, swap), expected);
}

TEST(MemoryWatch, ShrinksWhenLaunchWaitsTakeMuchOfTheTimeAndMacOsSwaps) {
    auto w = watch();
    slow(w, 0.6, kSwap, false);
    slow(w, 0.6, kSwap, false);
    slow(w, 0.6, kSwap, false); // the window is not full yet
    slow(w, 0.6, kSwap, true);
    EXPECT_NEAR(w.launch_share(), 0.6, 1e-9);
    EXPECT_NEAR(w.launch_seconds_per_token(), kToken * 1.5, 1e-9);
    EXPECT_EQ(w.window_swapin_bytes(), 4 * kSwap);
}

// The waits add up: one token that waits 600 ms among fast ones is enough, because it costs
// more than the window's other tokens together.
TEST(MemoryWatch, OneLongStallCounts) {
    auto w = watch();
    EXPECT_FALSE(w.record(kToken, kFastLaunch, kSwap));
    EXPECT_FALSE(w.record(kToken + 0.6, 0.6, kSwap));
    EXPECT_FALSE(w.record(kToken, kFastLaunch, kSwap));
    EXPECT_TRUE(w.record(kToken, kFastLaunch, kSwap));
}

// Waits of 10 to 25% of the time, as next to an app that kept 4 GB in use: the fixed cache
// still decoded at 6.4 to 7.1 tokens/s, and a smaller cache would miss more.
TEST(MemoryWatch, ModerateWaitsKeepTheCache) {
    auto w = watch();
    for (int token = 0; token < 20; ++token) {
        slow(w, token % 2 == 0 ? 0.10 : 0.25, kSwap, false);
    }
}

// Long launch waits without swap reads have another cause, for example another app that
// keeps the GPU busy. A smaller cache does not help then.
TEST(MemoryWatch, SlowLaunchesWithoutSwapReadsKeepTheCache) {
    auto w = watch();
    for (int token = 0; token < 20; ++token) {
        slow(w, 0.6, 0, false);
    }
}

// Swap reads alone are not enough: an app that pages its memory in while the engine runs at
// full speed does not slow it down.
TEST(MemoryWatch, SwapReadsWithFastLaunchesKeepTheCache) {
    auto w = watch();
    for (int token = 0; token < 20; ++token) {
        EXPECT_FALSE(w.record(kToken, kFastLaunch, kSwap)) << token;
    }
}

// The window's swap reads count together, so a single burst is enough.
TEST(MemoryWatch, OneSwapBurstInTheWindowIsEnough) {
    auto w = watch();
    slow(w, 0.6, 0, false);
    slow(w, 0.6, kSwap, false);
    slow(w, 0.6, 0, false);
    slow(w, 0.6, 0, true);
}

// After a shrink, the settle tokens do not count, and then a full window must fill again.
TEST(MemoryWatch, AShrinkStartsTheWindowOverAfterTheSettleTokens) {
    auto w = watch();
    for (int token = 0; token < 3; ++token) {
        slow(w, 0.6, kSwap, false);
    }
    slow(w, 0.6, kSwap, true);
    w.shrank();
    for (int token = 0; token < 3 + 3; ++token) {
        slow(w, 0.6, kSwap, false);
    }
    slow(w, 0.6, kSwap, true);
}

TEST(MemoryWatch, ClearForgetsTheWindow) {
    auto w = watch();
    for (int token = 0; token < 3; ++token) {
        slow(w, 0.6, kSwap, false);
    }
    w.clear();
    EXPECT_EQ(w.window_swapin_bytes(), 0u);
    EXPECT_EQ(w.launch_share(), 0.0);
    slow(w, 0.6, kSwap, false);
}

} // namespace
} // namespace macinfer::experts
