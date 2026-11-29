// Tests for the CPU phase intervals: they add their time and count to the totals of their
// phase, from any thread, and snapshots subtract.
#include <gtest/gtest.h>

#include <thread>
#include <vector>

#include "core/trace.hpp"

namespace macinfer::trace {
namespace {

TEST(Trace, IntervalsAddTimeAndCountToTheirPhase) {
    const auto before = totals();
    {
        const Interval sampling(Phase::Sample);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const Interval encoding(Phase::Encode); // another phase, inside the first
    }
    const auto delta = totals() - before;
    EXPECT_EQ(delta.count_of(Phase::Sample), 1u);
    EXPECT_GE(delta.seconds_of(Phase::Sample), 0.004);
    EXPECT_LT(delta.seconds_of(Phase::Sample), 1.0);
    EXPECT_EQ(delta.count_of(Phase::Encode), 1u);
    EXPECT_LT(delta.seconds_of(Phase::Encode), delta.seconds_of(Phase::Sample));
    EXPECT_EQ(delta.count_of(Phase::Tokenize), 0u);
}

TEST(Trace, ManyThreadsAtOnce) {
    const auto before = totals();
    std::vector<std::jthread> threads;
    threads.reserve(4);
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([] {
            for (int i = 0; i < 1000; ++i) {
                const Interval interval(Phase::Prefetch);
            }
        });
    }
    threads.clear(); // joins
    const auto delta = totals() - before;
    EXPECT_EQ(delta.count_of(Phase::Prefetch), 4000u);
    EXPECT_GE(delta.seconds_of(Phase::Prefetch), 0.0);
}

TEST(Trace, PhaseNames) {
    EXPECT_EQ(phase_name(Phase::Tokenize), "tokenize");
    EXPECT_EQ(phase_name(Phase::CachePolicy), "cache_policy");
    EXPECT_EQ(phase_name(Phase::ExpertWait), "expert_wait");
    EXPECT_EQ(phase_name(Phase::Encode), "encode");
}

} // namespace
} // namespace macinfer::trace
