// Tests for the memory counters of macOS (ADR-056). They belong to the whole Mac and change
// all the time, so the tests check only what always holds.
#include <gtest/gtest.h>

#include "core/memory_stats.hpp"

namespace macinfer {
namespace {

TEST(MemoryCounters, ReadTheWholeMac) {
    const auto first = read_memory_counters();
    ASSERT_TRUE(first) << first.error().describe();
    EXPECT_EQ(first->page_size, 16384U) << "Apple silicon pages are 16 KiB";
    EXPECT_GT(first->wired_pages, 0U) << "macOS always wires some memory";
    EXPECT_EQ(first->bytes(2), 2 * first->page_size);
    EXPECT_TRUE(first->pressure_level == 1 || first->pressure_level == 2 ||
                first->pressure_level == 4)
        << first->pressure_level;
    // The swap counters count since boot, so they never go down.
    const auto second = read_memory_counters();
    ASSERT_TRUE(second) << second.error().describe();
    EXPECT_GE(second->swapins, first->swapins);
    EXPECT_GE(second->swapouts, first->swapouts);
}

} // namespace
} // namespace macinfer
