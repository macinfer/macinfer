// The memory counters of macOS: how much RAM is free and wired, and how many pages went to
// the swap files and came back (ADR-056; design doc: Expert streaming).
//
// macOS keeps the counters since boot. The engine reads them twice and takes the
// difference, so it sees how fast macOS swaps right now. A page that goes out to the swap
// file once is cheap. A page that comes back in shows that its app still needs it: the
// memory is too small for the apps that run, and the swap reads compete with the expert
// reads for the same SSD.
#pragma once

#include <cstdint>

#include "core/error.hpp"

namespace macinfer {

struct MemoryCounters {
    std::uint64_t page_size = 0;   // bytes per page: 16 KiB on Apple silicon
    std::uint64_t swapins = 0;     // pages read back from the swap files since boot
    std::uint64_t swapouts = 0;    // pages written to the swap files since boot
    std::uint64_t free_pages = 0;  // pages that hold nothing
    std::uint64_t wired_pages = 0; // pages that macOS never moves out, Metal buffers too
    std::uint64_t compressed = 0;  // pages that the compressor uses for its data
    int pressure_level = 0;        // 1 normal, 2 warning, 4 critical; 0 when unknown

    std::uint64_t bytes(std::uint64_t pages) const { return pages * page_size; }
};

// Reads the counters of the whole Mac, not only of this process.
Result<MemoryCounters> read_memory_counters();

} // namespace macinfer
