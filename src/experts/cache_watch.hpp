// The step after each token that gives blocks of the expert cache back to macOS when RAM is
// short (ADR-056; design doc: Expert streaming).
//
// The rule is MemoryWatch's (memory_watch.hpp). This class does the steps around it that every
// GPU runner needs: it reads macOS's swap reads since the last token, gives the watch the
// token's wall time, its launch waits and those swap reads, and when the watch asks for less
// memory, it calls the runner's shrink function and keeps a record of each block that went
// back. The runner keeps what differs between models: which store gives a block, and how many
// slots must stay.
//
// The DeepSeek-V4 and Inkling-2-Mini runners each still keep their own copy of these steps
// (ADR-056, ADR-072). New runners use this class, and the older ones can move to it, each in
// its own change with its own measurements (owner, 2026-12-05).
//
// A runner calls observe() where no command buffer runs: at the end of a decode token, and at
// the end of each layer's hand-off in a prompt pass (ADR-078). The block of a pass's loan
// stays: ExpertStore::shrink() never takes it.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "experts/memory_watch.hpp"

namespace macinfer::experts {

// One block of the expert cache that went back to macOS.
struct CacheShrink {
    std::uint64_t bytes = 0;        // the block's bytes
    std::uint64_t cache_bytes = 0;  // the cache after the shrink
    double launch_seconds = 0;      // the window's launch waits per token or layer
    double launch_share = 0;        // their part of the window's time
    std::uint64_t swapin_bytes = 0; // macOS's swap reads during the watch's window
    // The tokens of the sequence when it happened. During a prompt pass, the tokens before
    // the pass.
    std::int64_t position = 0;
    bool prompt = false; // between two layers of a prompt pass
};

// macOS's swap reads since boot, in bytes, or nothing when they cannot be read.
using SwapReads = std::function<std::optional<std::uint64_t>()>;

// The swap reads of read_memory_counters().
std::optional<std::uint64_t> macos_swap_reads();

class CacheWatch {
public:
    // What the runner's shrink function freed: the block's bytes and the cache's bytes after.
    struct Freed {
        std::uint64_t bytes = 0;
        std::uint64_t cache_bytes = 0;
    };
    using Shrink = std::function<std::optional<Freed>()>;

    // swap_reads reads the counter; tests pass their own. When the counter cannot be read at
    // the start, the watch stays off.
    explicit CacheWatch(MemoryWatchConfig config = {}, SwapReads swap_reads = macos_swap_reads);

    bool active() const { return active_; }

    // One token, or one layer of a prompt pass, that took `seconds`, of which the GPU waited
    // `launch_seconds` to start its command buffers. When the watch asks for less memory, it
    // calls shrink(). Returns true when a block went back. When shrink() frees nothing, for
    // example because every block is in use, the watch asks again at the next call.
    bool observe(double seconds, double launch_seconds, std::int64_t position, bool prompt,
                 const Shrink& shrink);

    // The blocks that went back since the last call.
    std::vector<CacheShrink> take_shrinks();

    const MemoryWatch& watch() const { return watch_; }

private:
    MemoryWatch watch_;
    SwapReads swap_reads_;
    std::uint64_t last_reads_ = 0; // the counter at the last call
    bool active_ = false;
    std::vector<CacheShrink> shrinks_;
};

} // namespace macinfer::experts
