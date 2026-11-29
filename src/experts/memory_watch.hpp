// The memory watch: when the expert cache gives memory back to macOS (ADR-056; design doc:
// Expert streaming).
//
// The default expert cache takes most of the RAM that the GPU may use. On an idle Mac that
// is the fastest choice. When another app keeps using its memory, as a video call does,
// the Mac does not have enough RAM for both. Then the engine can slow down a lot: before a
// command buffer starts, Metal has to bring back the pages of its residency sets. On the M5
// Pro during a video call, the automatic cache of 8.88 GB decoded at 0.4 tokens/s, and a
// 4 GB cache at 5.0 tokens/s. On an idle Mac, the GPU waits about 4 ms of a 130 ms token to
// start the token's 44 command buffers. Under such pressure it waited 239 ms of a 378 ms
// token.
//
// The engine reports each decode token to the watch: its wall time, how long the GPU waited
// to start the token's command buffers, and the bytes that macOS read back from its swap
// files during the token. The watch asks for a smaller cache when, over the last `window`
// tokens:
//   - the launch waits add up to more than `launch_share` of the tokens' time, and
//   - macOS read at least `min_swapin_bytes` back from the swap files.
// The sum counts the waits as they come: under pressure most tokens start at once, and a few
// wait for hundreds of milliseconds. The swap reads show that RAM is short. Long launch
// waits without them can have another cause, for example another app that keeps the GPU
// busy, and a smaller cache does not help with that.
//
// A smaller cache also misses more often, so the watch only acts when the waits cost much
// more than a block of the cache saves. Next to a test app that kept 4 GB in use, the waits
// took 10 to 25% of the time, and the fixed cache still decoded at 6.4 to 7.1 tokens/s. A
// shrink never comes back during a run, so the watch leaves such cases alone.
//
// After the cache shrinks, macOS needs a moment to give the memory to the other apps. So the
// next `settle` tokens do not count, and then a full window must fill again.
//
// The watch is pure logic. The GPU runner gives it the measurements and does the shrinking.
#pragma once

#include <cstdint>
#include <vector>

namespace macinfer::experts {

struct MemoryWatchConfig {
    int window = 16;            // tokens that one decision looks at
    double launch_share = 0.30; // the part of the window's time that its launch waits may take
    std::uint64_t min_swapin_bytes = std::uint64_t{1} << 20; // swap reads in the window
    int settle = 16; // tokens that do not count after a shrink
};

class MemoryWatch {
public:
    explicit MemoryWatch(MemoryWatchConfig config = {});

    // One decode token. Returns true when the cache should give memory back now.
    bool record(double token_seconds, double launch_seconds, std::uint64_t swapin_bytes);
    // The cache gave memory back: the next settle tokens do not count.
    void shrank();
    // Forgets the window.
    void clear();

    // The window's launch waits per token, their part of its time, and its swap reads, for
    // messages.
    double launch_seconds_per_token() const;
    double launch_share() const;
    std::uint64_t window_swapin_bytes() const;

private:
    struct Sample {
        double token_seconds = 0;
        double launch_seconds = 0;
        std::uint64_t swapin_bytes = 0;
    };
    Sample window_sum() const;

    MemoryWatchConfig config_;
    std::vector<Sample> samples_; // ring of the last `window` tokens
    std::size_t next_ = 0;        // where the next sample goes
    std::size_t count_ = 0;       // samples in the ring, at most `window`
    int skip_ = 0;                // tokens that still do not count
};

} // namespace macinfer::experts
