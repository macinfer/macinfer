// The step after each token that gives blocks of the expert cache back to macOS
// (experts/cache_watch.hpp; design doc: Expert streaming).
#include "experts/cache_watch.hpp"

#include <algorithm>
#include <utility>

#include "core/memory_stats.hpp"

namespace macinfer::experts {

std::optional<std::uint64_t> macos_swap_reads() {
    const auto counters = read_memory_counters();
    if (!counters) {
        return std::nullopt;
    }
    return counters->bytes(counters->swapins);
}

CacheWatch::CacheWatch(MemoryWatchConfig config, SwapReads swap_reads)
    : watch_(config), swap_reads_(std::move(swap_reads)) {
    if (swap_reads_) {
        if (const auto reads = swap_reads_()) {
            last_reads_ = *reads;
            active_ = true;
        }
    }
}

bool CacheWatch::observe(double seconds, double launch_seconds, std::int64_t position, bool prompt,
                         const Shrink& shrink) {
    if (!active_) {
        return false;
    }
    const auto reads = swap_reads_();
    if (!reads) {
        return false;
    }
    // The counter only grows; a smaller value would be a new counter, which counts from 0.
    const std::uint64_t new_reads = *reads - std::min(last_reads_, *reads);
    last_reads_ = *reads;
    if (!watch_.record(seconds, launch_seconds, new_reads)) {
        return false;
    }
    const auto freed = shrink ? shrink() : std::nullopt;
    if (!freed) {
        return false;
    }
    shrinks_.push_back({.bytes = freed->bytes,
                        .cache_bytes = freed->cache_bytes,
                        .launch_seconds = watch_.launch_seconds_per_token(),
                        .launch_share = watch_.launch_share(),
                        .swapin_bytes = watch_.window_swapin_bytes(),
                        .position = position,
                        .prompt = prompt});
    watch_.shrank();
    return true;
}

std::vector<CacheShrink> CacheWatch::take_shrinks() {
    return std::exchange(shrinks_, {});
}

} // namespace macinfer::experts
