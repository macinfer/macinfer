// CPU phases, as os_signpost intervals and as running totals (design doc: Profiling, "CPU
// phases").
//
// Instruments shows os_signpost intervals in its "Points of Interest" track, on the same
// time line as the GPU work of a Metal System Trace. So a trace shows, for example, that
// the GPU waits while the CPU samples a token. When Instruments does not record, an
// interval costs one check of os_signpost_enabled().
//
// Every interval also adds its time to a running total for its phase, with two clock
// reads and two atomic additions, about 50 ns. The profile file then has the CPU phases
// of each token without Instruments. The totals are for the whole process and safe to
// update from any thread.
//
//     {
//         trace::Interval sampling(trace::Phase::Sample);
//         token = sampler.sample(logits);
//     }   // the interval ends here
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

namespace macinfer::trace {

enum class Phase {
    Tokenize,    // text to token IDs
    Sample,      // logits to the next token
    CachePolicy, // the expert table and the cache policy, in ExpertStore::acquire()
    ExpertWait,  // ExpertStore::acquire() waits for expert reads from the SSD
    Prefetch,    // choosing and starting prefetch reads, in Prefetcher
    Encode,      // encoding the kernels of a segment (the runner)
};
inline constexpr std::size_t kPhaseCount = 6;

inline constexpr std::array<std::string_view, kPhaseCount> kPhaseNames{
    "tokenize", "sample", "cache_policy", "expert_wait", "prefetch", "encode",
};

inline constexpr std::string_view phase_name(Phase phase) noexcept {
    const auto index = static_cast<std::size_t>(std::to_underlying(phase));
    return index < kPhaseNames.size() ? kPhaseNames[index] : "?";
}

class Interval {
public:
    explicit Interval(Phase phase);
    ~Interval();
    Interval(const Interval&) = delete;
    Interval& operator=(const Interval&) = delete;

private:
    Phase phase_;
    std::uint64_t signpost_id_ = 0; // 0 when Instruments does not record
    std::chrono::steady_clock::time_point start_;
};

struct PhaseTotals {
    std::array<double, kPhaseCount> seconds{};
    std::array<std::uint64_t, kPhaseCount> count{};

    double seconds_of(Phase phase) const { return seconds[static_cast<std::size_t>(phase)]; }
    std::uint64_t count_of(Phase phase) const { return count[static_cast<std::size_t>(phase)]; }
};

// The totals of all intervals that ended so far. The difference of two snapshots is the
// time of the work between them, for example one token.
PhaseTotals totals();
PhaseTotals operator-(const PhaseTotals& later, const PhaseTotals& earlier);

} // namespace macinfer::trace
