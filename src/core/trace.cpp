#include "core/trace.hpp"

#include <atomic>
#include <os/log.h>
#include <os/signpost.h>

namespace macinfer::trace {
namespace {

os_log_t points_of_interest() {
    static const os_log_t log = os_log_create("macinfer", OS_LOG_CATEGORY_POINTS_OF_INTEREST);
    return log;
}

struct Counters {
    std::array<std::atomic<std::uint64_t>, kPhaseCount> nanoseconds{};
    std::array<std::atomic<std::uint64_t>, kPhaseCount> count{};
};

Counters& counters() {
    static Counters instance;
    return instance;
}

// The os_signpost macros need the interval name as a string literal, so each phase has
// its own call.
void begin_signpost(Phase phase, os_signpost_id_t id) {
    const os_log_t log = points_of_interest();
    switch (phase) {
    case Phase::Tokenize:
        os_signpost_interval_begin(log, id, "tokenize");
        break;
    case Phase::Sample:
        os_signpost_interval_begin(log, id, "sample");
        break;
    case Phase::CachePolicy:
        os_signpost_interval_begin(log, id, "cache policy");
        break;
    case Phase::ExpertWait:
        os_signpost_interval_begin(log, id, "expert wait");
        break;
    case Phase::Prefetch:
        os_signpost_interval_begin(log, id, "prefetch");
        break;
    case Phase::Encode:
        os_signpost_interval_begin(log, id, "encode");
        break;
    }
}

void end_signpost(Phase phase, os_signpost_id_t id) {
    const os_log_t log = points_of_interest();
    switch (phase) {
    case Phase::Tokenize:
        os_signpost_interval_end(log, id, "tokenize");
        break;
    case Phase::Sample:
        os_signpost_interval_end(log, id, "sample");
        break;
    case Phase::CachePolicy:
        os_signpost_interval_end(log, id, "cache policy");
        break;
    case Phase::ExpertWait:
        os_signpost_interval_end(log, id, "expert wait");
        break;
    case Phase::Prefetch:
        os_signpost_interval_end(log, id, "prefetch");
        break;
    case Phase::Encode:
        os_signpost_interval_end(log, id, "encode");
        break;
    }
}

} // namespace

std::string_view phase_name(Phase phase) {
    switch (phase) {
    case Phase::Tokenize:
        return "tokenize";
    case Phase::Sample:
        return "sample";
    case Phase::CachePolicy:
        return "cache_policy";
    case Phase::ExpertWait:
        return "expert_wait";
    case Phase::Prefetch:
        return "prefetch";
    case Phase::Encode:
        return "encode";
    }
    return "?";
}

Interval::Interval(Phase phase) : phase_(phase), start_(std::chrono::steady_clock::now()) {
    if (os_signpost_enabled(points_of_interest())) {
        signpost_id_ = os_signpost_id_generate(points_of_interest());
        begin_signpost(phase_, signpost_id_);
    }
}

Interval::~Interval() {
    const auto elapsed = std::chrono::steady_clock::now() - start_;
    if (signpost_id_ != 0) {
        end_signpost(phase_, signpost_id_);
    }
    const auto index = static_cast<std::size_t>(phase_);
    counters().nanoseconds[index].fetch_add(
        static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()),
        std::memory_order_relaxed);
    counters().count[index].fetch_add(1, std::memory_order_relaxed);
}

PhaseTotals totals() {
    PhaseTotals result;
    for (std::size_t i = 0; i < kPhaseCount; ++i) {
        result.seconds[i] =
            static_cast<double>(counters().nanoseconds[i].load(std::memory_order_relaxed)) * 1e-9;
        result.count[i] = counters().count[i].load(std::memory_order_relaxed);
    }
    return result;
}

PhaseTotals operator-(const PhaseTotals& later, const PhaseTotals& earlier) {
    PhaseTotals difference;
    for (std::size_t i = 0; i < kPhaseCount; ++i) {
        difference.seconds[i] = later.seconds[i] - earlier.seconds[i];
        difference.count[i] = later.count[i] - earlier.count[i];
    }
    return difference;
}

} // namespace macinfer::trace
