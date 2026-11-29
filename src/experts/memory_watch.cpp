#include "experts/memory_watch.hpp"

#include <algorithm>

namespace macinfer::experts {

MemoryWatch::MemoryWatch(MemoryWatchConfig config)
    : config_(config), samples_(static_cast<std::size_t>(std::max(1, config.window))) {}

bool MemoryWatch::record(double token_seconds, double launch_seconds, std::uint64_t swapin_bytes) {
    if (skip_ > 0) {
        skip_ -= 1;
        return false;
    }
    samples_[next_] = {token_seconds, launch_seconds, swapin_bytes};
    next_ = (next_ + 1) % samples_.size();
    count_ = std::min(count_ + 1, samples_.size());
    if (count_ < samples_.size()) {
        return false;
    }
    return launch_share() > config_.launch_share &&
           window_swapin_bytes() >= config_.min_swapin_bytes;
}

void MemoryWatch::shrank() {
    clear();
    skip_ = config_.settle;
}

void MemoryWatch::clear() {
    next_ = 0;
    count_ = 0;
}

MemoryWatch::Sample MemoryWatch::window_sum() const {
    Sample sum;
    for (std::size_t i = 0; i < count_; ++i) {
        sum.token_seconds += samples_[i].token_seconds;
        sum.launch_seconds += samples_[i].launch_seconds;
        sum.swapin_bytes += samples_[i].swapin_bytes;
    }
    return sum;
}

double MemoryWatch::launch_seconds_per_token() const {
    return count_ == 0 ? 0.0 : window_sum().launch_seconds / static_cast<double>(count_);
}

double MemoryWatch::launch_share() const {
    const Sample sum = window_sum();
    return sum.token_seconds > 0 ? sum.launch_seconds / sum.token_seconds : 0.0;
}

std::uint64_t MemoryWatch::window_swapin_bytes() const {
    return window_sum().swapin_bytes;
}

} // namespace macinfer::experts
