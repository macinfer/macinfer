#include "experts/prefetcher.hpp"

#include <algorithm>
#include <numeric>

#include "core/trace.hpp"

namespace macinfer::experts {

std::vector<int> top_k(std::span<const float> scores, int k) {
    std::vector<int> order(scores.size());
    std::ranges::iota(order, 0);
    const auto count = static_cast<std::size_t>(std::clamp(k, 0, static_cast<int>(scores.size())));
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count),
                      order.end(), [&](int a, int b) {
                          const float sa = scores[static_cast<std::size_t>(a)];
                          const float sb = scores[static_cast<std::size_t>(b)];
                          return sa != sb ? sa > sb : a < b;
                      });
    order.resize(count);
    return order;
}

Prefetcher::Prefetcher(ExpertStore& store, int num_layers, int guesses)
    : store_(store), guesses_(guesses), last_guess_(static_cast<std::size_t>(num_layers)) {}

void Prefetcher::on_early_scores(int layer, std::span<const float> scores,
                                 std::uint64_t completed_value, int guesses) {
    const trace::Interval interval(trace::Phase::Prefetch);
    auto guess = top_k(scores, guesses > 0 ? guesses : guesses_);
    stats_.guesses += guess.size();
    store_.prefetch(layer, guess, completed_value);
    last_guess_[static_cast<std::size_t>(layer)] = std::move(guess);
}

void Prefetcher::on_real_choice(int layer, std::span<const int> experts) {
    const auto& guess = last_guess_[static_cast<std::size_t>(layer)];
    for (const int expert : experts) {
        stats_.picked += 1;
        if (std::ranges::find(guess, expert) != guess.end()) {
            stats_.correct += 1;
        }
    }
}

} // namespace macinfer::experts
