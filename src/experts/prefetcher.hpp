// Prefetch (design doc: Expert streaming, "Prefetch").
//
// At layer L the engine also runs the router of layer L+1 on the current hidden state. The
// hidden state changes little from one layer to the next, so the top experts of that early
// router are good guesses for what layer L+1 will really pick. Their reads can start while
// the GPU still works on layer L. A wrong guess costs SSD bandwidth only: the computation
// always uses the real router choice.
//
// The prefetcher also measures its own recall: of the experts that a layer really picked,
// how many had it guessed?
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "experts/expert_store.hpp"

namespace macinfer::experts {

// The indexes of the k highest scores, highest first; the lower index wins a tie.
std::vector<int> top_k(std::span<const float> scores, int k);

struct PrefetchStats {
    std::uint64_t guesses = 0; // experts guessed
    std::uint64_t picked = 0;  // experts that the layers really picked
    std::uint64_t correct = 0; // picked experts that were guessed
    double recall() const {
        return picked == 0 ? 0.0 : static_cast<double>(correct) / static_cast<double>(picked);
    }
};

class Prefetcher {
public:
    Prefetcher(ExpertStore& store, int num_layers, int guesses = 8);

    // The early router scores of `layer`, computed one layer ahead. guesses: the guesses of
    // this call, or 0 for the count of the constructor.
    void on_early_scores(int layer, std::span<const float> scores, std::uint64_t completed_value,
                         int guesses = 0);

    // The experts that `layer` really picked. Updates the recall.
    void on_real_choice(int layer, std::span<const int> experts);

    const PrefetchStats& stats() const { return stats_; }

private:
    ExpertStore& store_;
    int guesses_;
    std::vector<std::vector<int>> last_guess_; // per layer
    PrefetchStats stats_;
};

} // namespace macinfer::experts
