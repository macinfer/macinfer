// Picks the next token from the logits (design doc: Kernels, "Sampling runs on the CPU").
//
// The GPU writes one logit per vocabulary entry into a shared buffer, and the CPU reads
// that buffer in place, with no copy. Three modes:
//   greedy        temperature 0: the token with the highest logit.
//   temperature   softmax(logits / T), then a random draw from it.
//   top-p         the draw only considers the smallest set of most likely tokens whose
//                 probabilities sum to at least top_p ("nucleus sampling").
// The random generator is std::mt19937_64 with a fixed seed. Its output sequence is fixed
// by the C++ standard, so a seed gives the same tokens on every machine.
#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "core/error.hpp"

namespace macinfer::sampler {

struct SamplerConfig {
    float temperature = 0.0f; // 0 means greedy
    float top_p = 1.0f;       // 1 means no cut
    std::uint64_t seed = 0;
};

// The index of the largest logit, the first one on a tie. NaN values never win.
// Returns -1 for an empty span or a span with only NaN values.
std::int32_t argmax(std::span<const float> logits);

class Sampler {
public:
    explicit Sampler(SamplerConfig config);

    Result<std::int32_t> sample(std::span<const float> logits);

    const SamplerConfig& config() const { return config_; }

private:
    // A uniform value in [0, 1) from 53 random bits. std::uniform_real_distribution is not
    // used, because its output differs between standard libraries.
    double uniform();

    SamplerConfig config_;
    std::mt19937_64 rng_;
    std::vector<std::pair<float, std::int32_t>> scratch_; // reused between calls
};

} // namespace macinfer::sampler
