#include "sampler/sampler.hpp"

#include <algorithm>
#include <cmath>

namespace macinfer::sampler {

std::int32_t argmax(std::span<const float> logits) {
    std::int32_t best = -1;
    float best_value = 0.0f;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float value = logits[i];
        // "value > best_value" is false for NaN, so NaN never wins.
        if (!std::isnan(value) && (best < 0 || value > best_value)) {
            best = static_cast<std::int32_t>(i);
            best_value = value;
        }
    }
    return best;
}

Sampler::Sampler(SamplerConfig config) : config_(config), rng_(config.seed) {}

double Sampler::uniform() {
    return static_cast<double>(rng_() >> 11) * 0x1.0p-53;
}

Result<std::int32_t> Sampler::sample(std::span<const float> logits) {
    if (logits.empty()) {
        return fail(ErrorCode::InvalidArgument, "no logits to sample from");
    }
    if (config_.temperature < 0.0f || config_.top_p <= 0.0f || config_.top_p > 1.0f) {
        return fail(ErrorCode::InvalidArgument, "temperature {} or top_p {} is out of range",
                    config_.temperature, config_.top_p);
    }
    const std::int32_t best = argmax(logits);
    if (best < 0) {
        return fail(ErrorCode::InvalidArgument, "every logit is NaN");
    }
    if (config_.temperature == 0.0f) {
        return best;
    }

    // Softmax with the maximum subtracted first, so exp() never overflows. The constant
    // factor 1 / sum cancels later, so the weights stay unnormalized.
    const double max_logit = logits[static_cast<std::size_t>(best)];
    const double inverse_t = 1.0 / static_cast<double>(config_.temperature);
    scratch_.clear();
    double total = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (std::isnan(logits[i])) {
            continue;
        }
        const double weight = std::exp((static_cast<double>(logits[i]) - max_logit) * inverse_t);
        if (weight > 0.0) {
            scratch_.emplace_back(static_cast<float>(weight), static_cast<std::int32_t>(i));
            total += weight;
        }
    }

    double kept_total = total;
    if (config_.top_p < 1.0f) {
        // Most likely first. On equal weight the lower token ID comes first, so the order
        // does not depend on the sort algorithm.
        std::ranges::sort(scratch_, [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        const double target = static_cast<double>(config_.top_p) * total;
        double cumulative = 0.0;
        std::size_t keep = 0;
        while (keep < scratch_.size()) {
            cumulative += scratch_[keep].first;
            keep += 1;
            if (cumulative >= target) {
                break;
            }
        }
        scratch_.resize(keep);
        kept_total = cumulative;
    }

    const double draw = uniform() * kept_total;
    double cumulative = 0.0;
    for (const auto& [weight, id] : scratch_) {
        cumulative += weight;
        if (draw < cumulative) {
            return id;
        }
    }
    // Rounding can leave draw a hair above the last cumulative sum.
    return scratch_.back().second;
}

} // namespace macinfer::sampler
