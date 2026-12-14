#include "sampler/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace macinfer::sampler {

std::int32_t argmax(std::span<const float> logits) {
    const std::size_t n = logits.size();
    if (n == 0) {
        return -1;
    }
#if defined(__aarch64__)
    const float* data = logits.data();
    // FMAXNM ignores NaN whenever the other lane is a number, so starting from NaN finds the
    // exact maximum across all non-NaN lanes, including -infinity, and stays NaN if every
    // lane is NaN.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    float32x4_t m0 = vdupq_n_f32(nan);
    float32x4_t m1 = m0;
    float32x4_t m2 = m0;
    float32x4_t m3 = m0;
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        m0 = vmaxnmq_f32(m0, vld1q_f32(data + i));
        m1 = vmaxnmq_f32(m1, vld1q_f32(data + i + 4));
        m2 = vmaxnmq_f32(m2, vld1q_f32(data + i + 8));
        m3 = vmaxnmq_f32(m3, vld1q_f32(data + i + 12));
    }
    const float32x4_t m01 = vmaxnmq_f32(m0, m1);
    const float32x4_t m23 = vmaxnmq_f32(m2, m3);
    float max_value = vmaxnmvq_f32(vmaxnmq_f32(m01, m23));
    for (; i < n; ++i) {
        const float value = data[i];
        if (!std::isnan(value) && (std::isnan(max_value) || value > max_value)) {
            max_value = value;
        }
    }
    if (std::isnan(max_value)) {
        return -1;
    }
    // Second pass stops at the first match, keeping lowest-index tie-breaking (including
    // -0.0f vs +0.0f, which compare equal in IEEE 754).
    const float32x4_t target = vdupq_n_f32(max_value);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        const uint32x4_t eq0 = vceqq_f32(vld1q_f32(data + i), target);
        const uint32x4_t eq1 = vceqq_f32(vld1q_f32(data + i + 4), target);
        const uint32x4_t eq2 = vceqq_f32(vld1q_f32(data + i + 8), target);
        const uint32x4_t eq3 = vceqq_f32(vld1q_f32(data + i + 12), target);
        const uint32x4_t any = vorrq_u32(vorrq_u32(eq0, eq1), vorrq_u32(eq2, eq3));
        if (vmaxvq_u32(any) != 0) {
            for (std::size_t j = i; j < i + 16; ++j) {
                if (data[j] == max_value) {
                    return static_cast<std::int32_t>(j);
                }
            }
        }
    }
    for (; i < n; ++i) {
        if (data[i] == max_value) {
            return static_cast<std::int32_t>(i);
        }
    }
    return -1;
#else
    std::int32_t best = -1;
    float best_value = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float value = logits[i];
        // "value > best_value" is false for NaN, so NaN never wins.
        if (!std::isnan(value) && (best < 0 || value > best_value)) {
            best = static_cast<std::int32_t>(i);
            best_value = value;
        }
    }
    return best;
#endif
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
        // does not depend on the sort algorithm. Most distributions reach top_p inside the
        // first 256 tokens, so partial_sort avoids an O(V log V) full sort on 262k vocabs
        // while staying bit-identical to a full sort when cumulative >= target.
        const auto by_prob = [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        };
        const double target = static_cast<double>(config_.top_p) * total;
        const std::size_t fast_k = std::min<std::size_t>(scratch_.size(), 256);
        std::ranges::partial_sort(scratch_, scratch_.begin() + static_cast<std::ptrdiff_t>(fast_k),
                                  by_prob);
        double cumulative = 0.0;
        std::size_t keep = 0;
        while (keep < fast_k) {
            cumulative += scratch_[keep].first;
            keep += 1;
            if (cumulative >= target) {
                break;
            }
        }
        if (cumulative < target && fast_k < scratch_.size()) {
            // Flat distribution needed more than fast_k tokens: sort the remaining tail.
            std::ranges::sort(scratch_.begin() + static_cast<std::ptrdiff_t>(fast_k),
                              scratch_.end(), by_prob);
            while (keep < scratch_.size()) {
                cumulative += scratch_[keep].first;
                keep += 1;
                if (cumulative >= target) {
                    break;
                }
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
