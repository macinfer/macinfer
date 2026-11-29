#include "model/deepseek_v4/compressor.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

#include "model/deepseek_v4/linear.hpp"
#include "model/deepseek_v4/norm.hpp"
#include "model/deepseek_v4/quant.hpp"

namespace macinfer::deepseek_v4 {
namespace {

// The FP8 round trip of a cache entry works on blocks of 64 values, as for the window KV.
constexpr std::size_t kKvBlock = 64;

} // namespace

Compressor::Compressor(const DeepseekV4Config& config, int ratio, std::size_t head_dim, bool rotate,
                       const CompressorWeights& weights, RopeTable rope)
    : hidden_(static_cast<std::size_t>(config.hidden_size)), ratio_(ratio), head_dim_(head_dim),
      rope_dim_(static_cast<std::size_t>(config.rope_head_dim)), overlap_(ratio == 4),
      rotate_(rotate), bf16_(config.bf16_kv_cache), eps_(config.rms_norm_eps), weights_(weights),
      rope_(std::move(rope)) {
    const std::size_t coff = overlap_ ? 2 : 1;
    const std::size_t rows = coff * static_cast<std::size_t>(ratio);
    const std::size_t width = coff * head_dim;
    assert(weights.wkv.size() == width * hidden_ && weights.wgate.size() == width * hidden_);
    assert(weights.ape.size() == static_cast<std::size_t>(ratio) * width);
    assert(weights.norm.size() == head_dim);
    state_kv_.assign(rows * width, 0.0f);
    state_score_.assign(rows * width, -std::numeric_limits<float>::infinity());
}

void Compressor::forward(std::span<const float> x, std::int64_t start) {
    assert(start == next_position_ && x.size() % hidden_ == 0);
    const std::size_t tokens = x.size() / hidden_;
    const std::size_t width = (overlap_ ? 2 : 1) * head_dim_;
    const auto ratio = static_cast<std::size_t>(ratio_);
    // The reference runs these two products in float32 on float32 weights: no FP8 step.
    std::vector<float> kv(tokens * width);
    std::vector<float> score(tokens * width);
    linear(weights_.wkv, width, x, kv);
    linear(weights_.wgate, width, x, score);

    for (std::size_t t = 0; t < tokens; ++t) {
        const std::int64_t position = start + static_cast<std::int64_t>(t);
        const auto slot = static_cast<std::size_t>(position % ratio_);
        const std::size_t row = (overlap_ ? ratio : 0) + slot;
        for (std::size_t i = 0; i < width; ++i) {
            state_kv_[row * width + i] = kv[t * width + i];
            state_score_[row * width + i] = score[t * width + i] + weights_.ape[slot * width + i];
        }
        if (slot == ratio - 1) {
            emit(position / ratio_);
        }
    }
    next_position_ = start + static_cast<std::int64_t>(tokens);
}

void Compressor::emit(std::int64_t chunk) {
    const std::size_t d = head_dim_;
    const auto ratio = static_cast<std::size_t>(ratio_);
    const std::size_t width = (overlap_ ? 2 : 1) * d;
    const std::size_t rows = (overlap_ ? 2 : 1) * ratio;
    // With overlap, row r < ratio gives the first half of its values (the previous chunk)
    // and row r >= ratio the second half (this chunk). Without overlap, each row gives all.
    const auto value_index = [&](std::size_t r, std::size_t c) {
        return r * width + ((overlap_ && r >= ratio) ? d : 0) + c;
    };

    std::vector<float> entry(d);
    std::vector<float> weight(rows);
    for (std::size_t c = 0; c < d; ++c) {
        // softmax over the rows for value c, then the weighted sum of the candidates.
        float best = -std::numeric_limits<float>::infinity();
        for (std::size_t r = 0; r < rows; ++r) {
            best = std::max(best, state_score_[value_index(r, c)]);
        }
        float sum = 0.0f;
        for (std::size_t r = 0; r < rows; ++r) {
            weight[r] = std::exp(state_score_[value_index(r, c)] - best);
            sum += weight[r];
        }
        float value = 0.0f;
        for (std::size_t r = 0; r < rows; ++r) {
            value += state_kv_[value_index(r, c)] * (weight[r] / sum);
        }
        entry[c] = value;
    }
    if (overlap_) {
        // The open chunk becomes the previous chunk of the next one.
        std::copy(state_kv_.begin() + static_cast<std::ptrdiff_t>(ratio * width), state_kv_.end(),
                  state_kv_.begin());
        std::copy(state_score_.begin() + static_cast<std::ptrdiff_t>(ratio * width),
                  state_score_.end(), state_score_.begin());
    }

    rms_norm(entry, weights_.norm, eps_);
    const std::size_t nope = d - rope_dim_;
    rope_.rotate(std::span(entry).subspan(nope), chunk * ratio_);
    if (rotate_) {
        hadamard_transform(entry);
        fp4_round_trip(entry);
    } else {
        fp8_round_trip(std::span(entry).first(nope), kKvBlock);
    }
    if (bf16_) {
        round_to_bf16(entry);
    }
    entries_.insert(entries_.end(), entry.begin(), entry.end());
}

} // namespace macinfer::deepseek_v4
