// The n-gram layer (PLE) of Qwen 4 on the CPU (model/qwen4/layer.hpp; design doc: Models and weight
// formats). Milestone 11 ports Qwen4MoeTextNGramEmbedding and Qwen4MoeTextPLELayer of
// transformers 5.26.0.
//
// For each token, the last 2 to ngram_size tokens give heads_per_ngram hashes per length:
//   mixed = t[0] * m[0] XOR t[1] * m[1] XOR ...   t[k]: the token k places back
//   row   = mixed mod vocab_size[head] + offset[head]
// The multipliers, sizes and offsets come with the weights. A token before the start of
// its document counts as the end-of-text token: the hashes start again after each
// end-of-text token. Each hash picks one row of the n-gram table, and the rows of all heads
// form the token's n-gram embedding.
//
// The layer turns the embedding into one value and one key per stream. Each stream gates
// the value with its normed state, a short dilated convolution adds the context of nearby
// tokens, and the result goes into the streams.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>

#include "model/qwen4/layer.hpp"

namespace macinfer::qwen4 {

void NgramTable::row(std::int64_t row, std::span<float> out) const {
    assert(row >= 0 && static_cast<std::size_t>(row) < rows() && out.size() == head_dim);
    const auto index = static_cast<std::size_t>(row);
    const auto& shard = shards[index / rows_per_shard];
    const std::uint8_t* codes = shard.data() + (index % rows_per_shard) * head_dim;
    const float s = scale;
    float* dst = out.data();
    for (std::size_t i = 0; i < head_dim; ++i) {
        dst[i] = e4m3(codes[i]) * s;
    }
}

void NgramTable::decode_rows(std::span<const std::int64_t> indices, std::span<float> out) const {
    assert(out.size() == indices.size() * head_dim);
    const std::size_t count = indices.size();
    const std::size_t dim = head_dim;
    const std::size_t per_shard = rows_per_shard;
    const float s = scale;
    // Prefetch rows ahead to hide random DRAM latency across the large n-gram table.
    constexpr std::size_t kPrefetchAhead = 8;
    for (std::size_t r = 0; r < count; ++r) {
        if (r + kPrefetchAhead < count) {
            const auto next_idx = static_cast<std::size_t>(indices[r + kPrefetchAhead]);
            const std::uint8_t* next_codes =
                shards[next_idx / per_shard].data() + (next_idx % per_shard) * dim;
            __builtin_prefetch(next_codes, 0, 0);
        }
        const auto index = static_cast<std::size_t>(indices[r]);
        assert(indices[r] >= 0 && index < rows());
        const std::uint8_t* codes = shards[index / per_shard].data() + (index % per_shard) * dim;
        float* dst = out.data() + r * dim;
        for (std::size_t i = 0; i < dim; ++i) {
            dst[i] = e4m3(codes[i]) * s;
        }
    }
}

PleState::PleState(const Qwen4Config& config)
    : context(static_cast<std::size_t>(config.ngram_size - 1), config.eos_token_id),
      conv(static_cast<std::size_t>(config.stream_size()),
           static_cast<std::size_t>(config.ple_conv_kernel),
           static_cast<std::size_t>(config.ngram_size)) {}

std::vector<std::int64_t> ngram_rows(const PleWeights& w, const Qwen4Config& config,
                                     std::span<const std::int32_t> context,
                                     std::span<const std::int32_t> tokens) {
    std::vector<std::int64_t> history(context.begin(), context.end());
    history.insert(history.end(), tokens.begin(), tokens.end());
    const auto n = static_cast<std::int64_t>(history.size());
    const std::int64_t eos = config.eos_token_id;
    const auto per_ngram = static_cast<std::size_t>(config.heads_per_ngram);
    std::vector<std::int64_t> rows;
    std::int64_t last_eos = -1; // the last end-of-text token before t
    for (std::int64_t t = 0; t < n; ++t) {
        const std::int64_t in_segment = t - (last_eos + 1);
        if (t >= n - static_cast<std::int64_t>(tokens.size())) {
            // shifted[k]: the token k places back, or eos before the segment's start.
            const auto shifted = [&](std::int64_t k) {
                return in_segment >= k && t - k >= 0 ? history[static_cast<std::size_t>(t - k)]
                                                     : eos;
            };
            for (int length = 2; length <= config.ngram_size; ++length) {
                std::int64_t mixed = shifted(0) * w.multipliers[0];
                for (int k = 1; k < length; ++k) {
                    mixed ^= shifted(k) * w.multipliers[static_cast<std::size_t>(k)];
                }
                const std::size_t first = static_cast<std::size_t>(length - 2) * per_ngram;
                for (std::size_t h = first; h < first + per_ngram; ++h) {
                    // A Python-style modulo: mixed is not negative, so the % is the same.
                    rows.push_back(mixed % w.vocab_sizes[h] + w.offsets[h]);
                }
            }
        }
        if (history[static_cast<std::size_t>(t)] == eos) {
            last_eos = t;
        }
    }
    return rows;
}

std::vector<float> ple(const PleWeights& w, const Qwen4Config& config, PleState& state,
                       std::span<const float> streams, std::span<const std::int32_t> tokens,
                       std::vector<float>* embeddings) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const auto hc = static_cast<std::size_t>(config.hc_count);
    const auto heads = static_cast<std::size_t>(config.ngram_heads());
    const auto head_dim = static_cast<std::size_t>(config.ngram_head_dim());
    const std::size_t tokens_n = tokens.size();

    const auto rows = ngram_rows(w, config, state.context, tokens);
    std::vector<float> e(tokens_n * heads * head_dim);
    w.table.decode_rows(rows, e);
    if (embeddings != nullptr) {
        *embeddings = e;
    }
    // The context of the next call: the last ngram_size - 1 tokens.
    std::vector<std::int32_t> history(state.context);
    history.insert(history.end(), tokens.begin(), tokens.end());
    std::copy(history.end() - static_cast<std::ptrdiff_t>(state.context.size()), history.end(),
              state.context.begin());

    auto key = linear(w.key, e);
    rms_norm(key, w.norm_key, config.rms_norm_eps, hidden);
    const auto value = linear(w.value, e);
    std::vector<float> query(streams.begin(), streams.end());
    rms_norm(query, w.norm_query, config.rms_norm_eps, hidden);

    std::vector<float> gated(tokens_n * hc * hidden);
    for (std::size_t t = 0; t < tokens_n; ++t) {
        for (std::size_t s = 0; s < hc; ++s) {
            const std::size_t base = t * hc * hidden + s * hidden;
            float dot = 0.0f;
            for (std::size_t j = 0; j < hidden; ++j) {
                dot += key[base + j] * query[base + j];
            }
            dot /= std::sqrt(static_cast<float>(hidden));
            // sqrt(|gate|) with its sign, and at least sqrt(1e-6) away from 0.
            const float sign = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
            const float gate = sigmoid(std::sqrt(std::max(std::fabs(dot), 1e-6f)) * sign);
            for (std::size_t j = 0; j < hidden; ++j) {
                gated[base + j] = gate * value[t * hidden + j];
            }
        }
    }
    std::vector<float> normed(gated);
    rms_norm(normed, w.norm_conv, config.rms_norm_eps, hidden);
    const auto conv = state.conv.run(normed, w.conv);
    for (std::size_t i = 0; i < gated.size(); ++i) {
        gated[i] += conv[i];
    }
    return gated;
}

} // namespace macinfer::qwen4
