#include "model/deepseek_v4/attention.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "model/deepseek_v4/norm.hpp"
#include "model/deepseek_v4/quant.hpp"

namespace macinfer::deepseek_v4 {
namespace {

// The reference's KV round trip works on blocks of 64 values (act_quant(kv, 64, ...)).
constexpr std::size_t kKvBlock = 64;

// C [m][n] = A [m][k] times B [n][k] transposed (b_transposed) or B [k][n].
void sgemm(std::span<const float> a, std::span<const float> b, std::span<float> c, std::size_t m,
           std::size_t n, std::size_t k, bool b_transposed) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, b_transposed ? CblasTrans : CblasNoTrans,
                static_cast<__LAPACK_int>(m), static_cast<__LAPACK_int>(n),
                static_cast<__LAPACK_int>(k), 1.0f, a.data(), static_cast<__LAPACK_int>(k),
                b.data(), static_cast<__LAPACK_int>(b_transposed ? k : n), 0.0f, c.data(),
                static_cast<__LAPACK_int>(n));
}

} // namespace

Result<AttentionLayer> AttentionLayer::create(const DeepseekV4Config& config, int layer,
                                              const AttentionWeights& weights) {
    if (layer < 0 || layer >= config.num_layers) {
        return fail(ErrorCode::InvalidArgument, "layer {} is not in [0, {})", layer,
                    config.num_layers);
    }
    return AttentionLayer(config, layer, weights, RopeTable::for_layer(config, layer));
}

AttentionLayer::AttentionLayer(const DeepseekV4Config& config, int layer,
                               const AttentionWeights& weights, RopeTable rope)
    : config_(&config), weights_(weights), rope_(std::move(rope)),
      window_ring_(static_cast<std::size_t>(config.sliding_window * config.head_dim)) {
    const AttentionKind kind = config.attention(layer);
    if (kind != AttentionKind::Window) {
        const int ratio = config.compress_ratios[static_cast<std::size_t>(layer)];
        compressor_.emplace(config, ratio, static_cast<std::size_t>(config.head_dim), false,
                            weights.compressor, rope_);
    }
    if (kind == AttentionKind::Csa) {
        indexer_.emplace(config, weights.indexer, rope_);
    }
}

std::span<const float> AttentionLayer::kv_row(std::int64_t position, std::int64_t start,
                                              std::span<const float> pass_kv) const {
    const auto dim = static_cast<std::size_t>(config_->head_dim);
    if (position >= start) {
        return pass_kv.subspan(static_cast<std::size_t>(position - start) * dim, dim);
    }
    const auto row = static_cast<std::size_t>(position % config_->sliding_window);
    return std::span(window_ring_).subspan(row * dim, dim);
}

void AttentionLayer::forward(std::span<const float> x, std::int64_t start, std::span<float> out) {
    const DeepseekV4Config& c = *config_;
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    const auto heads = static_cast<std::size_t>(c.num_heads);
    const auto dim = static_cast<std::size_t>(c.head_dim);
    const auto rope_dim = static_cast<std::size_t>(c.rope_head_dim);
    const std::size_t nope_dim = dim - rope_dim;
    const auto window = static_cast<std::int64_t>(c.sliding_window);
    const std::size_t tokens = x.size() / hidden;
    assert(start == next_position_ && out.size() == x.size());

    // q: [tokens][heads][dim]. qr, the low-rank query after q_norm, also feeds the indexer.
    std::vector<float> qr(tokens * static_cast<std::size_t>(c.q_lora_rank));
    linear(weights_.wq_a, x, qr);
    rms_norm(qr, weights_.q_norm, c.rms_norm_eps);
    std::vector<float> q(tokens * heads * dim);
    linear(weights_.wq_b, qr, q);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t h = 0; h < heads; ++h) {
            auto head = std::span(q).subspan((t * heads + h) * dim, dim);
            const float scale = inverse_rms(head, c.rms_norm_eps);
            for (float& value : head) {
                value *= scale;
            }
            rope_.rotate(head.subspan(nope_dim), start + static_cast<std::int64_t>(t));
        }
    }

    // kv: [tokens][dim].
    std::vector<float> kv(tokens * dim);
    linear(weights_.wkv, x, kv);
    rms_norm(kv, weights_.kv_norm, c.rms_norm_eps);
    for (std::size_t t = 0; t < tokens; ++t) {
        auto row = std::span(kv).subspan(t * dim, dim);
        rope_.rotate(row.subspan(nope_dim), start + static_cast<std::int64_t>(t));
        fp8_round_trip(row.first(nope_dim), kKvBlock);
        if (c.bf16_kv_cache) {
            round_to_bf16(row); // the cache's format (ADR-082)
        }
    }

    // The compressed entries of every chunk that this pass completes, and for CSA the
    // entries that each token reads.
    if (indexer_) {
        indexer_->forward(x, qr, start, chosen_);
    }
    if (compressor_) {
        compressor_->forward(x, start);
    }
    const std::size_t topk = static_cast<std::size_t>(c.index_topk);

    // Attention for each token over its keys: the window's kv rows, then the compressed
    // entries it reads. scores = q keys^T / sqrt(dim), a softmax with the sink, and
    // o = weights keys.
    std::vector<float> o(tokens * heads * dim);
    std::vector<float> keys;
    std::vector<float> scores;
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(dim));
    for (std::size_t t = 0; t < tokens; ++t) {
        const std::int64_t position = start + static_cast<std::int64_t>(t);
        const std::int64_t first = std::max<std::int64_t>(0, position - window + 1);
        keys.clear();
        for (std::int64_t p = first; p <= position; ++p) {
            const auto row = kv_row(p, start, kv);
            keys.insert(keys.end(), row.begin(), row.end());
        }
        if (compressor_) {
            const auto entries = compressor_->entries();
            const auto visible = static_cast<std::size_t>((position + 1) / compressor_->ratio());
            const auto add = [&](std::size_t entry) {
                const auto row = entries.subspan(entry * dim, dim);
                keys.insert(keys.end(), row.begin(), row.end());
            };
            if (indexer_) {
                for (std::size_t i = 0; i < topk; ++i) {
                    const std::int32_t entry = chosen_[t * topk + i];
                    if (entry >= 0) {
                        add(static_cast<std::size_t>(entry));
                    }
                }
            } else {
                for (std::size_t entry = 0; entry < visible; ++entry) {
                    add(entry);
                }
            }
        }
        const std::size_t count = keys.size() / dim;
        const auto q_t = std::span<const float>(q).subspan(t * heads * dim, heads * dim);
        scores.resize(heads * count);
        sgemm(q_t, keys, scores, heads, count, dim, true);
        for (std::size_t h = 0; h < heads; ++h) {
            auto row = std::span(scores).subspan(h * count, count);
            const float sink = weights_.attn_sink[h];
            float best = sink;
            for (float& value : row) {
                value *= softmax_scale;
                best = std::max(best, value);
            }
            float sum = std::exp(sink - best);
            for (float& value : row) {
                value = std::exp(value - best);
                sum += value;
            }
            for (float& value : row) {
                value /= sum;
            }
        }
        auto o_t = std::span(o).subspan(t * heads * dim, heads * dim);
        sgemm(scores, keys, o_t, heads, dim, count, false);
        for (std::size_t h = 0; h < heads; ++h) {
            rope_.rotate(o_t.subspan(h * dim + nope_dim, rope_dim), position, true);
        }
    }

    // The grouped output: each group of heads through its own rows of wo_a, then wo_b.
    const auto groups = static_cast<std::size_t>(c.o_groups);
    const auto rank = static_cast<std::size_t>(c.o_lora_rank);
    const std::size_t group_width = heads * dim / groups;
    std::vector<float> group_in(tokens * group_width);
    std::vector<float> group_out(tokens * rank);
    std::vector<float> low_rank(tokens * groups * rank);
    for (std::size_t g = 0; g < groups; ++g) {
        for (std::size_t t = 0; t < tokens; ++t) {
            const auto from =
                o.begin() + static_cast<std::ptrdiff_t>(t * heads * dim + g * group_width);
            std::copy(from, from + static_cast<std::ptrdiff_t>(group_width),
                      group_in.begin() + static_cast<std::ptrdiff_t>(t * group_width));
        }
        linear(weights_.wo_a.row_slice(g * rank, rank), group_in, group_out, InputRounding::None);
        for (std::size_t t = 0; t < tokens; ++t) {
            std::copy_n(group_out.begin() + static_cast<std::ptrdiff_t>(t * rank), rank,
                        low_rank.begin() + static_cast<std::ptrdiff_t>((t * groups + g) * rank));
        }
    }
    linear(weights_.wo_b, low_rank, out);

    // Keep the kv of the last `window` positions for the next pass.
    const std::size_t kept = std::min(tokens, static_cast<std::size_t>(window));
    for (std::size_t t = tokens - kept; t < tokens; ++t) {
        const auto position = start + static_cast<std::int64_t>(t);
        const auto row = static_cast<std::size_t>(position % window);
        std::copy_n(kv.begin() + static_cast<std::ptrdiff_t>(t * dim), dim,
                    window_ring_.begin() + static_cast<std::ptrdiff_t>(row * dim));
    }
    next_position_ = start + static_cast<std::int64_t>(tokens);
}

} // namespace macinfer::deepseek_v4
