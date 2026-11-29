#include "model/deepseek_v4/indexer.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "model/deepseek_v4/quant.hpp"

namespace macinfer::deepseek_v4 {

Indexer::Indexer(const DeepseekV4Config& config, const IndexerWeights& weights, RopeTable rope)
    : hidden_(static_cast<std::size_t>(config.hidden_size)),
      heads_(static_cast<std::size_t>(config.index_heads)),
      head_dim_(static_cast<std::size_t>(config.index_head_dim)),
      rope_dim_(static_cast<std::size_t>(config.rope_head_dim)),
      topk_(static_cast<std::size_t>(config.index_topk)), ratio_(4), weights_(weights), rope_(rope),
      compressor_(config, ratio_, head_dim_, true, weights.compressor, rope) {
    assert(weights.wq_b.rows == heads_ * head_dim_);
    assert(weights.weights_proj.size() == heads_ * hidden_);
}

void Indexer::forward(std::span<const float> x, std::span<const float> qr, std::int64_t start,
                      std::vector<std::int32_t>& chosen) {
    const std::size_t tokens = x.size() / hidden_;
    const std::size_t width = heads_ * head_dim_;

    // q: RoPE, then the Hadamard transform and the FP4 round trip, per head.
    std::vector<float> q(tokens * width);
    linear(weights_.wq_b, qr, q);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t h = 0; h < heads_; ++h) {
            auto head = std::span(q).subspan((t * heads_ + h) * head_dim_, head_dim_);
            rope_.rotate(head.subspan(head_dim_ - rope_dim_), start + static_cast<std::int64_t>(t));
            hadamard_transform(head);
            fp4_round_trip(head);
        }
    }
    compressor_.forward(x, start);

    // The weight of each head for each token. Python computes the scale in double and
    // torch multiplies the float32 values by it as a float.
    std::vector<float> head_weights(tokens * heads_);
    linear(weights_.weights_proj, heads_, x, head_weights);
    const auto scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim_)) /
                                          std::sqrt(static_cast<double>(heads_)));
    for (float& w : head_weights) {
        w *= scale;
    }

    chosen.assign(tokens * topk_, -1);
    const auto keys = compressor_.entries();
    std::vector<float> dots;
    std::vector<float> scores;
    std::vector<std::int32_t> order;
    for (std::size_t t = 0; t < tokens; ++t) {
        const std::int64_t position = start + static_cast<std::int64_t>(t);
        const auto visible = static_cast<std::size_t>((position + 1) / ratio_);
        scores.assign(visible, 0.0f);
        if (visible > 0) {
            // dots [heads][visible] = q_t [heads][head_dim] times keys [visible][head_dim]^T.
            dots.resize(heads_ * visible);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<__LAPACK_int>(heads_),
                        static_cast<__LAPACK_int>(visible), static_cast<__LAPACK_int>(head_dim_),
                        1.0f, q.data() + t * width, static_cast<__LAPACK_int>(head_dim_),
                        keys.data(), static_cast<__LAPACK_int>(head_dim_), 0.0f, dots.data(),
                        static_cast<__LAPACK_int>(visible));
            for (std::size_t h = 0; h < heads_; ++h) {
                const float w = head_weights[t * heads_ + h];
                for (std::size_t e = 0; e < visible; ++e) {
                    scores[e] += std::max(dots[h * visible + e], 0.0f) * w;
                }
            }
        }
        // The highest scores first. torch.topk leaves the order of equal scores open; this
        // port puts the earlier entry first.
        const std::size_t count = std::min(topk_, visible);
        order.resize(visible);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count),
                          order.end(), [&](std::int32_t a, std::int32_t b) {
                              const float sa = scores[static_cast<std::size_t>(a)];
                              const float sb = scores[static_cast<std::size_t>(b)];
                              return sa > sb || (sa == sb && a < b);
                          });
        std::copy_n(order.begin(), count, chosen.begin() + static_cast<std::ptrdiff_t>(t * topk_));
        if (t + 1 == tokens) {
            last_scores_ = scores;
        }
    }
}

} // namespace macinfer::deepseek_v4
