// Manifold-constrained Sinkhorn hyper-connections for GLM-5.3-Flash on the CPU
// (model/glm5_next/hyper_connections.hpp; design doc: Models and weight formats).
#include "model/glm5_next/hyper_connections.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

#include "model/glm5_next/ops.hpp"

namespace macinfer::glm5_next {
namespace {

void hc_split_sinkhorn(const HcParams& params, std::span<const float> mixes,
                       std::span<const float> scale, std::span<const float> base,
                       std::span<float> pre, std::span<float> post, std::span<float> comb) {
    const auto hc = static_cast<std::size_t>(params.hc);
    const float eps = params.hc_eps;
    for (std::size_t j = 0; j < hc; ++j) {
        pre[j] = sigmoid(mixes[j] * scale[0] + base[j]) + eps;
        post[j] = 2.0f * sigmoid(mixes[hc + j] * scale[1] + base[hc + j]);
    }
    for (std::size_t i = 0; i < hc * hc; ++i) {
        comb[i] = mixes[2 * hc + i] * scale[2] + base[2 * hc + i];
    }
    const auto at = [&](std::size_t row, std::size_t col) -> float& {
        return comb[row * hc + col];
    };
    const auto normalize_columns = [&] {
        for (std::size_t k = 0; k < hc; ++k) {
            float sum = 0.0f;
            for (std::size_t j = 0; j < hc; ++j) {
                sum += at(j, k);
            }
            for (std::size_t j = 0; j < hc; ++j) {
                at(j, k) /= sum + eps;
            }
        }
    };
    // Row softmax plus eps, then first column normalization, then remaining Sinkhorn steps.
    for (std::size_t j = 0; j < hc; ++j) {
        float best = at(j, 0);
        for (std::size_t k = 1; k < hc; ++k) {
            best = std::max(best, at(j, k));
        }
        float sum = 0.0f;
        for (std::size_t k = 0; k < hc; ++k) {
            at(j, k) = std::exp(at(j, k) - best);
            sum += at(j, k);
        }
        for (std::size_t k = 0; k < hc; ++k) {
            at(j, k) = at(j, k) / sum + eps;
        }
    }
    normalize_columns();
    for (int iter = 1; iter < params.sinkhorn_iters; ++iter) {
        for (std::size_t j = 0; j < hc; ++j) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < hc; ++k) {
                sum += at(j, k);
            }
            for (std::size_t k = 0; k < hc; ++k) {
                at(j, k) /= sum + eps;
            }
        }
        normalize_columns();
    }
}

} // namespace

HcParams HcParams::from(const Glm5NextConfig& config) {
    return {.hc = config.hc_mult,
            .dim = static_cast<std::size_t>(config.hidden_size),
            .norm_eps = config.rms_norm_eps,
            .sinkhorn_iters = config.hc_sinkhorn_iters,
            .hc_eps = config.hc_eps};
}

void hc_pre(const HcParams& params, const HcWeights& weights, std::span<const float> streams,
            std::span<float> y, std::span<float> post, std::span<float> comb) {
    const auto hc = static_cast<std::size_t>(params.hc);
    const std::size_t width = hc * params.dim;
    const std::size_t tokens = streams.size() / width;
    const auto mix_size = static_cast<std::size_t>(params.mix_size());
    assert(streams.size() == tokens * width && y.size() == tokens * params.dim);
    assert(post.size() == tokens * hc && comb.size() == tokens * hc * hc);

    std::vector<float> normed(streams.begin(), streams.end());
    for (std::size_t t = 0; t < tokens; ++t) {
        auto row = std::span(normed).subspan(t * width, width);
        float square_sum = 0.0f;
        for (const float value : row) {
            square_sum += value * value;
        }
        const float inv =
            1.0f / std::sqrt(square_sum / static_cast<float>(width) + params.norm_eps);
        for (float& value : row) {
            value *= inv;
        }
    }
    const std::vector<float> all_mixes = linear(weights.fn, normed);
    std::vector<float> pre(hc);
    for (std::size_t t = 0; t < tokens; ++t) {
        const auto mixes = std::span<const float>(all_mixes).subspan(t * mix_size, mix_size);
        hc_split_sinkhorn(params, mixes, weights.scale, weights.base, pre, post.subspan(t * hc, hc),
                          comb.subspan(t * hc * hc, hc * hc));
        auto dst = y.subspan(t * params.dim, params.dim);
        std::fill(dst.begin(), dst.end(), 0.0f);
        const auto x = streams.subspan(t * width, width);
        for (std::size_t j = 0; j < hc; ++j) {
            for (std::size_t d = 0; d < params.dim; ++d) {
                dst[d] += pre[j] * x[j * params.dim + d];
            }
        }
    }
}

void hc_post(const HcParams& params, std::span<const float> layer_out,
             std::span<const float> streams, std::span<const float> post,
             std::span<const float> comb, std::span<float> out) {
    const auto hc = static_cast<std::size_t>(params.hc);
    const std::size_t dim = params.dim;
    const std::size_t tokens = layer_out.size() / dim;
    assert(streams.size() == tokens * hc * dim && out.size() == streams.size());
    for (std::size_t t = 0; t < tokens; ++t) {
        const auto x = layer_out.subspan(t * dim, dim);
        const auto old = streams.subspan(t * hc * dim, hc * dim);
        for (std::size_t j = 0; j < hc; ++j) {
            auto target = out.subspan((t * hc + j) * dim, dim);
            const float post_j = post[t * hc + j];
            for (std::size_t d = 0; d < dim; ++d) {
                float mixed = 0.0f;
                for (std::size_t k = 0; k < hc; ++k) {
                    mixed += comb[(t * hc + k) * hc + j] * old[k * dim + d];
                }
                target[d] = post_j * x[d] + mixed;
            }
        }
    }
}

void hc_head(const HcParams& params, std::span<const float> streams, std::span<float> y) {
    const auto hc = static_cast<std::size_t>(params.hc);
    const std::size_t dim = params.dim;
    const std::size_t tokens = streams.size() / (hc * dim);
    assert(streams.size() == tokens * hc * dim && y.size() == tokens * dim);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (std::size_t t = 0; t < tokens; ++t) {
        auto dst = y.subspan(t * dim, dim);
        std::fill(dst.begin(), dst.end(), 0.0f);
        for (std::size_t j = 0; j < hc; ++j) {
            const auto src = streams.subspan((t * hc + j) * dim, dim);
            for (std::size_t d = 0; d < dim; ++d) {
                dst[d] += src[d];
            }
        }
        for (float& value : dst) {
            value *= inv_hc;
        }
    }
}

} // namespace macinfer::glm5_next
