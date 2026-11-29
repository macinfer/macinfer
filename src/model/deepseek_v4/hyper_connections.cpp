#include "model/deepseek_v4/hyper_connections.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

namespace macinfer::deepseek_v4 {
namespace {

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// The linear map of a mix for one token: mixes[m] = (fn[m] . x) / rms(x). x holds the
// token's hc streams, hc * dim values, and the RMS runs over all of them.
void token_mixes(const HcParams& params, std::span<const float> fn, std::span<const float> x,
                 std::span<float> mixes) {
    float square_sum = 0.0f;
    for (const float value : x) {
        square_sum += value * value;
    }
    const float rsqrt =
        1.0f / std::sqrt(square_sum / static_cast<float>(x.size()) + params.norm_eps);
    for (std::size_t m = 0; m < mixes.size(); ++m) {
        const auto row = fn.subspan(m * x.size(), x.size());
        float dot = 0.0f;
        for (std::size_t i = 0; i < x.size(); ++i) {
            dot += row[i] * x[i];
        }
        mixes[m] = dot * rsqrt;
    }
}

// y = sum over j of pre[j] * streams[j], for one token.
void weighted_sum(const HcParams& params, std::span<const float> pre, std::span<const float> x,
                  std::span<float> y) {
    std::fill(y.begin(), y.end(), 0.0f);
    for (int j = 0; j < params.hc; ++j) {
        const auto stream = x.subspan(static_cast<std::size_t>(j) * params.dim, params.dim);
        for (std::size_t d = 0; d < params.dim; ++d) {
            y[d] += pre[static_cast<std::size_t>(j)] * stream[d];
        }
    }
}

} // namespace

HcParams HcParams::from(const DeepseekV4Config& config) {
    return {.hc = config.hc_mult,
            .dim = static_cast<std::size_t>(config.hidden_size),
            .norm_eps = config.rms_norm_eps,
            .sinkhorn_iters = config.hc_sinkhorn_iters,
            .hc_eps = config.hc_eps};
}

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
    // A softmax over each row, plus eps, then the first column normalization.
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
    for (int iteration = 1; iteration < params.sinkhorn_iters; ++iteration) {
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

void hc_pre(const HcParams& params, const HcWeights& weights, std::span<const float> streams,
            std::span<float> y, std::span<float> post, std::span<float> comb) {
    const auto hc = static_cast<std::size_t>(params.hc);
    const std::size_t width = hc * params.dim;
    const std::size_t tokens = streams.size() / width;
    assert(weights.fn.size() == static_cast<std::size_t>(params.mix_size()) * width);
    assert(y.size() == tokens * params.dim && post.size() == tokens * hc);
    std::vector<float> mixes(static_cast<std::size_t>(params.mix_size()));
    std::vector<float> pre(hc);
    for (std::size_t t = 0; t < tokens; ++t) {
        const auto x = streams.subspan(t * width, width);
        token_mixes(params, weights.fn, x, mixes);
        hc_split_sinkhorn(params, mixes, weights.scale, weights.base, pre, post.subspan(t * hc, hc),
                          comb.subspan(t * hc * hc, hc * hc));
        weighted_sum(params, pre, x, y.subspan(t * params.dim, params.dim));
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
                target[d] = post_j * x[d];
            }
            // The reference sums the hc products of torch.sum(comb * residual, dim=2)
            // first, then adds them to the post term.
            for (std::size_t d = 0; d < dim; ++d) {
                float mixed = 0.0f;
                for (std::size_t k = 0; k < hc; ++k) {
                    mixed += comb[(t * hc + k) * hc + j] * old[k * dim + d];
                }
                target[d] += mixed;
            }
        }
    }
}

void hc_head(const HcParams& params, const HcWeights& weights, std::span<const float> streams,
             std::span<float> y) {
    const auto hc = static_cast<std::size_t>(params.hc);
    const std::size_t width = hc * params.dim;
    const std::size_t tokens = streams.size() / width;
    assert(weights.fn.size() == hc * width && y.size() == tokens * params.dim);
    std::vector<float> mixes(hc);
    std::vector<float> pre(hc);
    for (std::size_t t = 0; t < tokens; ++t) {
        const auto x = streams.subspan(t * width, width);
        token_mixes(params, weights.fn, x, mixes);
        for (std::size_t j = 0; j < hc; ++j) {
            pre[j] = sigmoid(mixes[j] * weights.scale[0] + weights.base[j]) + params.hc_eps;
        }
        weighted_sum(params, pre, x, y.subspan(t * params.dim, params.dim));
    }
}

} // namespace macinfer::deepseek_v4
