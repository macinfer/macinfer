// Manifold-constrained Sinkhorn hyper-connections (mHC) for GLM-5.3-Flash on the CPU (design doc:
// Models and weight formats). Ports Glm5NextTextHyperConnection and Glm5NextTextHyperHead of
// transformers 5.26.0.
//
// Each layer maintains hc_mult residual streams of hidden_size values. Before attention and MLP,
// hc_pre() computes pre, post, and Sinkhorn-normalized comb weights from the flattened RMS-normed
// streams and collapses the streams into one block input. After the block, hc_post() expands the
// block output by post and adds comb^T @ residual. At the end of the model, hc_head() collapses
// the streams with an unweighted mean.
#pragma once

#include <cstddef>
#include <span>

#include "model/glm5_next/config.hpp"
#include "model/glm5_next/linear.hpp"

namespace macinfer::glm5_next {

struct HcParams {
    int hc = 0;
    std::size_t dim = 0;
    float norm_eps = 1e-5f;
    int sinkhorn_iters = 20;
    float hc_eps = 1e-6f;

    int mix_size() const { return (2 + hc) * hc; }
    static HcParams from(const Glm5NextConfig& config);
};

struct HcWeights {
    Bf16Matrix fn;                // [(2 + hc) * hc][hc * dim]
    std::span<const float> base;  // [(2 + hc) * hc]
    std::span<const float> scale; // [3]
};

// Computes collapsed input y [tokens][dim], post [tokens][hc], and comb [tokens][hc * hc] from
// streams [tokens][hc * dim].
void hc_pre(const HcParams& params, const HcWeights& weights, std::span<const float> streams,
            std::span<float> y, std::span<float> post, std::span<float> comb);

// Expands layer_out [tokens][dim] by post [tokens][hc] and adds comb^T @ streams into out.
void hc_post(const HcParams& params, std::span<const float> layer_out,
             std::span<const float> streams, std::span<const float> post,
             std::span<const float> comb, std::span<float> out);

// Final collapse: unweighted mean across the hc streams, streams [tokens][hc * dim] -> y
// [tokens][dim].
void hc_head(const HcParams& params, std::span<const float> streams, std::span<float> y);

} // namespace macinfer::glm5_next
