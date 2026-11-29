// The hyper-connections of DeepSeek-V4 (design doc: Models and weight formats). Milestone 8
// ports them from Block.hc_pre, Block.hc_post, Block.hc_head and the hc_split_sinkhorn
// kernel of DeepSeek's reference code (ADR-042).
//
// V4 keeps hc copies of each token's hidden state, the "streams" (hc = 4 in the released
// models). Before the attention and before the experts, hc_pre mixes the streams into one
// input vector. After them, hc_post writes the output back into every stream, plus a mix
// of the old streams. The streams themselves set the mixing weights: each layer has a
// small linear map (fn and base) and 3 scales. The stream-to-stream matrix then goes
// through a Sinkhorn normalization, which brings its row and column sums close to 1.
// Before the output head, hc_head mixes the streams into one vector a last time.
//
// Every value is float32, as in the reference, which converts the streams to float32
// for these steps.
#pragma once

#include <cstddef>
#include <span>

#include "model/deepseek_v4/config.hpp"

namespace macinfer::deepseek_v4 {

struct HcParams {
    int hc = 0;             // streams per token
    std::size_t dim = 0;    // values per stream: the hidden size
    float norm_eps = 1e-6f; // the RMS step before the linear map
    int sinkhorn_iters = 0; // row and column normalizations
    float hc_eps = 1e-6f;   // added in the sigmoid and Sinkhorn steps

    int mix_size() const { return (2 + hc) * hc; }
    static HcParams from(const DeepseekV4Config& config);
};

// The weights of one mix: hc_attn_* or hc_ffn_* of a layer, or hc_head_* of the model.
struct HcWeights {
    std::span<const float> fn;    // [mix rows][hc * dim]
    std::span<const float> base;  // [mix rows]
    std::span<const float> scale; // 3 values for a layer (pre, post, comb), 1 for the head
};

// hc_split_sinkhorn for one token. mixes holds mix_size() values: hc for pre, hc for post,
// then the hc x hc matrix row by row. Results:
//   pre[j]     = sigmoid(mixes[j] * scale[0] + base[j]) + hc_eps
//   post[j]    = 2 * sigmoid(mixes[hc + j] * scale[1] + base[hc + j])
//   comb[j][k] = softmax over k of (mixes[2 hc + j hc + k] * scale[2] + base[...]) + hc_eps,
//                then one column normalization and sinkhorn_iters - 1 pairs of row and
//                column normalizations, each dividing by (sum + hc_eps).
void hc_split_sinkhorn(const HcParams& params, std::span<const float> mixes,
                       std::span<const float> scale, std::span<const float> base,
                       std::span<float> pre, std::span<float> post, std::span<float> comb);

// Block.hc_pre. streams: [tokens][hc][dim]. Writes y [tokens][dim], the mixed input of
// the attention or the experts, and the token's post [tokens][hc] and
// comb [tokens][hc][hc] for hc_post.
void hc_pre(const HcParams& params, const HcWeights& weights, std::span<const float> streams,
            std::span<float> y, std::span<float> post, std::span<float> comb);

// Block.hc_post. layer_out: [tokens][dim]; streams: the streams before the step,
// [tokens][hc][dim]. Writes out [tokens][hc][dim] with
//   out[j] = post[j] * layer_out + sum over k of comb[k][j] * streams[k].
// out must not overlap streams.
void hc_post(const HcParams& params, std::span<const float> layer_out,
             std::span<const float> streams, std::span<const float> post,
             std::span<const float> comb, std::span<float> out);

// Block.hc_head: the mix before the final norm. Its weights have hc mix rows and one
// scale. pre[j] = sigmoid(mix[j] * scale + base[j]) + hc_eps, y = sum of pre[j] * streams[j].
void hc_head(const HcParams& params, const HcWeights& weights, std::span<const float> streams,
             std::span<float> y);

} // namespace macinfer::deepseek_v4
