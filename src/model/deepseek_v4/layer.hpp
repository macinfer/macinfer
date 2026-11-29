// One decoder layer of DeepSeek-V4 on the CPU (design doc: Models and weight formats).
// Milestone 8 ports Block.forward of DeepSeek's reference code (ADR-042).
//
// The layer works on the hc streams of each token (hyper_connections.hpp):
//
//   y   = attn_norm(hc_pre(streams)),  streams = hc_post(attention(y), streams)
//   y   = ffn_norm(hc_pre(streams)),   streams = hc_post(experts(y), streams)
//
// Each hc_pre and hc_post has its own mix weights: hc_attn_* and hc_ffn_*.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "model/deepseek_v4/attention.hpp"
#include "model/deepseek_v4/config.hpp"
#include "model/deepseek_v4/hyper_connections.hpp"
#include "model/deepseek_v4/moe.hpp"

namespace macinfer::deepseek_v4 {

struct LayerWeights {
    HcWeights hc_attn;
    HcWeights hc_ffn;
    std::span<const float> attn_norm; // [hidden]
    std::span<const float> ffn_norm;  // [hidden]
    AttentionWeights attention;
    MoeWeights moe;
};

// Read-ahead hints for a layer's weights in mapped files (core/file_io.hpp,
// advise_will_need): the FP8 matrices of the attention, the indexer and the shared expert,
// and with routed_experts also all routed experts. For copied weights they do nothing.
void advise_will_need(const LayerWeights& weights, bool routed_experts);
// The hint for one routed expert's codes and scales.
void advise_will_need(const RoutedExpertWeights& expert);

class DecoderLayer {
public:
    static Result<DecoderLayer> create(const DeepseekV4Config& config, int layer,
                                       const LayerWeights& weights);

    // streams: [tokens][hc][hidden] at positions start, start + 1, ...; token_ids:
    // [tokens]. Writes out [tokens][hc][hidden]. out must not overlap streams. The first
    // call starts at position 0, and each call continues where the previous one ended.
    void forward(std::span<const float> streams, std::span<const std::int32_t> token_ids,
                 std::int64_t start, std::span<float> out);

    const AttentionLayer& attention() const { return attention_; }
    const MoeLayer& moe() const { return moe_; }
    // The outputs of the attention and of the experts in the last pass, [tokens][hidden].
    // For tests.
    std::span<const float> last_attention_out() const { return attention_out_; }
    std::span<const float> last_moe_out() const { return moe_out_; }

private:
    DecoderLayer(const DeepseekV4Config& config, const LayerWeights& weights,
                 AttentionLayer attention, MoeLayer moe);

    const DeepseekV4Config* config_;
    LayerWeights weights_;
    HcParams hc_;
    AttentionLayer attention_;
    MoeLayer moe_;
    std::vector<float> attention_out_;
    std::vector<float> moe_out_;
};

} // namespace macinfer::deepseek_v4
