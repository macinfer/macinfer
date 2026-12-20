// One Mistral 5 decoder block on the CPU, with its weights and state (design doc: Models and
// weight formats).
//
// Each token travels as num_residual_streams (3) streams of hidden_size values. A block runs:
//   1. Pre-mixer reads from the streams:
//        - mixer_in = RMSNorm(wide_read(streams, attn_conn.read), attention_norm)
//        - if the block has an MoE sublayer, shortcut_in = RMSNorm(wide_read(streams,
//          shortcut_read), shortcut_pre_norm) from the SAME pre-mixer streams
//   2. Mixer (GDP linear attention or NoPE Sparse MQA with DSA indexer), written into streams.
//   3. Optional feed-forward sublayer:
//        - ffn_in = RMSNorm(wide_read(streams, ffn_conn.read), ffn_norm) from post-mixer streams
//        - dense clamped squared-ReLU FFN, or latent shortcut MoE (routed experts use shortcut_in,
//          shared expert uses ffn_in)
//        - written into streams through ffn_conn.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "model/mistral5/config.hpp"
#include "model/mistral5/linear.hpp"
#include "model/mistral5/ops.hpp"

namespace macinfer::mistral5 {

struct WideConnectionWeights {
    std::span<const float> read_logit;      // [num_streams]
    std::span<const float> write_logit;     // [num_streams]
    std::span<const float> retention_logit; // [num_streams]
};

struct GdpWeights {
    Bf16Matrix wq;                  // [gdp_q_dim][hidden]
    Bf16Matrix wk;                  // [gdp_k_dim][hidden]
    Bf16Matrix wv;                  // [gdp_v_dim][hidden]
    Bf16Matrix wo_gate;             // [gdp_out_dim][hidden]
    Bf16Matrix w_decay;             // [gdp_num_v_heads][hidden]
    Bf16Matrix w_beta;              // [gdp_num_v_heads * gdp_num_householder][hidden]
    Bf16Matrix wo;                  // [hidden][gdp_out_dim]
    std::span<const float> conv;    // [gdp_conv_channels][gdp_conv_kernel], concatenated q/k/v
    std::span<const float> a_log;   // [gdp_num_v_heads]
    std::span<const float> dt_bias; // [gdp_num_v_heads]
    std::span<const float> o_norm;  // [gdp_out_dim]
};

struct SparseMqaWeights {
    Bf16Matrix wq; // [num_heads * head_dim][hidden]
    Bf16Matrix wk; // [head_dim][hidden] (n_kv_heads = 1)
    Bf16Matrix wv; // [head_dim][hidden] (n_kv_heads = 1)
    Bf16Matrix wo; // [hidden][num_heads * head_dim]
    // DSA lightning indexer (present when block.has_indexer is true).
    std::span<const float> indexer_q_norm_weight; // [hidden]
    std::span<const float> indexer_q_norm_bias;   // [hidden]
    Bf16Matrix indexer_wq_b;                      // [index_heads * index_head_dim][hidden]
    Bf16Matrix indexer_wk;                        // [index_head_dim][hidden]
    std::span<const float> indexer_k_norm_weight; // [index_head_dim]
    std::span<const float> indexer_k_norm_bias;   // [index_head_dim]
    Bf16Matrix indexer_weights_proj;              // [index_heads][hidden]
};

struct DenseFfnWeights {
    Bf16Matrix w1; // [intermediate][hidden]
    Bf16Matrix w2; // [hidden][intermediate]
};

struct RoutedExpertWeights {
    Mxfp4Matrix w1; // [moe_intermediate][moe_latent]
    Mxfp4Matrix w2; // [moe_latent][moe_intermediate]
};

struct MoeWeights {
    std::span<const float> shortcut_read_logit; // [num_streams]
    std::span<const float> shortcut_pre_norm;   // [hidden]
    Bf16Matrix router;                          // [num_experts][hidden]
    std::span<const float> router_bias;         // [num_experts] (optional)
    Bf16Matrix down_proj;                       // [moe_latent][hidden]
    std::span<const float> latent_norm;         // [moe_latent]
    Bf16Matrix up_proj;                         // [hidden][moe_latent]
    std::vector<RoutedExpertWeights> experts;   // [num_experts]
    DenseFfnWeights shared_expert;              // [shared_intermediate][hidden]
};

struct BlockWeights {
    WideConnectionWeights attn_conn;
    std::span<const float> attention_norm; // [hidden]
    GdpWeights gdp;
    SparseMqaWeights attn;

    WideConnectionWeights ffn_conn;
    std::span<const float> ffn_norm; // [hidden]
    DenseFfnWeights dense_ffn;
    MoeWeights moe;
};

struct GdpState {
    explicit GdpState(const Mistral5Config& config);
    CausalConv conv;
    std::vector<float> state; // [gdp_num_v_heads][gdp_v_head_dim][gdp_qk_head_dim]
};

struct SparseMqaState {
    std::vector<float> keys;         // [positions][head_dim]
    std::vector<float> values;       // [positions][head_dim]
    std::vector<float> indexer_keys; // [positions][index_head_dim]
    std::int64_t length = 0;
};

struct BlockState {
    BlockState(const Mistral5Config& config, int block_index);
    std::optional<GdpState> gdp;
    std::optional<SparseMqaState> attn;
};

// Intermediate values from one block call, for fixture tests against the Python reference.
struct BlockTrace {
    std::vector<float> mixer_in;       // [tokens][hidden]
    std::vector<float> mixer_out;      // [tokens][hidden]
    std::vector<std::int32_t> picks;   // [tokens][min(len, topk)], SparseMqa only
    std::vector<float> ffn_in;         // [tokens][hidden], when block has FFN
    std::vector<float> shortcut_in;    // [tokens][hidden], MoE only
    std::vector<float> router_logits;  // [tokens][num_experts], MoE only
    std::vector<std::int32_t> experts; // [tokens][experts_per_token], MoE only
    std::vector<float> ffn_out;        // [tokens][hidden], when block has FFN
    std::vector<float> out;            // [tokens][num_streams * hidden]
};

// gdp.cpp. x [tokens][hidden] -> [tokens][hidden].
std::vector<float> gdp(const GdpWeights& w, const Mistral5Config& config, GdpState& state,
                       std::span<const float> x);

// dsa.cpp. x [tokens][hidden] -> [tokens][hidden].
std::vector<float> sparse_mqa(const SparseMqaWeights& w, const Mistral5Config& config,
                              bool has_indexer, SparseMqaState& state, std::span<const float> x,
                              std::vector<std::int32_t>* picks);

// moe.cpp. Dense clamped squared-ReLU FFN and latent shortcut MoE.
std::vector<float> dense_ffn(const DenseFfnWeights& w, float clamp_scale, std::span<const float> x);
std::vector<float> latent_moe(const MoeWeights& w, const Mistral5Config& config,
                              std::span<const float> ffn_in, std::span<const float> shortcut_in,
                              std::vector<float>* router_logits,
                              std::vector<std::int32_t>* experts);

// layer.cpp. Runs one block in place on streams [tokens][num_streams * hidden].
void run_block(const BlockWeights& w, const Mistral5Config& config, int block_index,
               BlockState& state, std::vector<float>& streams, BlockTrace* trace);

} // namespace macinfer::mistral5
