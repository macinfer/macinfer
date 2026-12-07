// One GLM-5.3-Flash decoder layer on the CPU, with its parts (design doc: Models and weight
// formats). Stage 2 of issue #26 ports Glm5NextTextDecoderLayer of transformers 5.26.0.
//
// Each token travels as hc_mult streams of hidden_size values. A layer runs:
//   1. Attention block: hc_pre collapses streams, input_layernorm normalizes, then KDA (kda.cpp)
//      or DSA (dsa.cpp) runs, and hc_post mixes the output back into the streams.
//   2. Feed-forward block: hc_pre collapses streams, post_attention_layernorm normalizes, then a
//      dense clamped-SwiGLU MLP (layers 0 to 2) or MoE (layers 3 to 44, moe.cpp) runs, and
//      hc_post mixes the output back into the streams.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "model/glm5_next/config.hpp"
#include "model/glm5_next/hyper_connections.hpp"
#include "model/glm5_next/linear.hpp"
#include "model/glm5_next/ops.hpp"

namespace macinfer::glm5_next {

struct KdaWeights {
    Bf16Matrix q_proj;              // [qkv_dim][hidden]
    Bf16Matrix k_proj;              // [qkv_dim][hidden]
    Bf16Matrix v_proj;              // [qkv_dim][hidden]
    Bf16Matrix o_proj;              // [hidden][qkv_dim]
    Bf16Matrix b_proj;              // [num_heads][hidden]
    Bf16Matrix f_a_proj;            // [head_dim][hidden]
    Bf16Matrix f_b_proj;            // [qkv_dim][head_dim]
    Bf16Matrix g_a_proj;            // [head_dim][hidden]
    Bf16Matrix g_b_proj;            // [qkv_dim][head_dim]
    std::span<const float> conv;    // [3 * qkv_dim][kernel], concatenated q/k/v_conv1d
    std::span<const float> a_log;   // [num_heads]
    std::span<const float> dt_bias; // [qkv_dim]
    std::span<const float> o_norm;  // [head_dim]
};

struct DsaWeights {
    Fp8Matrix q_a_proj;                    // [q_lora_rank][hidden]
    std::span<const float> q_a_layernorm;  // [q_lora_rank]
    Fp8Matrix q_b_proj;                    // [num_heads * qk_nope_head_dim][q_lora_rank]
    Fp8Matrix kv_a_proj;                   // [kv_lora_rank][hidden]
    std::span<const float> kv_a_layernorm; // [kv_lora_rank]
    Bf16Matrix kv_b_proj;                  // [num_heads * (qk_nope + v)][kv_lora_rank]
    Fp8Matrix o_proj;                      // [hidden][num_heads * v_head_dim]
    // Pooled-key indexer (all BF16 in the release).
    Bf16Matrix indexer_wq_b;                      // [index_heads * index_head_dim][q_lora_rank]
    Bf16Matrix indexer_wk;                        // [index_head_dim][hidden]
    std::span<const float> indexer_k_norm_weight; // [index_head_dim]
    std::span<const float> indexer_k_norm_bias;   // [index_head_dim]
    Bf16Matrix indexer_weights_proj;              // [index_heads][hidden]
    Bf16Matrix indexer_compress_gate;             // [index_head_dim][hidden]
    std::span<const float> indexer_compress_ape;  // [index_kpool][index_head_dim]
};

struct ExpertWeights {
    Fp8Matrix gate; // [intermediate][hidden]
    Fp8Matrix up;   // [intermediate][hidden]
    Fp8Matrix down; // [hidden][intermediate]
};

struct MoeWeights {
    Bf16Matrix router;                  // [num_experts][hidden]
    std::span<const float> router_bias; // [num_experts]
    std::vector<ExpertWeights> experts; // [num_experts]
    ExpertWeights shared_expert;        // [shared_intermediate][hidden]
};

struct LayerWeights {
    HcWeights attn_hc;
    HcWeights ffn_hc;
    std::span<const float> input_layernorm;          // [hidden]
    std::span<const float> post_attention_layernorm; // [hidden]
    KdaWeights kda;                                  // KDA layers
    DsaWeights dsa;                                  // DSA layers
    ExpertWeights dense_mlp;                         // dense MLP layers (0..2)
    MoeWeights moe;                                  // MoE layers (3..44)
};

struct KdaState {
    explicit KdaState(const Glm5NextConfig& config);
    CausalConv conv;
    std::vector<float> state; // [num_heads][head_dim][head_dim]
};

struct DsaState {
    std::vector<float> keys;       // [positions][num_heads][qk_nope_head_dim]
    std::vector<float> values;     // [positions][num_heads][v_head_dim]
    std::vector<float> group_keys; // [complete_groups][index_head_dim]
    std::vector<float> open_keys;  // [tail_len][index_head_dim]
    std::vector<float> open_gates; // [tail_len][index_head_dim]
    std::int64_t length = 0;
};

struct LayerState {
    LayerState(const Glm5NextConfig& config, int layer);
    std::optional<KdaState> kda;
    std::optional<DsaState> dsa;
};

// Intermediate values from one call of a layer, for tests against transformers hooks.
struct LayerTrace {
    std::vector<float> attn_post;      // [tokens][hc]
    std::vector<float> attn_comb;      // [tokens][hc * hc]
    std::vector<float> attn_collapsed; // [tokens][hidden]
    std::vector<float> attn_out;       // [tokens][hidden]
    std::vector<std::int32_t> picks;   // [tokens][index_pick_width], DSA layers only
    std::vector<float> ffn_post;       // [tokens][hc]
    std::vector<float> ffn_comb;       // [tokens][hc * hc]
    std::vector<float> ffn_collapsed;  // [tokens][hidden]
    std::vector<float> router_logits;  // [tokens][num_experts], MoE layers only
    std::vector<std::int32_t> experts; // [tokens][experts_per_token], MoE layers only
    std::vector<float> mlp_out;        // [tokens][hidden]
    std::vector<float> out;            // [tokens][hc * hidden]
};

// kda.cpp. x [tokens][hidden] -> [tokens][hidden].
std::vector<float> kda(const KdaWeights& w, const Glm5NextConfig& config, KdaState& state,
                       std::span<const float> x);

// dsa.cpp. x [tokens][hidden] -> [tokens][hidden].
std::vector<float> dsa(const DsaWeights& w, const Glm5NextConfig& config, DsaState& state,
                       std::span<const float> x, std::vector<std::int32_t>* picks);

// moe.cpp. Clamped SwiGLU MLP and MoE, x [tokens][hidden] -> [tokens][hidden].
std::vector<float> dense_mlp(const ExpertWeights& w, float swiglu_limit, std::span<const float> x);
std::vector<float> moe(const MoeWeights& w, const Glm5NextConfig& config, std::span<const float> x,
                       std::vector<float>* router_logits, std::vector<std::int32_t>* experts);

// layer.cpp. Runs one layer in place on streams [tokens][hc * hidden].
void run_layer(const LayerWeights& w, const Glm5NextConfig& config, int layer, LayerState& state,
               std::vector<float>& streams, LayerTrace* trace);

} // namespace macinfer::glm5_next
