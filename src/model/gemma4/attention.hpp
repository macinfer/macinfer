// The sliding-window and global attention of Gemma 4 on the CPU (design doc: Models and
// weight formats; ADR-099).
//
// Ports Gemma4TextAttention of transformers v5.24.1 models/gemma4/modeling_gemma4.py:
//   - Q and K get learned RMSNorms and split-half RoPE (standard on sliding layers,
//     proportional on global layers).
//   - V gets a weightless RMSNorm. When attention_k_eq_v is true on a global layer, there is
//     no v_proj and V copies the raw k_proj output before k_norm and RoPE.
//   - Attention score scaling is 1.0 because Q and K are already normalized.
//   - Sliding layers attend to the last sliding_window positions, the current one included.
#pragma once

#include <span>
#include <vector>

#include "model/gemma4/config.hpp"
#include "model/gemma4/linear.hpp"

namespace macinfer::gemma4 {

struct AttentionWeights {
    Bf16Matrix wq;                 // [num_heads * head_dim][hidden]
    Bf16Matrix wk;                 // [kv_heads * head_dim][hidden]
    Bf16Matrix wv;                 // [kv_heads * head_dim][hidden], empty when k_eq_v
    Bf16Matrix wo;                 // [hidden][num_heads * head_dim]
    std::span<const float> q_norm; // [head_dim]
    std::span<const float> k_norm; // [head_dim]
};

struct AttentionState {
    std::vector<float> keys;   // [length][kv_heads * head_dim]
    std::vector<float> values; // [length][kv_heads * head_dim]
    // Cached RoPE inverse frequencies for this layer's head_dim and rope config.
    std::vector<float> inv_freq;
    bool inv_freq_ready = false;
    long length = 0;
};

// One pass of `tokens` tokens at positions state.length, state.length + 1, ...
// x: [tokens][hidden], already normed. out: [tokens][hidden].
void attention(const Gemma4Config& config, int layer, const AttentionWeights& w,
               AttentionState& state, std::span<const float> x, std::span<float> out);

} // namespace macinfer::gemma4
