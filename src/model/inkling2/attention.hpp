// The attention of Inkling-2-Mini on the CPU (design doc: Models and weight formats).
// Milestone 10 ports Inkling2LoopSlidingAttention and Inkling2LoopFullAttention of the
// inkling2_loop code of transformers (ADR-066).
//
// The model has no RoPE. These parts carry the position and shape the scores:
//   - A short causal convolution on the keys and on the values. In global layers its taps
//     add a weight per token and key-value head to the fixed weight per channel.
//   - A relative-position bias: each query head mixes rel_dim learned profiles into one
//     bias per distance below the extent. Distances from the extent on get no bias.
//   - Length limits: each query head and its relative state are scaled by learned weights
//     and then shortened to a maximum length. Each key head is shortened too. Each value
//     head gets an RMS norm without weight.
//   - Global layers multiply the queries and the relative states by a factor that grows
//     with the log of the position after log_scaling_floor tokens.
//   - A sink: one more score per query head and token, from a projection of the token. It
//     takes a share of the softmax but adds no value.
//   - An output gate: sigmoid(gate(x)) multiplies the attention output before the output
//     projection.
// Window layers attend to the last sliding_window positions, the current one included.
// Global layers attend to all positions.
//
// The queries, the bias, the sink and the gate come from the query input. The keys and
// values come from their own inputs, which differ from it in global layers and in the
// later passes of the loop.
#pragma once

#include <span>
#include <vector>

#include "model/inkling2/config.hpp"
#include "model/inkling2/linear.hpp"
#include "model/inkling2/ops.hpp"

namespace macinfer::inkling2 {

struct AttentionWeights {
    Bf16Matrix wq;                    // [heads * head_dim][hidden]
    Bf16Matrix wk;                    // [kv_heads * head_dim][hidden]
    Bf16Matrix wv;                    // [kv_heads * head_dim][hidden]
    Bf16Matrix wr;                    // [heads * rel_dim][hidden], the relative states
    Bf16Matrix gate;                  // [heads * head_dim][hidden]
    Bf16Matrix wo;                    // [hidden][heads * head_dim]
    Bf16Matrix sink;                  // [heads][hidden]
    std::span<const float> q_scale;   // [heads][head_dim]
    std::span<const float> rel_scale; // [heads][rel_dim]
    std::span<const float> rel_proj;  // [rel_dim][extent]

    // Window layers: fixed taps, [kv_heads * head_dim][taps].
    std::span<const float> k_conv;
    std::span<const float> v_conv;
    // Global layers: fixed taps [taps][kv_heads * head_dim], and the taps per token.
    std::span<const float> k_static;
    std::span<const float> v_static;
    Bf16Matrix k_taps; // [kv_heads * taps][hidden]
    Bf16Matrix v_taps; // [kv_heads * taps][hidden]
};

// The state of one layer run across passes: its keys, values and convolution inputs.
// A loop layer has one state for each pass.
struct AttentionState {
    ConvState k_conv;
    ConvState v_conv;
    std::vector<float> keys;   // [length][kv_heads * head_dim], every position so far
    std::vector<float> values; // [length][kv_heads * head_dim]
    long length = 0;

    AttentionState() = default;
    explicit AttentionState(const Inkling2Config& config);
};

// The parts of a pass that the tests compare with the reference. Each is optional.
struct AttentionTrace {
    std::vector<float>* q = nullptr; // [tokens][heads][head_dim], after the limits
    std::vector<float>* k = nullptr; // [tokens][kv_heads][head_dim]
    std::vector<float>* v = nullptr; // [tokens][kv_heads][head_dim]
};

// One pass of `tokens` tokens at positions state.length, state.length + 1, ...
// q_in, k_in, v_in: [tokens][hidden], already normed. out: [tokens][hidden].
void attention(const Inkling2Config& config, int layer, const AttentionWeights& w,
               AttentionState& state, std::span<const float> q_in, std::span<const float> k_in,
               std::span<const float> v_in, std::span<float> out, const AttentionTrace& trace = {});

} // namespace macinfer::inkling2
