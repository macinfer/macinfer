// One decoder layer of Gemma 4 on the CPU (design doc: Models and weight formats; ADR-099).
//
// Ports Gemma4TextDecoderLayer of transformers v5.24.1:
//   1. residual = x; h = post_attention_layernorm(self_attn(input_layernorm(x)));
//      residual = residual + h
//   2. Dense branch: h1 = post_feedforward_layernorm_1(mlp(pre_feedforward_layernorm(residual)))
//   3. MoE branch (when enable_moe_block):
//      routing = router(residual)
//      h2 = post_feedforward_layernorm_2(experts(pre_feedforward_layernorm_2(residual), routing))
//   4. h = post_feedforward_layernorm(h1 + h2)
//   5. out = (residual + h) * layer_scalar
#pragma once

#include <span>
#include <vector>

#include "model/gemma4/attention.hpp"
#include "model/gemma4/config.hpp"
#include "model/gemma4/moe.hpp"

namespace macinfer::gemma4 {

struct LayerWeights {
    int layer = 0;
    std::span<const float> input_layernorm;
    std::span<const float> post_attention_layernorm;
    std::span<const float> pre_feedforward_layernorm;
    std::span<const float> post_feedforward_layernorm;
    // Used when config.enable_moe_block is true.
    std::span<const float> post_feedforward_layernorm_1;
    std::span<const float> pre_feedforward_layernorm_2;
    std::span<const float> post_feedforward_layernorm_2;

    AttentionWeights attn;
    MlpWeights mlp;
    MoeWeights moe;
    float layer_scalar = 1.0f;
};

struct LayerState {
    AttentionState attn;
};

// Optional trace hooks for per-component reference tests.
struct LayerTrace {
    std::vector<float>* attn_out = nullptr;
    std::vector<float>* mlp_out = nullptr;
    Routing* routing = nullptr;
    std::vector<float>* moe_out = nullptr;
};

// Runs one decoder layer on x: [tokens][hidden]. Writes [tokens][hidden] to out.
void run_layer(const Gemma4Config& config, const LayerWeights& w, LayerState& state,
               std::span<const float> x, std::span<float> out, const LayerTrace& trace = {});

} // namespace macinfer::gemma4
