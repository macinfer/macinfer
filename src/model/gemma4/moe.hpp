// The dense MLP, router, and sparse MoE block of Gemma 4 on the CPU (design doc: Models and
// weight formats; ADR-099).
//
// Ports Gemma4TextMLP, Gemma4TextRouter, and Gemma4TextExperts of transformers v5.24.1:
//   - Dense MLP: down(gelu_pytorch_tanh(gate(x)) * up(x)).
//   - Router: weightless RMSNorm on the residual, multiplied by router.scale * hidden^-0.5,
//     projected to num_experts logits, float32 softmax, top-k renormalized to sum 1, then
//     multiplied by per_expert_scale[expert].
//   - Experts: gate_up_proj holds gate rows first and up rows second (chunked in two),
//     followed by gelu_pytorch_tanh(gate) * up and down_proj.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "model/gemma4/config.hpp"
#include "model/gemma4/linear.hpp"

namespace macinfer::gemma4 {

struct MlpWeights {
    Bf16Matrix gate; // [intermediate][hidden]
    Bf16Matrix up;   // [intermediate][hidden]
    Bf16Matrix down; // [hidden][intermediate]
};

struct ExpertWeights {
    Bf16Matrix gate_up; // [2 * moe_intermediate][hidden]: first half gate, second half up
    Bf16Matrix down;    // [hidden][moe_intermediate]
};

struct MoeWeights {
    Bf16Matrix router_proj;                  // [num_experts][hidden]
    std::span<const float> router_scale;     // [hidden]
    std::span<const float> per_expert_scale; // [num_experts]
    std::vector<ExpertWeights> experts;
};

struct Routing {
    std::vector<std::int32_t> experts; // [tokens][top_k_experts]
    std::vector<float> weights;        // [tokens][top_k_experts]
};

// Dense GeGLU MLP. x: [tokens][hidden], already normed. out: [tokens][hidden].
void mlp(const MlpWeights& w, std::span<const float> x, std::span<float> out);

// Router on the un-normed residual x: [tokens][hidden].
Routing route(const Gemma4Config& config, const MoeWeights& w, std::span<const float> x);

// Routed experts on x: [tokens][hidden], already normed by pre_feedforward_layernorm_2.
void run_experts(const Gemma4Config& config, const MoeWeights& w, std::span<const float> x,
                 const Routing& routing, std::span<float> out);

} // namespace macinfer::gemma4
