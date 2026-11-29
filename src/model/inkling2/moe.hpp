// The mixture of experts of Inkling-2-Mini on the CPU (design doc: Models and weight
// formats). Milestone 10 ports Inkling2LoopSparseMoeBlock of the inkling2_loop code of
// transformers (ADR-066).
//
// The router scores each expert with a sigmoid of its logit. It picks the experts_per_token
// experts with the highest score plus a learned bias. Their weights are their scores without
// the bias, normalized to a sum of 1 and multiplied by route_scale. Each expert computes
//   down(softcap(gate, gate_softcap) * sigmoid(gate) * softcap(up, up_softcap))
// with gate and up from one matrix. Its rows alternate: row 2i is gate value i, and row
// 2i + 1 is up value i. The output is the weighted sum of the experts, in the order of the
// expert numbers, as in transformers.
#pragma once

#include <span>
#include <variant>
#include <vector>

#include "model/inkling2/config.hpp"
#include "model/inkling2/linear.hpp"

namespace macinfer::inkling2 {

// An expert matrix in the format of its layer.
using ExpertMatrix = std::variant<Nvfp4Matrix, Mxfp8Matrix>;

struct ExpertWeights {
    ExpertMatrix gate_up; // [2 * moe_intermediate_size][hidden], gate and up rows alternate
    ExpertMatrix down;    // [hidden][moe_intermediate_size]
};

struct MoeWeights {
    std::span<const float> router; // [experts][hidden]
    std::span<const float> bias;   // [experts], for the choice only
    std::vector<ExpertWeights> experts;
};

// The choice of each token: [tokens][experts_per_token], in the order of the scores.
struct Routing {
    std::vector<int> experts;
    std::vector<float> weights;
    std::vector<float> logits; // [tokens][experts]
};

void linear(const ExpertMatrix& w, std::span<const float> x, std::span<float> y);

// x: [tokens][hidden], already normed. out: [tokens][hidden]. routing: if not null, gets
// the choice of each token.
void moe(const Inkling2Config& config, const MoeWeights& w, std::span<const float> x,
         std::span<float> out, Routing* routing = nullptr);

} // namespace macinfer::inkling2
