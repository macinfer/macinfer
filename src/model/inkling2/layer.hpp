// One decoder layer of Inkling-2-Mini on the CPU (design doc: Models and weight formats).
// Milestone 10 ports the four decoder layer classes of the inkling2_loop code of
// transformers (ADR-066): window or global attention, inside or outside the loop.
//
// The residual stream is split into blocks of layers_per_block layers ("block
// residuals"). The model keeps the sum of each finished block, and the running sum of the
// current block. A layer reads its attention input and its expert input as a learned mix of
// these sums (block_mix in ops.hpp). A global layer mixes three inputs: one each for the
// queries, the keys and the values. Layer 0 has no attention mix: it reads the embedding.
//
// A layer at the start of a block (block_boundary) adds its input to the block sums for its
// expert mix. It starts the running sum again from its attention output. After the layer,
// the model adds the same input to its own list of block sums.
//
// In the later passes of the loop, a loop layer also gets four messages from the pass
// before: for the query, key, value and expert inputs. Message gates mix them into the
// inputs before the norms.
//
// The attention output and the expert output each go through a short causal convolution.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "model/inkling2/attention.hpp"
#include "model/inkling2/config.hpp"
#include "model/inkling2/moe.hpp"
#include "model/inkling2/ops.hpp"

namespace macinfer::inkling2 {

struct LayerWeights {
    int layer = 0;
    // The block-residual queries: [1 or 3][hidden] for the attention, none for layer 0, and
    // [hidden] for the experts.
    std::span<const float> attn_query;
    std::span<const float> mlp_query;
    // Window layers: one norm for the attention inputs. Global layers: one each.
    std::span<const float> attn_norm;
    std::span<const float> q_norm;
    std::span<const float> k_norm;
    std::span<const float> v_norm;
    std::span<const float> mlp_norm;
    AttentionWeights attn;
    // The convolutions of the attention and expert outputs: [hidden][taps].
    std::span<const float> attn_conv;
    std::span<const float> mlp_conv;
    MoeWeights moe;
    // Loop layers: the message gates of the query, key, value and expert inputs.
    std::array<MessageGateWeights, 4> gates;
};

// The state of one layer run: its attention state and the convolution inputs.
struct LayerState {
    AttentionState attn;
    ConvState attn_conv;
    ConvState mlp_conv;

    LayerState() = default;
    explicit LayerState(const Inkling2Config& config);
};

// The inputs of a layer run for a pass of `tokens` tokens.
struct LayerInput {
    std::span<const float> hidden; // [tokens][hidden], the running sum of the block
    std::span<const float> blocks; // [block count][tokens][hidden], the finished blocks
    // [4][tokens][hidden]: the query, key, value and expert messages, or empty in the first
    // pass and outside the loop.
    std::span<const float> messages;
};

// The parts of a layer run that the tests compare with the reference. Each is optional.
struct LayerTrace {
    AttentionTrace attn;
    std::vector<float>* attn_out = nullptr; // [tokens][hidden], before the convolution
    std::vector<float>* moe_in = nullptr;   // [tokens][hidden], after the norm
    std::vector<float>* moe_out = nullptr;  // [tokens][hidden], before the convolution
    Routing* routing = nullptr;
};

// One run of a layer. out: [tokens][hidden], the running sum after the layer.
void run_layer(const Inkling2Config& config, const LayerWeights& w, LayerState& state,
               const LayerInput& in, std::span<float> out, const LayerTrace& trace = {});

} // namespace macinfer::inkling2
