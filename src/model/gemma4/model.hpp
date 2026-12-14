// The whole Gemma 4 text model on the CPU (design doc: Models and weight formats; ADR-099).
//
// Ports Gemma4ForCausalLM of transformers v5.24.1:
//   1. Look up token rows in embed_tokens and multiply by sqrt(hidden_size).
//   2. Run each decoder layer in order, keeping each layer's KV cache across calls.
//   3. Apply the final RMSNorm, project through lm_head (tied to embed_tokens), and apply
//      final_logit_softcapping when configured.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "model/gemma4/config.hpp"
#include "model/gemma4/layer.hpp"
#include "model/gemma4/weights.hpp"

namespace macinfer::gemma4 {

class Model {
public:
    Model(const Gemma4Config& config, const ModelWeights& weights,
          std::vector<const LayerWeights*> layers);

    // One pass over token_ids at the next positions. Returns logits: [tokens][vocab_size].
    std::vector<float> forward(std::span<const std::int32_t> token_ids);

    // The final normed hidden states of the last pass: [tokens][hidden_size].
    const std::vector<float>& last_hidden() const { return last_hidden_; }
    long length() const { return length_; }

private:
    const Gemma4Config& config_;
    const ModelWeights& weights_;
    std::vector<const LayerWeights*> layers_;
    std::vector<LayerState> states_;
    std::vector<float> last_hidden_;
    long length_ = 0;
};

} // namespace macinfer::gemma4
