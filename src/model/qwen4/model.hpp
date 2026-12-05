// The whole Qwen 4 text model on the CPU (design doc: Models and weight formats). Milestone
// 11 ports Qwen4MoeTextModel.forward and the output head of transformers 5.26.0.
//
// A call runs these steps on its tokens, at the next positions:
//   1. The embedding row of each token, copied into hc_count streams.
//   2. Every layer in order (layer.hpp). Each layer keeps its own state between calls.
//   3. The last gated residual mixes the streams into one hidden state, and the output head
//      gives the logits. Qwen 4 has no last norm: the mix normalizes the streams first.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/layer.hpp"
#include "model/qwen4/weights.hpp"

namespace macinfer::qwen4 {

class Model {
public:
    // layers: the weights of every layer, in order. The weights must outlive the model.
    Model(const Qwen4Config& config, const ModelWeights& weights,
          std::vector<const LayerWeights*> layers);

    // One call over token_ids. Returns the logits of every token: [tokens][vocab_size].
    // traces: one entry per layer, filled when not null. A token outside [0, vocab_size)
    // gives an error and changes no state.
    Result<std::vector<float>> forward(std::span<const std::int32_t> token_ids,
                                       std::vector<LayerTrace>* traces = nullptr);

    // The hidden state after the last mix, of the last call: [tokens][hidden].
    const std::vector<float>& last_mix() const { return last_mix_; }
    std::int64_t length() const { return length_; }

private:
    const Qwen4Config& config_;
    const ModelWeights& weights_;
    std::vector<const LayerWeights*> layers_;
    Rope rope_;
    std::vector<LayerState> states_;
    std::vector<float> last_mix_;
    std::int64_t length_ = 0;
};

} // namespace macinfer::qwen4
