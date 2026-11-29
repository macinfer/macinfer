// The whole Inkling-2-Mini model on the CPU (design doc: Models and weight formats).
// Milestone 10 ports Inkling2LoopTextModel.forward and the output head of the inkling2_loop
// code of transformers (ADR-066).
//
// A pass runs these steps:
//   1. The embedding row of each token, then an RMS norm.
//   2. The layers before the loop, once.
//   3. The loop layers, `passes` times. Each pass after the first starts again from the
//      state after step 2: the running sum and the block sums. Each of its layers also
//      gets four messages: a block mix with that layer's four message queries over the
//      blocks that the pass before added and its last running sum.
//   4. The layers after the loop, once.
//   5. A last block mix with the output query, an RMS norm, the output head, and a softcap
//      of the logits.
// A layer at the start of a block adds its input to the block sums.
//
// Each run of a layer keeps its own state: a loop layer has one state per pass. For
// Inkling-2-Mini that is 48 layer runs for 24 layers.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "model/inkling2/config.hpp"
#include "model/inkling2/layer.hpp"
#include "model/inkling2/weights.hpp"

namespace macinfer::inkling2 {

class Model {
public:
    // layers: the weights of every layer, in order. The weights must outlive the model.
    Model(const Inkling2Config& config, const ModelWeights& weights,
          std::vector<const LayerWeights*> layers);

    // One pass over token_ids at the next positions. Returns the logits of every token:
    // [tokens][unpadded_vocab_size].
    std::vector<float> forward(std::span<const std::int32_t> token_ids);

    // The block mix before the last norm, of the last pass: [tokens][hidden].
    const std::vector<float>& last_mix() const { return last_mix_; }
    long length() const { return length_; }

private:
    // The run of a layer in pass `pass`: its state index.
    int run_index(int layer, int pass) const;
    void run(int layer, int pass, std::vector<float>& hidden, std::vector<float>& blocks,
             std::span<const float> messages);

    const Inkling2Config& config_;
    const ModelWeights& weights_;
    std::vector<const LayerWeights*> layers_;
    std::vector<LayerState> states_;
    std::vector<float> last_mix_;
    long length_ = 0;
};

} // namespace macinfer::inkling2
