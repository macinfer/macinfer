// The full Mistral 5 text model on the CPU (design doc: Models and weight formats).
//
// Each forward() call:
//   1. Looks up tok_embeddings and repeats each row across num_residual_streams (3) streams.
//   2. Runs all num_blocks decoder blocks in order (layer.hpp), keeping per-block GDP and Sparse
//      MQA states across calls.
//   3. Collapses the streams with wide_residual_readout.read_logit, applies final RMSNorm, and
//      projects through output.weight to float32 logits [tokens][vocab_size].
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "model/mistral5/config.hpp"
#include "model/mistral5/layer.hpp"
#include "model/mistral5/weights.hpp"

namespace macinfer::mistral5 {

class Model {
public:
    Model(const Mistral5Config& config, const ModelWeights& weights,
          std::vector<const BlockWeights*> blocks);

    Result<std::vector<float>> forward(std::span<const std::int32_t> token_ids,
                                       std::vector<BlockTrace>* traces = nullptr);

    const std::vector<float>& last_readout() const { return last_readout_; }
    const std::vector<float>& last_hidden() const { return last_hidden_; }
    std::int64_t length() const { return length_; }

private:
    const Mistral5Config& config_;
    const ModelWeights& weights_;
    std::vector<const BlockWeights*> blocks_;
    std::vector<BlockState> states_;
    std::vector<float> last_readout_;
    std::vector<float> last_hidden_;
    std::int64_t length_ = 0;
};

} // namespace macinfer::mistral5
