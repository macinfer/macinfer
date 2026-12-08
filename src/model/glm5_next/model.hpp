// The whole GLM-5.3-Flash text model on the CPU (design doc: Models and weight formats). Stage 2
// of issue #26 ports Glm5NextTextModel.forward and lm_head of transformers 5.26.0.
//
// A call runs these steps on token_ids:
//   1. Look up embed_tokens and broadcast each row into hc_mult streams.
//   2. Run all num_layers decoder layers in order (layer.hpp), keeping per-layer state.
//   3. Collapse streams with an unweighted mean (hc_head), apply final RMSNorm, and project
//      through lm_head to logits [tokens][vocab_size].
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "model/glm5_next/config.hpp"
#include "model/glm5_next/layer.hpp"
#include "model/glm5_next/weights.hpp"

namespace macinfer::glm5_next {

class Model {
public:
    Model(const Glm5NextConfig& config, const ModelWeights& weights,
          std::vector<const LayerWeights*> layers);

    Result<std::vector<float>> forward(std::span<const std::int32_t> token_ids,
                                       std::vector<LayerTrace>* traces = nullptr);

    const std::vector<float>& last_hc_head() const { return last_hc_head_; }
    const std::vector<float>& last_hidden() const { return last_hidden_; }
    std::int64_t length() const { return length_; }

private:
    const Glm5NextConfig& config_;
    const ModelWeights& weights_;
    std::vector<const LayerWeights*> layers_;
    std::vector<LayerState> states_;
    std::vector<float> last_hc_head_;
    std::vector<float> last_hidden_;
    std::int64_t length_ = 0;
};

} // namespace macinfer::glm5_next
