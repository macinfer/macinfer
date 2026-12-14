// The whole Gemma 4 text model on the CPU (model/gemma4/model.hpp; design doc: Models and
// weight formats; ADR-099).
#include "model/gemma4/model.hpp"

#include <cassert>
#include <cmath>

#include "model/gemma4/ops.hpp"

namespace macinfer::gemma4 {

Model::Model(const Gemma4Config& config, const ModelWeights& weights,
             std::vector<const LayerWeights*> layers)
    : config_(config), weights_(weights), layers_(std::move(layers)),
      states_(static_cast<std::size_t>(config.num_layers)) {
    assert(layers_.size() == static_cast<std::size_t>(config.num_layers));
}

std::vector<float> Model::forward(std::span<const std::int32_t> token_ids) {
    const auto hidden_size = static_cast<std::size_t>(config_.hidden_size);
    const std::size_t tokens = token_ids.size();
    const std::size_t size = tokens * hidden_size;

    std::vector<float> hidden(size);
    // Gemma4TextScaledWordEmbedding casts sqrt(hidden_size) to the embedding weight dtype.
    // The float32 CPU reference keeps float32 (matching transformers in float32); a BF16
    // runner on google/gemma-4-26B-A4B-it (hidden_size 2816) rounds 53.066 to 53.0 in BF16.
    const float embed_scale = std::sqrt(static_cast<float>(config_.hidden_size));
    for (std::size_t t = 0; t < tokens; ++t) {
        assert(token_ids[t] >= 0 && token_ids[t] < config_.vocab_size);
        auto row = std::span(hidden).subspan(t * hidden_size, hidden_size);
        decode_rows(weights_.embed, static_cast<std::size_t>(token_ids[t]), 1, row);
        for (float& value : row) {
            value *= embed_scale;
        }
    }

    std::vector<float> next(size);
    for (int layer = 0; layer < config_.num_layers; ++layer) {
        run_layer(config_, *layers_[static_cast<std::size_t>(layer)],
                  states_[static_cast<std::size_t>(layer)], hidden, next);
        hidden.swap(next);
    }

    rms_norm(hidden, weights_.norm, config_.rms_norm_eps);
    last_hidden_ = hidden;

    std::vector<float> logits(tokens * weights_.head.rows);
    linear(weights_.head, hidden, logits);
    if (config_.final_logit_softcap > 0.0f) {
        for (float& logit : logits) {
            logit = softcap(logit, config_.final_logit_softcap);
        }
    }
    length_ += static_cast<long>(tokens);
    return logits;
}

} // namespace macinfer::gemma4
