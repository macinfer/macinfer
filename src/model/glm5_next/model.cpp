// The whole GLM-5.3-Flash text model on the CPU (model/glm5_next/model.hpp; design doc: Models
// and weight formats).
#include "model/glm5_next/model.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>

namespace macinfer::glm5_next {

Model::Model(const Glm5NextConfig& config, const ModelWeights& weights,
             std::vector<const LayerWeights*> layers)
    : config_(config), weights_(weights), layers_(std::move(layers)) {
    assert(static_cast<int>(layers_.size()) == config.num_layers);
    states_.reserve(layers_.size());
    for (int layer = 0; layer < config.num_layers; ++layer) {
        states_.emplace_back(config, layer);
    }
}

Result<std::vector<float>> Model::forward(std::span<const std::int32_t> token_ids,
                                          std::vector<LayerTrace>* traces) {
    for (const std::int32_t token : token_ids) {
        if (token < 0 || token >= config_.vocab_size) {
            return fail(ErrorCode::InvalidArgument, "token {} is outside the vocabulary of {}",
                        token, config_.vocab_size);
        }
    }
    const auto hidden = static_cast<std::size_t>(config_.hidden_size);
    const auto hc = static_cast<std::size_t>(config_.hc_mult);
    const std::size_t tokens = token_ids.size();

    std::vector<float> streams(tokens * hc * hidden);
    std::vector<float> row(hidden);
    for (std::size_t t = 0; t < tokens; ++t) {
        decode_rows(weights_.embed, static_cast<std::size_t>(token_ids[t]), 1, row);
        for (std::size_t s = 0; s < hc; ++s) {
            std::copy(row.begin(), row.end(),
                      streams.begin() + static_cast<std::ptrdiff_t>((t * hc + s) * hidden));
        }
    }

    if (traces != nullptr) {
        traces->assign(layers_.size(), {});
    }
    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
        run_layer(*layers_[layer], config_, static_cast<int>(layer), states_[layer], streams,
                  traces != nullptr ? &(*traces)[layer] : nullptr);
    }

    last_hc_head_.resize(tokens * hidden);
    hc_head(HcParams::from(config_), streams, last_hc_head_);
    last_hidden_ = last_hc_head_;
    rms_norm(last_hidden_, weights_.norm, config_.rms_norm_eps);
    length_ += static_cast<std::int64_t>(tokens);
    return linear(weights_.head, last_hidden_);
}

} // namespace macinfer::glm5_next
