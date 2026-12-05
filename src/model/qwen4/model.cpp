// The whole Qwen 4 text model on the CPU (model/qwen4/model.hpp; design doc: Models and weight
// formats).
#include "model/qwen4/model.hpp"

#include <cassert>
#include <cstddef>

namespace macinfer::qwen4 {

Model::Model(const Qwen4Config& config, const ModelWeights& weights,
             std::vector<const LayerWeights*> layers)
    : config_(config), weights_(weights), layers_(std::move(layers)),
      rope_(config.rotary_dim, config.rope_theta) {
    assert(static_cast<int>(layers_.size()) == config.num_layers);
    for (int layer = 0; layer < config.num_layers; ++layer) {
        states_.emplace_back(config, layer);
    }
}

Result<std::vector<float>> Model::forward(std::span<const std::int32_t> token_ids,
                                          std::vector<LayerTrace>* traces) {
    // The embedding row and the n-gram hashes need a token of the vocabulary: a larger id
    // reads past the table and overflows the hash.
    for (const std::int32_t token : token_ids) {
        if (token < 0 || token >= config_.vocab_size) {
            return fail(ErrorCode::InvalidArgument, "token {} is outside the vocabulary of {}",
                        token, config_.vocab_size);
        }
    }
    const auto hidden = static_cast<std::size_t>(config_.hidden_size);
    const auto hc = static_cast<std::size_t>(config_.hc_count);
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
        run_layer(*layers_[layer], config_, rope_, static_cast<int>(layer), states_[layer], streams,
                  token_ids, traces != nullptr ? &(*traces)[layer] : nullptr);
    }
    last_mix_ = gated_mix(weights_.final_mix, config_, streams, nullptr);
    length_ += static_cast<std::int64_t>(tokens);
    return linear(weights_.head, last_mix_);
}

} // namespace macinfer::qwen4
