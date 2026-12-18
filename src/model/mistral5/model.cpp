// The full Mistral 5 text model on the CPU (model/mistral5/model.hpp; design doc: Models and
// weight formats).
#include "model/mistral5/model.hpp"

#include <cassert>

namespace macinfer::mistral5 {

Model::Model(const Mistral5Config& config, const ModelWeights& weights,
             std::vector<const BlockWeights*> blocks)
    : config_(config), weights_(weights), blocks_(std::move(blocks)) {
    assert(static_cast<int>(blocks_.size()) == config_.num_blocks);
    states_.reserve(blocks_.size());
    for (int i = 0; i < config_.num_blocks; ++i) {
        states_.emplace_back(config_, i);
    }
}

Result<std::vector<float>> Model::forward(std::span<const std::int32_t> token_ids,
                                          std::vector<BlockTrace>* traces) {
    const auto hidden = static_cast<std::size_t>(config_.hidden_size);
    const auto num_streams = static_cast<std::size_t>(config_.num_residual_streams);
    const std::size_t tokens = token_ids.size();

    for (std::size_t t = 0; t < tokens; ++t) {
        if (token_ids[t] < 0 || token_ids[t] >= config_.vocab_size) {
            return fail(ErrorCode::InvalidArgument, "token {} at index {} is outside 0..{}",
                        token_ids[t], t, config_.vocab_size - 1);
        }
    }

    std::vector<float> streams(tokens * num_streams * hidden);
    std::vector<float> row(hidden);
    for (std::size_t t = 0; t < tokens; ++t) {
        decode_rows(weights_.embed, static_cast<std::size_t>(token_ids[t]), 1, row);
        float* dst = streams.data() + t * num_streams * hidden;
        for (std::size_t s = 0; s < num_streams; ++s) {
            std::copy_n(row.data(), hidden, dst + s * hidden);
        }
    }

    if (traces != nullptr) {
        traces->assign(static_cast<std::size_t>(config_.num_blocks), BlockTrace{});
    }
    for (int b = 0; b < config_.num_blocks; ++b) {
        run_block(*blocks_[static_cast<std::size_t>(b)], config_, b,
                  states_[static_cast<std::size_t>(b)], streams,
                  traces != nullptr ? &(*traces)[static_cast<std::size_t>(b)] : nullptr);
    }

    last_readout_ = wide_residual_read(streams, weights_.readout_logit, num_streams, hidden);
    last_hidden_ = last_readout_;
    rms_norm(last_hidden_, weights_.norm, config_.rms_norm_eps);

    length_ += static_cast<std::int64_t>(tokens);
    return linear(weights_.head, last_hidden_);
}

} // namespace macinfer::mistral5
