#include "model/inkling2/model.hpp"

#include <cassert>

#include "model/inkling2/ops.hpp"

namespace macinfer::inkling2 {

Model::Model(const Inkling2Config& config, const ModelWeights& weights,
             std::vector<const LayerWeights*> layers)
    : config_(config), weights_(weights), layers_(std::move(layers)) {
    assert(layers_.size() == static_cast<std::size_t>(config.num_layers));
    states_.reserve(static_cast<std::size_t>(config.layer_runs()));
    for (int run = 0; run < config.layer_runs(); ++run) {
        states_.emplace_back(config);
    }
}

int Model::run_index(int layer, int pass) const {
    const LoopConfig& loop = config_.loop;
    if (layer < loop.start) {
        return layer;
    }
    if (layer < loop.end) {
        return loop.start + pass * loop.layers() + (layer - loop.start);
    }
    return loop.start + loop.passes * loop.layers() + (layer - loop.end);
}

void Model::run(int layer, int pass, std::vector<float>& hidden, std::vector<float>& blocks,
                std::span<const float> messages) {
    std::vector<float> out(hidden.size());
    const LayerInput in{.hidden = hidden, .blocks = blocks, .messages = messages};
    auto& state = states_[static_cast<std::size_t>(run_index(layer, pass))];
    run_layer(config_, *layers_[static_cast<std::size_t>(layer)], state, in, out);
    if (config_.block_boundary(layer)) {
        blocks.insert(blocks.end(), hidden.begin(), hidden.end());
    }
    hidden = std::move(out);
}

std::vector<float> Model::forward(std::span<const std::int32_t> token_ids) {
    const auto hidden_size = static_cast<std::size_t>(config_.hidden_size);
    const std::size_t tokens = token_ids.size();
    const std::size_t size = tokens * hidden_size;
    const LoopConfig& loop = config_.loop;

    std::vector<float> hidden(size);
    for (std::size_t t = 0; t < tokens; ++t) {
        decode_rows(weights_.embed, static_cast<std::size_t>(token_ids[t]), 1,
                    std::span(hidden).subspan(t * hidden_size, hidden_size));
    }
    rms_norm(hidden, weights_.embed_norm, config_.rms_norm_eps);

    std::vector<float> blocks;
    for (int layer = 0; layer < loop.start; ++layer) {
        run(layer, 0, hidden, blocks, {});
    }
    const std::vector<float> start_hidden = hidden;
    const std::vector<float> start_blocks = blocks;
    const std::size_t start_count = start_blocks.size() / size;
    for (int pass = 0; pass < loop.passes; ++pass) {
        std::vector<float> sources;
        if (pass > 0) {
            // The blocks of the pass before, without the first one: that block is the state
            // before the loop, which every pass shares. Then its last running sum.
            sources.assign(blocks.begin() + static_cast<std::ptrdiff_t>((start_count + 1) * size),
                           blocks.end());
            sources.insert(sources.end(), hidden.begin(), hidden.end());
            hidden = start_hidden;
            blocks = start_blocks;
        }
        std::vector<float> messages(4 * size);
        for (int i = 0; i < loop.layers(); ++i) {
            if (pass > 0) {
                const auto queries =
                    std::span(weights_.message_queries)
                        .subspan(static_cast<std::size_t>(i) * 4 * hidden_size, 4 * hidden_size);
                block_mix(sources, sources.size() / size, hidden_size, queries, messages);
            }
            run(loop.start + i, pass, hidden, blocks,
                pass > 0 ? std::span<const float>(messages) : std::span<const float>{});
        }
    }
    for (int layer = loop.end; layer < config_.num_layers; ++layer) {
        run(layer, 0, hidden, blocks, {});
    }

    blocks.insert(blocks.end(), hidden.begin(), hidden.end());
    last_mix_.resize(size);
    block_mix(blocks, blocks.size() / size, hidden_size, weights_.output_query, last_mix_);
    std::vector<float> normed = last_mix_;
    rms_norm(normed, weights_.norm, config_.rms_norm_eps);
    std::vector<float> logits(tokens * weights_.head.rows);
    linear(weights_.head, normed, logits);
    for (float& logit : logits) {
        logit = softcap(logit, config_.final_logit_softcap);
    }
    length_ += static_cast<long>(tokens);
    return logits;
}

} // namespace macinfer::inkling2
