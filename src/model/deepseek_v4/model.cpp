#include "model/deepseek_v4/model.hpp"

#include <algorithm>

#include "model/deepseek_v4/norm.hpp"

namespace macinfer::deepseek_v4 {

Result<Model> Model::load(const TensorLookup& lookup, const DeepseekV4Config& config,
                          FileMaps* maps, const RepackedExperts* experts) {
    Model model;
    model.config_ = std::make_unique<DeepseekV4Config>(config);
    model.lookup_ = lookup;
    auto head = HeadWeightStore::load(lookup, config, maps);
    if (!head) {
        return forward_error(head);
    }
    model.head_ = std::make_unique<HeadWeightStore>(std::move(*head));
    const auto layers = static_cast<std::size_t>(config.num_layers);
    model.stores_.reserve(layers);
    model.layers_.reserve(layers);
    for (int layer = 0; layer < config.num_layers; ++layer) {
        auto store = LayerWeightStore::load(lookup, config, layer, maps, experts);
        if (!store) {
            return forward_error(store);
        }
        model.stores_.push_back(std::move(*store));
        // The layer copies the spans of the store, which stay valid when the store moves.
        auto decoder = DecoderLayer::create(*model.config_, layer, model.stores_.back().weights());
        if (!decoder) {
            return forward_error(decoder);
        }
        model.layers_.push_back(std::move(*decoder));
    }
    return model;
}

Status Model::forward(std::span<const std::int32_t> token_ids, std::int64_t start,
                      std::span<float> logits) {
    const DeepseekV4Config& c = *config_;
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    const auto hc = static_cast<std::size_t>(c.hc_mult);
    const std::size_t stream = hc * hidden;
    const std::size_t tokens = token_ids.size();
    if (tokens == 0 || logits.size() != static_cast<std::size_t>(c.vocab_size)) {
        return fail(ErrorCode::InvalidArgument, "a pass needs tokens and {} logits", c.vocab_size);
    }

    // Each token's streams start as copies of its embedding row.
    auto embedded = embed_tokens(lookup_, c, token_ids);
    if (!embedded) {
        return forward_error(embedded);
    }
    std::vector<float> streams(tokens * stream);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t j = 0; j < hc; ++j) {
            std::copy_n(embedded->begin() + static_cast<std::ptrdiff_t>(t * hidden), hidden,
                        streams.begin() + static_cast<std::ptrdiff_t>((t * hc + j) * hidden));
        }
    }

    // While a layer computes, the OS reads the next layer's weights from a mapped
    // checkpoint. If the tokens of the pass pick at least as many experts as there are,
    // the routed experts come too. A smaller pass announces only the experts it picks, in
    // moe.cpp.
    const bool most_experts = tokens * static_cast<std::size_t>(c.experts_per_token) >=
                              static_cast<std::size_t>(c.num_experts);
    advise_will_need(stores_.front().weights(), most_experts);

    std::vector<float> next(streams.size());
    last_token_streams_.resize(layers_.size() * stream);
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        if (l + 1 < layers_.size()) {
            advise_will_need(stores_[l + 1].weights(), most_experts);
        }
        layers_[l].forward(streams, token_ids, start, next);
        std::swap(streams, next);
        std::copy_n(streams.end() - static_cast<std::ptrdiff_t>(stream), stream,
                    last_token_streams_.begin() + static_cast<std::ptrdiff_t>(l * stream));
    }

    // The head, on the last token only.
    const HeadWeights& head = head_->weights();
    std::vector<float> y(hidden);
    hc_head(HcParams::from(c), head.hc_head,
            std::span<const float>(streams).subspan((tokens - 1) * stream, stream), y);
    rms_norm(y, head.norm, c.rms_norm_eps);
    linear(head.head, y, logits);
    return {};
}

std::uint64_t Model::size_bytes() const {
    std::uint64_t total = head_->size_bytes();
    for (const LayerWeightStore& store : stores_) {
        total += store.size_bytes();
    }
    return total;
}

} // namespace macinfer::deepseek_v4
