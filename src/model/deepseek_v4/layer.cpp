#include "model/deepseek_v4/layer.hpp"

#include <cassert>

#include "core/file_io.hpp"

#include "model/deepseek_v4/norm.hpp"

namespace macinfer::deepseek_v4 {

namespace {

template <class Matrix> void advise_matrix(const Matrix& m) {
    macinfer::advise_will_need(std::as_bytes(m.codes));
    macinfer::advise_will_need(std::as_bytes(m.scales));
}

} // namespace

void advise_will_need(const RoutedExpertWeights& expert) {
    advise_matrix(expert.w1);
    advise_matrix(expert.w2);
    advise_matrix(expert.w3);
}

void advise_will_need(const LayerWeights& weights, bool routed_experts) {
    const AttentionWeights& a = weights.attention;
    for (const Fp8Matrix* m :
         {&a.wq_a, &a.wq_b, &a.wkv, &a.wo_a, &a.wo_b, &a.indexer.wq_b, &weights.moe.shared.w1,
          &weights.moe.shared.w2, &weights.moe.shared.w3}) {
        advise_matrix(*m);
    }
    if (routed_experts) {
        for (const RoutedExpertWeights& expert : weights.moe.experts) {
            advise_will_need(expert);
        }
    }
}

Result<DecoderLayer> DecoderLayer::create(const DeepseekV4Config& config, int layer,
                                          const LayerWeights& weights) {
    auto attention = AttentionLayer::create(config, layer, weights.attention);
    if (!attention) {
        return forward_error(attention);
    }
    auto moe = MoeLayer::create(config, layer, weights.moe);
    if (!moe) {
        return forward_error(moe);
    }
    return DecoderLayer(config, weights, std::move(*attention), std::move(*moe));
}

DecoderLayer::DecoderLayer(const DeepseekV4Config& config, const LayerWeights& weights,
                           AttentionLayer attention, MoeLayer moe)
    : config_(&config), weights_(weights), hc_(HcParams::from(config)),
      attention_(std::move(attention)), moe_(std::move(moe)) {}

void DecoderLayer::forward(std::span<const float> streams, std::span<const std::int32_t> token_ids,
                           std::int64_t start, std::span<float> out) {
    const auto hidden = static_cast<std::size_t>(config_->hidden_size);
    const auto hc = static_cast<std::size_t>(hc_.hc);
    const std::size_t tokens = streams.size() / (hc * hidden);
    assert(out.size() == streams.size() && token_ids.size() == tokens);

    std::vector<float> y(tokens * hidden);
    std::vector<float> post(tokens * hc);
    std::vector<float> comb(tokens * hc * hc);
    std::vector<float> mid(streams.size());

    hc_pre(hc_, weights_.hc_attn, streams, y, post, comb);
    rms_norm(y, weights_.attn_norm, config_->rms_norm_eps);
    attention_out_.resize(tokens * hidden);
    attention_.forward(y, start, attention_out_);
    hc_post(hc_, attention_out_, streams, post, comb, mid);

    hc_pre(hc_, weights_.hc_ffn, mid, y, post, comb);
    rms_norm(y, weights_.ffn_norm, config_->rms_norm_eps);
    moe_out_.resize(tokens * hidden);
    moe_.forward(y, token_ids, moe_out_);
    hc_post(hc_, moe_out_, mid, post, comb, out);
}

} // namespace macinfer::deepseek_v4
