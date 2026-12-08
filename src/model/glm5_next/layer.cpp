// One GLM-5.3-Flash decoder layer on the CPU (model/glm5_next/layer.hpp; design doc: Models and
// weight formats).
#include "model/glm5_next/layer.hpp"

#include <cassert>
#include <utility>

namespace macinfer::glm5_next {

LayerState::LayerState(const Glm5NextConfig& config, int layer) {
    if (config.attention_kind(layer) == AttentionKind::Kda) {
        kda.emplace(config);
    } else {
        dsa.emplace();
    }
}

void run_layer(const LayerWeights& w, const Glm5NextConfig& config, int layer, LayerState& state,
               std::vector<float>& streams, LayerTrace* trace) {
    const HcParams hc_params = HcParams::from(config);
    const auto hc = static_cast<std::size_t>(config.hc_mult);
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const std::size_t width = hc * hidden;
    const std::size_t tokens = streams.size() / width;
    assert(streams.size() == tokens * width);

    std::vector<float> collapsed(tokens * hidden);
    std::vector<float> post(tokens * hc);
    std::vector<float> comb(tokens * hc * hc);
    std::vector<float> next(streams.size());

    // Attention block.
    hc_pre(hc_params, w.attn_hc, streams, collapsed, post, comb);
    if (trace != nullptr) {
        trace->attn_post = post;
        trace->attn_comb = comb;
        trace->attn_collapsed = collapsed;
    }
    rms_norm(collapsed, w.input_layernorm, config.rms_norm_eps);
    std::vector<float> attn_out =
        config.attention_kind(layer) == AttentionKind::Kda
            ? kda(w.kda, config, *state.kda, collapsed)
            : dsa(w.dsa, config, *state.dsa, collapsed, trace != nullptr ? &trace->picks : nullptr);
    if (trace != nullptr) {
        trace->attn_out = attn_out;
    }
    hc_post(hc_params, attn_out, streams, post, comb, next);
    streams.swap(next);

    // Feed-forward block.
    hc_pre(hc_params, w.ffn_hc, streams, collapsed, post, comb);
    if (trace != nullptr) {
        trace->ffn_post = post;
        trace->ffn_comb = comb;
        trace->ffn_collapsed = collapsed;
    }
    rms_norm(collapsed, w.post_attention_layernorm, config.rms_norm_eps);
    std::vector<float> mlp_out =
        config.is_moe(layer)
            ? moe(w.moe, config, collapsed, trace != nullptr ? &trace->router_logits : nullptr,
                  trace != nullptr ? &trace->experts : nullptr)
            : dense_mlp(w.dense_mlp, config.swiglu_limit, collapsed);
    if (trace != nullptr) {
        trace->mlp_out = mlp_out;
    }
    hc_post(hc_params, mlp_out, streams, post, comb, next);
    streams.swap(next);

    if (trace != nullptr) {
        trace->out = streams;
    }
}

} // namespace macinfer::glm5_next
