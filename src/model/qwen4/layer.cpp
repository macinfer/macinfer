// One Qwen 4 decoder layer on the CPU (model/qwen4/layer.hpp; design doc: Models and weight
// formats). Milestone 11 ports Qwen4MoeTextDecoderLayer of transformers 5.26.0.
#include <cstddef>

#include "model/qwen4/layer.hpp"

namespace macinfer::qwen4 {

LayerState::LayerState(const Qwen4Config& config, int layer) {
    if (config.kind(layer) == LayerKind::DeltaNet) {
        deltanet.emplace(config);
    } else {
        attention.emplace();
    }
    if (layer == config.ple_layer) {
        ple.emplace(config);
    }
}

void run_layer(const LayerWeights& w, const Qwen4Config& config, const Rope& rope, int layer,
               LayerState& state, std::vector<float>& streams, std::span<const std::int32_t> tokens,
               LayerTrace* trace) {
    if (state.ple && w.ple) {
        auto added = ple(*w.ple, config, *state.ple, streams, tokens,
                         trace != nullptr ? &trace->ngram : nullptr);
        for (std::size_t i = 0; i < streams.size(); ++i) {
            streams[i] += added[i];
        }
        if (trace != nullptr) {
            trace->ple = std::move(added);
        }
    }

    std::vector<float> inject;
    auto mix = gated_mix(w.attn_residual, config, streams, &inject);
    std::vector<float> out;
    if (config.kind(layer) == LayerKind::DeltaNet) {
        out = deltanet(w.deltanet, config, *state.deltanet, mix);
    } else {
        out = sparse_attention(w.attention, config, rope, *state.attention, mix,
                               trace != nullptr ? &trace->picks : nullptr);
    }
    add_injection(streams, out, inject, config);
    if (trace != nullptr) {
        trace->attn_mix = std::move(mix);
        trace->attn_inject = inject;
        trace->attn_out = std::move(out);
    }

    mix = gated_mix(w.mlp_residual, config, streams, &inject);
    out = moe(w.moe, config, mix, trace != nullptr ? &trace->router : nullptr,
              trace != nullptr ? &trace->experts : nullptr);
    add_injection(streams, out, inject, config);
    if (trace != nullptr) {
        trace->mlp_mix = std::move(mix);
        trace->mlp_inject = std::move(inject);
        trace->mlp_out = std::move(out);
        trace->out = streams;
    }
}

} // namespace macinfer::qwen4
