// One decoder layer of Gemma 4 on the CPU (model/gemma4/layer.hpp; design doc: Models and
// weight formats; ADR-099).
#include "model/gemma4/layer.hpp"

#include <cassert>
#include <vector>

#include "model/gemma4/ops.hpp"

namespace macinfer::gemma4 {

void run_layer(const Gemma4Config& config, const LayerWeights& w, LayerState& state,
               std::span<const float> x, std::span<float> out, const LayerTrace& trace) {
    const std::size_t size = x.size();
    assert(size % static_cast<std::size_t>(config.hidden_size) == 0 && out.size() == size);
    if (size == 0) {
        return;
    }

    std::vector<float> residual(x.begin(), x.end());
    std::vector<float> work(x.begin(), x.end());
    rms_norm(work, w.input_layernorm, config.rms_norm_eps);

    // Use `out` as scratch for attention output before writing the final layer result.
    attention(config, w.layer, w.attn, state.attn, work, out);
    if (trace.attn_out != nullptr) {
        trace.attn_out->assign(out.begin(), out.end());
    }
    rms_norm(out, w.post_attention_layernorm, config.rms_norm_eps);
    for (std::size_t i = 0; i < size; ++i) {
        residual[i] += out[i];
    }

    // Dense MLP branch.
    work = residual;
    rms_norm(work, w.pre_feedforward_layernorm, config.rms_norm_eps);
    std::vector<float> mlp_out(size);
    mlp(w.mlp, work, mlp_out);
    if (trace.mlp_out != nullptr) {
        *trace.mlp_out = mlp_out;
    }

    if (config.enable_moe_block) {
        rms_norm(mlp_out, w.post_feedforward_layernorm_1, config.rms_norm_eps);

        // Router sees the residual before either feed-forward norm; experts see norm_2(residual).
        Routing routing = route(config, w.moe, residual);
        if (trace.routing != nullptr) {
            *trace.routing = routing;
        }
        work = residual;
        rms_norm(work, w.pre_feedforward_layernorm_2, config.rms_norm_eps);
        run_experts(config, w.moe, work, routing, out);
        if (trace.moe_out != nullptr) {
            trace.moe_out->assign(out.begin(), out.end());
        }
        rms_norm(out, w.post_feedforward_layernorm_2, config.rms_norm_eps);

        for (std::size_t i = 0; i < size; ++i) {
            mlp_out[i] += out[i];
        }
    }

    rms_norm(mlp_out, w.post_feedforward_layernorm, config.rms_norm_eps);
    for (std::size_t i = 0; i < size; ++i) {
        out[i] = (residual[i] + mlp_out[i]) * w.layer_scalar;
    }
}

} // namespace macinfer::gemma4
