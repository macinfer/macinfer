// Dense clamped squared-ReLU FFN and latent shortcut MoE for Mistral 5 on the CPU
// (model/mistral5/layer.hpp; design doc: Models and weight formats). Ports ClampedReLU2FeedForward
// and MistralLatentMoE from mistral/Mistral5-NemoChonk-Preview.
//
// In a shortcut MoE block:
//   - Routed experts consume `shortcut_in` (read from the pre-mixer residual streams).
//   - The router uses sigmoid scores with optional load-balancing bias in either score space
//     (Nano: sigmoid(logits) + bias) or logit space (Flash: logits + bias), selects top-k,
//     renormalizes the selected sigmoid scores, and multiplies by routed_scaling_factor.
//   - Tokens project from hidden_size into moe_latent_size before routed experts, pass through
//     routed_expert_norm (RMSNorm), and project back to hidden_size.
//   - The shared expert consumes `ffn_in` (read from the post-mixer residual streams).
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <numeric>
#include <vector>

#include "model/mistral5/layer.hpp"

namespace macinfer::mistral5 {

std::vector<float> dense_ffn(const DenseFfnWeights& w, float clamp_scale,
                             std::span<const float> x) {
    std::vector<float> mid = linear(w.w1, x);
    clamped_relu2(mid, clamp_scale);
    return linear(w.w2, mid);
}

std::vector<float> latent_moe(const MoeWeights& w, const Mistral5Config& config,
                              std::span<const float> ffn_in, std::span<const float> shortcut_in,
                              std::vector<float>* router_logits,
                              std::vector<std::int32_t>* experts) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const auto latent = static_cast<std::size_t>(config.moe_latent_size);
    const auto num_experts = static_cast<std::size_t>(config.num_experts);
    const auto topk = static_cast<std::size_t>(config.experts_per_token);
    const std::size_t tokens = ffn_in.size() / hidden;
    assert(ffn_in.size() == tokens * hidden);
    assert(shortcut_in.size() == tokens * hidden);

    const std::vector<float> logits = linear(w.router, shortcut_in);
    const std::vector<float> latent_in = linear(w.down_proj, shortcut_in);
    std::vector<float> routed_latent(tokens * latent, 0.0f);

    if (router_logits != nullptr) {
        *router_logits = logits;
    }
    if (experts != nullptr) {
        experts->clear();
        experts->reserve(tokens * topk);
    }

    std::vector<float> scores(num_experts);
    std::vector<float> keys(num_experts);
    std::vector<std::size_t> order(num_experts);
    std::vector<float> expert_mid(static_cast<std::size_t>(config.moe_intermediate_size));
    std::vector<float> expert_out(latent);

    for (std::size_t t = 0; t < tokens; ++t) {
        const float* tok_logits = logits.data() + t * num_experts;
        for (std::size_t e = 0; e < num_experts; ++e) {
            scores[e] = sigmoid(tok_logits[e]);
            const float bias = w.router_bias.empty() ? 0.0f : w.router_bias[e];
            keys[e] =
                (config.router_bias_space == RouterBiasSpace::Logit ? tok_logits[e] : scores[e]) +
                bias;
        }
        std::iota(order.begin(), order.end(), 0);
        // Stable sort keeps lower expert index first on ties, matching deterministic topk.
        std::stable_sort(order.begin(), order.end(),
                         [&](std::size_t a, std::size_t b) { return keys[a] > keys[b]; });

        float weight_sum = 0.0f;
        for (std::size_t i = 0; i < topk; ++i) {
            weight_sum += scores[order[i]];
        }
        const float inv_sum = weight_sum > 0.0f ? config.routed_scaling_factor / weight_sum : 0.0f;

        const auto tok_in = std::span<const float>(latent_in).subspan(t * latent, latent);
        float* tok_out = routed_latent.data() + t * latent;

        for (std::size_t i = 0; i < topk; ++i) {
            const std::size_t expert = order[i];
            const float weight = scores[expert] * inv_sum;
            if (experts != nullptr) {
                experts->push_back(static_cast<std::int32_t>(expert));
            }
            linear(w.experts[expert].w1, tok_in, expert_mid);
            clamped_relu2(expert_mid, config.clamp_scale);
            linear(w.experts[expert].w2, expert_mid, expert_out);
            for (std::size_t d = 0; d < latent; ++d) {
                tok_out[d] += weight * expert_out[d];
            }
        }
    }

    rms_norm(routed_latent, w.latent_norm, config.rms_norm_eps);
    std::vector<float> out = linear(w.up_proj, routed_latent);
    const std::vector<float> shared = dense_ffn(w.shared_expert, config.clamp_scale, ffn_in);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] += shared[i];
    }
    return out;
}

} // namespace macinfer::mistral5
