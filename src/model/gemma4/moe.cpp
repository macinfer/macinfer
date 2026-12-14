// The dense MLP, router, and sparse MoE block of Gemma 4 on the CPU (model/gemma4/moe.hpp;
// design doc: Models and weight formats; ADR-099).
#include "model/gemma4/moe.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "model/gemma4/ops.hpp"

namespace macinfer::gemma4 {

void mlp(const MlpWeights& w, std::span<const float> x, std::span<float> out) {
    const std::size_t hidden = w.gate.cols;
    const std::size_t inter = w.gate.rows;
    const std::size_t tokens = x.size() / hidden;
    assert(x.size() == tokens * hidden && out.size() == tokens * hidden);
    if (tokens == 0) {
        return;
    }
    std::vector<float> gate(tokens * inter);
    std::vector<float> up(tokens * inter);
    linear(w.gate, x, gate);
    linear(w.up, x, up);
    for (std::size_t i = 0; i < gate.size(); ++i) {
        gate[i] = gelu_pytorch_tanh(gate[i]) * up[i];
    }
    linear(w.down, gate, out);
}

Routing route(const Gemma4Config& config, const MoeWeights& w, std::span<const float> x) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const auto num_experts = static_cast<std::size_t>(config.num_experts);
    const auto top_k = static_cast<std::size_t>(config.top_k_experts);
    const std::size_t tokens = x.size() / hidden;
    assert(x.size() == tokens * hidden);

    Routing out;
    out.experts.resize(tokens * top_k);
    out.weights.resize(tokens * top_k);
    if (tokens == 0) {
        return out;
    }

    std::vector<float> h(x.begin(), x.end());
    unit_rms_norm(h, hidden, config.rms_norm_eps);
    const float inv_root = 1.0f / std::sqrt(static_cast<float>(hidden));
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t i = 0; i < hidden; ++i) {
            h[t * hidden + i] = h[t * hidden + i] * w.router_scale[i] * inv_root;
        }
    }

    std::vector<float> logits(tokens * num_experts);
    linear(w.router_proj, h, logits);

    std::vector<float> probs(num_experts);
    std::vector<std::int32_t> order(num_experts);
    for (std::size_t t = 0; t < tokens; ++t) {
        const float* row = logits.data() + t * num_experts;
        float max_v = -std::numeric_limits<float>::infinity();
        for (std::size_t e = 0; e < num_experts; ++e) {
            max_v = std::max(max_v, row[e]);
        }
        double sum = 0.0;
        for (std::size_t e = 0; e < num_experts; ++e) {
            probs[e] = std::exp(row[e] - max_v);
            sum += probs[e];
        }
        const float inv_sum = static_cast<float>(1.0 / sum);
        for (std::size_t e = 0; e < num_experts; ++e) {
            probs[e] *= inv_sum;
        }

        std::iota(order.begin(), order.end(), 0);
        // Stable descending order so equal probabilities pick the lower expert index.
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top_k),
                          order.end(), [&](std::int32_t a, std::int32_t b) {
                              const float pa = probs[static_cast<std::size_t>(a)];
                              const float pb = probs[static_cast<std::size_t>(b)];
                              return pa != pb ? pa > pb : a < b;
                          });

        double top_sum = 0.0;
        for (std::size_t k = 0; k < top_k; ++k) {
            top_sum += probs[static_cast<std::size_t>(order[k])];
        }
        const float inv_top = static_cast<float>(1.0 / top_sum);
        for (std::size_t k = 0; k < top_k; ++k) {
            const std::int32_t idx = order[k];
            const auto u = static_cast<std::size_t>(idx);
            out.experts[t * top_k + k] = idx;
            out.weights[t * top_k + k] = (probs[u] * inv_top) * w.per_expert_scale[u];
        }
    }
    return out;
}

void run_experts(const Gemma4Config& config, const MoeWeights& w, std::span<const float> x,
                 const Routing& routing, std::span<float> out) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const auto inter = static_cast<std::size_t>(config.moe_intermediate_size);
    const auto num_experts = static_cast<std::size_t>(config.num_experts);
    const auto top_k = static_cast<std::size_t>(config.top_k_experts);
    const std::size_t tokens = x.size() / hidden;
    assert(x.size() == tokens * hidden && out.size() == tokens * hidden);
    std::ranges::fill(out, 0.0f);
    if (tokens == 0) {
        return;
    }

    struct Assignment {
        std::size_t token;
        float weight;
    };
    thread_local std::vector<float> batch_x;
    thread_local std::vector<float> gate_up;
    thread_local std::vector<float> act;
    thread_local std::vector<float> down;

    // Decode fast path: sort the active experts in ascending expert order to match
    // Gemma4TextExperts summation order without building per-expert buckets.
    if (tokens == 1) {
        struct Hit {
            std::size_t expert;
            float weight;
        };
        std::vector<Hit> hits(top_k);
        for (std::size_t k = 0; k < top_k; ++k) {
            hits[k] = {static_cast<std::size_t>(routing.experts[k]), routing.weights[k]};
        }
        std::ranges::sort(hits, {}, &Hit::expert);

        gate_up.resize(2 * inter);
        act.resize(inter);
        down.resize(hidden);
        for (const auto& hit : hits) {
            linear(w.experts[hit.expert].gate_up, x, gate_up);
            for (std::size_t j = 0; j < inter; ++j) {
                act[j] = gelu_pytorch_tanh(gate_up[j]) * gate_up[inter + j];
            }
            linear(w.experts[hit.expert].down, act, down);
            for (std::size_t j = 0; j < hidden; ++j) {
                out[j] += down[j] * hit.weight;
            }
        }
        return;
    }

    // Flat CSR grouping avoids allocating one vector per expert.
    std::vector<std::size_t> offsets(num_experts + 1, 0);
    for (const std::int32_t expert : routing.experts) {
        ++offsets[static_cast<std::size_t>(expert) + 1];
    }
    for (std::size_t e = 0; e < num_experts; ++e) {
        offsets[e + 1] += offsets[e];
    }
    std::vector<std::size_t> cursor(offsets.begin(),
                                    offsets.begin() + static_cast<std::ptrdiff_t>(num_experts));
    std::vector<Assignment> grouped(tokens * top_k);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t k = 0; k < top_k; ++k) {
            const auto expert = static_cast<std::size_t>(routing.experts[t * top_k + k]);
            grouped[cursor[expert]++] = {t, routing.weights[t * top_k + k]};
        }
    }

    for (std::size_t e = 0; e < num_experts; ++e) {
        const std::size_t begin = offsets[e];
        const std::size_t end = offsets[e + 1];
        if (begin == end) {
            continue;
        }
        const std::size_t n = end - begin;
        batch_x.resize(n * hidden);
        for (std::size_t i = 0; i < n; ++i) {
            const float* src = x.data() + grouped[begin + i].token * hidden;
            std::copy_n(src, hidden, batch_x.data() + i * hidden);
        }

        gate_up.resize(n * 2 * inter);
        linear(w.experts[e].gate_up, batch_x, gate_up);

        act.resize(n * inter);
        for (std::size_t i = 0; i < n; ++i) {
            // Gemma4TextExperts chunks gate_up_proj along the last dimension: gate then up.
            const float* gate = gate_up.data() + i * 2 * inter;
            const float* up = gate + inter;
            float* dst = act.data() + i * inter;
            for (std::size_t j = 0; j < inter; ++j) {
                dst[j] = gelu_pytorch_tanh(gate[j]) * up[j];
            }
        }

        down.resize(n * hidden);
        linear(w.experts[e].down, act, down);

        for (std::size_t i = 0; i < n; ++i) {
            const float weight = grouped[begin + i].weight;
            const float* src = down.data() + i * hidden;
            float* dst = out.data() + grouped[begin + i].token * hidden;
            for (std::size_t j = 0; j < hidden; ++j) {
                dst[j] += src[j] * weight;
            }
        }
    }
}

} // namespace macinfer::gemma4
