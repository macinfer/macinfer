#include "model/inkling2/moe.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>

#include "model/inkling2/ops.hpp"

namespace macinfer::inkling2 {
namespace {

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

} // namespace

void linear(const ExpertMatrix& w, std::span<const float> x, std::span<float> y) {
    std::visit([&](const auto& matrix) { linear(matrix, x, y); }, w);
}

void moe(const Inkling2Config& config, const MoeWeights& w, std::span<const float> x,
         std::span<float> out, Routing* routing) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const auto inter = static_cast<std::size_t>(config.moe_intermediate_size);
    const auto num_experts = static_cast<std::size_t>(config.num_experts);
    const auto top_k = static_cast<std::size_t>(config.experts_per_token);
    const std::size_t tokens = x.size() / hidden;
    assert(out.size() == x.size() && w.experts.size() == num_experts);

    // The router runs in float32 in transformers too.
    std::vector<float> logits(tokens * num_experts);
    linear(w.router, num_experts, x, logits);
    std::vector<int> chosen(tokens * top_k);
    std::vector<float> weights(tokens * top_k);
    std::vector<std::size_t> order(num_experts);
    std::vector<float> scores(num_experts);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t e = 0; e < num_experts; ++e) {
            scores[e] = sigmoid(logits[t * num_experts + e]);
        }
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top_k),
                          order.end(), [&](std::size_t a, std::size_t b) {
                              const float sa = scores[a] + w.bias[a];
                              const float sb = scores[b] + w.bias[b];
                              return sa > sb || (sa == sb && a < b);
                          });
        float total = 0.0f;
        for (std::size_t k = 0; k < top_k; ++k) {
            total += scores[order[k]];
        }
        for (std::size_t k = 0; k < top_k; ++k) {
            chosen[t * top_k + k] = static_cast<int>(order[k]);
            weights[t * top_k + k] = scores[order[k]] / (total + 1e-20f) * config.route_scale;
        }
    }

    // The experts in the order of their numbers. Each one runs on all of its tokens.
    std::fill(out.begin(), out.end(), 0.0f);
    std::vector<float> input;
    std::vector<float> gate_up;
    std::vector<float> act;
    std::vector<float> down;
    std::vector<std::size_t> users;
    std::vector<float> user_weights;
    for (std::size_t e = 0; e < num_experts; ++e) {
        users.clear();
        user_weights.clear();
        for (std::size_t t = 0; t < tokens; ++t) {
            for (std::size_t k = 0; k < top_k; ++k) {
                if (chosen[t * top_k + k] == static_cast<int>(e)) {
                    users.push_back(t);
                    user_weights.push_back(weights[t * top_k + k]);
                }
            }
        }
        if (users.empty()) {
            continue;
        }
        const std::size_t n = users.size();
        input.resize(n * hidden);
        for (std::size_t i = 0; i < n; ++i) {
            std::copy_n(x.data() + users[i] * hidden, hidden, input.data() + i * hidden);
        }
        gate_up.resize(n * 2 * inter);
        linear(w.experts[e].gate_up, input, gate_up);
        act.resize(n * inter);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < inter; ++j) {
                const float gate = gate_up[i * 2 * inter + 2 * j];
                const float up = gate_up[i * 2 * inter + 2 * j + 1];
                act[i * inter + j] = softcap(gate, config.gate_softcap) * sigmoid(gate) *
                                     softcap(up, config.up_softcap);
            }
        }
        down.resize(n * hidden);
        linear(w.experts[e].down, act, down);
        for (std::size_t i = 0; i < n; ++i) {
            float* dst = out.data() + users[i] * hidden;
            for (std::size_t j = 0; j < hidden; ++j) {
                dst[j] += down[i * hidden + j] * user_weights[i];
            }
        }
    }

    if (routing != nullptr) {
        routing->experts = std::move(chosen);
        routing->weights = std::move(weights);
        routing->logits = std::move(logits);
    }
}

} // namespace macinfer::inkling2
