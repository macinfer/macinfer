// The mixture of experts of Qwen 4 on the CPU (model/qwen4/layer.hpp; design doc: Models and weight
// formats). Milestone 11 ports Qwen4MoeTextSparseMoeBlock of transformers 5.26.0.
//
// The router gives a softmax over all experts. A token runs its experts_per_token best
// experts, with their probabilities as weights; with norm_topk_prob, the weights sum to 1.
// An expert computes down(silu(gate x) * up x). The shared expert runs for every token, and
// its output is multiplied by sigmoid(shared_expert_gate . x).
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numeric>

#include "model/qwen4/layer.hpp"

namespace macinfer::qwen4 {
namespace {

// down(silu(gate x) * up x) for x [tokens][hidden].
template <class Matrix>
std::vector<float> expert(const Matrix& gate, const Matrix& up, const Matrix& down,
                          std::span<const float> x) {
    auto g = linear(gate, x);
    const auto u = linear(up, x);
    for (std::size_t i = 0; i < g.size(); ++i) {
        g[i] = silu(g[i]) * u[i];
    }
    return linear(down, g);
}

} // namespace

std::vector<float> moe(const MoeWeights& w, const Qwen4Config& config, std::span<const float> x,
                       std::vector<float>* router_logits, std::vector<std::int32_t>* experts) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const std::size_t tokens = x.size() / hidden;
    const auto count = static_cast<std::size_t>(config.num_experts);
    const auto top = static_cast<std::size_t>(config.experts_per_token);
    const auto logits = linear(w.router, x);
    if (router_logits != nullptr) {
        *router_logits = logits;
    }
    if (experts != nullptr) {
        experts->clear();
    }

    std::vector<float> out = expert(w.shared_gate, w.shared_up, w.shared_down, x);
    const auto shared_gate = linear(w.shared_expert_gate, x);
    for (std::size_t t = 0; t < tokens; ++t) {
        const float gate = sigmoid(shared_gate[t]);
        for (std::size_t j = 0; j < hidden; ++j) {
            out[t * hidden + j] *= gate;
        }
    }

    // The routing of every token first, then each expert once for all of its tokens: an
    // expert's matrices are decoded once per call, not once per token.
    std::vector<std::vector<std::size_t>> users(count); // the tokens of each expert
    std::vector<std::vector<float>> weights(count);     // their router weights
    for (std::size_t t = 0; t < tokens; ++t) {
        const float* row = logits.data() + t * count;
        const float peak = *std::max_element(row, row + count);
        std::vector<float> probs(count);
        float sum = 0.0f;
        for (std::size_t e = 0; e < count; ++e) {
            probs[e] = std::exp(row[e] - peak);
            sum += probs[e];
        }
        for (float& p : probs) {
            p /= sum;
        }
        std::vector<std::size_t> order(count);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](std::size_t a, std::size_t b) { return probs[a] > probs[b]; });
        float chosen = 0.0f;
        for (std::size_t i = 0; i < top; ++i) {
            chosen += probs[order[i]];
        }
        for (std::size_t i = 0; i < top; ++i) {
            const std::size_t e = order[i];
            users[e].push_back(t);
            weights[e].push_back(config.norm_topk_prob ? probs[e] / chosen : probs[e]);
            if (experts != nullptr) {
                experts->push_back(static_cast<std::int32_t>(e));
            }
        }
    }
    std::vector<float> batch;
    for (std::size_t e = 0; e < count; ++e) {
        if (users[e].empty()) {
            continue;
        }
        batch.resize(users[e].size() * hidden);
        for (std::size_t i = 0; i < users[e].size(); ++i) {
            std::copy_n(x.data() + users[e][i] * hidden, hidden, batch.data() + i * hidden);
        }
        const ExpertWeights& ew = w.experts.at(e);
        const auto y = expert(ew.gate, ew.up, ew.down, std::span<const float>(batch));
        for (std::size_t i = 0; i < users[e].size(); ++i) {
            const float weight = weights[e][i];
            float* dst = out.data() + users[e][i] * hidden;
            for (std::size_t j = 0; j < hidden; ++j) {
                dst[j] += weight * y[i * hidden + j];
            }
        }
    }
    return out;
}

} // namespace macinfer::qwen4
