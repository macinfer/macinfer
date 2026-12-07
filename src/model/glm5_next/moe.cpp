// Dense MLP and Mixture of Experts for GLM-5.3-Flash on the CPU (model/glm5_next/layer.hpp;
// design doc: Models and weight formats). Ports Glm5NextTextMLP, Glm5NextTextTopkRouter,
// Glm5NextTextExperts, and Glm5NextTextMoE of transformers 5.26.0.
//
// Dense MLPs, shared experts, and routed experts all apply clamped SwiGLU (swiglu_limit = 10.0 in
// the release). The router computes sigmoid scores in float32, adds e_score_correction_bias for
// top-k group and expert selection, gathers the unbiased sigmoid scores, normalizes by
// sum + 1e-20 when norm_topk_prob is true, and multiplies by routed_scaling_factor.
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

#include "model/glm5_next/layer.hpp"

namespace macinfer::glm5_next {

std::vector<float> dense_mlp(const ExpertWeights& w, float swiglu_limit, std::span<const float> x) {
    std::vector<float> gate = linear(w.gate, x);
    const std::vector<float> up = linear(w.up, x);
    clamped_swiglu(gate, up, swiglu_limit);
    return linear(w.down, gate);
}

std::vector<float> moe(const MoeWeights& w, const Glm5NextConfig& config, std::span<const float> x,
                       std::vector<float>* router_logits, std::vector<std::int32_t>* experts) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const std::size_t tokens = x.size() / hidden;
    const auto count = static_cast<std::size_t>(config.num_experts);
    const auto top = static_cast<std::size_t>(config.experts_per_token);
    const auto groups = static_cast<std::size_t>(config.n_group);
    const auto top_groups = static_cast<std::size_t>(config.topk_group);
    const std::size_t per_group = count / groups;
    assert(x.size() == tokens * hidden);

    const std::vector<float> logits = linear(w.router, x);
    if (router_logits != nullptr) {
        *router_logits = logits;
    }
    if (experts != nullptr) {
        experts->clear();
    }

    std::vector<float> out = dense_mlp(w.shared_expert, config.swiglu_limit, x);

    std::vector<std::vector<std::size_t>> users(count);
    std::vector<std::vector<float>> weights(count);
    std::vector<float> scores(count);
    std::vector<float> choice(count);
    std::vector<std::size_t> order(count);

    for (std::size_t t = 0; t < tokens; ++t) {
        const float* row = logits.data() + t * count;
        for (std::size_t e = 0; e < count; ++e) {
            scores[e] = sigmoid(row[e]);
            choice[e] = scores[e] + w.router_bias[e];
        }

        // Group masking: keep the topk_group groups ranked by the sum of their top 2 scores.
        if (groups > 1 && top_groups < groups) {
            std::vector<float> group_score(groups, 0.0f);
            for (std::size_t g = 0; g < groups; ++g) {
                float first = -std::numeric_limits<float>::infinity();
                float second = -std::numeric_limits<float>::infinity();
                for (std::size_t i = 0; i < per_group; ++i) {
                    const float v = choice[g * per_group + i];
                    if (v > first) {
                        second = first;
                        first = v;
                    } else if (v > second) {
                        second = v;
                    }
                }
                group_score[g] = first + second;
            }
            std::vector<std::size_t> g_order(groups);
            std::iota(g_order.begin(), g_order.end(), 0);
            std::stable_sort(g_order.begin(), g_order.end(), [&](std::size_t a, std::size_t b) {
                return group_score[a] > group_score[b];
            });
            std::vector<bool> keep(groups, false);
            for (std::size_t i = 0; i < top_groups; ++i) {
                keep[g_order[i]] = true;
            }
            for (std::size_t g = 0; g < groups; ++g) {
                if (!keep[g]) {
                    for (std::size_t i = 0; i < per_group; ++i) {
                        choice[g * per_group + i] = -std::numeric_limits<float>::infinity();
                    }
                }
            }
        }

        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](std::size_t a, std::size_t b) { return choice[a] > choice[b]; });
        float denom = 0.0f;
        for (std::size_t i = 0; i < top; ++i) {
            denom += scores[order[i]];
        }
        denom += 1e-20f;
        for (std::size_t i = 0; i < top; ++i) {
            const std::size_t e = order[i];
            float weight = config.norm_topk_prob ? scores[e] / denom : scores[e];
            weight *= config.routed_scaling_factor;
            users[e].push_back(t);
            weights[e].push_back(weight);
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
        const std::vector<float> y =
            dense_mlp(w.experts.at(e), config.swiglu_limit, std::span<const float>(batch));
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

} // namespace macinfer::glm5_next
