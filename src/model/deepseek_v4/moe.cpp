#include "model/deepseek_v4/moe.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>

#include <dispatch/dispatch.h>

#include "core/file_io.hpp"

namespace macinfer::deepseek_v4 {
namespace {

// The SwiGLU block of Expert.forward. weights: one routing weight per token, or empty for
// the shared expert. x: [tokens][hidden]; y: [tokens][hidden].
template <class Matrix>
void run_expert(const Matrix& w1, const Matrix& w2, const Matrix& w3, std::span<const float> x,
                std::span<const float> weights, float limit, std::span<float> y) {
    const std::size_t tokens = x.size() / w1.cols;
    const std::size_t inter = w1.rows;
    std::vector<float> gate(tokens * inter);
    std::vector<float> up(tokens * inter);
    linear(w1, x, gate);
    linear(w3, x, up);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t i = 0; i < inter; ++i) {
            float g = gate[t * inter + i];
            float u = up[t * inter + i];
            if (limit > 0.0f) {
                u = std::clamp(u, -limit, limit);
                g = std::min(g, limit);
            }
            // F.silu computes x / (1 + exp(-x)).
            float h = g / (1.0f + std::exp(-g)) * u;
            if (!weights.empty()) {
                h = weights[t] * h;
            }
            gate[t * inter + i] = h;
        }
    }
    linear(w2, gate, y);
}

// softplus with torch's default threshold: above 20 it returns x.
float softplus(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

} // namespace

Result<MoeLayer> MoeLayer::create(const DeepseekV4Config& config, int layer,
                                  const MoeWeights& weights) {
    // A DSpark stage is a scored layer after the last one.
    if (layer < 0 || layer >= config.all_layers()) {
        return fail(ErrorCode::InvalidArgument, "layer {} is not in [0, {})", layer,
                    config.all_layers());
    }
    const auto experts = static_cast<std::size_t>(config.num_experts);
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const bool hash = config.hash_routed(layer);
    if (weights.gate.size() != experts * hidden || weights.experts.size() != experts) {
        return fail(ErrorCode::InvalidArgument,
                    "layer {}: the router or the experts have the "
                    "wrong size",
                    layer);
    }
    if (hash && weights.tid2eid.size() != static_cast<std::size_t>(config.vocab_size) *
                                              static_cast<std::size_t>(config.experts_per_token)) {
        return fail(ErrorCode::InvalidArgument, "layer {}: tid2eid has the wrong size", layer);
    }
    if (!hash && !weights.gate_bias.empty() && weights.gate_bias.size() != experts) {
        return fail(ErrorCode::InvalidArgument, "layer {}: the router bias has the wrong size",
                    layer);
    }
    return MoeLayer(config, hash, weights);
}

MoeLayer::MoeLayer(const DeepseekV4Config& config, bool hash, const MoeWeights& weights)
    : config_(&config), hash_(hash), weights_(weights) {}

Routing MoeLayer::route(std::span<const float> x, std::span<const std::int32_t> token_ids) const {
    const DeepseekV4Config& c = *config_;
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    const auto experts = static_cast<std::size_t>(c.num_experts);
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const std::size_t tokens = x.size() / hidden;

    std::vector<float> scores(tokens * experts);
    linear(weights_.gate, experts, x, scores);
    Routing routing;
    routing.experts.resize(tokens * k);
    routing.weights.resize(tokens * k);
    std::vector<float> biased(experts);
    std::vector<std::int32_t> order(experts);
    for (std::size_t t = 0; t < tokens; ++t) {
        auto row = std::span(scores).subspan(t * experts, experts);
        switch (c.score_function) {
        case ScoreFunction::Softmax: {
            const float best = *std::max_element(row.begin(), row.end());
            float sum = 0.0f;
            for (float& s : row) {
                s = std::exp(s - best);
                sum += s;
            }
            for (float& s : row) {
                s /= sum;
            }
            break;
        }
        case ScoreFunction::Sigmoid:
            for (float& s : row) {
                s = 1.0f / (1.0f + std::exp(-s));
            }
            break;
        case ScoreFunction::SqrtSoftplus:
            for (float& s : row) {
                s = std::sqrt(softplus(s));
            }
            break;
        }

        auto picked = std::span(routing.experts).subspan(t * k, k);
        if (hash_) {
            const auto id = static_cast<std::size_t>(token_ids[t]);
            for (std::size_t i = 0; i < k; ++i) {
                picked[i] = static_cast<std::int32_t>(weights_.tid2eid[id * k + i]);
            }
        } else {
            for (std::size_t e = 0; e < experts; ++e) {
                biased[e] = row[e] + (weights_.gate_bias.empty() ? 0.0f : weights_.gate_bias[e]);
            }
            // torch.topk: the highest first. Equal scores keep the lower expert first.
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k),
                              order.end(), [&](std::int32_t a, std::int32_t b) {
                                  const float sa = biased[static_cast<std::size_t>(a)];
                                  const float sb = biased[static_cast<std::size_t>(b)];
                                  return sa > sb || (sa == sb && a < b);
                              });
            std::copy_n(order.begin(), k, picked.begin());
        }

        auto weights = std::span(routing.weights).subspan(t * k, k);
        float sum = 0.0f;
        for (std::size_t i = 0; i < k; ++i) {
            weights[i] = row[static_cast<std::size_t>(picked[i])];
            sum += weights[i];
        }
        for (float& w : weights) {
            if (c.score_function != ScoreFunction::Softmax) {
                w /= sum;
            }
            w *= c.routed_scaling_factor;
        }
    }
    return routing;
}

void MoeLayer::forward(std::span<const float> x, std::span<const std::int32_t> token_ids,
                       std::span<float> out) {
    const DeepseekV4Config& c = *config_;
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const std::size_t tokens = x.size() / hidden;
    assert(out.size() == x.size() && token_ids.size() == tokens);
    routing_ = route(x, token_ids);

    // The experts of this pass, announced to a mapped checkpoint before the first one
    // runs, so the OS reads them while the others compute.
    std::vector<bool> used(weights_.experts.size(), false);
    for (const std::int32_t e : routing_.experts) {
        used[static_cast<std::size_t>(e)] = true;
    }
    for (std::size_t e = 0; e < used.size(); ++e) {
        if (used[e]) {
            const RoutedExpertWeights& w = weights_.experts[e];
            for (const Fp4Matrix* m : {&w.w1, &w.w2, &w.w3}) {
                advise_will_need(std::as_bytes(m->codes));
                advise_will_need(std::as_bytes(m->scales));
            }
        }
    }

    // Each routed expert runs once on the tokens that picked it.
    struct ExpertWork {
        const RoutedExpertWeights* weights = nullptr;
        std::vector<std::size_t> rows; // the tokens that picked the expert
        std::vector<float> ws;         // their routing weights
        std::vector<float> ys;         // the expert's output for each of them
    };
    std::vector<ExpertWork> work;
    for (std::size_t e = 0; e < weights_.experts.size(); ++e) {
        ExpertWork item{.weights = &weights_.experts[e]};
        for (std::size_t t = 0; t < tokens; ++t) {
            for (std::size_t i = 0; i < k; ++i) {
                if (routing_.experts[t * k + i] == static_cast<std::int32_t>(e)) {
                    item.rows.push_back(t);
                    item.ws.push_back(routing_.weights[t * k + i]);
                }
            }
        }
        if (!item.rows.empty()) {
            work.push_back(std::move(item));
        }
    }

    // The experts do not depend on each other, so they run on all CPU cores. Each one writes
    // its own output, and the sums below go in expert order, as MoE.forward adds them. So
    // the result does not depend on the number of cores.
    struct Context {
        std::vector<ExpertWork>* work;
        std::span<const float> x;
        std::size_t hidden;
        float limit;
    } context{&work, x, hidden, c.swiglu_limit};
    dispatch_queue_t cores = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(work.size(), cores, &context, [](void* raw, std::size_t n) {
        const auto& ctx = *static_cast<const Context*>(raw);
        ExpertWork& item = (*ctx.work)[n];
        std::vector<float> xs(item.rows.size() * ctx.hidden);
        for (std::size_t r = 0; r < item.rows.size(); ++r) {
            std::copy_n(ctx.x.begin() + static_cast<std::ptrdiff_t>(item.rows[r] * ctx.hidden),
                        ctx.hidden, xs.begin() + static_cast<std::ptrdiff_t>(r * ctx.hidden));
        }
        item.ys.resize(xs.size());
        const RoutedExpertWeights& w = *item.weights;
        run_expert(w.w1, w.w2, w.w3, xs, item.ws, ctx.limit, item.ys);
    });

    std::fill(out.begin(), out.end(), 0.0f);
    for (const ExpertWork& item : work) {
        for (std::size_t r = 0; r < item.rows.size(); ++r) {
            for (std::size_t i = 0; i < hidden; ++i) {
                out[item.rows[r] * hidden + i] += item.ys[r * hidden + i];
            }
        }
    }

    std::vector<float> ys(tokens * hidden);
    const SharedExpertWeights& s = weights_.shared;
    run_expert(s.w1, s.w2, s.w3, x, {}, c.swiglu_limit, ys);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] += ys[i];
    }
}

} // namespace macinfer::deepseek_v4
