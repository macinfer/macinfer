#include "model/gpt_oss/plan.hpp"

#include <format>

namespace macinfer::gpt_oss {

std::string_view op_name(Op op) {
    switch (op) {
    case Op::Embed:
        return "embed";
    case Op::RmsNorm:
        return "rms_norm";
    case Op::Linear:
        return "linear";
    case Op::Rope:
        return "rope";
    case Op::KvWrite:
        return "kv_write";
    case Op::Attention:
        return "attention";
    case Op::Add:
        return "add";
    case Op::Router:
        return "router";
    case Op::RouterGuess:
        return "router_guess";
    case Op::ExpertGateUp:
        return "expert_gate_up";
    case Op::SwiGlu:
        return "swiglu";
    case Op::ExpertDown:
        return "expert_down";
    }
    return "?";
}

namespace {

// Builds the steps in order. Each add_* call appends the steps of one block to the
// current segment.
class Builder {
public:
    Builder(const GptOssConfig& config, const TensorBytes& tensor_bytes)
        : config_(config), tensor_bytes_(tensor_bytes) {
        plan_.segments.emplace_back();
    }

    Status add_embedding() {
        // One token reads one row of the table: the table's bytes divided by the vocabulary.
        return add({.op = Op::Embed,
                    .label = "embedding",
                    .weights = {"model.embed_tokens.weight"},
                    .inputs = {"token"},
                    .outputs = {"residual"}},
                   static_cast<std::uint64_t>(config_.vocab_size), 1);
    }

    Status add_attention_block(int l) {
        const auto t = [l](std::string_view suffix) { return layer_tensor(l, suffix); };
        const auto layer = [l](std::string_view what) {
            return std::format("layer {} {}", l, what);
        };
        const std::string kv = std::format("kv.{}", l);
        const std::int64_t window =
            config_.sliding_layers[static_cast<std::size_t>(l)] ? config_.sliding_window : 0;
        const std::vector<Step> steps{
            {.op = Op::RmsNorm,
             .layer = l,
             .label = layer("input norm"),
             .weights = {t("input_layernorm.weight")},
             .inputs = {"residual"},
             .outputs = {"normed"}},
            {.op = Op::Linear,
             .layer = l,
             .label = layer("q_proj"),
             .weights = {t("self_attn.q_proj.weight"), t("self_attn.q_proj.bias")},
             .inputs = {"normed"},
             .outputs = {"q"}},
            {.op = Op::Linear,
             .layer = l,
             .label = layer("k_proj"),
             .weights = {t("self_attn.k_proj.weight"), t("self_attn.k_proj.bias")},
             .inputs = {"normed"},
             .outputs = {"k"}},
            {.op = Op::Linear,
             .layer = l,
             .label = layer("v_proj"),
             .weights = {t("self_attn.v_proj.weight"), t("self_attn.v_proj.bias")},
             .inputs = {"normed"},
             .outputs = {"v"}},
            {.op = Op::Rope,
             .layer = l,
             .label = layer("rope"),
             .inputs = {"q", "k", "position"},
             .outputs = {"q", "k"}},
            {.op = Op::KvWrite,
             .layer = l,
             .label = layer("kv write"),
             .inputs = {"k", "v", "position"},
             .outputs = {kv}},
            {.op = Op::Attention,
             .layer = l,
             .label = layer(window > 0 ? "attention, window" : "attention, full"),
             .weights = {t("self_attn.sinks")},
             .inputs = {"q", kv, "position"},
             .outputs = {"attention"},
             .window = window},
            {.op = Op::Linear,
             .layer = l,
             .label = layer("o_proj"),
             .weights = {t("self_attn.o_proj.weight"), t("self_attn.o_proj.bias")},
             .inputs = {"attention"},
             .outputs = {"projected"}},
            {.op = Op::Add,
             .layer = l,
             .label = layer("residual + attention"),
             .inputs = {"residual", "projected"},
             .outputs = {"residual"}},
            {.op = Op::RmsNorm,
             .layer = l,
             .label = layer("post-attention norm"),
             .weights = {t("post_attention_layernorm.weight")},
             .inputs = {"residual"},
             .outputs = {"normed"}},
            {.op = Op::Router,
             .layer = l,
             .label = layer("router"),
             .weights = {t("mlp.router.weight"), t("mlp.router.bias")},
             .inputs = {"normed"},
             .outputs = {"router_logits", "expert_ids", "expert_weights"}},
        };
        for (const auto& step : steps) {
            if (auto ok = add(step, 1, 1); !ok) {
                return ok;
            }
        }
        return {};
    }

    // The router of layer `next` on the hidden state of the layer before it. Its scores
    // only choose which experts to read ahead; the real choice comes from Router.
    Status add_router_guess(int next) {
        return add({.op = Op::RouterGuess,
                    .layer = next - 1,
                    .label = std::format("layer {} router guess for layer {}", next - 1, next),
                    .weights = {layer_tensor(next, "mlp.router.weight"),
                                layer_tensor(next, "mlp.router.bias")},
                    .inputs = {"normed"},
                    .outputs = {"guess_logits"}},
                   1, 1);
    }

    void end_segment(Handoff handoff, int layer) {
        plan_.segments.back().handoff = handoff;
        plan_.segments.back().handoff_layer = layer;
        plan_.segments.emplace_back();
    }

    Status add_expert_block(int l) {
        // Each tensor holds all experts; a token reads experts_per_token of them.
        const auto experts = static_cast<std::uint64_t>(config_.num_experts);
        const auto active = static_cast<std::uint64_t>(config_.experts_per_token);
        const auto t = [l](std::string_view part) {
            return layer_tensor(l, "mlp.experts." + std::string(part));
        };
        if (auto ok = add({.op = Op::ExpertGateUp,
                           .layer = l,
                           .label = std::format("layer {} experts gate_up", l),
                           .weights = {t("gate_up_proj_blocks"), t("gate_up_proj_scales"),
                                       t("gate_up_proj_bias")},
                           .inputs = {"normed", "expert_slots"},
                           .outputs = {"expert_gate_up"}},
                          experts, active);
            !ok) {
            return ok;
        }
        if (auto ok = add({.op = Op::SwiGlu,
                           .layer = l,
                           .label = std::format("layer {} experts swiglu", l),
                           .inputs = {"expert_gate_up"},
                           .outputs = {"expert_act"}},
                          1, 1);
            !ok) {
            return ok;
        }
        if (auto ok =
                add({.op = Op::ExpertDown,
                     .layer = l,
                     .label = std::format("layer {} experts down", l),
                     .weights = {t("down_proj_blocks"), t("down_proj_scales"), t("down_proj_bias")},
                     .inputs = {"expert_act", "expert_weights", "expert_slots"},
                     .outputs = {"moe_out"}},
                    experts, active);
            !ok) {
            return ok;
        }
        return add({.op = Op::Add,
                    .layer = l,
                    .label = std::format("layer {} residual + experts", l),
                    .inputs = {"residual", "moe_out"},
                    .outputs = {"residual"}},
                   1, 1);
    }

    Status add_output() {
        if (auto ok = add({.op = Op::RmsNorm,
                           .label = "final norm",
                           .weights = {"model.norm.weight"},
                           .inputs = {"residual"},
                           .outputs = {"normed"}},
                          1, 1);
            !ok) {
            return ok;
        }
        return add({.op = Op::Linear,
                    .label = "lm_head",
                    .weights = {"lm_head.weight"},
                    .inputs = {"normed"},
                    .outputs = {"logits"}},
                   1, 1);
    }

    ForwardPlan finish() {
        plan_.segments.pop_back(); // end_segment() always opens one more
        const auto h = static_cast<std::int64_t>(config_.hidden_size);
        const auto k = static_cast<std::int64_t>(config_.experts_per_token);
        const auto e = static_cast<std::int64_t>(config_.num_experts);
        const auto i = static_cast<std::int64_t>(config_.intermediate_size);
        plan_.activations = {
            {"token", DType::I32, 1},
            {"position", DType::I32, 1},
            {"residual", DType::F32, h},
            {"normed", DType::F32, h},
            {"q", DType::F32, config_.q_dim()},
            {"k", DType::F32, config_.kv_dim()},
            {"v", DType::F32, config_.kv_dim()},
            {"attention", DType::F32, config_.q_dim()},
            {"projected", DType::F32, h},
            {"router_logits", DType::F32, e},
            {"guess_logits", DType::F32, e},
            {"expert_ids", DType::I32, k},
            {"expert_weights", DType::F32, k},
            {"expert_slots", DType::U64, k}, // GPU addresses of the chosen slots
            {"expert_gate_up", DType::F32, k * 2 * i},
            {"expert_act", DType::F32, k * i},
            {"moe_out", DType::F32, h},
            {"logits", DType::F32, config_.vocab_size, false},
        };
        return std::move(plan_);
    }

private:
    // Appends a step; its weight bytes are the sum of its tensors, each divided by
    // `divisor` and multiplied by `multiplier`, as in decode_byte_budget().
    Status add(Step step, std::uint64_t divisor, std::uint64_t multiplier) {
        for (const auto& name : step.weights) {
            const auto bytes = tensor_bytes_(name);
            if (!bytes) {
                return fail(ErrorCode::NotFound, "{}: tensor {} is missing", step.label, name);
            }
            step.weight_bytes += *bytes / divisor * multiplier;
        }
        plan_.segments.back().steps.push_back(std::move(step));
        return {};
    }

    const GptOssConfig& config_;
    const TensorBytes& tensor_bytes_;
    ForwardPlan plan_;
};

} // namespace

std::size_t ForwardPlan::step_count() const {
    std::size_t count = 0;
    for (const auto& segment : segments) {
        count += segment.steps.size();
    }
    return count;
}

std::uint64_t ForwardPlan::weight_bytes_per_token() const {
    std::uint64_t total = 0;
    for (const auto& segment : segments) {
        for (const auto& step : segment.steps) {
            total += step.weight_bytes;
        }
    }
    return total;
}

std::uint64_t ForwardPlan::workspace_bytes(std::int64_t tokens) const {
    std::uint64_t total = 0;
    for (const auto& activation : activations) {
        const std::int64_t count =
            activation.per_token ? activation.elements * tokens : activation.elements;
        total += static_cast<std::uint64_t>(count) * dtype_bits(activation.dtype) / 8;
    }
    return total;
}

Result<ForwardPlan> decode_plan(const GptOssConfig& config, const TensorBytes& tensor_bytes,
                                const PlanOptions& options) {
    if (config.num_layers <= 0 ||
        static_cast<int>(config.sliding_layers.size()) != config.num_layers) {
        return fail(ErrorCode::InvalidArgument, "the config has {} layers and {} layer types",
                    config.num_layers, config.sliding_layers.size());
    }
    Builder builder(config, tensor_bytes);
    if (auto ok = builder.add_embedding(); !ok) {
        return forward_error(ok);
    }
    for (int l = 0; l < config.num_layers; ++l) {
        if (l > 0) {
            if (auto ok = builder.add_expert_block(l - 1); !ok) {
                return forward_error(ok);
            }
        }
        if (auto ok = builder.add_attention_block(l); !ok) {
            return forward_error(ok);
        }
        if (options.prefetch_guess && l + 1 < config.num_layers) {
            if (auto ok = builder.add_router_guess(l + 1); !ok) {
                return forward_error(ok);
            }
        }
        builder.end_segment(Handoff::RouterChoice, l);
    }
    if (auto ok = builder.add_expert_block(config.num_layers - 1); !ok) {
        return forward_error(ok);
    }
    if (auto ok = builder.add_output(); !ok) {
        return forward_error(ok);
    }
    builder.end_segment(Handoff::Logits, -1);
    return builder.finish();
}

std::vector<KvLayerSpec> kv_layers(const GptOssConfig& config) {
    std::vector<KvLayerSpec> layers;
    layers.reserve(config.sliding_layers.size());
    for (const bool sliding : config.sliding_layers) {
        layers.push_back({.kv_heads = config.num_kv_heads,
                          .head_dim = config.head_dim,
                          .window = sliding ? config.sliding_window : 0});
    }
    return layers;
}

} // namespace macinfer::gpt_oss
