#include "model/gpt_oss/weights.hpp"

#include <format>

namespace macinfer::gpt_oss {

Result<GptOssWeights> bind_weights(const WeightStore& store, const GptOssConfig& config) {
    const std::int64_t hidden = config.hidden_size;
    const std::int64_t q_dim = config.q_dim();
    const std::int64_t kv_dim = config.kv_dim();
    const std::int64_t experts = config.num_experts;
    const std::int64_t vocab = config.vocab_size;

    GptOssWeights weights;
    // One lookup with its error, so each line below stays short.
    auto get = [&](const std::string& name, const std::vector<std::int64_t>& shape,
                   const WeightTensor*& out) -> Status {
        auto tensor = store.require(name, DType::BF16, shape);
        if (!tensor) {
            return forward_error(tensor);
        }
        out = *tensor;
        return {};
    };

    Status status = get("model.embed_tokens.weight", {vocab, hidden}, weights.embedding);
    if (status) {
        status = get("model.norm.weight", {hidden}, weights.final_norm);
    }
    if (status) {
        status = get("lm_head.weight", {vocab, hidden}, weights.lm_head);
    }
    if (!status) {
        return forward_error(status);
    }

    for (int l = 0; l < config.num_layers; ++l) {
        LayerWeights layer;
        auto name = [l](const char* suffix) { return layer_tensor(l, suffix); };
        const struct {
            std::string name;
            std::vector<std::int64_t> shape;
            const WeightTensor** out;
        } wanted[] = {
            {name("input_layernorm.weight"), {hidden}, &layer.input_norm},
            {name("post_attention_layernorm.weight"), {hidden}, &layer.post_attention_norm},
            {name("self_attn.q_proj.weight"), {q_dim, hidden}, &layer.q_weight},
            {name("self_attn.q_proj.bias"), {q_dim}, &layer.q_bias},
            {name("self_attn.k_proj.weight"), {kv_dim, hidden}, &layer.k_weight},
            {name("self_attn.k_proj.bias"), {kv_dim}, &layer.k_bias},
            {name("self_attn.v_proj.weight"), {kv_dim, hidden}, &layer.v_weight},
            {name("self_attn.v_proj.bias"), {kv_dim}, &layer.v_bias},
            {name("self_attn.o_proj.weight"), {hidden, q_dim}, &layer.o_weight},
            {name("self_attn.o_proj.bias"), {hidden}, &layer.o_bias},
            {name("self_attn.sinks"), {config.num_heads}, &layer.sinks},
            {name("mlp.router.weight"), {experts, hidden}, &layer.router_weight},
            {name("mlp.router.bias"), {experts}, &layer.router_bias},
        };
        for (const auto& w : wanted) {
            if (auto bound = get(w.name, w.shape, *w.out); !bound) {
                return forward_error(bound);
            }
        }
        weights.layers.push_back(layer);
    }
    return weights;
}

Result<DecodeByteBudget> decode_byte_budget(
    const GptOssConfig& config,
    const std::function<std::optional<std::uint64_t>(std::string_view)>& tensor_bytes) {
    DecodeByteBudget budget;
    auto add = [&](const std::string& name, std::uint64_t& into, std::uint64_t divisor,
                   std::uint64_t multiplier) -> Status {
        const auto bytes = tensor_bytes(name);
        if (!bytes) {
            return fail(ErrorCode::NotFound, "tensor {} is missing", name);
        }
        into += *bytes / divisor * multiplier;
        return {};
    };

    const auto experts = static_cast<std::uint64_t>(config.num_experts);
    const auto active = static_cast<std::uint64_t>(config.experts_per_token);
    for (int l = 0; l < config.num_layers; ++l) {
        for (const char* part : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
            for (const char* kind : {"weight", "bias"}) {
                const auto name = layer_tensor(l, std::format("self_attn.{}.{}", part, kind));
                if (auto ok = add(name, budget.attention, 1, 1); !ok) {
                    return forward_error(ok);
                }
            }
        }
        if (auto ok = add(layer_tensor(l, "self_attn.sinks"), budget.attention, 1, 1); !ok) {
            return forward_error(ok);
        }
        for (const char* suffix : {"mlp.router.weight", "mlp.router.bias"}) {
            if (auto ok = add(layer_tensor(l, suffix), budget.routers, 1, 1); !ok) {
                return forward_error(ok);
            }
        }
        for (const char* suffix : {"input_layernorm.weight", "post_attention_layernorm.weight"}) {
            if (auto ok = add(layer_tensor(l, suffix), budget.norms, 1, 1); !ok) {
                return forward_error(ok);
            }
        }
        // Each expert tensor holds all experts; a token reads `active` of them.
        for (const auto& part : expert_part_names()) {
            const auto name = layer_tensor(l, "mlp.experts." + part);
            if (auto ok = add(name, budget.experts, experts, active); !ok) {
                return forward_error(ok);
            }
        }
    }
    if (auto ok = add("model.norm.weight", budget.norms, 1, 1); !ok) {
        return forward_error(ok);
    }
    if (auto ok = add("lm_head.weight", budget.lm_head, 1, 1); !ok) {
        return forward_error(ok);
    }
    // One token reads one row of the embedding table.
    if (auto ok = add("model.embed_tokens.weight", budget.embedding_row,
                      static_cast<std::uint64_t>(config.vocab_size), 1);
        !ok) {
        return forward_error(ok);
    }
    return budget;
}

} // namespace macinfer::gpt_oss
