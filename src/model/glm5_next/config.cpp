// Reads the GLM-5.3-Flash configuration from config.json (model/glm5_next/config.hpp; design doc:
// Models and weight formats).
#include "model/glm5_next/config.hpp"

#include <cassert>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>

namespace macinfer::glm5_next {
namespace {

using Json = nlohmann::json;

Result<int> require_int(const Json& obj, const char* key, int min_value) {
    if (!obj.contains(key) || !obj[key].is_number_integer()) {
        return fail(ErrorCode::Format, "config.json: missing integer {}", key);
    }
    const int value = obj[key].get<int>();
    if (value < min_value) {
        return fail(ErrorCode::Format, "config.json: {} must be at least {}", key, min_value);
    }
    return value;
}

int optional_int(const Json& obj, const char* key, int fallback) {
    if (!obj.contains(key) || !obj[key].is_number_integer()) {
        return fallback;
    }
    return obj[key].get<int>();
}

float optional_float(const Json& obj, const char* key, float fallback) {
    if (!obj.contains(key) || !obj[key].is_number()) {
        return fallback;
    }
    return obj[key].get<float>();
}

bool optional_bool(const Json& obj, const char* key, bool fallback) {
    if (!obj.contains(key) || !obj[key].is_boolean()) {
        return fallback;
    }
    return obj[key].get<bool>();
}

} // namespace

AttentionKind Glm5NextConfig::attention_kind(int layer) const {
    assert(layer >= 0 && static_cast<std::size_t>(layer) < attention_kinds.size());
    return attention_kinds[static_cast<std::size_t>(layer)];
}

MlpKind Glm5NextConfig::mlp_kind(int layer) const {
    assert(layer >= 0 && static_cast<std::size_t>(layer) < mlp_kinds.size());
    return mlp_kinds[static_cast<std::size_t>(layer)];
}

Result<Glm5NextConfig> Glm5NextConfig::parse(std::string_view text) {
    const Json root = Json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (root.is_discarded() || !root.is_object()) {
        return fail(ErrorCode::Format, "config.json is not a JSON object");
    }
    const Json& cfg = root.contains("text_config") && root["text_config"].is_object()
                          ? root["text_config"]
                          : root;

    Glm5NextConfig out;
    auto hidden = require_int(cfg, "hidden_size", 1);
    auto layers = require_int(cfg, "num_hidden_layers", 1);
    auto vocab = require_int(cfg, "vocab_size", 1);
    auto max_pos = require_int(cfg, "max_position_embeddings", 1);
    auto inter = require_int(cfg, "intermediate_size", 1);
    auto moe_inter = require_int(cfg, "moe_intermediate_size", 1);
    auto heads = require_int(cfg, "num_attention_heads", 1);
    auto q_lora = require_int(cfg, "q_lora_rank", 1);
    auto kv_lora = require_int(cfg, "kv_lora_rank", 1);
    auto qk_nope = require_int(cfg, "qk_nope_head_dim", 1);
    auto v_dim = require_int(cfg, "v_head_dim", 1);
    auto idx_heads = require_int(cfg, "index_n_heads", 1);
    auto idx_dim = require_int(cfg, "index_head_dim", 1);
    auto idx_topk = require_int(cfg, "index_topk", 1);
    auto experts = require_int(cfg, "n_routed_experts", 1);
    auto topk = require_int(cfg, "num_experts_per_tok", 1);
    if (!hidden || !layers || !vocab || !max_pos || !inter || !moe_inter || !heads || !q_lora ||
        !kv_lora || !qk_nope || !v_dim || !idx_heads || !idx_dim || !idx_topk || !experts ||
        !topk) {
        for (const auto* err :
             {&hidden, &layers, &vocab, &max_pos, &inter, &moe_inter, &heads, &q_lora, &kv_lora,
              &qk_nope, &v_dim, &idx_heads, &idx_dim, &idx_topk, &experts, &topk}) {
            if (!*err) {
                return forward_error(*err);
            }
        }
    }

    out.hidden_size = *hidden;
    out.num_layers = *layers;
    out.vocab_size = *vocab;
    out.max_position_embeddings = *max_pos;
    out.intermediate_size = *inter;
    out.moe_intermediate_size = *moe_inter;
    out.rms_norm_eps = optional_float(cfg, "rms_norm_eps", 1e-5f);
    out.swiglu_limit = optional_float(cfg, "swiglu_limit", 10.0f);

    out.hc_mult = optional_int(cfg, "hc_mult", 4);
    out.hc_sinkhorn_iters = optional_int(cfg, "hc_sinkhorn_iters", 20);
    out.hc_eps = optional_float(cfg, "hc_eps", 1e-6f);
    if (out.hc_mult < 1 || out.hc_sinkhorn_iters < 1) {
        return fail(ErrorCode::Format, "config.json: hc_mult and hc_sinkhorn_iters must be >= 1");
    }

    out.num_heads = *heads;
    out.num_kv_heads = optional_int(cfg, "num_key_value_heads", out.num_heads);
    if (out.num_kv_heads != out.num_heads) {
        return fail(ErrorCode::Format, "config.json: num_key_value_heads must match num_heads");
    }
    out.q_lora_rank = *q_lora;
    out.kv_lora_rank = *kv_lora;
    out.qk_nope_head_dim = *qk_nope;
    out.qk_rope_head_dim = optional_int(cfg, "qk_rope_head_dim", 0);
    if (out.qk_rope_head_dim != 0) {
        return fail(ErrorCode::Unsupported,
                    "config.json: glm5_next expects NoPE (qk_rope_head_dim == 0)");
    }
    out.v_head_dim = *v_dim;

    out.index_heads = *idx_heads;
    out.index_head_dim = *idx_dim;
    out.index_kpool = optional_int(cfg, "index_kpool", 4);
    out.index_topk = *idx_topk;
    out.index_kpool_always_select_tail = optional_bool(cfg, "index_kpool_always_select_tail", true);
    if (out.index_kpool < 1 || out.index_topk % out.index_kpool != 0) {
        return fail(ErrorCode::Format, "config.json: index_topk must be a multiple of index_kpool");
    }
    // The CPU and GPU indexers always score one pooled key per group of index_kpool tokens.
    // Per-token keys are another computation, so a config that turns pooling off must fail.
    if (!optional_bool(cfg, "index_kpool_compress", true)) {
        return fail(ErrorCode::Unsupported,
                    "config.json: glm5_next expects pooled indexer keys (index_kpool_compress)");
    }

    out.num_experts = *experts;
    out.num_shared_experts = optional_int(cfg, "n_shared_experts", 1);
    out.experts_per_token = *topk;
    out.n_group = optional_int(cfg, "n_group", 1);
    out.topk_group = optional_int(cfg, "topk_group", 1);
    out.norm_topk_prob = optional_bool(cfg, "norm_topk_prob", true);
    out.routed_scaling_factor = optional_float(cfg, "routed_scaling_factor", 2.5f);
    out.mtp_layers = optional_int(cfg, "num_nextn_predict_layers", 0);
    if (out.n_group < 1 || out.num_experts % out.n_group != 0 || out.topk_group < 1 ||
        out.topk_group > out.n_group || out.experts_per_token > out.num_experts) {
        return fail(ErrorCode::Format, "config.json: invalid MoE router group configuration");
    }

    // KDA fields live under linear_attn_config in the release, or flat in a text config.
    if (cfg.contains("linear_attn_config") && cfg["linear_attn_config"].is_object()) {
        const Json& lin = cfg["linear_attn_config"];
        out.linear_num_heads = optional_int(lin, "num_heads", 64);
        out.linear_head_dim = optional_int(lin, "head_dim", 128);
        out.linear_conv_kernel = optional_int(lin, "short_conv_kernel_size", 4);
        if (lin.contains("gate_lower_bound") && lin["gate_lower_bound"].is_number()) {
            out.linear_lower_bound = lin["gate_lower_bound"].get<float>();
        } else if (optional_bool(lin, "safe_gate", true)) {
            out.linear_lower_bound = -5.0f;
        }
    } else {
        out.linear_num_heads = optional_int(cfg, "linear_num_heads", 64);
        out.linear_head_dim = optional_int(cfg, "linear_head_dim", 128);
        out.linear_conv_kernel = optional_int(cfg, "linear_conv_kernel_dim", 4);
        if (cfg.contains("linear_lower_bound") && cfg["linear_lower_bound"].is_number()) {
            out.linear_lower_bound = cfg["linear_lower_bound"].get<float>();
        } else if (!cfg.contains("linear_lower_bound")) {
            out.linear_lower_bound = -5.0f;
        }
    }
    if (out.linear_num_heads < 1 || out.linear_head_dim < 1 || out.linear_conv_kernel < 1) {
        return fail(ErrorCode::Format, "config.json: invalid KDA linear attention dimensions");
    }

    // Attention schedule: release uses "deepseek_sparse_attention", transformers uses
    // "indexed_attention".
    if (cfg.contains("layer_types") && cfg["layer_types"].is_array()) {
        const Json& types = cfg["layer_types"];
        if (static_cast<int>(types.size()) != out.num_layers) {
            return fail(ErrorCode::Format, "config.json: layer_types length must match num_layers");
        }
        for (const Json& entry : types) {
            if (!entry.is_string()) {
                return fail(ErrorCode::Format, "config.json: layer_types entries must be strings");
            }
            const std::string kind = entry.get<std::string>();
            if (kind == "linear_attention") {
                out.attention_kinds.push_back(AttentionKind::Kda);
            } else if (kind == "deepseek_sparse_attention" || kind == "indexed_attention" ||
                       kind == "full_attention") {
                out.attention_kinds.push_back(AttentionKind::Dsa);
            } else {
                return fail(ErrorCode::Format, "config.json: unknown layer_type {}", kind);
            }
        }
    } else {
        for (int i = 0; i < out.num_layers; ++i) {
            out.attention_kinds.push_back(i % 4 == 3 ? AttentionKind::Dsa : AttentionKind::Kda);
        }
    }

    // Feed-forward schedule: dense for the first_k_dense_replace layers, sparse elsewhere.
    if (cfg.contains("mlp_layer_types") && cfg["mlp_layer_types"].is_array()) {
        const Json& types = cfg["mlp_layer_types"];
        if (static_cast<int>(types.size()) != out.num_layers) {
            return fail(ErrorCode::Format,
                        "config.json: mlp_layer_types length must match num_layers");
        }
        for (const Json& entry : types) {
            if (!entry.is_string()) {
                return fail(ErrorCode::Format,
                            "config.json: mlp_layer_types entries must be strings");
            }
            const std::string kind = entry.get<std::string>();
            if (kind == "dense") {
                out.mlp_kinds.push_back(MlpKind::Dense);
            } else if (kind == "sparse") {
                out.mlp_kinds.push_back(MlpKind::Sparse);
            } else {
                return fail(ErrorCode::Format, "config.json: unknown mlp_layer_type {}", kind);
            }
        }
    } else {
        const int dense = optional_int(cfg, "first_k_dense_replace", 3);
        for (int i = 0; i < out.num_layers; ++i) {
            out.mlp_kinds.push_back(i < dense ? MlpKind::Dense : MlpKind::Sparse);
        }
    }

    if (cfg.contains("indexer_types") && cfg["indexer_types"].is_array()) {
        for (const Json& entry : cfg["indexer_types"]) {
            if (entry.is_string() && entry.get<std::string>() != "full") {
                return fail(ErrorCode::Unsupported,
                            "config.json: shared indexer_types are not supported yet");
            }
        }
    }

    const Json* quant =
        root.contains("quantization_config") && root["quantization_config"].is_object()
            ? &root["quantization_config"]
            : (cfg.contains("quantization_config") && cfg["quantization_config"].is_object()
                   ? &cfg["quantization_config"]
                   : nullptr);
    if (quant != nullptr && quant->contains("quant_method") && (*quant)["quant_method"] == "fp8") {
        out.fp8 = true;
    }

    return out;
}

Result<Glm5NextConfig> Glm5NextConfig::load(const std::filesystem::path& config_json) {
    std::ifstream in(config_json, std::ios::binary);
    if (!in) {
        return fail(ErrorCode::NotFound, "cannot open {}", config_json.string());
    }
    const std::string text{std::istreambuf_iterator<char>(in), {}};
    return parse(text);
}

} // namespace macinfer::glm5_next
