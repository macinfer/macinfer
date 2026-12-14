// The Gemma 4 configuration parser (model/gemma4/config.hpp; design doc: Models and weight
// formats; ADR-099).
#include "model/gemma4/config.hpp"

#include <cassert>
#include <nlohmann/json.hpp>
#include <string>

#include "core/file_io.hpp"

namespace macinfer::gemma4 {
namespace {

using nlohmann::json;

Result<int> required_positive_int(const json& obj, std::string_view key) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number_integer()) {
        return fail(ErrorCode::Format, "gemma4 config: missing integer '{}'", key);
    }
    const int value = it->get<int>();
    if (value <= 0) {
        return fail(ErrorCode::Format, "gemma4 config: '{}' must be positive, got {}", key, value);
    }
    return value;
}

Result<std::string> opt_string(const json& obj, std::string_view key, std::string_view fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return std::string(fallback);
    }
    if (!it->is_string()) {
        return fail(ErrorCode::Format, "gemma4 config: '{}' must be a string", key);
    }
    return it->get<std::string>();
}

Result<bool> opt_bool(const json& obj, std::string_view key, bool fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return fallback;
    }
    if (!it->is_boolean()) {
        return fail(ErrorCode::Format, "gemma4 config: '{}' must be a boolean", key);
    }
    return it->get<bool>();
}

Result<int> opt_int(const json& obj, std::string_view key, int fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return fallback;
    }
    if (!it->is_number_integer()) {
        return fail(ErrorCode::Format, "gemma4 config: '{}' must be an integer", key);
    }
    return it->get<int>();
}

Result<float> opt_float(const json& obj, std::string_view key, float fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return fallback;
    }
    if (!it->is_number()) {
        return fail(ErrorCode::Format, "gemma4 config: '{}' must be a number", key);
    }
    return it->get<float>();
}

Result<RopeConfig> parse_rope(const json& obj, std::string_view key, RopeConfig fallback) {
    if (!obj.contains("rope_parameters") || obj["rope_parameters"].is_null()) {
        return fallback;
    }
    const auto& params = obj["rope_parameters"];
    if (!params.is_object() || !params.contains(key) || params[key].is_null()) {
        return fallback;
    }
    const auto& entry = params[key];
    if (!entry.is_object()) {
        return fail(ErrorCode::Format, "gemma4 config: rope_parameters.{} is not an object", key);
    }
    RopeConfig out = fallback;
    auto type = opt_string(entry, "rope_type", "default");
    if (!type) {
        return forward_error(type);
    }
    if (*type == "default") {
        out.proportional = false;
    } else if (*type == "proportional") {
        out.proportional = true;
    } else {
        return fail(ErrorCode::Unsupported, "gemma4 config: unsupported rope_type '{}'", *type);
    }
    auto theta = opt_float(entry, "rope_theta", out.theta);
    auto partial = opt_float(entry, "partial_rotary_factor", out.partial_rotary_factor);
    auto factor = opt_float(entry, "factor", out.factor);
    if (!theta) {
        return forward_error(theta);
    }
    if (!partial) {
        return forward_error(partial);
    }
    if (!factor) {
        return forward_error(factor);
    }
    out.theta = *theta;
    out.partial_rotary_factor = *partial;
    out.factor = *factor;
    if (out.theta <= 0.0f || out.factor <= 0.0f || out.partial_rotary_factor <= 0.0f ||
        out.partial_rotary_factor > 1.0f) {
        return fail(ErrorCode::Format, "gemma4 config: invalid rope_parameters for {}", key);
    }
    return out;
}

} // namespace

bool Gemma4Config::is_full(int layer) const {
    assert(layer >= 0 && layer < num_layers);
    return layer_types[static_cast<std::size_t>(layer)] == AttentionKind::Full;
}

int Gemma4Config::head_dim_of(int layer) const {
    return is_full(layer) ? global_head_dim : head_dim;
}

int Gemma4Config::kv_heads_of(int layer) const {
    return is_full(layer) ? num_global_kv_heads : num_kv_heads;
}

bool Gemma4Config::k_eq_v_of(int layer) const {
    return attention_k_eq_v && is_full(layer);
}

const RopeConfig& Gemma4Config::rope_of(int layer) const {
    return is_full(layer) ? full_rope : sliding_rope;
}

Result<Gemma4Config> Gemma4Config::parse(std::string_view text) {
    const auto root = json::parse(text, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        return fail(ErrorCode::Format, "gemma4 config: invalid JSON");
    }

    const json* cfg = &root;
    auto root_type = opt_string(root, "model_type", "");
    if (!root_type) {
        return forward_error(root_type);
    }
    if (*root_type == "gemma4") {
        const auto tc = root.find("text_config");
        if (tc == root.end() || !tc->is_object()) {
            return fail(ErrorCode::Format, "gemma4 config: missing text_config object");
        }
        cfg = &(*tc);
    } else if (*root_type != "gemma4_text") {
        return fail(ErrorCode::Unsupported, "gemma4 config: unexpected model_type '{}'",
                    *root_type);
    }

    auto act = opt_string(*cfg, "hidden_activation", "gelu_pytorch_tanh");
    if (!act) {
        return forward_error(act);
    }
    if (*act != "gelu_pytorch_tanh") {
        return fail(ErrorCode::Unsupported, "gemma4 config: unsupported hidden_activation '{}'",
                    *act);
    }
    auto attn_bias = opt_bool(*cfg, "attention_bias", false);
    if (!attn_bias) {
        return forward_error(attn_bias);
    }
    if (*attn_bias) {
        return fail(ErrorCode::Unsupported, "gemma4 config: attention_bias is not supported");
    }
    auto ple = opt_int(*cfg, "hidden_size_per_layer_input", 0);
    if (!ple) {
        return forward_error(ple);
    }
    if (*ple != 0) {
        return fail(ErrorCode::Unsupported,
                    "gemma4 config: per-layer embeddings are not supported");
    }
    auto kv_shared = opt_int(*cfg, "num_kv_shared_layers", 0);
    if (!kv_shared) {
        return forward_error(kv_shared);
    }
    if (*kv_shared != 0) {
        return fail(ErrorCode::Unsupported,
                    "gemma4 config: cross-layer KV sharing is not supported");
    }

    Gemma4Config out;
    auto hidden = required_positive_int(*cfg, "hidden_size");
    auto inter = required_positive_int(*cfg, "intermediate_size");
    auto layers = required_positive_int(*cfg, "num_hidden_layers");
    auto vocab = required_positive_int(*cfg, "vocab_size");
    auto heads = required_positive_int(*cfg, "num_attention_heads");
    auto kv_heads = required_positive_int(*cfg, "num_key_value_heads");
    auto head_dim = required_positive_int(*cfg, "head_dim");
    if (!hidden) {
        return forward_error(hidden);
    }
    if (!inter) {
        return forward_error(inter);
    }
    if (!layers) {
        return forward_error(layers);
    }
    if (!vocab) {
        return forward_error(vocab);
    }
    if (!heads) {
        return forward_error(heads);
    }
    if (!kv_heads) {
        return forward_error(kv_heads);
    }
    if (!head_dim) {
        return forward_error(head_dim);
    }

    out.hidden_size = *hidden;
    out.intermediate_size = *inter;
    out.num_layers = *layers;
    out.vocab_size = *vocab;
    out.num_heads = *heads;
    out.num_kv_heads = *kv_heads;
    out.head_dim = *head_dim;
    auto max_pos = opt_int(*cfg, "max_position_embeddings", 131072);
    if (!max_pos) {
        return forward_error(max_pos);
    }
    out.max_position_embeddings = *max_pos;
    if (out.max_position_embeddings <= 0) {
        return fail(ErrorCode::Format, "gemma4 config: max_position_embeddings must be positive");
    }

    if (cfg->contains("eos_token_id")) {
        const auto& eos = (*cfg)["eos_token_id"];
        if (eos.is_number_integer()) {
            out.eos_token_id = eos.get<int>();
        } else if (eos.is_array() && !eos.empty() && eos[0].is_number_integer()) {
            out.eos_token_id = eos[0].get<int>();
        }
    }
    auto eps = opt_float(*cfg, "rms_norm_eps", 1e-6f);
    auto root_tie = opt_bool(root, "tie_word_embeddings", true);
    if (!eps) {
        return forward_error(eps);
    }
    if (!root_tie) {
        return forward_error(root_tie);
    }
    auto tie = opt_bool(*cfg, "tie_word_embeddings", *root_tie);
    if (!tie) {
        return forward_error(tie);
    }
    out.rms_norm_eps = *eps;
    out.tie_word_embeddings = *tie;
    if (cfg->contains("final_logit_softcapping") && !(*cfg)["final_logit_softcapping"].is_null()) {
        if (!(*cfg)["final_logit_softcapping"].is_number()) {
            return fail(ErrorCode::Format,
                        "gemma4 config: final_logit_softcapping must be numeric");
        }
        out.final_logit_softcap = (*cfg)["final_logit_softcapping"].get<float>();
        if (out.final_logit_softcap <= 0.0f) {
            return fail(ErrorCode::Format,
                        "gemma4 config: final_logit_softcapping must be positive");
        }
    }

    auto k_eq_v = opt_bool(*cfg, "attention_k_eq_v", false);
    auto global_hd = opt_int(*cfg, "global_head_dim", 512);
    auto window = opt_int(*cfg, "sliding_window", 512);
    if (!k_eq_v) {
        return forward_error(k_eq_v);
    }
    if (!global_hd) {
        return forward_error(global_hd);
    }
    if (!window) {
        return forward_error(window);
    }
    out.attention_k_eq_v = *k_eq_v;
    // Gemma4TextConfig defaults global_head_dim to 512 when omitted.
    out.global_head_dim = *global_hd;
    if (out.attention_k_eq_v) {
        auto gkv = opt_int(*cfg, "num_global_key_value_heads", out.num_kv_heads);
        if (!gkv) {
            return forward_error(gkv);
        }
        out.num_global_kv_heads = *gkv;
    } else {
        out.num_global_kv_heads = out.num_kv_heads;
    }
    out.sliding_window = *window;
    if (out.global_head_dim <= 0 || out.global_head_dim % 2 != 0 || out.head_dim % 2 != 0) {
        return fail(ErrorCode::Format, "gemma4 config: head dimensions must be positive and even");
    }
    if (out.num_heads % out.num_kv_heads != 0 || out.num_global_kv_heads <= 0 ||
        out.num_heads % out.num_global_kv_heads != 0) {
        return fail(ErrorCode::Format,
                    "gemma4 config: num_attention_heads must divide cleanly by KV head counts");
    }
    if (out.sliding_window <= 0) {
        return fail(ErrorCode::Format, "gemma4 config: sliding_window must be positive");
    }

    if (cfg->contains("layer_types") && (*cfg)["layer_types"].is_array()) {
        const auto& types = (*cfg)["layer_types"];
        if (static_cast<int>(types.size()) != out.num_layers) {
            return fail(ErrorCode::Format, "gemma4 config: layer_types length {} != num_layers {}",
                        types.size(), out.num_layers);
        }
        out.layer_types.reserve(types.size());
        for (const auto& entry : types) {
            if (!entry.is_string()) {
                return fail(ErrorCode::Format, "gemma4 config: non-string entry in layer_types");
            }
            const auto name = entry.get<std::string>();
            if (name == "sliding_attention") {
                out.layer_types.push_back(AttentionKind::Sliding);
            } else if (name == "full_attention") {
                out.layer_types.push_back(AttentionKind::Full);
            } else {
                return fail(ErrorCode::Unsupported, "gemma4 config: unknown layer_type '{}'", name);
            }
        }
        // Gemma4TextConfig forces the final layer to full_attention.
        if (!out.layer_types.empty() && out.layer_types.back() != AttentionKind::Full) {
            out.layer_types.back() = AttentionKind::Full;
        }
    } else {
        // Default 5:1 pattern from Gemma4TextConfig, with the last layer forced to full_attention.
        out.layer_types.reserve(static_cast<std::size_t>(out.num_layers));
        for (int i = 0; i < out.num_layers; ++i) {
            const bool full = ((i + 1) % 6 == 0) || (i + 1 == out.num_layers);
            out.layer_types.push_back(full ? AttentionKind::Full : AttentionKind::Sliding);
        }
    }

    auto sliding_rope =
        parse_rope(*cfg, "sliding_attention", RopeConfig{.proportional = false, .theta = 10000.0f});
    if (!sliding_rope) {
        return forward_error(sliding_rope);
    }
    auto full_rope = parse_rope(
        *cfg, "full_attention",
        RopeConfig{.proportional = true, .theta = 1000000.0f, .partial_rotary_factor = 0.25f});
    if (!full_rope) {
        return forward_error(full_rope);
    }
    out.sliding_rope = *sliding_rope;
    out.full_rope = *full_rope;

    auto moe_en = opt_bool(*cfg, "enable_moe_block", false);
    if (!moe_en) {
        return forward_error(moe_en);
    }
    out.enable_moe_block = *moe_en;
    if (out.enable_moe_block) {
        auto experts = required_positive_int(*cfg, "num_experts");
        auto top_k = required_positive_int(*cfg, "top_k_experts");
        auto moe_inter = required_positive_int(*cfg, "moe_intermediate_size");
        if (!experts) {
            return forward_error(experts);
        }
        if (!top_k) {
            return forward_error(top_k);
        }
        if (!moe_inter) {
            return forward_error(moe_inter);
        }
        if (*top_k > *experts) {
            return fail(ErrorCode::Format, "gemma4 config: top_k_experts {} > num_experts {}",
                        *top_k, *experts);
        }
        out.num_experts = *experts;
        out.top_k_experts = *top_k;
        out.moe_intermediate_size = *moe_inter;
    }

    return out;
}

Result<Gemma4Config> Gemma4Config::load(const std::filesystem::path& config_json) {
    auto text = read_text_file(config_json);
    if (!text) {
        return forward_error(text);
    }
    return parse(*text);
}

} // namespace macinfer::gemma4
