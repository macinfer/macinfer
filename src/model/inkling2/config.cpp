#include "model/inkling2/config.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <string>

#include "core/file_io.hpp"

namespace macinfer::inkling2 {
namespace {

// The NVFP4 decode works on groups of 16 values, and the MXFP8 decode on groups of 32. Every
// matrix that the experts multiply must have whole groups in its rows.
constexpr int kExpertGroup = 32;

Result<int> require_int(const nlohmann::json& root, const char* key) {
    const auto it = root.find(key);
    if (it == root.end() || !it->is_number_integer()) {
        return fail(ErrorCode::Format, "config.json: {} is missing or not an integer", key);
    }
    return it->get<int>();
}

Result<float> require_float(const nlohmann::json& root, const char* key) {
    const auto it = root.find(key);
    if (it == root.end() || !it->is_number()) {
        return fail(ErrorCode::Format, "config.json: {} is missing or not a number", key);
    }
    return it->get<float>();
}

// The port copies one variant of the transformers code (ADR-066). These keys switch parts
// of the model on or off. A file that asks for the other setting needs other code.
Result<void> check_switches(const nlohmann::json& text) {
    struct Switch {
        const char* key;
        bool expected;
    };
    const Switch switches[] = {
        {"q_bias", false},
        {"o_bias", false},
        {"use_value_norm_no_gamma", true},
        {"attn_res_normalize_values", true},
        {"use_gate_bias", true},
    };
    for (const auto& s : switches) {
        const auto it = text.find(s.key);
        if (it != text.end() && (!it->is_boolean() || it->get<bool>() != s.expected)) {
            return fail(ErrorCode::Unsupported, "config.json: {} must be {}", s.key, s.expected);
        }
    }
    if (text.value("n_shared_experts", 0) != 0) {
        return fail(ErrorCode::Unsupported, "config.json: the engine needs n_shared_experts 0");
    }
    // The window layers and the global layers have the same head shapes in the release.
    // transformers allows other shapes for the window layers. The port does not.
    const bool same_heads =
        text.value("swa_num_attention_heads", -1) == text.value("num_attention_heads", -2) &&
        text.value("swa_num_key_value_heads", -1) == text.value("num_key_value_heads", -2) &&
        text.value("swa_head_dim", -1) == text.value("head_dim", -2);
    if (!same_heads) {
        return fail(ErrorCode::Unsupported,
                    "config.json: the window layers need the head shapes of the global layers");
    }
    return {};
}

// The experts are NVFP4 or MXFP8 (ADR-066). The loader finds the format of each layer from
// the dtypes of its tensors. The configuration only names the method.
Result<void> check_quantization(const nlohmann::json& root) {
    const auto it = root.find("quantization_config");
    if (it == root.end()) {
        return {};
    }
    if (!it->is_object() || it->value("quant_method", "") != "modelopt" ||
        it->value("quant_algo", "") != "NVFP4") {
        return fail(ErrorCode::Unsupported, "config.json: quantization_config must be modelopt "
                                            "NVFP4");
    }
    return {};
}

Result<LoopConfig> parse_loop(const nlohmann::json& text) {
    const auto it = text.find("loop_config");
    if (it == text.end() || !it->is_object()) {
        return fail(ErrorCode::Format, "config.json: loop_config is missing");
    }
    // A loop with a variable number of passes needs a halting rule that the port has not.
    if (it->value("is_varloop", false)) {
        return fail(ErrorCode::Unsupported, "config.json: is_varloop");
    }
    LoopConfig loop;
    const struct {
        const char* key;
        int* target;
    } fields[] = {
        {"core_start", &loop.start},
        {"core_end", &loop.end},
        {"num_passes", &loop.passes},
        {"gate_rank", &loop.gate_rank},
    };
    for (const auto& field : fields) {
        auto value = require_int(*it, field.key);
        if (!value) {
            return forward_error(value);
        }
        *field.target = *value;
    }
    return loop;
}

Result<std::vector<AttentionKind>> parse_kinds(const nlohmann::json& text, int num_layers) {
    const auto it = text.find("local_layer_ids");
    if (it == text.end() || !it->is_array()) {
        return fail(ErrorCode::Format, "config.json: local_layer_ids is missing");
    }
    std::vector<AttentionKind> kinds(static_cast<std::size_t>(num_layers), AttentionKind::Global);
    for (const auto& id : *it) {
        if (!id.is_number_integer() || id.get<int>() < 0 || id.get<int>() >= num_layers) {
            return fail(ErrorCode::Format, "config.json: local_layer_ids has a bad layer");
        }
        kinds[static_cast<std::size_t>(id.get<int>())] = AttentionKind::Window;
    }
    return kinds;
}

} // namespace

AttentionKind Inkling2Config::attention(int layer) const {
    return attention_kinds.at(static_cast<std::size_t>(layer));
}

int Inkling2Config::rel_extent_of(int layer) const {
    return attention(layer) == AttentionKind::Window ? sliding_window : rel_extent;
}

Result<Inkling2Config> Inkling2Config::parse(std::string_view json) {
    const auto root = nlohmann::json::parse(json, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        return fail(ErrorCode::Format, "config.json is not a JSON object");
    }
    if (root.value("model_type", "") != "inkling2_loop") {
        return fail(ErrorCode::Unsupported, "model_type {} is not inkling2_loop",
                    root.value("model_type", "(none)"));
    }
    const auto text_it = root.find("text_config");
    if (text_it == root.end() || !text_it->is_object()) {
        return fail(ErrorCode::Format, "config.json: text_config is missing");
    }
    const nlohmann::json& text = *text_it;

    Inkling2Config config;
    const struct {
        const char* key;
        int* target;
    } ints[] = {
        {"hidden_size", &config.hidden_size},
        {"num_hidden_layers", &config.num_layers},
        {"vocab_size", &config.vocab_size},
        {"unpadded_vocab_size", &config.unpadded_vocab_size},
        {"model_max_length", &config.max_position_embeddings},
        {"num_attention_heads", &config.num_heads},
        {"num_key_value_heads", &config.num_kv_heads},
        {"head_dim", &config.head_dim},
        {"sliding_window_size", &config.sliding_window},
        {"d_rel", &config.rel_dim},
        {"rel_extent", &config.rel_extent},
        {"log_scaling_n_floor", &config.log_scaling_floor},
        {"sconv_kernel_size", &config.conv_kernel_size},
        {"n_layers_per_attn_res_block", &config.layers_per_block},
        {"n_routed_experts", &config.num_experts},
        {"num_experts_per_tok", &config.experts_per_token},
        {"intermediate_size", &config.moe_intermediate_size},
    };
    for (const auto& field : ints) {
        auto value = require_int(text, field.key);
        if (!value) {
            return forward_error(value);
        }
        *field.target = *value;
    }
    const struct {
        const char* key;
        float* target;
    } floats[] = {
        {"rms_norm_eps", &config.rms_norm_eps},
        {"qk_l2_clip_threshold", &config.qk_clip},
        {"rel_l2_clip_threshold", &config.rel_clip},
        {"log_scaling_alpha", &config.log_scaling_alpha},
        {"mlp_gate_softcap", &config.gate_softcap},
        {"mlp_up_softcap", &config.up_softcap},
        {"route_scale", &config.route_scale},
        {"final_logit_softcapping", &config.final_logit_softcap},
    };
    for (const auto& field : floats) {
        auto value = require_float(text, field.key);
        if (!value) {
            return forward_error(value);
        }
        *field.target = *value;
    }
    auto eos = require_int(root, "eos_token_id");
    if (!eos) {
        return forward_error(eos);
    }
    config.eos_token_id = *eos;
    // The dtype of the weights, which transformers uses for the cache too. Newer configs name
    // it "dtype", older ones "torch_dtype".
    for (const nlohmann::json* object : {&text, &root}) {
        for (const char* key : {"dtype", "torch_dtype"}) {
            const auto it = object->find(key);
            if (it != object->end() && it->is_string() && *it == "bfloat16") {
                config.bf16_kv_cache = true;
            }
        }
    }

    if (auto switches = check_switches(text); !switches) {
        return forward_error(switches);
    }
    if (auto quant = check_quantization(root); !quant) {
        return forward_error(quant);
    }
    auto loop = parse_loop(text);
    if (!loop) {
        return forward_error(loop);
    }
    config.loop = *loop;
    auto kinds = parse_kinds(text, config.num_layers);
    if (!kinds) {
        return forward_error(kinds);
    }
    config.attention_kinds = std::move(*kinds);

    const LoopConfig& l = config.loop;
    const int block = config.layers_per_block;
    // transformers needs a loop that starts after layer 0 and on block edges.
    const bool loop_ok = block > 0 && l.start > 0 && l.start < l.end &&
                         l.end <= config.num_layers && l.start % block == 0 && l.end % block == 0 &&
                         l.passes >= 1 && l.gate_rank > 0;
    if (config.num_layers <= 0 || config.num_heads <= 0 || config.num_kv_heads <= 0 ||
        config.num_heads % config.num_kv_heads != 0 || config.head_dim <= 0 ||
        config.hidden_size % kExpertGroup != 0 ||
        config.moe_intermediate_size % kExpertGroup != 0 || config.unpadded_vocab_size <= 0 ||
        config.unpadded_vocab_size > config.vocab_size || config.sliding_window <= 0 ||
        config.rel_dim <= 0 || config.rel_extent <= 0 || config.log_scaling_floor <= 0 ||
        config.conv_kernel_size <= 0 || config.num_experts <= 0 || config.experts_per_token <= 0 ||
        config.experts_per_token > config.num_experts || config.gate_softcap <= 0.0f ||
        config.up_softcap <= 0.0f || config.final_logit_softcap <= 0.0f || !loop_ok) {
        return fail(ErrorCode::Format, "config.json: inconsistent dimensions");
    }
    return config;
}

Result<Inkling2Config> Inkling2Config::load(const std::filesystem::path& config_json) {
    auto text = read_text_file(config_json);
    if (!text) {
        return forward_error(text);
    }
    auto config = parse(*text);
    if (!config) {
        return forward_error(config, config_json.string());
    }
    return config;
}

} // namespace macinfer::inkling2
