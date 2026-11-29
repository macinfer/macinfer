#include "model/gpt_oss/config.hpp"

#include <format>
#include <nlohmann/json.hpp>

#include "core/file_io.hpp"

namespace macinfer::gpt_oss {
namespace {

// Reads a required integer field, with a clear error when it is missing.
Result<int> require_int(const nlohmann::json& root, const char* key) {
    const auto it = root.find(key);
    if (it == root.end() || !it->is_number_integer()) {
        return fail(ErrorCode::Format, "config.json: {} is missing or not an integer", key);
    }
    return it->get<int>();
}

} // namespace

Result<GptOssConfig> GptOssConfig::parse(std::string_view json) {
    const auto root = nlohmann::json::parse(json, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        return fail(ErrorCode::Format, "config.json is not a JSON object");
    }
    if (root.value("model_type", "") != "gpt_oss") {
        return fail(ErrorCode::Unsupported, "model_type {} is not gpt_oss",
                    root.value("model_type", "(none)"));
    }

    GptOssConfig config;
    struct Field {
        const char* key;
        int* target;
    };
    const Field fields[] = {
        {"hidden_size", &config.hidden_size},
        {"num_hidden_layers", &config.num_layers},
        {"num_attention_heads", &config.num_heads},
        {"num_key_value_heads", &config.num_kv_heads},
        {"head_dim", &config.head_dim},
        {"num_local_experts", &config.num_experts},
        {"num_experts_per_tok", &config.experts_per_token},
        {"intermediate_size", &config.intermediate_size},
        {"vocab_size", &config.vocab_size},
        {"sliding_window", &config.sliding_window},
        {"max_position_embeddings", &config.max_position_embeddings},
        {"eos_token_id", &config.eos_token_id},
        {"pad_token_id", &config.pad_token_id},
    };
    for (const auto& field : fields) {
        auto value = require_int(root, field.key);
        if (!value) {
            return forward_error(value);
        }
        *field.target = *value;
    }
    config.rms_norm_eps = root.value("rms_norm_eps", 1e-5f);
    config.rope_theta = root.value("rope_theta", 0.0f);
    config.swiglu_alpha = root.value("swiglu_alpha", 1.702f);
    config.swiglu_limit = root.value("swiglu_limit", 7.0f);
    config.attention_bias = root.value("attention_bias", true);
    config.tie_word_embeddings = root.value("tie_word_embeddings", false);
    if (root.contains("quantization_config")) {
        config.quant_method = root["quantization_config"].value("quant_method", "");
    }
    if (root.contains("rope_scaling") && root["rope_scaling"].is_object()) {
        const auto& scaling = root["rope_scaling"];
        if (scaling.value("rope_type", "") != "yarn") {
            return fail(ErrorCode::Unsupported, "rope_type {} is not yarn",
                        scaling.value("rope_type", "(none)"));
        }
        config.rope_scaling.factor = scaling.value("factor", 1.0f);
        config.rope_scaling.beta_fast = scaling.value("beta_fast", 32.0f);
        config.rope_scaling.beta_slow = scaling.value("beta_slow", 1.0f);
        config.rope_scaling.original_max_position =
            scaling.value("original_max_position_embeddings", 4096);
        config.rope_scaling.truncate = scaling.value("truncate", true);
    }

    const auto& types = root["layer_types"];
    if (!types.is_array() || static_cast<int>(types.size()) != config.num_layers) {
        return fail(ErrorCode::Format, "config.json: layer_types needs {} entries",
                    config.num_layers);
    }
    for (const auto& type : types) {
        const auto name = type.get<std::string>();
        if (name != "sliding_attention" && name != "full_attention") {
            return fail(ErrorCode::Unsupported, "layer type {}", name);
        }
        config.sliding_layers.push_back(name == "sliding_attention");
    }

    if (config.num_heads % config.num_kv_heads != 0 ||
        config.experts_per_token > config.num_experts || config.hidden_size % 32 != 0 ||
        config.intermediate_size % 32 != 0) {
        return fail(ErrorCode::Format, "config.json: inconsistent dimensions");
    }
    return config;
}

Result<GptOssConfig> GptOssConfig::load(const std::filesystem::path& config_json) {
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

const std::vector<std::string>& expert_part_names() {
    // gate_up first: the kernels read it first, so it is first in each record.
    static const std::vector<std::string> names{
        "gate_up_proj_blocks", "gate_up_proj_scales", "gate_up_proj_bias",
        "down_proj_blocks",    "down_proj_scales",    "down_proj_bias",
    };
    return names;
}

std::string layer_tensor(int layer, std::string_view suffix) {
    return std::format("model.layers.{}.{}", layer, suffix);
}

experts::RepackSpec repack_spec(const GptOssConfig& config) {
    experts::RepackSpec spec;
    spec.num_layers = config.num_layers;
    spec.num_experts = config.num_experts;
    spec.part_names = expert_part_names();
    spec.tensor_name = [](int layer, std::string_view part) {
        return layer_tensor(layer, std::format("mlp.experts.{}", part));
    };
    return spec;
}

} // namespace macinfer::gpt_oss
