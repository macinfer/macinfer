// The Qwen 4 configuration (model/qwen4/config.hpp; design doc: Models and weight formats).
#include "model/qwen4/config.hpp"

#include <nlohmann/json.hpp>
#include <string>
#include <type_traits>

#include "core/file_io.hpp"

namespace macinfer::qwen4 {
namespace {

// The FP8 block of the release's quantization_config.
constexpr int kFp8Block = 128;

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

// The value of an optional key: the fallback when the key is missing or null, an error when
// it has another JSON type. nlohmann's value() throws in that case, and the parsers must
// return an error instead: `macinfer models` reads every folder's config.json.
template <class T>
Result<T> optional_value(const nlohmann::json& object, const char* key, T fallback) {
    const auto it = object.find(key);
    if (it == object.end() || it->is_null()) {
        return fallback;
    }
    bool typed = false;
    if constexpr (std::is_same_v<T, bool>) {
        typed = it->is_boolean();
    } else if constexpr (std::is_same_v<T, int>) {
        typed = it->is_number_integer();
    } else if constexpr (std::is_same_v<T, float>) {
        typed = it->is_number();
    } else {
        typed = it->is_string();
    }
    if (!typed) {
        return fail(ErrorCode::Format, "config.json: {} has the wrong type", key);
    }
    return it->get<T>();
}

// An int, or the first entry of a list of ints. The release gives eos_token_id as an int,
// and transformers allows a list, of which the n-gram hash uses the first.
Result<int> first_int(const nlohmann::json& root, const char* key) {
    const auto it = root.find(key);
    if (it != root.end() && it->is_array() && !it->empty() && it->front().is_number_integer()) {
        return it->front().get<int>();
    }
    return require_int(root, key);
}

// The port copies one variant of the transformers code. These keys switch parts of the
// model on or off. A file that asks for another setting needs other code.
Result<void> check_switches(const nlohmann::json& text) {
    const struct {
        const char* key;
        bool allowed;
    } flags[] = {{"attention_bias", false}, {"tie_word_embeddings", false}};
    for (const auto& flag : flags) {
        auto value = optional_value(text, flag.key, flag.allowed);
        if (!value) {
            return forward_error(value);
        }
        if (*value != flag.allowed) {
            return fail(ErrorCode::Unsupported, "config.json: {} must be {}", flag.key,
                        flag.allowed);
        }
    }
    auto act = optional_value<std::string>(text, "hidden_act", "silu");
    if (!act) {
        return forward_error(act);
    }
    // The DeltaNet output norm gates with this activation. transformers falls back to
    // hidden_act when it is null.
    auto gate = optional_value<std::string>(text, "output_gate_type", "sigmoid");
    if (!gate) {
        return forward_error(gate);
    }
    if (*act != "silu" || *gate != "sigmoid") {
        return fail(ErrorCode::Unsupported,
                    "config.json: hidden_act must be silu and output_gate_type sigmoid");
    }
    auto index_kv = optional_value(text, "indexer_kv_heads", 1);
    if (!index_kv) {
        return forward_error(index_kv);
    }
    if (*index_kv != 1) {
        return fail(ErrorCode::Unsupported, "config.json: indexer_kv_heads must be 1");
    }
    return {};
}

// The FP8 release: experts and the n-gram table in FP8 E4M3 with scales.
Result<bool> check_quantization(const nlohmann::json& root) {
    const auto it = root.find("quantization_config");
    if (it == root.end() || it->is_null()) {
        return false;
    }
    if (!it->is_object()) {
        return fail(ErrorCode::Format, "config.json: quantization_config is not an object");
    }
    auto method = optional_value<std::string>(*it, "quant_method", "");
    auto scheme = optional_value<std::string>(*it, "activation_scheme", "dynamic");
    if (!method || !scheme) {
        return fail(ErrorCode::Format, "config.json: quantization_config has a key of the wrong "
                                       "type");
    }
    const auto block = it->find("weight_block_size");
    const bool block_ok = block != it->end() && *block == nlohmann::json{kFp8Block, kFp8Block};
    if (*method != "fp8" || !block_ok || *scheme != "dynamic") {
        return fail(ErrorCode::Unsupported,
                    "config.json: quantization_config must be fp8 in {}x{} blocks", kFp8Block,
                    kFp8Block);
    }
    return true;
}

// RoPE: a plain rotation of the first rotary_dim values. The release gives multimodal
// sections, which only matter for image and video positions: for text, all three position
// streams are equal, and the sections give the plain rotation.
Result<void> parse_rope(const nlohmann::json& text, Qwen4Config& config) {
    const auto it = text.find("rope_parameters");
    if (it == text.end() || !it->is_object()) {
        return fail(ErrorCode::Format, "config.json: rope_parameters is missing");
    }
    auto type = optional_value<std::string>(*it, "rope_type", "default");
    if (!type) {
        return forward_error(type);
    }
    if (*type != "default") {
        return fail(ErrorCode::Unsupported, "config.json: rope_type must be default");
    }
    auto theta = require_float(*it, "rope_theta");
    if (!theta) {
        return forward_error(theta);
    }
    config.rope_theta = *theta;
    auto factor = optional_value(*it, "partial_rotary_factor", 1.0f);
    if (!factor) {
        return forward_error(factor);
    }
    config.rotary_dim = static_cast<int>(static_cast<float>(config.head_dim) * *factor);
    const auto sections = it->find("mrope_section");
    if (sections != it->end()) {
        if (!sections->is_array()) {
            return fail(ErrorCode::Format, "config.json: mrope_section is not a list");
        }
        int sum = 0;
        for (const auto& section : *sections) {
            if (!section.is_number_integer()) {
                return fail(ErrorCode::Format, "config.json: mrope_section is not a list of ints");
            }
            sum += section.get<int>();
        }
        if (2 * sum != config.rotary_dim) {
            return fail(ErrorCode::Format, "config.json: mrope_section does not cover the "
                                           "rotary dims");
        }
    }
    return {};
}

Result<std::vector<LayerKind>> parse_kinds(const nlohmann::json& text, int num_layers) {
    const auto it = text.find("layer_types");
    if (it == text.end() || !it->is_array() || static_cast<int>(it->size()) != num_layers) {
        return fail(ErrorCode::Format, "config.json: layer_types is missing or has the wrong size");
    }
    std::vector<LayerKind> kinds;
    for (const auto& type : *it) {
        if (type == "linear_attention") {
            kinds.push_back(LayerKind::DeltaNet);
        } else if (type == "full_attention" || type == "indexed_attention") {
            // The release writes "full_attention" for the layers with an indexer.
            kinds.push_back(LayerKind::SparseAttention);
        } else {
            return fail(ErrorCode::Unsupported, "config.json: layer type {}", type.dump());
        }
    }
    return kinds;
}

// One PLE layer at most: the release has one, and the engine keeps one n-gram table.
Result<int> parse_ple_layer(const nlohmann::json& text, int num_layers) {
    const auto it = text.find("ple_layer_ids");
    if (it == text.end() || it->is_null() || (it->is_array() && it->empty())) {
        return -1;
    }
    if (!it->is_array() || it->size() != 1 || !it->front().is_number_integer()) {
        return fail(ErrorCode::Unsupported, "config.json: the engine needs one entry in "
                                            "ple_layer_ids");
    }
    // transformers counts these layers from 1: layer i has PLE when i + 1 is in the list.
    const int layer = it->front().get<int>() - 1;
    if (layer < 0 || layer >= num_layers) {
        return fail(ErrorCode::Format, "config.json: ple_layer_ids has a bad layer");
    }
    return layer;
}

} // namespace

LayerKind Qwen4Config::kind(int layer) const {
    return layer_kinds.at(static_cast<std::size_t>(layer));
}

Result<Qwen4Config> Qwen4Config::parse(std::string_view json) {
    const auto root = nlohmann::json::parse(json, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        return fail(ErrorCode::Format, "config.json is not a JSON object");
    }
    auto model_type = optional_value<std::string>(root, "model_type", "(none)");
    if (!model_type || *model_type != "qwen4_moe") {
        return fail(ErrorCode::Unsupported, "model_type {} is not qwen4_moe",
                    model_type ? *model_type : std::string("(not a string)"));
    }
    const auto text_it = root.find("text_config");
    if (text_it == root.end() || !text_it->is_object()) {
        return fail(ErrorCode::Format, "config.json: text_config is missing");
    }
    const nlohmann::json& text = *text_it;

    Qwen4Config config;
    const struct {
        const char* key;
        int* target;
    } ints[] = {
        {"hidden_size", &config.hidden_size},
        {"num_hidden_layers", &config.num_layers},
        {"vocab_size", &config.vocab_size},
        {"max_position_embeddings", &config.max_position_embeddings},
        {"num_attention_heads", &config.num_heads},
        {"num_key_value_heads", &config.num_kv_heads},
        {"head_dim", &config.head_dim},
        {"indexer_n_heads", &config.index_heads},
        {"indexer_head_dim", &config.index_head_dim},
        {"indexer_budget", &config.index_budget},
        {"indexer_compress_ratio", &config.compress_ratio},
        {"linear_num_key_heads", &config.linear_key_heads},
        {"linear_num_value_heads", &config.linear_value_heads},
        {"linear_key_head_dim", &config.linear_key_dim},
        {"linear_value_head_dim", &config.linear_value_dim},
        {"linear_conv_kernel_dim", &config.linear_conv_kernel},
        {"num_experts", &config.num_experts},
        {"num_experts_per_tok", &config.experts_per_token},
        {"moe_intermediate_size", &config.moe_intermediate_size},
        {"shared_expert_intermediate_size", &config.shared_intermediate_size},
        {"hc_count", &config.hc_count},
        {"hc_lowrank", &config.hc_lowrank},
        {"ple_conv_kernel_size", &config.ple_conv_kernel},
        {"ngram_size", &config.ngram_size},
        {"heads_per_ngram", &config.heads_per_ngram},
    };
    for (const auto& field : ints) {
        auto value = require_int(text, field.key);
        if (!value) {
            return forward_error(value);
        }
        *field.target = *value;
    }
    auto eps = require_float(text, "rms_norm_eps");
    if (!eps) {
        return forward_error(eps);
    }
    config.rms_norm_eps = *eps;
    auto eos = first_int(text, "eos_token_id");
    if (!eos) {
        return forward_error(eos);
    }
    config.eos_token_id = *eos;
    auto norm_topk = optional_value(text, "norm_topk_prob", true);
    auto mtp = optional_value(text, "mtp_num_hidden_layers", 0);
    if (!norm_topk || !mtp) {
        return fail(ErrorCode::Format,
                    "config.json: norm_topk_prob or mtp_num_hidden_layers has the wrong type");
    }
    config.norm_topk_prob = *norm_topk;
    config.mtp_layers = *mtp;
    // transformers uses hidden_size when ple_embed_dim is null.
    const auto ple_dim = text.find("ple_embed_dim");
    config.ple_embed_dim = ple_dim != text.end() && ple_dim->is_number_integer()
                               ? ple_dim->get<int>()
                               : config.hidden_size;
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
    auto fp8 = check_quantization(root);
    if (!fp8) {
        return forward_error(fp8);
    }
    config.fp8 = *fp8;
    if (auto rope = parse_rope(text, config); !rope) {
        return forward_error(rope);
    }
    auto kinds = parse_kinds(text, config.num_layers);
    if (!kinds) {
        return forward_error(kinds);
    }
    config.layer_kinds = std::move(*kinds);
    auto ple = parse_ple_layer(text, config.num_layers);
    if (!ple) {
        return forward_error(ple);
    }
    config.ple_layer = *ple;

    const bool attention_ok =
        config.num_heads > 0 && config.num_kv_heads > 0 &&
        config.num_heads % config.num_kv_heads == 0 && config.head_dim > 0 &&
        config.rotary_dim > 0 && config.rotary_dim % 2 == 0 &&
        config.rotary_dim <= config.head_dim && config.rotary_dim <= config.index_head_dim &&
        config.index_heads > 0 && config.index_head_dim > 0 && config.compress_ratio > 0 &&
        config.index_budget > 0 && config.index_budget % config.compress_ratio == 0;
    const bool deltanet_ok = config.linear_key_heads > 0 && config.linear_value_heads > 0 &&
                             config.linear_value_heads % config.linear_key_heads == 0 &&
                             config.linear_key_dim > 0 && config.linear_value_dim > 0 &&
                             config.linear_conv_kernel > 0;
    const bool experts_ok = config.num_experts > 0 && config.experts_per_token > 0 &&
                            config.experts_per_token <= config.num_experts &&
                            config.moe_intermediate_size > 0 && config.shared_intermediate_size > 0;
    const bool ple_ok =
        config.ple_layer < 0 ||
        (config.ngram_size >= 2 && config.heads_per_ngram > 0 &&
         config.ple_embed_dim % config.ngram_heads() == 0 && config.ple_conv_kernel > 0);
    if (config.hidden_size <= 0 || config.num_layers <= 0 || config.vocab_size <= 0 ||
        config.hc_count < 2 || config.hc_lowrank <= 0 || !attention_ok || !deltanet_ok ||
        !experts_ok || !ple_ok) {
        return fail(ErrorCode::Format, "config.json: inconsistent dimensions");
    }
    return config;
}

Result<Qwen4Config> Qwen4Config::load(const std::filesystem::path& config_json) {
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

} // namespace macinfer::qwen4
