#include "model/deepseek_v4/config.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>

#include "core/file_io.hpp"

namespace macinfer::deepseek_v4 {
namespace {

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

// The engine copies the reference's FP8 and FP4 formats exactly (ADR-042). Other formats
// need other kernels.
Result<void> check_weight_format(const nlohmann::json& root) {
    const auto it = root.find("quantization_config");
    if (it == root.end() || !it->is_object()) {
        return fail(ErrorCode::Unsupported, "config.json has no quantization_config");
    }
    const auto& quant = *it;
    const auto block = quant.value("weight_block_size", nlohmann::json::array());
    if (quant.value("quant_method", "") != "fp8" || quant.value("fmt", "") != "e4m3" ||
        quant.value("scale_fmt", "") != "ue8m0" || block != nlohmann::json{kFp8Block, kFp8Block}) {
        return fail(ErrorCode::Unsupported,
                    "dense weights must be FP8 e4m3 in {}x{} blocks with ue8m0 scales", kFp8Block,
                    kFp8Block);
    }
    if (root.value("expert_dtype", "") != "fp4") {
        return fail(ErrorCode::Unsupported, "expert_dtype {} is not fp4",
                    root.value("expert_dtype", "(none)"));
    }
    return {};
}

// The DSpark keys. A config.json without dspark_block_size has no drafter: its extra
// compress ratios, if any, stay unused. The reference runs its stages as window layers.
Result<void> parse_dspark(const nlohmann::json& root, DeepseekV4Config& config) {
    DsparkConfig& d = config.dspark;
    d.block_size = root.value("dspark_block_size", 0);
    if (d.block_size <= 0) {
        d = {};
        config.compress_ratios.resize(static_cast<std::size_t>(config.num_layers));
        return {};
    }
    d.stages = static_cast<int>(config.compress_ratios.size()) - config.num_layers;
    d.noise_token = root.value("dspark_noise_token_id", -1);
    d.markov_rank = root.value("dspark_markov_rank", 0);
    d.target_layers = root.value("dspark_target_layer_ids", std::vector<int>{});
    const bool window_stages =
        std::all_of(config.compress_ratios.begin() + config.num_layers,
                    config.compress_ratios.end(), [](int ratio) { return ratio == 0; });
    const bool targets_ok =
        !d.target_layers.empty() && std::ranges::all_of(d.target_layers, [&](int layer) {
            return layer >= 0 && layer < config.num_layers;
        });
    if (d.stages <= 0 || !window_stages || !targets_ok || d.markov_rank <= 0 || d.noise_token < 0 ||
        d.noise_token >= config.vocab_size) {
        return fail(ErrorCode::Format, "config.json: inconsistent DSpark keys");
    }
    return {};
}

Result<ScoreFunction> parse_score_function(const nlohmann::json& root) {
    const auto name = root.value("scoring_func", "");
    ScoreFunction function{};
    if (name == "softmax") {
        function = ScoreFunction::Softmax;
    } else if (name == "sigmoid") {
        function = ScoreFunction::Sigmoid;
    } else if (name == "sqrtsoftplus") {
        function = ScoreFunction::SqrtSoftplus;
    } else {
        return fail(ErrorCode::Unsupported, "scoring_func {}", name.empty() ? "(none)" : name);
    }
    // The reference makes the chosen weights sum to 1 for sigmoid and sqrtsoftplus, and
    // never for softmax. A file that asks for the other rule needs other code.
    const bool normalize = root.value("norm_topk_prob", function != ScoreFunction::Softmax);
    if (normalize != (function != ScoreFunction::Softmax)) {
        return fail(ErrorCode::Unsupported, "norm_topk_prob {} with scoring_func {}", normalize,
                    name);
    }
    return function;
}

} // namespace

AttentionKind DeepseekV4Config::attention(int layer) const {
    const int ratio = compress_ratios.at(static_cast<std::size_t>(layer));
    if (ratio == 0) {
        return AttentionKind::Window;
    }
    return ratio == 4 ? AttentionKind::Csa : AttentionKind::Hca;
}

Result<DeepseekV4Config> DeepseekV4Config::parse(std::string_view json) {
    const auto root = nlohmann::json::parse(json, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        return fail(ErrorCode::Format, "config.json is not a JSON object");
    }
    if (root.value("model_type", "") != "deepseek_v4") {
        return fail(ErrorCode::Unsupported, "model_type {} is not deepseek_v4",
                    root.value("model_type", "(none)"));
    }

    DeepseekV4Config config;
    struct IntField {
        const char* key;
        int* target;
    };
    const IntField ints[] = {
        {"hidden_size", &config.hidden_size},
        {"num_hidden_layers", &config.num_layers},
        {"vocab_size", &config.vocab_size},
        {"max_position_embeddings", &config.max_position_embeddings},
        {"bos_token_id", &config.bos_token_id},
        {"eos_token_id", &config.eos_token_id},
        {"num_attention_heads", &config.num_heads},
        {"head_dim", &config.head_dim},
        {"qk_rope_head_dim", &config.rope_head_dim},
        {"q_lora_rank", &config.q_lora_rank},
        {"o_groups", &config.o_groups},
        {"o_lora_rank", &config.o_lora_rank},
        {"sliding_window", &config.sliding_window},
        {"index_n_heads", &config.index_heads},
        {"index_head_dim", &config.index_head_dim},
        {"index_topk", &config.index_topk},
        {"hc_mult", &config.hc_mult},
        {"hc_sinkhorn_iters", &config.hc_sinkhorn_iters},
        {"n_routed_experts", &config.num_experts},
        {"n_shared_experts", &config.num_shared_experts},
        {"num_experts_per_tok", &config.experts_per_token},
        {"moe_intermediate_size", &config.moe_intermediate_size},
        {"num_hash_layers", &config.num_hash_layers},
    };
    for (const auto& field : ints) {
        auto value = require_int(root, field.key);
        if (!value) {
            return forward_error(value);
        }
        *field.target = *value;
    }
    struct FloatField {
        const char* key;
        float* target;
    };
    const FloatField floats[] = {
        {"rms_norm_eps", &config.rms_norm_eps},
        {"rope_theta", &config.rope_theta},
        {"compress_rope_theta", &config.compress_rope_theta},
        {"hc_eps", &config.hc_eps},
        {"routed_scaling_factor", &config.routed_scaling_factor},
        {"swiglu_limit", &config.swiglu_limit},
    };
    for (const auto& field : floats) {
        auto value = require_float(root, field.key);
        if (!value) {
            return forward_error(value);
        }
        *field.target = *value;
    }

    if (auto format = check_weight_format(root); !format) {
        return forward_error(format);
    }
    auto score = parse_score_function(root);
    if (!score) {
        return forward_error(score);
    }
    config.score_function = *score;

    // The reference has one key-value head, no attention bias and its own output head.
    if (root.value("num_key_value_heads", 1) != 1 || root.value("attention_bias", false) ||
        root.value("tie_word_embeddings", false)) {
        return fail(ErrorCode::Unsupported,
                    "the engine needs one key-value head, no attention bias and untied "
                    "embeddings");
    }

    const auto scaling = root.find("rope_scaling");
    if (scaling == root.end() || !scaling->is_object()) {
        return fail(ErrorCode::Format, "config.json: rope_scaling is missing");
    }
    // transformers names the key "rope_type". The V4 config.json names it "type".
    const auto rope_type = scaling->value("type", scaling->value("rope_type", ""));
    if (rope_type != "yarn") {
        return fail(ErrorCode::Unsupported, "rope_scaling type {} is not yarn",
                    rope_type.empty() ? "(none)" : rope_type);
    }
    config.rope_scaling.factor = scaling->value("factor", 1.0f);
    config.rope_scaling.beta_fast = scaling->value("beta_fast", 32.0f);
    config.rope_scaling.beta_slow = scaling->value("beta_slow", 1.0f);
    config.rope_scaling.original_max_position =
        scaling->value("original_max_position_embeddings", 0);

    const auto ratios = root.find("compress_ratios");
    if (ratios == root.end() || !ratios->is_array() ||
        std::cmp_less(ratios->size(), config.num_layers)) {
        return fail(ErrorCode::Format, "config.json: compress_ratios needs {} entries or more",
                    config.num_layers);
    }
    for (std::size_t layer = 0; layer < ratios->size(); ++layer) {
        const auto& ratio = (*ratios)[layer];
        if (!ratio.is_number_integer() || ratio.get<int>() < 0) {
            return fail(ErrorCode::Format, "config.json: compress ratio of layer {}", layer);
        }
        config.compress_ratios.push_back(ratio.get<int>());
    }
    if (auto dspark = parse_dspark(root, config); !dspark) {
        return forward_error(dspark);
    }

    config.bf16_kv_cache = root.value("torch_dtype", "") == "bfloat16";

    const bool has_csa = std::ranges::contains(config.compress_ratios, 4);
    if (config.num_layers <= 0 || config.num_heads <= 0 || config.o_groups <= 0 ||
        config.num_heads % config.o_groups != 0 || config.rope_head_dim % 2 != 0 ||
        config.rope_head_dim >= config.head_dim || config.hidden_size % kFp8Block != 0 ||
        config.moe_intermediate_size % kFp8Block != 0 || config.sliding_window <= 0 ||
        config.hc_mult <= 0 || config.experts_per_token > config.num_experts ||
        config.num_hash_layers < 0 || config.num_hash_layers > config.num_layers ||
        (has_csa && (config.index_heads <= 0 || config.index_topk <= 0))) {
        return fail(ErrorCode::Format, "config.json: inconsistent dimensions");
    }
    return config;
}

Result<DeepseekV4Config> DeepseekV4Config::load(const std::filesystem::path& config_json) {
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

} // namespace macinfer::deepseek_v4
