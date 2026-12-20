// Parses the Mistral 5 params.json configuration (model/mistral5/config.hpp; design doc: Models
// and weight formats).
#include "model/mistral5/config.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "core/file_io.hpp"

namespace macinfer::mistral5 {
namespace {

using Json = nlohmann::json;

Result<int> require_int(const Json& obj, const char* key, int min_value) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number_integer()) {
        return fail(ErrorCode::Format, "params.json: missing integer {}", key);
    }
    const int value = it->get<int>();
    if (value < min_value) {
        return fail(ErrorCode::Format, "params.json: {} must be at least {}", key, min_value);
    }
    return value;
}

Result<float> require_float(const Json& obj, const char* key) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number()) {
        return fail(ErrorCode::Format, "params.json: missing number {}", key);
    }
    return it->get<float>();
}

Result<std::string> require_string(const Json& obj, const char* key) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_string()) {
        return fail(ErrorCode::Format, "params.json: missing string {}", key);
    }
    return it->get<std::string>();
}

const Json* find_object(const Json& obj, const char* key) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_object()) {
        return nullptr;
    }
    return &*it;
}

std::vector<std::string> split_comma(std::string_view text) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        if (comma == std::string_view::npos) {
            parts.emplace_back(text.substr(start));
            break;
        }
        parts.emplace_back(text.substr(start, comma - start));
        start = comma + 1;
    }
    return parts;
}

} // namespace

int Mistral5Config::num_gdp_blocks() const {
    int count = 0;
    for (const BlockSpec& block : blocks) {
        if (block.mixer == MixerKind::Gdp) {
            ++count;
        }
    }
    return count;
}

int Mistral5Config::num_attn_blocks() const {
    int count = 0;
    for (const BlockSpec& block : blocks) {
        if (block.mixer == MixerKind::SparseMqa) {
            ++count;
        }
    }
    return count;
}

int Mistral5Config::num_moe_blocks() const {
    int count = 0;
    for (const BlockSpec& block : blocks) {
        if (block.ffn == FfnKind::Moe) {
            ++count;
        }
    }
    return count;
}

std::vector<int> Mistral5Config::moe_sublayers() const {
    std::vector<int> layers;
    for (const BlockSpec& block : blocks) {
        if (block.ffn == FfnKind::Moe) {
            layers.push_back(block.ffn_sublayer);
        }
    }
    return layers;
}

bool Mistral5Config::is_mistral5_json(std::string_view json) {
    const auto root = Json::parse(json, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        return false;
    }
    const auto type_it = root.find("model_type");
    if (type_it != root.end() && type_it->is_string()) {
        const auto type = type_it->get<std::string>();
        if (type == "mistral_large5" || type == "mistral5") {
            return true;
        }
    }
    const auto pat_it = root.find("hybrid_layer_pattern");
    const auto gdp_it = root.find("gdp");
    const auto res_it = root.find("residual");
    return pat_it != root.end() && pat_it->is_string() && !pat_it->get<std::string>().empty() &&
           gdp_it != root.end() && gdp_it->is_object() && res_it != root.end() &&
           res_it->is_object() && res_it->contains("wide_residual");
}

std::filesystem::path Mistral5Config::config_path(const std::filesystem::path& dir) {
    std::error_code error;
    const auto params = dir / "params.json";
    if (std::filesystem::is_regular_file(params, error)) {
        return params;
    }
    return dir / "config.json";
}

Result<Mistral5Config> Mistral5Config::parse(std::string_view json) {
    const auto root = Json::parse(json, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        return fail(ErrorCode::Format, "params.json is not a JSON object");
    }

    Mistral5Config c;
    auto hidden = require_int(root, "dim", 1);
    if (!hidden) {
        return forward_error(hidden);
    }
    c.hidden_size = *hidden;

    auto n_layers = require_int(root, "n_layers", 1);
    if (!n_layers) {
        return forward_error(n_layers);
    }
    c.num_sublayers = *n_layers;

    auto head_dim = require_int(root, "head_dim", 1);
    if (!head_dim) {
        return forward_error(head_dim);
    }
    c.head_dim = *head_dim;

    auto hidden_dim = require_int(root, "hidden_dim", 1);
    if (!hidden_dim) {
        return forward_error(hidden_dim);
    }
    c.intermediate_size = *hidden_dim;

    auto n_heads = require_int(root, "n_heads", 1);
    if (!n_heads) {
        return forward_error(n_heads);
    }
    c.num_heads = *n_heads;

    auto n_kv_heads = require_int(root, "n_kv_heads", 1);
    if (!n_kv_heads) {
        return forward_error(n_kv_heads);
    }
    c.num_kv_heads = *n_kv_heads;
    if (c.num_kv_heads != 1) {
        return fail(ErrorCode::Unsupported, "params.json: Mistral 5 requires n_kv_heads == 1");
    }

    auto vocab = require_int(root, "vocab_size", 1);
    if (!vocab) {
        return forward_error(vocab);
    }
    c.vocab_size = *vocab;

    auto eps = require_float(root, "norm_eps");
    if (!eps) {
        return forward_error(eps);
    }
    c.rms_norm_eps = *eps;

    int max_pos = 0;
    if (const auto it = root.find("max_position_embeddings");
        it != root.end() && it->is_number_integer()) {
        max_pos = std::max(max_pos, it->get<int>());
    }
    if (const auto it = root.find("max_seq_len"); it != root.end() && it->is_number_integer()) {
        max_pos = std::max(max_pos, it->get<int>());
    }
    c.max_position_embeddings = max_pos > 0 ? max_pos : 128000;

    c.tied_embeddings = root.value("tied_embeddings", false);
    c.unemb_logits_in_fp32 = root.value("unemb_logits_in_fp32", true);

    auto naming = require_string(root, "layer_naming_convention");
    if (!naming) {
        return forward_error(naming);
    }
    if (*naming != "megatron") {
        return fail(ErrorCode::Unsupported,
                    "params.json: layer_naming_convention must be megatron");
    }

    auto nope = require_string(root, "nope");
    if (!nope) {
        return forward_error(nope);
    }
    if (*nope != "nope") {
        return fail(ErrorCode::Unsupported, "params.json: Mistral 5 expects nope == \"nope\"");
    }

    auto ffn_type = require_string(root, "ffn_type");
    if (!ffn_type) {
        return forward_error(ffn_type);
    }
    if (*ffn_type != "squared_relu") {
        return fail(ErrorCode::Unsupported, "params.json: ffn_type must be squared_relu");
    }

    auto clamp = require_float(root, "squared_relu_tanh_clamp_scale");
    if (!clamp) {
        return forward_error(clamp);
    }
    if (*clamp <= 0.0f) {
        return fail(ErrorCode::Format, "params.json: squared_relu_tanh_clamp_scale must be > 0");
    }
    c.clamp_scale = *clamp;

    auto pattern = require_string(root, "hybrid_layer_pattern");
    if (!pattern) {
        return forward_error(pattern);
    }
    c.hybrid_layer_pattern = *pattern;
    if (static_cast<int>(c.hybrid_layer_pattern.size()) != c.num_sublayers) {
        return fail(ErrorCode::Format,
                    "params.json: hybrid_layer_pattern length ({}) must match n_layers ({})",
                    c.hybrid_layer_pattern.size(), c.num_sublayers);
    }

    // Wide residual configuration.
    const Json* residual = find_object(root, "residual");
    if (residual == nullptr) {
        return fail(ErrorCode::Format, "params.json: missing residual object");
    }
    const Json* wide = find_object(*residual, "wide_residual");
    if (wide == nullptr) {
        return fail(ErrorCode::Format, "params.json: missing residual.wide_residual object");
    }
    auto num_res = require_int(*wide, "num_residuals", 1);
    if (!num_res) {
        return forward_error(num_res);
    }
    c.num_residual_streams = *num_res;
    if (wide->value("wide_embedding", false)) {
        return fail(ErrorCode::Unsupported, "params.json: wide_embedding is not supported");
    }
    const Json* retention = find_object(*wide, "retention");
    if (retention == nullptr) {
        return fail(ErrorCode::Format, "params.json: missing wide_residual.retention object");
    }
    auto max_forget = require_float(*retention, "max_forget");
    if (!max_forget) {
        return forward_error(max_forget);
    }
    c.wide_residual_max_forget = *max_forget;

    // Gated DeltaProduct (GDP) configuration.
    const Json* gdp = find_object(root, "gdp");
    if (gdp == nullptr) {
        return fail(ErrorCode::Format, "params.json: missing gdp object");
    }
    auto qk_heads = require_int(*gdp, "n_qk_heads", 1);
    auto v_heads = require_int(*gdp, "n_v_heads", 1);
    auto qk_dim = require_int(*gdp, "qk_head_dim", 1);
    auto v_dim = require_int(*gdp, "v_head_dim", 1);
    auto conv_k = require_int(*gdp, "conv_kernel_size", 1);
    auto householder = require_int(*gdp, "num_householder", 1);
    auto out_gate = require_string(*gdp, "output_gate");
    if (!qk_heads || !v_heads || !qk_dim || !v_dim || !conv_k || !householder || !out_gate) {
        return fail(ErrorCode::Format, "params.json: incomplete gdp configuration");
    }
    if (*qk_heads != *v_heads) {
        return fail(ErrorCode::Unsupported, "params.json: gdp n_qk_heads must equal n_v_heads");
    }
    if (*out_gate != "mamba2") {
        return fail(ErrorCode::Unsupported, "params.json: gdp output_gate must be mamba2");
    }
    c.gdp_num_qk_heads = *qk_heads;
    c.gdp_num_v_heads = *v_heads;
    c.gdp_qk_head_dim = *qk_dim;
    c.gdp_v_head_dim = *v_dim;
    c.gdp_conv_kernel = *conv_k;
    c.gdp_num_householder = *householder;

    if (const Json* decay = find_object(*gdp, "decay")) {
        const auto act = decay->value("activation", std::string("softplus"));
        if (act != "softplus") {
            return fail(ErrorCode::Unsupported,
                        "params.json: gdp decay activation must be softplus");
        }
        const auto lb = decay->find("lower_bound");
        if (lb != decay->end() && !lb->is_null()) {
            if (!lb->is_number()) {
                return fail(ErrorCode::Format, "params.json: gdp decay lower_bound is invalid");
            }
            c.gdp_decay_lower_bound = lb->get<float>();
        }
    }

    // DSA sparse MQA and lightning indexer configuration.
    const Json* dsa = find_object(root, "dsa");
    if (dsa == nullptr) {
        return fail(ErrorCode::Format, "params.json: missing dsa object");
    }
    auto topk = require_int(*dsa, "topk", 1);
    auto idx_heads = require_int(*dsa, "n_heads", 1);
    auto idx_dim = require_int(*dsa, "head_dim", 1);
    if (!topk || !idx_heads || !idx_dim) {
        return fail(ErrorCode::Format, "params.json: incomplete dsa configuration");
    }
    if (dsa->value("rope_head_dim", 0) != 0) {
        return fail(ErrorCode::Unsupported, "params.json: dsa rope_head_dim must be 0 (NoPE)");
    }
    if (dsa->value("ssmax_scaling", false)) {
        return fail(ErrorCode::Unsupported, "params.json: dsa ssmax_scaling is not supported");
    }
    c.index_topk = *topk;
    c.index_heads = *idx_heads;
    c.index_head_dim = *idx_dim;
    c.indexer_norm_eps = dsa->value("norm_eps", 1e-6f);
    c.dsa_fp8_indexer = dsa->value("fp8_indexer", true);
    c.dsa_fp8_kv_cache = dsa->value("fp8_kv_cache", true);

    std::vector<std::string> sharing;
    if (const auto it = dsa->find("sharing"); it != dsa->end() && it->is_string()) {
        sharing = split_comma(it->get<std::string>());
        if (static_cast<int>(sharing.size()) != c.num_sublayers) {
            return fail(ErrorCode::Format, "params.json: dsa.sharing length must match n_layers");
        }
    }

    // Latent shortcut MoE configuration.
    const Json* moe = find_object(root, "moe");
    if (moe == nullptr) {
        return fail(ErrorCode::Format, "params.json: missing moe object");
    }
    auto num_exp = require_int(*moe, "num_experts", 1);
    auto per_tok = require_int(*moe, "num_experts_per_tok", 1);
    auto exp_hidden = require_int(*moe, "expert_hidden_dim", 1);
    auto exp_latent = require_int(*moe, "expert_latent_dim", 1);
    if (!num_exp || !per_tok || !exp_hidden || !exp_latent) {
        return fail(ErrorCode::Format, "params.json: incomplete moe configuration");
    }
    if (*per_tok > *num_exp) {
        return fail(ErrorCode::Format, "params.json: num_experts_per_tok exceeds num_experts");
    }
    if (*exp_hidden % 32 != 0 || *exp_latent % 32 != 0) {
        return fail(ErrorCode::Format,
                    "params.json: MXFP4 expert_hidden_dim and expert_latent_dim must be "
                    "multiples of 32");
    }
    if (!moe->value("shortcut_moe_pos1", false)) {
        return fail(ErrorCode::Unsupported, "params.json: moe.shortcut_moe_pos1 must be true");
    }
    if (!moe->value("expert_latent_rms_norm", false)) {
        return fail(ErrorCode::Unsupported, "params.json: moe.expert_latent_rms_norm must be true");
    }
    const auto renorm = moe->value("renorm_strategy", std::string("NORMALIZED_SIGMOID"));
    if (renorm != "NORMALIZED_SIGMOID") {
        return fail(ErrorCode::Unsupported,
                    "params.json: moe.renorm_strategy must be NORMALIZED_SIGMOID");
    }
    const auto bias_space = moe->value("router_bias_space", std::string("score"));
    if (bias_space == "score") {
        c.router_bias_space = RouterBiasSpace::Score;
    } else if (bias_space == "logit") {
        c.router_bias_space = RouterBiasSpace::Logit;
    } else {
        return fail(ErrorCode::Unsupported, "params.json: unknown moe.router_bias_space {}",
                    bias_space);
    }
    c.num_experts = *num_exp;
    c.experts_per_token = *per_tok;
    c.moe_intermediate_size = *exp_hidden;
    c.moe_latent_size = *exp_latent;
    c.num_shared_experts = moe->value("num_shared_experts", 1);
    if (c.num_shared_experts < 1) {
        return fail(ErrorCode::Unsupported, "params.json: num_shared_experts must be at least 1");
    }
    c.routed_scaling_factor = moe->value("routed_scale", 1.0f);
    c.use_load_balancing_bias = moe->value("use_load_balancing_bias", true);

    const Json* converted = find_object(root, "converted");
    c.packed_mxfp4_routed_experts =
        converted != nullptr && converted->value("PackMxfp4RoutedExperts", false);
    if (!c.packed_mxfp4_routed_experts) {
        return fail(ErrorCode::Unsupported,
                    "params.json: Mistral 5 requires packed MXFP4 routed experts "
                    "(converted.PackMxfp4RoutedExperts == true)");
    }

    // Parse hybrid_layer_pattern into decoder blocks.
    int gdp_count = 0;
    int attn_count = 0;
    int moe_count = 0;
    for (int i = 0; i < c.num_sublayers; ++i) {
        const char sym = c.hybrid_layer_pattern[static_cast<std::size_t>(i)];
        if (sym == 'M' || sym == '*') {
            BlockSpec block;
            block.block_index = static_cast<int>(c.blocks.size());
            block.mixer_sublayer = i;
            if (sym == 'M') {
                block.mixer = MixerKind::Gdp;
                block.gdp_index = gdp_count++;
            } else {
                block.mixer = MixerKind::SparseMqa;
                block.attn_index = attn_count++;
                if (sharing.empty()) {
                    block.has_indexer = true;
                } else {
                    const std::string& mode = sharing[static_cast<std::size_t>(i)];
                    if (mode == "full") {
                        block.has_indexer = true;
                    } else if (mode == "shared") {
                        return fail(ErrorCode::Unsupported,
                                    "params.json: shared DSA indexers are not supported");
                    } else {
                        return fail(ErrorCode::Format,
                                    "params.json: attention sublayer {} has dsa.sharing \"{}\"", i,
                                    mode);
                    }
                }
            }
            c.blocks.push_back(block);
        } else if (sym == '-' || sym == 'E') {
            if (c.blocks.empty() || c.blocks.back().ffn != FfnKind::None) {
                return fail(ErrorCode::Format,
                            "params.json: unexpected FFN symbol '{}' at sublayer {}", sym, i);
            }
            if (sym == '-') {
                c.blocks.back().ffn = FfnKind::Dense;
                c.blocks.back().ffn_sublayer = i;
            } else {
                // Shortcut MoE (shortcut_moe_pos1) fuses the MoE sublayer into the preceding
                // mixer's checkpoint namespace (layers.<mixer_sublayer>.*).
                c.blocks.back().ffn = FfnKind::Moe;
                c.blocks.back().ffn_sublayer = c.blocks.back().mixer_sublayer;
                c.blocks.back().moe_index = moe_count++;
            }
        } else {
            return fail(ErrorCode::Format,
                        "params.json: unknown symbol '{}' in hybrid_layer_pattern at {}", sym, i);
        }
    }
    if (c.blocks.empty()) {
        return fail(ErrorCode::Format, "params.json: hybrid_layer_pattern produced no blocks");
    }
    c.num_blocks = static_cast<int>(c.blocks.size());
    return c;
}

Result<Mistral5Config> Mistral5Config::load(const std::filesystem::path& path) {
    auto text = read_text_file(path);
    if (!text) {
        return forward_error(text);
    }
    return parse(*text);
}

Result<Mistral5Config> Mistral5Config::load_dir(const std::filesystem::path& dir) {
    return load(config_path(dir));
}

} // namespace macinfer::mistral5
