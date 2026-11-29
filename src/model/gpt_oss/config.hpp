// The gpt-oss configuration, read from config.json (design doc: Models and weight formats).
//
// gpt-oss-20b: 24 layers, hidden size 2880, 64 query heads and 8 key-value heads of size
// 64, 32 experts with 4 active per token, sliding-window attention (128 tokens) on every
// other layer, and YaRN rope scaling by 32. The experts are MXFP4; everything else is BF16.
#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "experts/repack.hpp"

namespace macinfer::gpt_oss {

struct YarnScaling {
    float factor = 1.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    int original_max_position = 4096;
    // Rounds the YaRN correction range to whole dimensions. transformers takes true when
    // config.json has no "truncate"; gpt-oss sets false.
    bool truncate = true;
};

struct GptOssConfig {
    int hidden_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int num_experts = 0;
    int experts_per_token = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    int sliding_window = 0;
    int max_position_embeddings = 0;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 0.0f;
    // The expert activation: gate * sigmoid(alpha * gate) * (up + 1), with gate clamped
    // above at limit and up clamped to [-limit, limit]. config.json has the limit; alpha
    // is transformers' default, because the file does not list it.
    float swiglu_alpha = 1.702f;
    float swiglu_limit = 7.0f;
    YarnScaling rope_scaling;
    // One entry per layer: true for sliding-window attention, false for full attention.
    std::vector<bool> sliding_layers;
    int eos_token_id = 0;
    int pad_token_id = 0;
    bool attention_bias = true;
    bool tie_word_embeddings = false;
    std::string quant_method; // "mxfp4" for the released checkpoints

    int q_dim() const { return num_heads * head_dim; }
    int kv_dim() const { return num_kv_heads * head_dim; }

    static Result<GptOssConfig> parse(std::string_view json);
    static Result<GptOssConfig> load(const std::filesystem::path& config_json);
};

// The six tensors per layer that hold the experts, as suffixes of
// "model.layers.<L>.mlp.experts.".
const std::vector<std::string>& expert_part_names();

// The checkpoint name of a layer tensor: layer_tensor(3, "self_attn.q_proj.weight").
std::string layer_tensor(int layer, std::string_view suffix);

// Tells the repack tool where the expert weights of gpt-oss live.
experts::RepackSpec repack_spec(const GptOssConfig& config);

} // namespace macinfer::gpt_oss
