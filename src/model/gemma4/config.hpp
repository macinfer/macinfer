// The Gemma 4 text configuration, read from config.json (design doc: Models and weight
// formats; ADR-099).
//
// google/gemma-4-26B-A4B-it stores its language model fields inside "text_config" under a
// top-level object with model_type "gemma4". This parser accepts both that nested layout and
// a standalone "gemma4_text" object.
//
// Each layer uses either sliding-window attention (head_dim 256, 8 KV heads, standard RoPE)
// or full global attention (global_head_dim 512, 2 KV heads, attention_k_eq_v, proportional
// RoPE). Every layer runs a dense GeGLU block in parallel with a 128-expert top-8 MoE block.
#pragma once

#include <filesystem>
#include <string_view>
#include <vector>

#include "core/error.hpp"

namespace macinfer::gemma4 {

enum class AttentionKind {
    Sliding,
    Full,
};

struct RopeConfig {
    bool proportional = false;
    float theta = 10000.0f;
    float partial_rotary_factor = 1.0f;
    float factor = 1.0f;
};

struct Gemma4Config {
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_layers = 0;
    int vocab_size = 0;
    int max_position_embeddings = 0;
    int eos_token_id = 1;
    float rms_norm_eps = 1e-6f;
    bool tie_word_embeddings = true;
    // 0 means no final logit softcapping.
    float final_logit_softcap = 0.0f;

    // Attention. Full layers can override head_dim and num_kv_heads and reuse K as V.
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int global_head_dim = 0;
    int num_global_kv_heads = 0;
    bool attention_k_eq_v = false;
    int sliding_window = 0;
    std::vector<AttentionKind> layer_types;
    RopeConfig sliding_rope;
    RopeConfig full_rope;

    // Sparse MoE block, run in parallel with the dense MLP when enable_moe_block is true.
    bool enable_moe_block = false;
    int num_experts = 0;
    int top_k_experts = 0;
    int moe_intermediate_size = 0;

    // Rounds KV cache writes to bfloat16 on the CPU to match the GPU cache format (ADR-080).
    bool bf16_kv_cache = false;

    bool is_full(int layer) const;
    int head_dim_of(int layer) const;
    int kv_heads_of(int layer) const;
    bool k_eq_v_of(int layer) const;
    const RopeConfig& rope_of(int layer) const;

    static Result<Gemma4Config> parse(std::string_view json);
    static Result<Gemma4Config> load(const std::filesystem::path& config_json);
};

} // namespace macinfer::gemma4
