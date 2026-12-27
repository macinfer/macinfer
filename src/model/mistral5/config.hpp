// Configuration of the Mistral 5 family (NemoChonk Nano 95B-A7B and Flash 422B-A24B), read
// from params.json or a converted config.json (design doc: Models and weight formats).
//
// Each checkpoint lists sublayers in `hybrid_layer_pattern`:
//   - `M`: Gated DeltaProduct (GDP) linear attention mixer
//   - `*`: NoPE Sparse Multi-Query Attention (MQA) with a DSA lightning indexer
//   - `-`: Dense clamped squared-ReLU feed-forward sublayer
//   - `E`: Latent shortcut Mixture of Experts (512 MXFP4 routed experts + 1 shared expert)
//
// Sublayers group into decoder blocks: each mixer (`M` or `*`) starts a block, and an
// immediately following feed-forward (`-` or `E`) belongs to that same block. A mixer followed
// by another mixer has no feed-forward sublayer.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"

namespace macinfer::mistral5 {

enum class MixerKind {
    Gdp,
    SparseMqa,
};

enum class FfnKind {
    None,
    Dense,
    Moe,
};

enum class RouterBiasSpace {
    Score,
    Logit,
};

struct BlockSpec {
    int block_index = 0;
    int mixer_sublayer = -1; // checkpoint layers.<N> index for the mixer
    int ffn_sublayer = -1;   // checkpoint layers.<N> index for the FFN/MoE, or -1 for None
    MixerKind mixer = MixerKind::Gdp;
    FfnKind ffn = FfnKind::None;
    bool has_indexer = false; // true when SparseMqa owns a full DSA indexer
    int gdp_index = -1;       // 0..num_gdp_blocks-1 for GDP blocks
    int attn_index = -1;      // 0..num_attn_blocks-1 for SparseMqa blocks
    int moe_index = -1;       // 0..num_moe_blocks-1 for MoE blocks
};

struct Mistral5Config {
    int hidden_size = 0;
    int num_sublayers = 0;
    int num_blocks = 0;
    int vocab_size = 0;
    int max_position_embeddings = 0;
    int intermediate_size = 0;
    float rms_norm_eps = 1e-5f;
    bool tied_embeddings = false;
    float clamp_scale = 16.0f;
    bool unemb_logits_in_fp32 = true;

    std::string hybrid_layer_pattern;
    std::vector<BlockSpec> blocks;

    // Wide residual streams.
    int num_residual_streams = 3;
    float wide_residual_max_forget = 0.1f;

    // Gated DeltaProduct (GDP) linear attention.
    int gdp_num_qk_heads = 0;
    int gdp_num_v_heads = 0;
    int gdp_qk_head_dim = 0;
    int gdp_v_head_dim = 0;
    int gdp_conv_kernel = 4;
    int gdp_num_householder = 3;
    std::optional<float> gdp_decay_lower_bound;

    // NoPE Sparse MQA and DSA lightning indexer.
    int num_heads = 0;
    int num_kv_heads = 1;
    int head_dim = 256;
    int index_topk = 2048;
    int index_heads = 0;
    int index_head_dim = 128;
    float indexer_norm_eps = 1e-6f;
    bool dsa_fp8_indexer = true;
    bool dsa_fp8_kv_cache = true;
    // Matches the GPU runner's bfloat16 K, V, and indexer caches in parity tests (ADR-080).
    bool bf16_kv_cache = false;

    // Latent shortcut Mixture of Experts.
    int num_experts = 0;
    int experts_per_token = 0;
    int moe_intermediate_size = 0;
    int moe_latent_size = 0;
    int num_shared_experts = 1;
    float routed_scaling_factor = 1.0f;
    bool use_load_balancing_bias = true;
    RouterBiasSpace router_bias_space = RouterBiasSpace::Score;
    bool packed_mxfp4_routed_experts = true;

    int gdp_q_dim() const { return gdp_num_qk_heads * gdp_qk_head_dim; }
    int gdp_k_dim() const { return gdp_num_qk_heads * gdp_num_householder * gdp_qk_head_dim; }
    int gdp_v_dim() const { return gdp_num_v_heads * gdp_num_householder * gdp_v_head_dim; }
    int gdp_out_dim() const { return gdp_num_v_heads * gdp_v_head_dim; }
    int gdp_conv_channels() const { return gdp_q_dim() + gdp_k_dim() + gdp_v_dim(); }
    int stream_size() const { return num_residual_streams * hidden_size; }
    int shared_intermediate_size() const { return moe_intermediate_size * num_shared_experts; }

    int num_gdp_blocks() const;
    int num_attn_blocks() const;
    int num_moe_blocks() const;
    std::vector<int> moe_sublayers() const;

    // True when json describes a Mistral 5 params.json or converted config.json.
    static bool is_mistral5_json(std::string_view json);
    // Returns params.json if present in dir, otherwise config.json.
    static std::filesystem::path config_path(const std::filesystem::path& dir);

    static Result<Mistral5Config> parse(std::string_view json);
    static Result<Mistral5Config> load(const std::filesystem::path& path);
    static Result<Mistral5Config> load_dir(const std::filesystem::path& dir);
};

} // namespace macinfer::mistral5
