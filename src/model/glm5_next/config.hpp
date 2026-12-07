// The GLM-5.3-Flash (`glm5_next`) configuration, read from config.json (design doc: Models and
// weight formats). Stage 2 of issue #26 ports Glm5NextTextConfig of Hugging Face transformers
// 5.26.0 as the CPU reference.
//
// The release config.json keeps text fields inside "text_config" and quantization metadata in
// top-level "quantization_config". The parser reads both that nested layout and a flat text
// config.
//
// A GLM-5.3-Flash model has three layer layouts:
//   - Dense KDA layers (layers 0 to 2): Kimi Delta Attention + dense clamped-SwiGLU MLP.
//   - Sparse DSA layers (layers 3, 7, ..., 43): NoPE MLA with pooled-key indexer + MoE.
//   - Sparse KDA layers (the remaining 31 layers): Kimi Delta Attention + MoE.
//
// Every layer runs inside 4-stream Sinkhorn hyper-connections (hc_mult = 4). The final collapse
// before the output norm is an unweighted mean over the streams.
#pragma once

#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

#include "core/error.hpp"

namespace macinfer::glm5_next {

enum class AttentionKind {
    // Kimi Delta Attention: linear attention with depthwise conv1d and per-channel decay.
    Kda,
    // DeepSeek Sparse Attention: NoPE MLA with a 4-token pooled-key indexer.
    Dsa,
};

enum class MlpKind {
    Dense,
    Sparse,
};

struct Glm5NextConfig {
    int hidden_size = 0;
    int num_layers = 0;
    int vocab_size = 0;
    int max_position_embeddings = 0;
    int intermediate_size = 0;
    int moe_intermediate_size = 0;
    float rms_norm_eps = 1e-5f;
    float swiglu_limit = 10.0f;

    std::vector<AttentionKind> attention_kinds;
    std::vector<MlpKind> mlp_kinds;

    // Sinkhorn hyper-connections (mHC).
    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;

    // Kimi Delta Attention (KDA).
    int linear_num_heads = 0;
    int linear_head_dim = 0;
    int linear_conv_kernel = 0;
    std::optional<float> linear_lower_bound;

    // DeepSeek Sparse Attention (DSA, pure NoPE MLA).
    int num_heads = 0;
    int num_kv_heads = 0;
    int q_lora_rank = 0;
    int kv_lora_rank = 0;
    int qk_nope_head_dim = 0;
    int qk_rope_head_dim = 0;
    int v_head_dim = 0;

    // Pooled-key DSA indexer.
    int index_heads = 0;
    int index_head_dim = 0;
    int index_kpool = 0;
    int index_topk = 0;
    bool index_kpool_always_select_tail = true;

    // Mixture of experts.
    int num_experts = 0;
    int num_shared_experts = 0;
    int experts_per_token = 0;
    int n_group = 1;
    int topk_group = 1;
    bool norm_topk_prob = true;
    float routed_scaling_factor = 1.0f;

    // Multi-token prediction drafter layers stored after the text layers (excluded from repack).
    int mtp_layers = 0;

    // FP8 E4M3 weights with 128 x 128 float32 block scales.
    bool fp8 = false;

    AttentionKind attention_kind(int layer) const;
    MlpKind mlp_kind(int layer) const;
    bool is_moe(int layer) const { return mlp_kind(layer) == MlpKind::Sparse; }
    int qkv_dim() const { return linear_num_heads * linear_head_dim; }
    int conv_channels() const { return 3 * qkv_dim(); }
    int stream_size() const { return hc_mult * hidden_size; }
    int shared_intermediate_size() const { return moe_intermediate_size * num_shared_experts; }
    int index_groups() const { return index_topk / index_kpool; }
    int index_pick_width() const {
        return index_topk + (index_kpool_always_select_tail ? index_kpool - 1 : 0);
    }

    static Result<Glm5NextConfig> parse(std::string_view json);
    static Result<Glm5NextConfig> load(const std::filesystem::path& config_json);
};

} // namespace macinfer::glm5_next
