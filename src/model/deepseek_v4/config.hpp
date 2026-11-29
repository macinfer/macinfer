// The DeepSeek-V4 configuration, read from config.json (design doc: Models and weight
// formats). Milestone 8 builds the V4 port on it (ADR-042).
//
// A V4 layer has one of three attention kinds. Its compress ratio in config.json sets the
// kind. The first num_hash_layers layers pick their experts from the token ID ("hash
// routing"), and the other layers from router scores. The hidden state has hc_mult copies
// ("hyper-connections"). The dense weights are FP8 E4M3 in blocks of 128 by 128 with
// power-of-two scales, and the routed experts are FP4.
//
// For example, DeepSeek-V4-Flash-0731 has 43 layers, hidden size 4096, 64 query heads of
// size 512 that share one key-value head, and 256 experts with 6 active per token plus
// one shared expert.
#pragma once

#include <filesystem>
#include <string_view>
#include <vector>

#include "core/error.hpp"

namespace macinfer::deepseek_v4 {

// The FP8 weights and the FP8 rounding of the activations work in blocks of this size.
// DeepSeek's reference code fixes it, and the parser rejects other block sizes.
inline constexpr int kFp8Block = 128;

// The attention of a layer, from its compress ratio.
enum class AttentionKind {
    // Ratio 0: attention to the last sliding_window tokens only.
    Window,
    // Ratio 4, compressed sparse attention (CSA): one cache entry for each 4 tokens,
    // with overlapping windows. The Lightning Indexer picks index_topk entries for each
    // query, and the sliding window adds the recent tokens.
    Csa,
    // Every other ratio, heavily compressed attention (HCA): one cache entry for each
    // ratio tokens. Each query reads every entry, and the sliding window adds the recent
    // tokens.
    Hca,
};

// The function that turns router logits into expert scores.
enum class ScoreFunction { Softmax, Sigmoid, SqrtSoftplus };

struct YarnScaling {
    float factor = 1.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    int original_max_position = 0;
};

// The DSpark drafter of the checkpoint's "mtp.*" tensors (dspark.hpp, ADR-063). The engine
// does not decode with it (ADR-041). bench_v4_dspark measures how often its drafts are right.
struct DsparkConfig {
    // The window layers after the last layer: the compress_ratios entries after num_layers,
    // each 0. 0 stages: the checkpoint has no drafter.
    int stages = 0;
    // Tokens per block: the main model's next token, then block_size - 1 noise tokens. The
    // drafter writes one draft for each position of the block.
    int block_size = 0;
    int noise_token = 0;
    // The main model's layers whose streams the drafter reads, as the mean of their hc streams.
    std::vector<int> target_layers;
    // The width of the Markov head's embedding of the previous token.
    int markov_rank = 0;
};

struct DeepseekV4Config {
    int hidden_size = 0;
    int num_layers = 0;
    int vocab_size = 0;
    int max_position_embeddings = 0;
    float rms_norm_eps = 1e-6f;
    int bos_token_id = 0;
    int eos_token_id = 0;

    // Attention. Every query head and the one key-value head have head_dim values. RoPE
    // applies to the last rope_head_dim of them.
    int num_heads = 0;
    int head_dim = 0;
    int rope_head_dim = 0;
    // The queries go through a low-rank step of q_lora_rank values.
    int q_lora_rank = 0;
    // The output projection splits the heads into o_groups groups. Each group goes
    // through its own low-rank step of o_lora_rank values.
    int o_groups = 0;
    int o_lora_rank = 0;
    int sliding_window = 0;
    // One entry per layer. config.json has more entries than layers: the extra ones are
    // for the DSpark stages (DsparkConfig::stages).
    std::vector<int> compress_ratios;

    // The Lightning Indexer of the CSA layers.
    int index_heads = 0;
    int index_head_dim = 0;
    int index_topk = 0;

    // RoPE. Window layers use rope_theta without YaRN. Compressed layers use
    // compress_rope_theta with YaRN, as DeepSeek's reference code does.
    float rope_theta = 0.0f;
    float compress_rope_theta = 0.0f;
    YarnScaling rope_scaling;

    // Hyper-connections: hc_mult copies of the hidden state, mixed by a Sinkhorn
    // normalization of hc_sinkhorn_iters steps.
    int hc_mult = 0;
    int hc_sinkhorn_iters = 0;
    float hc_eps = 1e-6f;

    // Experts. The router weights of a token's experts sum to 1 for the sigmoid and
    // sqrtsoftplus scores and are then multiplied by routed_scaling_factor.
    int num_experts = 0;
    int num_shared_experts = 0;
    int experts_per_token = 0;
    int moe_intermediate_size = 0;
    int num_hash_layers = 0;
    ScoreFunction score_function = ScoreFunction::SqrtSoftplus;
    float routed_scaling_factor = 1.0f;
    // The expert activation clamps its two inputs at this limit.
    float swiglu_limit = 0.0f;

    // inference/model.py keeps its KV caches in the default dtype, bfloat16 for the published
    // checkpoint ("torch_dtype" in config.json). The FP8 and FP4 round trips give values that
    // bfloat16 holds exactly, so only the RoPE values of a row round. The small test model
    // and the fixtures ran in float32. With true, the CPU reference rounds its window rows
    // and compressed entries to bfloat16 (ADR-082). The GPU runner always keeps bfloat16.
    bool bf16_kv_cache = false;

    DsparkConfig dspark;

    // The attention of a layer or of a DSpark stage: layer num_layers + stage.
    AttentionKind attention(int layer) const;
    bool hash_routed(int layer) const { return layer < num_hash_layers; }
    // The main layers and the DSpark stages: the layer numbers that the weights use.
    int all_layers() const { return num_layers + dspark.stages; }
    int nope_head_dim() const { return head_dim - rope_head_dim; }

    static Result<DeepseekV4Config> parse(std::string_view json);
    static Result<DeepseekV4Config> load(const std::filesystem::path& config_json);
};

} // namespace macinfer::deepseek_v4
