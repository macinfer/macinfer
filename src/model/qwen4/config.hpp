// The Qwen 4 configuration, read from config.json (design doc: Models and weight formats).
// Milestone 11 builds the Qwen 4 port on it, with the qwen4_moe code of Hugging Face
// transformers 5.26.0 as the reference.
//
// The release's config.json keeps the text model's keys in "text_config". The parser reads
// the release's names.
//
// A Qwen 4 model has two kinds of layers. Most layers are Gated DeltaNet layers: a linear
// attention that keeps a fixed-size state per head instead of a key-value cache. Every
// fourth layer is a Qwen Sparse Attention (QSA) layer: an indexer scores groups of past
// tokens, and the attention reads only the tokens of the best groups. Every layer ends with
// a mixture of experts and one shared expert.
//
// The hidden state is hc_count copies of hidden_size values ("streams"). A gated residual
// mixes them into one input before each block, and adds the block's output back to each
// stream with its own weight. One layer also adds hashed n-gram embeddings (PLE).
//
// For example, Qwen4-35B-A3B has 40 layers with hidden size 2048 and 4 streams. Its QSA
// layers have 16 query heads and 2 key-value heads of 256 values. It has 256 experts with 8
// active per token, and 16 n-gram rows of 128 values per token in layer 1.
#pragma once

#include <filesystem>
#include <string_view>
#include <vector>

#include "core/error.hpp"

namespace macinfer::qwen4 {

enum class LayerKind {
    // Gated DeltaNet: a linear attention with a state of [key dim][value dim] per value head.
    DeltaNet,
    // Qwen Sparse Attention: grouped-query attention over the tokens that an indexer picks.
    SparseAttention,
};

struct Qwen4Config {
    int hidden_size = 0;
    int num_layers = 0;
    int vocab_size = 0;
    int max_position_embeddings = 0;
    // The token that ends a document. The n-gram hashes start again after it.
    int eos_token_id = 0;
    float rms_norm_eps = 1e-6f;
    // One entry per layer, from layer_types.
    std::vector<LayerKind> layer_kinds;

    // Sparse attention. Only the first rotary_dim values of a head turn with RoPE.
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int rotary_dim = 0;
    float rope_theta = 0.0f;
    // The indexer: index_heads query heads and one key head of index_head_dim values. It
    // averages the keys of each group of compress_ratio tokens, and keeps the best
    // index_budget / compress_ratio groups for each query.
    int index_heads = 0;
    int index_head_dim = 0;
    int index_budget = 0;
    int compress_ratio = 0;

    // Gated DeltaNet. Each query and key head serves linear_value_heads / linear_key_heads
    // value heads. A short causal convolution of linear_conv_kernel taps runs on the queries,
    // keys and values first.
    int linear_key_heads = 0;
    int linear_value_heads = 0;
    int linear_key_dim = 0;
    int linear_value_dim = 0;
    int linear_conv_kernel = 0;

    // Experts. With norm_topk_prob, the router weights of a token's experts sum to 1.
    int num_experts = 0;
    int experts_per_token = 0;
    int moe_intermediate_size = 0;
    int shared_intermediate_size = 0;
    bool norm_topk_prob = true;

    // Streams of the gated residual, and the rank of its gate.
    int hc_count = 0;
    int hc_lowrank = 0;

    // The n-gram embeddings (PLE). ple_layer is the 0-based layer that adds them before its
    // first block, or -1 for none. The release names it "ple_layer_ids" counted from 1.
    int ple_layer = -1;
    int ple_embed_dim = 0;
    int ple_conv_kernel = 0;
    // Hashes of the last 2 to ngram_size tokens, heads_per_ngram hashes for each length.
    int ngram_size = 0;
    int heads_per_ngram = 0;

    // The release's multi-token prediction layers. The engine does not run them yet.
    int mtp_layers = 0;

    // The routed experts are FP8 E4M3 with float32 scales per 128 x 128 block, and the
    // n-gram table FP8 with one bfloat16 scale. Every other weight stays BF16.
    bool fp8 = false;

    // transformers keeps the caches in the model's dtype. config.json gives bfloat16 for the
    // release, and the small test model has none, so float32. With true, the CPU reference
    // rounds what the attention stores to bfloat16: the keys, the values, the indexer's keys
    // of the unfinished group, and the group keys.
    bool bf16_kv_cache = false;

    LayerKind kind(int layer) const;
    int linear_key_size() const { return linear_key_heads * linear_key_dim; }
    int linear_value_size() const { return linear_value_heads * linear_value_dim; }
    // The channels of the DeltaNet convolution: queries, keys, then values.
    int linear_conv_channels() const { return 2 * linear_key_size() + linear_value_size(); }
    int ngram_heads() const { return (ngram_size - 1) * heads_per_ngram; }
    int ngram_head_dim() const { return ple_embed_dim / ngram_heads(); }
    int stream_size() const { return hc_count * hidden_size; }
    int index_groups() const { return index_budget / compress_ratio; }

    static Result<Qwen4Config> parse(std::string_view json);
    static Result<Qwen4Config> load(const std::filesystem::path& config_json);
};

} // namespace macinfer::qwen4
