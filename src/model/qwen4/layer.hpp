// One Qwen 4 decoder layer on the CPU, with its parts (design doc: Models and weight
// formats). Milestone 11 ports Qwen4MoeTextDecoderLayer of transformers 5.26.0.
//
// The hidden state of a token is hc_count streams of hidden_size values. A layer runs:
//   1. In the n-gram layer only: add the n-gram output (ple.cpp) to the streams.
//   2. The attention block: a gated residual mixes the streams into one input; a Gated
//      DeltaNet (deltanet.cpp) or a sparse attention (attention.cpp) runs on it; each
//      stream adds the output times its own injection weight.
//   3. The expert block: the same with the mixture of experts (moe.cpp).
//
// The gated residual (residual.cpp): the streams go through a grouped RMS norm. A low-rank
// gate, sigmoid(up(silu(down(normed) / hc_count))), weighs every value, and the mean over
// the streams is the block's input. The injection weights are
// 2 * sigmoid(inject(normed) / hc_count), one per stream.
//
// Every part keeps its own state between calls, so a call can hold a prompt or one decode
// token: the DeltaNet's convolution and recurrent state, the attention's key-value cache
// and the indexer's group keys, and the n-gram layer's last tokens and convolution.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "model/qwen4/config.hpp"
#include "model/qwen4/linear.hpp"
#include "model/qwen4/ops.hpp"

namespace macinfer::qwen4 {

struct GatedResidualWeights {
    std::span<const float> norm; // [hc * hidden]
    Bf16Matrix down;             // [lowrank][hc * hidden]
    Bf16Matrix up;               // [hc * hidden][lowrank]
    Bf16Matrix inject;           // [hc][hc * hidden], no rows for the final mix
};

struct DeltaNetWeights {
    Bf16Matrix in_qkv;              // [2 * key size + value size][hidden]
    Bf16Matrix in_z;                // [value size][hidden], the output gate
    Bf16Matrix in_b;                // [value heads][hidden], the write strength
    Bf16Matrix in_a;                // [value heads][hidden], the decay
    Bf16Matrix out;                 // [hidden][value size]
    std::span<const float> conv;    // [conv channels][taps]
    std::span<const float> a_log;   // [value heads]
    std::span<const float> dt_bias; // [value heads]
    std::span<const float> norm;    // [value dim]
};

struct AttentionWeights {
    Bf16Matrix q;                        // [heads * 2 * head_dim][hidden]: query, then gate
    Bf16Matrix k;                        // [kv heads * head_dim][hidden]
    Bf16Matrix v;                        // [kv heads * head_dim][hidden]
    Bf16Matrix o;                        // [hidden][heads * head_dim]
    std::span<const float> q_norm;       // [head_dim]
    std::span<const float> k_norm;       // [head_dim]
    Bf16Matrix index_qk;                 // [(index heads + 1) * index_head_dim][hidden]
    std::span<const float> index_q_norm; // [index_head_dim]
    std::span<const float> index_k_norm; // [index_head_dim]
};

struct ExpertWeights {
    Fp8Matrix gate; // [intermediate][hidden]
    Fp8Matrix up;   // [intermediate][hidden]
    Fp8Matrix down; // [hidden][intermediate]
};

struct MoeWeights {
    Bf16Matrix router; // [experts][hidden]
    std::vector<ExpertWeights> experts;
    Bf16Matrix shared_gate;        // [shared intermediate][hidden]
    Bf16Matrix shared_up;          // [shared intermediate][hidden]
    Bf16Matrix shared_down;        // [hidden][shared intermediate]
    Bf16Matrix shared_expert_gate; // [1][hidden]
};

// The n-gram table: FP8 E4M3 rows of ngram_head_dim codes with one scale (bfloat16 in the
// release, decoded to float32 here), in shards
// of rows_per_shard rows.
struct NgramTable {
    std::vector<std::span<const std::uint8_t>> shards;
    std::size_t rows_per_shard = 0;
    std::size_t head_dim = 0;
    float scale = 1.0f;

    std::size_t rows() const { return shards.size() * rows_per_shard; }
    // Row `row` decoded into out, head_dim floats.
    void row(std::int64_t row, std::span<float> out) const;
    // Decodes a batch of rows into out (indices.size() * head_dim floats), prefetching ahead.
    void decode_rows(std::span<const std::int64_t> indices, std::span<float> out) const;
};

struct PleWeights {
    NgramTable table;
    std::span<const std::int64_t> multipliers; // [ngram_size]
    std::span<const std::int64_t> offsets;     // [ngram heads], first row of each head
    std::span<const std::int64_t> vocab_sizes; // [ngram heads], rows of each head
    Bf16Matrix key;                            // [hc * hidden][ple dim]
    Bf16Matrix value;                          // [hidden][ple dim]
    std::span<const float> norm_key;           // [hc * hidden]
    std::span<const float> norm_query;         // [hc * hidden]
    std::span<const float> norm_conv;          // [hc * hidden]
    std::span<const float> conv;               // [hc * hidden][taps]
};

struct LayerWeights {
    GatedResidualWeights attn_residual;
    GatedResidualWeights mlp_residual;
    DeltaNetWeights deltanet;   // DeltaNet layers
    AttentionWeights attention; // sparse attention layers
    MoeWeights moe;
    std::optional<PleWeights> ple; // the n-gram layer
};

struct DeltaNetState {
    explicit DeltaNetState(const Qwen4Config& config);
    CausalConv conv;
    std::vector<float> state; // [value heads][key dim][value dim]
};

struct AttentionState {
    std::vector<float> keys;   // [positions][kv heads][head_dim], after the norm and RoPE
    std::vector<float> values; // [positions][kv heads][head_dim]
    // The indexer's key of each finished group: the mean of its tokens' keys, then the norm
    // and RoPE at the group's first position.
    std::vector<float> group_keys; // [groups][index_head_dim]
    std::vector<float> open_group; // the keys of the tokens of the unfinished group
    std::int64_t length = 0;
};

struct PleState {
    explicit PleState(const Qwen4Config& config);
    // The last ngram_size - 1 tokens before the next call, oldest first. They start as the
    // end-of-text token, as transformers pads them.
    std::vector<std::int32_t> context;
    CausalConv conv;
};

struct LayerState {
    LayerState(const Qwen4Config& config, int layer);
    std::optional<DeltaNetState> deltanet;
    std::optional<AttentionState> attention;
    std::optional<PleState> ple;
};

// The values inside one call of a layer, for the tests.
struct LayerTrace {
    std::vector<float> ple;            // [tokens][hc * hidden], the n-gram output
    std::vector<float> ngram;          // [tokens][ple dim], the n-gram embeddings
    std::vector<float> attn_mix;       // [tokens][hidden]
    std::vector<float> attn_inject;    // [tokens][hc]
    std::vector<float> attn_out;       // [tokens][hidden]
    std::vector<std::int32_t> picks;   // [tokens][index budget + compress ratio - 1], -1 empty
    std::vector<float> mlp_mix;        // [tokens][hidden]
    std::vector<float> mlp_inject;     // [tokens][hc]
    std::vector<float> router;         // [tokens][experts], the router's logits
    std::vector<std::int32_t> experts; // [tokens][experts per token]
    std::vector<float> mlp_out;        // [tokens][hidden]
    std::vector<float> out;            // [tokens][hc * hidden], the streams after the layer
};

// residual.cpp. The block input [tokens][hidden] from the streams [tokens][hc * hidden].
// inject: the injection weights [tokens][hc], when the weights have them.
std::vector<float> gated_mix(const GatedResidualWeights& w, const Qwen4Config& config,
                             std::span<const float> streams, std::vector<float>* inject);
// streams += inject * out, per stream.
void add_injection(std::span<float> streams, std::span<const float> out,
                   std::span<const float> inject, const Qwen4Config& config);

// deltanet.cpp. x [tokens][hidden] -> [tokens][hidden].
std::vector<float> deltanet(const DeltaNetWeights& w, const Qwen4Config& config,
                            DeltaNetState& state, std::span<const float> x);
// The core of deltanet() after the projections and the convolution, for the GPU tests: qkv
// [tokens][conv channels] after the convolution, z [tokens][value size], a and b [tokens][value
// heads]. Returns the gated-normed output [tokens][value size], before out_proj. It uses
// only a_log, dt_bias and norm of the weights, and only the recurrent state.
std::vector<float> deltanet_core(const DeltaNetWeights& w, const Qwen4Config& config,
                                 DeltaNetState& state, std::span<const float> qkv,
                                 std::span<const float> z, std::span<const float> a,
                                 std::span<const float> b);

// attention.cpp. x [tokens][hidden] -> [tokens][hidden]. picks: the positions that each
// token reads, as the indexer gives them.
std::vector<float> sparse_attention(const AttentionWeights& w, const Qwen4Config& config,
                                    const Rope& rope, AttentionState& state,
                                    std::span<const float> x, std::vector<std::int32_t>* picks);

// moe.cpp. x [tokens][hidden] -> [tokens][hidden].
std::vector<float> moe(const MoeWeights& w, const Qwen4Config& config, std::span<const float> x,
                       std::vector<float>* router_logits, std::vector<std::int32_t>* experts);

// ple.cpp. The table rows of each token: [tokens][ngram heads].
std::vector<std::int64_t> ngram_rows(const PleWeights& w, const Qwen4Config& config,
                                     std::span<const std::int32_t> context,
                                     std::span<const std::int32_t> tokens);
// The output to add to the streams [tokens][hc * hidden]. It moves the state's context.
std::vector<float> ple(const PleWeights& w, const Qwen4Config& config, PleState& state,
                       std::span<const float> streams, std::span<const std::int32_t> tokens,
                       std::vector<float>* embeddings);

// layer.cpp. One call of a layer on streams [tokens][hc * hidden], in place.
void run_layer(const LayerWeights& w, const Qwen4Config& config, const Rope& rope, int layer,
               LayerState& state, std::vector<float>& streams, std::span<const std::int32_t> tokens,
               LayerTrace* trace);

} // namespace macinfer::qwen4
