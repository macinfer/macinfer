// The parameter structs of the Qwen 4 kernels (design doc: Kernels, milestone 11).
//
// The kernels of kernels/qwen4_*.h and the host code of src/model/qwen4 both include this
// file. It follows the rules of params.h, which it includes for the shared macros: only
// 32-bit and 64-bit fields, each 64-bit field at a multiple of 8 bytes. The Qwen 4 kernels
// have their own structs, so a change for another model cannot change them.
#pragma once

#include "params.h"

// The threads of the element-wise and reduction kernels: 8 SIMD groups of 32.
#define MACINFER_QWEN4_THREADS 256
// The output rows of one threadgroup of the matrix-vector kernels: one per SIMD group.
#define MACINFER_QWEN4_ROWS_PER_GROUP 8
// The most experts that the router scores, one thread each, and the most that it picks.
#define MACINFER_QWEN4_ROUTER_THREADS 256
#define MACINFER_QWEN4_MAX_TOP_K 16
// The longest attention head: each lane of a SIMD group holds 8 values.
#define MACINFER_QWEN4_MAX_HEAD_DIM 256
// The longest DeltaNet key head: a thread keeps one state column of this many values.
#define MACINFER_QWEN4_MAX_KEY_DIM 128
// The threads of the top-k selection of the indexer: one threadgroup.
#define MACINFER_QWEN4_TOPK_THREADS 1024
// The SIMD groups of the sparse attention of one query head. They split the positions.
#define MACINFER_QWEN4_ATTENTION_SIMDGROUPS 16
// The threads that share one state column of the DeltaNet step: each holds key dim / 4 of its
// values. A threadgroup has value dim * 4 threads, at most 1024.
#define MACINFER_QWEN4_DELTANET_PARTS 4

MACINFER_KERNEL_NAMESPACE_BEGIN

// count values, for the element-wise kernels.
struct Qwen4CountParams {
    u32 count;
    u32 pad;
};

// y = W x for W [rows][cols] and a float32 vector x. cols is a multiple of 4.
struct Qwen4MatvecParams {
    u32 rows;
    u32 cols;
};

// y = W x for an FP8 E4M3 matrix W [rows][cols] with one float32 scale per block of
// block_rows x block_cols values, scale_cols blocks per row of blocks (model/qwen4/linear.hpp).
// cols and block_cols are multiples of 4.
struct Qwen4Fp8MatvecParams {
    u32 rows;
    u32 cols;
    u32 block_rows;
    u32 block_cols;
    u32 scale_cols;
    u32 pad;
};

// The RMS norm with weight (1 + w) of `rows` groups of `group` values (ops.hpp: rms_norm).
// The weight has weight_size values: group g of the input uses the values from
// (g * group) % weight_size on.
struct Qwen4RmsNormParams {
    u32 group;
    u32 rows;
    u32 weight_size;
    float eps;
};

// The down product of the gated residual and its inject product, which read the same normed
// streams x [cols] (qwen4_mix_down): low = silu((D x) * scale) with D [rank][cols], then
// inject = I x with I [inject_rows][cols]. inject_rows is 0 for the final mix.
struct Qwen4MixDownParams {
    u32 rank;
    u32 inject_rows;
    u32 cols;
    float scale;
};

// The up product and the stream mix of the gated residual (qwen4_mix_up):
// mixed[j] = mean over s of sigmoid(U[s * hidden + j] . low) * normed[s][j], with
// U [streams * hidden][rank] BF16 and low [rank] from qwen4_mix_down.
struct Qwen4MixUpParams {
    u32 hidden;
    u32 streams;
    u32 rank;
    u32 pad;
};

// streams[s][j] += 2 * sigmoid(inject[s] / streams) * out[j] (residual.cpp: add_injection).
struct Qwen4InjectParams {
    u32 hidden;
    u32 streams;
};

// RoPE on the first rotary_dim values of each of `heads` heads of head_dim values
// (ops.hpp: Rope). inv_freq holds rotary_dim / 2 frequencies from the host.
struct Qwen4RopeParams {
    u32 heads;
    u32 head_dim;
    u32 rotary_dim;
    u32 position;
};

// The router (moe.cpp): a softmax over `experts` logits, the top_k best, and with normalize
// weights that sum to 1. The kernel writes the experts and their weights.
struct Qwen4RouterParams {
    u32 experts;
    u32 top_k;
    u32 normalize;
    u32 pad;
};

// out = silu(gate) * up for `count` values (moe.cpp: expert).
struct Qwen4SwigluParams {
    u32 count;
    u32 pad;
};

// out += scale * y, where scale is weights[index], or sigmoid(*gate) for the shared expert.
struct Qwen4AccumulateParams {
    u32 count;
    u32 index;
    u32 use_gate; // 1: scale = sigmoid(gate[0])
    u32 pad;
};

// One causal convolution step with SiLU (ops.hpp: CausalConv) for `channels` channels and
// `taps` taps, dilation `dilation`. The state ring keeps the last (taps - 1) * dilation inputs
// in `state_rows` rows; `head` is the row of the oldest input.
struct Qwen4ConvParams {
    u32 channels;
    u32 taps;
    u32 dilation;
    u32 state_rows;
    u32 head;
    u32 pad;
};

// One Gated DeltaNet token (deltanet.cpp), one threadgroup per value head. qkv holds the
// convolved queries, keys and values; the state is float32 [value heads][key dim][value dim].
struct Qwen4DeltaNetParams {
    u32 key_heads;
    u32 value_heads;
    u32 key_dim;
    u32 value_dim;
    float eps; // the eps of the gated output norm
    u32 pad;
};

// The indexer of the sparse attention (attention.cpp). Group keys are [groups][dim]; a token
// scores the `groups` finished groups with index_heads query heads.
struct Qwen4IndexScoreParams {
    u32 groups;
    u32 heads;
    u32 dim;
    u32 pad;
};

// The group key of the group that a token finished: the mean of the `ratio` keys of the
// open group, then the norm with weight (1 + w), then RoPE at the group's first position.
struct Qwen4GroupKeyParams {
    u32 dim;
    u32 ratio;
    u32 rotary_dim;
    u32 group; // the row of the group key
    float eps;
    u32 round_bf16;
    u32 first_position;
    u32 pad;
};

// The top-k of the indexer: the best `pick` of `groups` scores, the lower group first on equal
// scores. It writes token positions: each picked group's `ratio` positions, -1 for each pick
// without a group, then the unfinished group's positions up to `position`.
struct Qwen4TopkParams {
    u32 groups;
    u32 pick;
    u32 ratio;
    u32 position;
};

// The sparse attention of one token over `count` positions (attention.cpp), one SIMD group
// per query head. keys and values are bfloat16 [positions][kv_heads][head_dim].
struct Qwen4AttentionParams {
    u32 heads;
    u32 kv_heads;
    u32 head_dim;
    u32 count;
    float scale;
    u32 pad;
};

// Splits the query projection [heads][query | gate] of head_dim values each into the queries
// and the gates (attention.cpp).
struct Qwen4SplitQueryParams {
    u32 heads;
    u32 head_dim;
};

// The gate of the n-gram layer (ple.cpp): for each of `streams` streams of `hidden` values,
// g = (key . query) / sqrt(hidden), then sqrt(max(|g|, 1e-6)) with the sign of g, and
// gated[s] = sigmoid(g) * value. One threadgroup per stream.
struct Qwen4PleGateParams {
    u32 hidden;
    u32 streams;
};

// The parts of one routed expert in its slot: FP8 E4M3 codes and float32 block scales of the
// gate and up matrices [inter][hidden] and of the down matrix [hidden][inter].
struct Qwen4ExpertProduct {
    MACINFER_DEVICE_POINTER(uchar) gate;
    MACINFER_DEVICE_POINTER(float) gate_scales;
    MACINFER_DEVICE_POINTER(uchar) up;
    MACINFER_DEVICE_POINTER(float) up_scales;
    MACINFER_DEVICE_POINTER(uchar) down;
    MACINFER_DEVICE_POINTER(float) down_scales;
};

// The experts of one token in two dispatches (moe.cpp). The gate and up matrices have scale
// blocks of in_block_rows x in_block_cols values, the down matrix of out_block_rows x
// out_block_cols. groups_per_product: threadgroups per expert in qwen4_experts_gate_up.
struct Qwen4ExpertParams {
    u32 hidden;
    u32 inter;
    u32 products;
    u32 groups_per_product;
    u32 in_block_rows;
    u32 in_block_cols;
    u32 out_block_rows;
    u32 out_block_cols;
};

// h = silu(gate x) * up x for BF16 gate and up matrices [rows][cols] (the shared expert).
struct Qwen4GateUpParams {
    u32 rows;
    u32 cols;
};

// Copies `size` values into row `row` of a float32 table, rounded to bfloat16 first with
// round_bf16: the indexer's raw keys of the unfinished group (attention.cpp).
struct Qwen4StoreRowParams {
    u32 size;
    u32 row;
    u32 round_bf16;
    u32 pad;
};

// Writes one token's keys and values into the cache, as bfloat16, at row `position`.
struct Qwen4StoreKvParams {
    u32 size; // kv_heads * head_dim
    u32 position;
};

MACINFER_KERNEL_NAMESPACE_END
