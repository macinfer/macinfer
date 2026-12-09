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

// ----- Prompt passes ---------------------------------------------------------------------

// The matrix products of a pass compute tiles of this many tokens by outputs, with this many
// SIMD groups: the shape of the Inkling-2-Mini passes (ADR-074). The tile's outputs match the
// 128 rows of an FP8 scale block, so one tile reads one scale per block of inputs.
#define MACINFER_QWEN4_MATMUL_TILE_TOKENS 32
#define MACINFER_QWEN4_MATMUL_TILE_OUTPUTS 128
#define MACINFER_QWEN4_MATMUL_SIMDGROUPS 4
// The inputs along K that the FP8 product decodes into threadgroup memory at a time, and the
// side of an FP8 scale block.
#define MACINFER_QWEN4_MATMUL_BLOCK 64
#define MACINFER_QWEN4_FP8_BLOCK 128

// Function constant indices for Metal pipeline specialization (MTL4::SpecializedFunctionDescriptor).
// Indices are shared across engine.metallib, so Qwen 4 uses the 100..139 range.
#define MACINFER_QWEN4_FC_KEY_HEADS 100
#define MACINFER_QWEN4_FC_VALUE_HEADS 101
#define MACINFER_QWEN4_FC_KEY_DIM 102
#define MACINFER_QWEN4_FC_VALUE_DIM 103
#define MACINFER_QWEN4_FC_ATTN_HEADS 104
#define MACINFER_QWEN4_FC_KV_HEADS 105
#define MACINFER_QWEN4_FC_HEAD_DIM 106
#define MACINFER_QWEN4_FC_ROTARY_DIM 107
#define MACINFER_QWEN4_FC_INDEX_HEADS 108
#define MACINFER_QWEN4_FC_INDEX_DIM 109
#define MACINFER_QWEN4_FC_COMPRESS_RATIO 110
#define MACINFER_QWEN4_FC_INDEX_PICK 111
#define MACINFER_QWEN4_FC_HIDDEN 112
#define MACINFER_QWEN4_FC_INTER 113
#define MACINFER_QWEN4_FC_EXPERTS_K 114
#define MACINFER_QWEN4_FC_NUM_EXPERTS 115
#define MACINFER_QWEN4_FC_NORM_TOPK 116
#define MACINFER_QWEN4_FC_IN_BLOCK_ROWS 117
#define MACINFER_QWEN4_FC_IN_BLOCK_COLS 118
#define MACINFER_QWEN4_FC_OUT_BLOCK_ROWS 119
#define MACINFER_QWEN4_FC_OUT_BLOCK_COLS 120
#define MACINFER_QWEN4_FC_STREAMS 121
#define MACINFER_QWEN4_FC_HC_RANK 122
#define MACINFER_QWEN4_FC_CONV_TAPS 123
#define MACINFER_QWEN4_FC_CONV_DILATION 124
#define MACINFER_QWEN4_FC_CONV_STATE_ROWS 125
#define MACINFER_QWEN4_FC_CONV_CHANNELS 126
#define MACINFER_QWEN4_FC_MATVEC_COLS 127
#define MACINFER_QWEN4_FC_NORM_GROUP 128
#define MACINFER_QWEN4_FC_NORM_WEIGHT_SIZE 129
#define MACINFER_QWEN4_FC_SHARED_INTER 130
#define MACINFER_QWEN4_FC_USE_GATE 131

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

// Split-KV GQA sparse attention for decode: shares each KV head load across all query heads in
// its group while splitting `count` positions across `splits` threadgroups per KV head.
struct Qwen4AttentionGqaSplitParams {
    u32 heads;
    u32 kv_heads;
    u32 head_dim;
    u32 count;
    float scale;
    u32 splits;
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

// ----- Prompt passes ---------------------------------------------------------------------

// Y = X W^T for a pass (qwen4_matmul_*): X holds a row of `cols` values per token, x_stride
// values apart, W is [rows][cols], and Y a row of `rows` floats per token, y_stride apart.
struct Qwen4MatmulParams {
    u32 tokens;
    u32 rows;
    u32 cols;
    u32 x_stride;
    u32 y_stride;
    u32 pad;
};

// The FP8 product of a pass (qwen4_matmul_fp8*): W [rows][cols] E4M3 codes with one float
// scale per block of 128 x 128 values, scales [rows / 128][scale_cols].
struct Qwen4Fp8MatmulParams {
    u32 tokens;
    u32 rows;
    u32 cols;
    u32 x_stride;
    u32 y_stride;
    u32 scale_cols;
};

// `count` values of a pass, or `rows` rows of `cols` values. As a gather: row i of the output
// comes from row index[i] of the input, rows src_stride and dst_stride values apart.
struct Qwen4RowsParams {
    u32 rows;
    u32 cols;
    u32 src_stride;
    u32 dst_stride;
};

// RoPE of a pass: `heads` heads of head_dim values per token, the first rotary_dim of each
// rotated, at position first + token.
struct Qwen4RopePassParams {
    u32 tokens;
    u32 heads;
    u32 head_dim;
    u32 rotary_dim;
    u32 first;
    u32 pad;
};

// The causal convolution of a pass (deltanet.cpp, ple.cpp): x [tokens][channels], weight
// [channels][taps], tap k reading (taps - 1 - k) * dilation tokens back. The ring state holds
// the last state_rows inputs before the pass, the input of position q at row q % state_rows.
struct Qwen4ConvPassParams {
    u32 tokens;
    u32 channels;
    u32 taps;
    u32 dilation;
    u32 state_rows;
    u32 first; // the position of the pass's first token
};

// The DeltaNet of a pass: the decode step for each token, in order.
struct Qwen4DeltaNetPassParams {
    u32 tokens;
    u32 key_heads;
    u32 value_heads;
    u32 key_dim;
    u32 value_dim;
    float eps;
};

// The gated mix of a pass: mixed[t][j] = mean over s of sigmoid(gate[t][s][j]) *
// normed[t][s][j].
struct Qwen4StreamMixPassParams {
    u32 tokens;
    u32 hidden;
    u32 streams;
    u32 pad;
};

// streams[t][s][j] += 2 * sigmoid(inject[t][s] / streams) * out[t][j], and the n-gram gate of
// a pass (qwen4_ple_gate_pass).
struct Qwen4StreamsPassParams {
    u32 tokens;
    u32 hidden;
    u32 streams;
    u32 pad;
};

// x = silu(x * scale), `count` values.
struct Qwen4SiluScaleParams {
    u32 count;
    float scale;
};

// The group keys that finish in a pass: groups first_group ... first_group + groups - 1.
// Group g reads the raw keys of positions g * ratio ... g * ratio + ratio - 1: those before
// the pass from `open` (row position % ratio), the others from the pass's raw keys.
struct Qwen4GroupKeyPassParams {
    u32 groups;
    u32 first_group;
    u32 first; // the pass's first position
    u32 dim;
    u32 ratio;
    u32 rotary_dim;
    float eps;
    u32 pad;
};

// The unfinished group after a pass: the raw keys of positions from ... first + tokens - 1 go
// into `open`, at row position % ratio.
struct Qwen4OpenPassParams {
    u32 from;
    u32 first;
    u32 tokens;
    u32 dim;
    u32 ratio;
    u32 pad;
};

// The index scores of a pass: token t at position first + t scores the groups that its
// position finished, when it finished more than `pick`. scores [tokens][stride].
struct Qwen4IndexScorePassParams {
    u32 tokens;
    u32 first;
    u32 heads;
    u32 dim;
    u32 ratio;
    u32 pick;
    u32 stride;
    u32 pad;
};

// The positions of a pass: qwen4_topk per token, positions [tokens][stride], scores
// [tokens][score_stride].
struct Qwen4TopkPassParams {
    u32 tokens;
    u32 first;
    u32 pick;
    u32 ratio;
    u32 stride;
    u32 score_stride;
};

// The sparse attention of a pass: qwen4_sparse_attention per token, the token's count from its
// position. queries, gates and out are [tokens][heads][head_dim].
struct Qwen4AttentionPassParams {
    u32 tokens;
    u32 heads;
    u32 kv_heads;
    u32 head_dim;
    u32 first;
    u32 pick;
    u32 ratio;
    u32 stride; // of positions
    float scale;
    u32 pad;
};

// The router of a pass: qwen4_router per token, logits [tokens][experts], experts and weights
// [tokens][top_k].
struct Qwen4RouterPassParams {
    u32 tokens;
    u32 experts;
    u32 top_k;
    u32 normalize;
};

// The expert output of a pass: out[t][j] = sigmoid(gate[t]) * shared[t][j] to start, then each
// chunk adds weight * down[row][j] for each choice of token t whose grouped row lies in
// first ... first + rows - 1, in the router's order.
struct Qwen4ExpertSumParams {
    u32 tokens;
    u32 hidden;
    u32 k;
    u32 first;
    u32 rows;
    u32 pad;
};

MACINFER_KERNEL_NAMESPACE_END
