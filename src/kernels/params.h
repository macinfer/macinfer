// The parameter structs of the kernels (design doc: Kernels).
//
// The Metal kernels and the C++ host both include this file, so the two sides cannot
// disagree on a field's offset or size. Metal 4 has no setBytes: the host copies a struct
// into a ParamArena (metal/dispatch.hpp) and binds its address. Only 32-bit and 64-bit
// fields appear here (u32, u64 and float), each 64-bit field at a multiple of 8 bytes, so
// that the two compilers lay out every struct the same way with no hidden padding.
#pragma once

#ifdef __METAL_VERSION__
#define MACINFER_KERNEL_NAMESPACE_BEGIN
#define MACINFER_KERNEL_NAMESPACE_END
using u32 = uint;
using u64 = ulong;
#define MACINFER_DEVICE_POINTER(T) device const T*
#else
#include <cstdint>
#define MACINFER_KERNEL_NAMESPACE_BEGIN namespace macinfer::kernels {
#define MACINFER_KERNEL_NAMESPACE_END }
using u32 = std::uint32_t;
using u64 = std::uint64_t;
#define MACINFER_DEVICE_POINTER(T) u64 // a GPU address
#endif

// The rows that one threadgroup of matvec_bf16 and matvec_mxfp4 computes: one per SIMD
// group, 8 SIMD groups of 32 threads. The host divides the rows by it to size the grid.
#define MACINFER_MATVEC_ROWS_PER_GROUP 8

// The tile of Y that one threadgroup of a prefill matmul computes: 32 tokens by 128 outputs,
// with 4 SIMD groups of 32 threads, so each SIMD group computes 32 x 32 values (ADR-038).
// The host sizes the grid with them. A prompt pass gives each expert a group of tokens of
// any size, and a group of 32 rows pads less than one of 64.
#define MACINFER_MATMUL_TILE_TOKENS 32
#define MACINFER_MATMUL_TILE_OUTPUTS 128
#define MACINFER_MATMUL_SIMDGROUPS 4

// The tiles of attention_prefill (kernels/attention_prefill.h): 64 tokens of one query head
// against 64 positions at a time, with 4 SIMD groups of 32 threads. It needs heads of 64
// values, and KV cache layers whose rows are a multiple of the key tile (ADR-039).
#define MACINFER_PREFILL_ATTENTION_ROWS 128
#define MACINFER_PREFILL_ATTENTION_KEYS 64
#define MACINFER_PREFILL_ATTENTION_DIM 64
#define MACINFER_PREFILL_ATTENTION_SIMDGROUPS 4

// Function constant indices for Metal pipeline specialization.
// DeepSeek-V4 uses 200..239; Inkling-2 uses 250..289; GPT-OSS uses 300..339.
#define MACINFER_V4_FC_MATMUL_HAS_LOW 200
#define MACINFER_V4_FC_ATTN_HEADS 201
#define MACINFER_V4_FC_HEAD_DIM 202
#define MACINFER_V4_FC_WINDOW 203
#define MACINFER_V4_FC_INDEX_TOPK 204
#define MACINFER_V4_FC_COMPRESS_RATIO 205
#define MACINFER_V4_FC_USE_CHOSEN 206
#define MACINFER_V4_FC_HIDDEN 207
#define MACINFER_V4_FC_NUM_EXPERTS 208
#define MACINFER_V4_FC_EXPERTS_K 209
#define MACINFER_V4_FC_SCORE_FN 210
#define MACINFER_V4_FC_ROUTE_HASH 211
#define MACINFER_V4_FC_ROUTE_HAS_BIAS 212
#define MACINFER_V4_FC_ROUTE_HAS_BONUS 213
#define MACINFER_V4_FC_INTER 214
#define MACINFER_V4_FC_SWIGLU_HAS_WEIGHTS 215
#define MACINFER_V4_FC_ROUND_BLOCK 216
#define MACINFER_V4_FC_ROUND_FORMAT 217

#define MACINFER_GPTOSS_FC_HEADS 300
#define MACINFER_GPTOSS_FC_KV_HEADS 301
#define MACINFER_GPTOSS_FC_HEAD_DIM 302
#define MACINFER_GPTOSS_FC_CAPACITY 303
#define MACINFER_GPTOSS_FC_WINDOW 304
#define MACINFER_GPTOSS_FC_KV_ROW_FLOATS 305
#define MACINFER_GPTOSS_FC_NUM_EXPERTS 306
#define MACINFER_GPTOSS_FC_EXPERTS_K 307
#define MACINFER_GPTOSS_FC_NORM_COLS 308
#define MACINFER_GPTOSS_FC_NORM_NO_WEIGHT 309
#define MACINFER_GPTOSS_FC_HAS_BIAS 310

MACINFER_KERNEL_NAMESPACE_BEGIN

// A BF16 matrix W [rows][cols] times one vector: y = W x + bias.
struct MatvecParams {
    u32 rows;
    u32 cols;     // a multiple of 4
    u32 has_bias; // 0 or 1
    u32 pad;
};

// One product of an MXFP4 batch. The weights of the experts live in the slots of the
// expert pool, which can span several Metal buffers, so each product holds the GPU addresses
// of its parts. Metal reads an address stored in a buffer as a pointer, as long as the
// allocation is resident. The C++ side writes buffer->gpuAddress() + offset; the kernel sees
// a device pointer of the same 8 bytes. x and y count floats inside the dispatch's buffers.
struct Mxfp4Product {
    MACINFER_DEVICE_POINTER(uchar) blocks; // [rows][cols / 32][16]: low nibble first
    MACINFER_DEVICE_POINTER(uchar) scales; // [rows][cols / 32] E8M0 bytes
    MACINFER_DEVICE_POINTER(ushort) bias;  // BF16 [rows], or 0 (null) for none
    u32 x;                                 // the product's input: cols floats
    u32 y;                                 // the product's output: rows floats
};

// Several MXFP4 products of the same shape in one dispatch.
struct Mxfp4Params {
    u32 rows;
    u32 cols; // a multiple of 32
    u32 products;
    u32 groups_per_product; // threadgroups per product: ceil(rows / rows per threadgroup)
};

// The rows of `tokens` token ids from a BF16 table [vocab][cols].
struct EmbedParams {
    u32 cols;
    u32 tokens;
};

// One RMS norm per token row of `cols` values.
struct RmsNormParams {
    u32 cols;
    u32 tokens;
    float eps;
    u32 no_weight; // 1: no weight, as the per-head query norm of DeepSeek-V4
};

// A count of values, for the element-wise kernels that need nothing else: add (out[i] +=
// other[i]) and to_half.
struct CountParams {
    u32 count;
    u32 pad;
};

// The clamped SwiGLU of gpt-oss on `rows` rows of [inter] gate and up pairs.
struct SwiGluParams {
    u32 inter;
    u32 rows;
    float alpha;
    float limit;
};

// The weighted sum of each token's k expert outputs of `hidden` values.
struct ExpertSumParams {
    u32 hidden;
    u32 k;
    u32 tokens;
    u32 pad;
};

// Rows of a float32 matrix [tokens][cols], copied as half in the order of a row list: the
// inputs of each expert's matmul in a prefill pass (gather_half, ADR-030).
struct GatherParams {
    u32 rows; // rows of the output, one per entry of the list
    u32 cols;
};

// RoPE on the q and k heads of `tokens` tokens at positions start_position, + 1, ...
struct RopeParams {
    u32 heads;
    u32 kv_heads;
    u32 head_dim;
    u32 tokens;
    u64 start_position;
    float attention_scaling;
    u32 pad;
};

// Keys and values of `tokens` tokens into the KV cache rows of their positions.
struct KvWriteParams {
    u32 row_floats; // kv_heads * head_dim
    u32 tokens;
    u64 start_position;
    u64 capacity; // rows of the layer; position p lives in row p mod capacity
};

// Attention of `tokens` query tokens over the KV cache of one layer.
struct AttentionParams {
    u32 heads;
    u32 kv_heads;
    u32 head_dim; // a multiple of 32, at most 128
    u32 tokens;
    u64 start_position;
    u64 capacity;
    u64 window; // 0 for full attention
    float scale;
    u32 pad;
};

// The router's top k of `experts` logits per token, and the softmax over those k.
struct RouterParams {
    u32 experts;
    u32 k; // at most 8
    u32 tokens;
    u32 pad;
};

// The expert product tables of one layer, built on the GPU from the router's choice, for
// the resident fast path (ADR-023): records holds the GPU address of each expert's slot,
// [layers][experts], and each offset is a part's place inside a record.
struct ExpertTablesParams {
    u64 gate_up_blocks;
    u64 gate_up_scales;
    u64 gate_up_bias;
    u64 down_blocks;
    u64 down_scales;
    u64 down_bias;
    u32 layer;
    u32 experts; // per layer
    u32 k;
    u32 inter;
    u32 hidden;
    u32 pad;
};

// Y [tokens][rows] = X [tokens][cols] W^T for a prefill pass, with W [rows][cols] as the
// checkpoint stores it (kernels/matmul.h).
struct MatmulParams {
    u32 tokens;
    u32 rows;     // outputs
    u32 cols;     // inputs; a multiple of 32 for MXFP4
    u32 has_bias; // 0 or 1: add a BF16 bias [rows] to each token's outputs
};

// ----- DeepSeek-V4 (kernels/v4_*.h, milestone 9) -------------------------------------

// The FP8 or FP4 round trip of DeepSeek-V4's reference (act_quant, fp4_act_quant): in each
// of `rows` rows of row_stride floats, the first `count` values, in blocks of `block`. Each
// block gets a power-of-two scale from its largest value, and each value becomes the
// nearest FP8 E4M3 (format 0) or FP4 E2M1 (format 1) value times the scale.
struct RoundTripParams {
    u32 rows;
    u32 row_stride;
    u32 count;  // a multiple of block
    u32 block;  // 32, 64 or 128
    u32 format; // 0: FP8 E4M3, 1: FP4 E2M1
    u32 pad0;
    u32 pad1;
    u32 pad2;
};

// An FP8 E4M3 matrix [rows][cols] with one E8M0 scale per 128 x 128 tile, times a vector.
// Row r reads its input at (r / rows_per_input) * cols: rows_per_input = rows for one input,
// or the rows of one group of the grouped output projection wo_a.
struct Fp8MatvecParams {
    u32 rows;
    u32 cols; // a multiple of 128
    u32 rows_per_input;
    u32 pad;
};

// The Hadamard transform of `rows` rows of 128 values, `row_stride` floats apart, times
// `scale` (128^-0.5, computed in double by the host as in the reference).
struct HadamardParams {
    u32 rows;
    u32 row_stride;
    float scale;
    u32 pad;
};

// RoPE of DeepSeek-V4 on `rows` rows of row_stride floats: the pairs of neighbor values
// (offset + 2i, offset + 2i + 1) for i < pairs turn by position * inv_freq[i], or back with
// inverse = 1. With rows_per_position > 0, row r is at position
// position + (r / rows_per_position) * position_step: the heads of each token of a prompt
// pass, or the entries of the chunks that a pass completes. With 0, every row is at position.
struct RopePairsParams {
    u32 rows;
    u32 row_stride;
    u32 offset;
    u32 pairs;
    u32 position;
    u32 inverse;
    u32 rows_per_position;
    u32 position_step;
};

// The hyper-connection mix before a layer step (hc_pre) or before the head (head = 1), for
// `tokens` tokens of hc streams of dim values. A layer's mix has (2 + hc) * hc rows, the
// head's hc rows.
struct HcPreParams {
    u32 tokens;
    u32 hc;
    u32 dim;
    u32 mixes;
    u32 sinkhorn_iters;
    u32 head;
    float norm_eps;
    float hc_eps;
};

// out[j] = post[j] * layer_out + sum over k of comb[k][j] * streams[k], per token.
struct HcPostParams {
    u32 tokens;
    u32 hc;
    u32 dim;
    u32 pad;
};

// The DeepSeek-V4 router for `tokens` tokens: scores from the logits, then the k experts
// with the highest score plus bias, or the k experts of tid2eid[token] (hash = 1). The
// weights are the chosen scores, normalized unless the score function is softmax, times
// route_scale. With has_bonus = 1, the choice also adds bonus[e] to each expert's score: the
// opt-in cache-aware routing of ADR-057. The weights stay the chosen experts' own scores.
struct V4RouteParams {
    u32 tokens;
    u32 experts;
    u32 k;
    u32 score_function; // 0: softmax, 1: sigmoid, 2: sqrt(softplus)
    u32 hash;
    u32 has_bias;
    float route_scale;
    u32 has_bonus;
};

// The SwiGLU of DeepSeek-V4 for `rows` experts: gate and up come as [rows][2][inter], the
// gate first. h = silu(min(gate, limit)) * clamp(up, -limit, limit), then times the row's
// routing weight when has_weights = 1. limit = 0: no clamp.
struct V4SwigluParams {
    u32 rows;
    u32 inter;
    u32 has_weights;
    float limit;
};

// The sum of a token's routed expert outputs in the order of their expert ids, as
// MoE.forward adds them, then the shared expert's output.
struct V4ExpertSumParams {
    u32 k;
    u32 hidden;
    u32 pad0;
    u32 pad1;
};

// One token into a compressor's state: state_kv[row] = kv and state_score[row] = score +
// ape[slot], width values each. row = ratio + slot for the overlapping CSA chunks, else slot.
struct CompressorUpdateParams {
    u32 width;
    u32 row;
    u32 slot;
    u32 pad;
};

// The entry of a completed chunk: for each of dim values, a softmax over the state's rows
// weighs the candidates. With overlap, rows below ratio give their first dim values and the
// others their second dim values, and afterwards the open chunk's rows move down.
struct CompressorEmitParams {
    u32 dim;
    u32 width; // dim, or 2 * dim with overlap
    u32 rows;  // ratio, or 2 * ratio with overlap
    u32 ratio;
    u32 overlap;
    u32 pad0;
    u32 pad1;
    u32 pad2;
};

// The Lightning Indexer's score of each of `entries` keys: the sum over heads h of
// relu(q_h . key) * w_h * weight_scale.
struct IndexerScoresParams {
    u32 heads;
    u32 dim; // 128
    u32 entries;
    float weight_scale;
};

// The k largest of `count` scores, ties to the lower index, as indexes in index order.
// With count <= k, all of them.
struct TopKParams {
    u32 count;
    u32 k;
    u32 pad0;
    u32 pad1;
};

// Decode attention of DeepSeek-V4 for one token: each of `heads` query heads reads the kv
// rows of the last `window` positions (a ring of window rows, position q in row q % window)
// and `compressed` entries: entries 0, 1, ... or, with use_chosen = 1, the entries in the
// chosen list. A sink logit per head joins the softmax.
struct V4AttentionParams {
    u32 heads;
    u32 dim;
    u32 window;
    u32 position;
    u32 compressed;
    u32 use_chosen;
    float softmax_scale;
    u32 pad;
};

// ----- DeepSeek-V4 prompt passes (kernels/v4_matmul.h) ----------------------------------

// Y = X W^T for the `tokens` tokens of a prompt pass (kernels/v4_matmul.h). Token t's row
// of X starts x_stride elements after token t - 1's, and its row of Y y_stride floats after
// it, so a kernel can read one group's columns of X or write into interleaved rows of Y.
struct V4MatmulParams {
    u32 tokens;
    u32 rows;     // outputs
    u32 cols;     // inputs, a multiple of 128
    u32 x_stride; // elements between two tokens' inputs
    u32 y_stride; // floats between two tokens' outputs
    u32 has_low;  // matmul_fp8: 1 when x_low holds the rest of a float input, X - half(X)
    u32 pad0;
    u32 pad1;
};

// A compressor in a prompt pass of `tokens` tokens from position start (kernels/v4_prompt.h).
// The pass completes the chunks first_chunk, first_chunk + 1, ..., `chunks` of them. dim,
// width, rows, ratio and overlap as in CompressorEmitParams.
struct CompressorPassParams {
    u32 dim;
    u32 width;
    u32 rows;
    u32 ratio;
    u32 overlap;
    u32 start;
    u32 tokens;
    u32 first_chunk;
    u32 chunks;
    u32 pad0;
    u32 pad1;
    u32 pad2;
};

// The Lightning Indexer in a prompt pass (kernels/v4_prompt.h): token t at position
// start + t sees the first (start + t + 1) / ratio entries. Its scores take row t of a
// [tokens][stride] matrix, and its chosen entries row t of [tokens][k].
struct IndexerPassParams {
    u32 heads;
    u32 dim; // 128
    u32 stride;
    float weight_scale;
    u32 start;
    u32 tokens;
    u32 ratio;
    u32 k;
};

// The attention of a prompt pass's tokens (kernels/v4_prompt.h), for `tokens` tokens from
// token `first` of a pass that starts at position start: token t is at position
// start + first + t. It reads the kv rows of its window, from the ring for positions before
// the pass and from the pass's own rows after, and its compressed entries: with ratio 0 none,
// with use_chosen its row of the indexer's chosen entries (at most topk), else the first
// (position + 1) / ratio entries.
struct V4AttentionPassParams {
    u32 heads;
    u32 dim; // at most 512
    u32 window;
    u32 start;
    u32 tokens;
    u32 ratio;
    u32 use_chosen;
    u32 topk;
    float softmax_scale;
    u32 first;
    u32 pad0;
    u32 pad1;
};

// The pass's last kv rows into the window's ring: position q goes to row q % window.
struct V4RingStoreParams {
    u32 dim;
    u32 window;
    u32 start;
    u32 tokens;
};

// The routed expert outputs of one chunk of a prompt pass, added into each token's running
// sum (kernels/v4_prompt.h): the chunk holds the grouped rows first .. first + rows - 1.
struct V4ExpertAccumulateParams {
    u32 k;
    u32 hidden;
    u32 tokens;
    u32 first;
    u32 rows;
    u32 pad0;
    u32 pad1;
    u32 pad2;
};

MACINFER_KERNEL_NAMESPACE_END
