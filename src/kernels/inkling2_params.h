// The parameter structs of the Inkling-2-Mini kernels (design doc: Kernels, milestone 10).
//
// The kernels of kernels/inkling2_*.h and the host code of src/model/inkling2 both include
// this file. It follows the rules of params.h, which it includes for the shared macros:
// only 32-bit and 64-bit fields, each 64-bit field at a multiple of 8 bytes. The Inkling
// kernels have their own structs, so a change for another model cannot change them.
#pragma once

#include "params.h"

// The most sources of a block mix: the finished blocks plus one more row. Inkling-2-Mini
// mixes at most 5.
#define MACINFER_INKLING2_MAX_SOURCES 8
// The longest head of the attention kernel: each lane of a SIMD group holds 4 values.
#define MACINFER_INKLING2_MAX_HEAD_DIM 128
// The most experts that the router kernel scores (one thread each) and picks.
#define MACINFER_INKLING2_ROUTER_THREADS 256
#define MACINFER_INKLING2_MAX_TOP_K 8

// The output rows of one threadgroup of inkling2_matvec_bf16 and the expert products: one per
// SIMD group, 8 SIMD groups of 32 threads.
#define MACINFER_INKLING2_ROWS_PER_GROUP 8

// Function constant indices for Metal pipeline specialization.
// Inkling-2 uses the 250..289 range inside engine.metallib.
#define MACINFER_INKLING2_FC_HEADS 250
#define MACINFER_INKLING2_FC_KV_HEADS 251
#define MACINFER_INKLING2_FC_REL_DIM 252
#define MACINFER_INKLING2_FC_EXTENT 253
#define MACINFER_INKLING2_FC_RING 254
#define MACINFER_INKLING2_FC_HIDDEN 255
#define MACINFER_INKLING2_FC_NORM_NO_WEIGHT 256
#define MACINFER_INKLING2_FC_EXPERTS_K 257
#define MACINFER_INKLING2_FC_HEAD_DIM 258

MACINFER_KERNEL_NAMESPACE_BEGIN

// out[i] = x[i] for count values, or out[i] = a[i] + b[i].
struct Inkling2CountParams {
    u32 count;
    u32 pad;
};

// y = W x for a BF16 matrix W [rows][cols] and a float32 vector x.
struct Inkling2MatvecParams {
    u32 rows;
    u32 cols; // a multiple of 4
};

// The RMS norm of `rows` rows of `cols` values: out = x / sqrt(mean(x^2) + eps) * weight.
// The weight is BF16. With no_weight = 1 there is no weight.
struct Inkling2RmsNormParams {
    u32 cols;
    u32 rows;
    float eps;
    u32 no_weight;
};

// The block mix of the block residuals (model/inkling2/ops.hpp, block_mix): for each query,
// a softmax over the sources' scores, then the weighted sum of the unit-RMS-normed sources.
// The sources are `blocks` rows of `dim` values, and with has_extra one more row elsewhere.
struct Inkling2BlockMixParams {
    u32 dim;
    u32 blocks;
    u32 has_extra; // 1: the extra row is the last source
    u32 queries;   // one threadgroup and one output row each
    float eps;     // the eps of the unit RMS norm of the sources
    u32 pad;
};

// The message gate of the loop: x = (1 - tanh(forget)) x + tanh(gain) message.
struct Inkling2MessageGateParams {
    u32 count;
    u32 pad;
};

// A short causal convolution over `channels` values with `taps` taps, and its state of the
// last taps - 1 inputs. dynamic = 0: one weight per channel and tap, [channels][taps], and
// the sum is divided by sqrt(taps + 1). dynamic = 1: a fixed weight [taps][channels] plus
// one weight per token, head and tap, [heads][taps], and the division is by
// sqrt(2 taps + 1). Lag 0 is the current input.
struct Inkling2ConvParams {
    u32 channels;
    u32 taps;
    u32 heads; // dynamic only: channels / heads channels per head
    u32 dynamic;
    float norm; // the divisor: sqrt(taps + 1) or sqrt(2 taps + 1)
    u32 pad;
};

// The length limits of the attention heads, one SIMD group per row of `dim` values:
//   mode 0: x = x * scale (with has_scale), then the L2 clip to `limit`, then times `factor`
//   mode 1: the RMS norm without weight, with eps
// in and out can be the same buffer. out can also be a row of a KV cache.
struct Inkling2HeadLimitParams {
    u32 rows;
    u32 dim;
    u32 mode;
    u32 has_scale; // scale: [rows][dim] float32
    float limit;
    float factor; // the log scaling of the global layers, 1 elsewhere
    float eps;
    u32 pad;
};

// The attention of one token: each query head against `count` keys, with the relative bias,
// the sink and the output gate (model/inkling2/attention.hpp). The keys are the positions
// position - count + 1 to position. A window layer keeps them in a ring of `ring` rows at
// row position % ring. A global layer has ring = 0 and keeps row = position.
struct Inkling2AttentionParams {
    u32 heads;
    u32 kv_heads;
    u32 head_dim; // at most MACINFER_INKLING2_MAX_HEAD_DIM
    u32 rel_dim;  // at most 32
    u32 extent;   // the distances with a bias: 0 to extent - 1
    u32 count;
    u32 position;
    u32 ring;
    float scaling; // 1 / sqrt(head_dim)
    u32 pad;
};

// The attention of one token, split over its positions (ADR-079). inkling2_attention_split
// gives a threadgroup one key head, all query heads that share it, and one chunk of
// positions. Each SIMD group of the threadgroup reads the rows of UNROLL consecutive positions
// at a time. The heads have DIM values, and at most MAX_GROUP query heads share a key head.
#define MACINFER_INKLING2_SPLIT_SIMDGROUPS 8
#define MACINFER_INKLING2_SPLIT_UNROLL 4
#define MACINFER_INKLING2_SPLIT_MAX_GROUP 4
#define MACINFER_INKLING2_SPLIT_DIM 128
// The floats of one partial result: the DIM weighted sums of the values, the largest score,
// the sum of the exponentials, and 2 unused floats. So each result starts on 16 bytes.
#define MACINFER_INKLING2_SPLIT_STRIDE 132

// The keys and positions as in Inkling2AttentionParams. Chunk c holds the keys c * chunk to
// (c + 1) * chunk - 1 of the count keys. chunks * chunk >= count. The partial results go to
// [heads][chunks][MACINFER_INKLING2_SPLIT_STRIDE].
struct Inkling2SplitAttentionParams {
    u32 heads;
    u32 kv_heads;
    u32 rel_dim; // at most 32
    u32 extent;
    u32 count;
    u32 position;
    u32 ring;
    u32 chunk;
    u32 chunks;
    float scaling; // 1 / sqrt(head_dim)
};

// inkling2_attention_merge joins the chunks' partial results of each query head with its sink,
// and applies the output gate.
struct Inkling2AttentionMergeParams {
    u32 heads;
    u32 chunks;
};

// The router. Each expert gets a sigmoid score. The router picks the k experts with the
// largest score plus the bias, plus the cache bonus with has_bonus. Their scores are the
// weights, normalized to a sum of 1 and times route_scale.
struct Inkling2RouteParams {
    u32 experts;
    u32 k;
    float route_scale;
    u32 has_bonus;
};

// One product of an expert matrix in a slot of the expert pool, as Mxfp4Product in
// params.h: the GPU addresses of its parts, and its input and output offsets in floats.
// NVFP4 has codes (two E2M1 values per byte, low nibble first), one E4M3 scale per 16
// values, and the expert's factor. MXFP8 has E4M3 values and one E8M0 scale per 32 values,
// and no factor.
struct Inkling2ExpertProduct {
    MACINFER_DEVICE_POINTER(uchar) values; // NVFP4 codes or MXFP8 values, row after row
    MACINFER_DEVICE_POINTER(uchar) scales;
    float factor; // NVFP4: amax[expert] / outer_scale_denominator
    u32 x;
    u32 y;
    u32 pad;
};

// Several expert products of the same shape in one dispatch.
struct Inkling2ExpertParams {
    u32 rows;
    u32 cols; // a multiple of 16 (NVFP4) or 32 (MXFP8)
    u32 products;
    u32 groups_per_product; // threadgroups per product: ceil(rows / rows per threadgroup)
};

// The softcapped SwiGLU of the experts on `rows` rows of 2 * inter values. Value 2j is
// gate j, and value 2j + 1 is up j. h = softcap(gate, gate_cap) sigmoid(gate)
// softcap(up, up_cap).
struct Inkling2SwigluParams {
    u32 rows;
    u32 inter;
    float gate_cap;
    float up_cap;
};

// The sum of the k expert outputs [k][hidden], each times its routing weight. The sum goes
// in the order of the expert ids, as in the CPU reference.
struct Inkling2ExpertSumParams {
    u32 k;
    u32 hidden;
};

// x = tanh(x / cap) * cap for count values.
struct Inkling2SoftcapParams {
    u32 count;
    float cap;
};

// ----- Prompt passes (ADR-074) -----------------------------------------------------------

// The matrix products of a pass compute tiles of this many tokens by outputs, with this many
// SIMD groups: the shape of matmul.h, the fastest of six for gpt-oss (ADR-038).
#define MACINFER_INKLING2_MATMUL_TILE_TOKENS 32
#define MACINFER_INKLING2_MATMUL_TILE_OUTPUTS 128
#define MACINFER_INKLING2_MATMUL_SIMDGROUPS 4
// The inputs along K that the NVFP4 product decodes into threadgroup memory at a time. The
// columns of an NVFP4 matrix are a multiple of it.
#define MACINFER_INKLING2_MATMUL_BLOCK 64
// The tokens of one threadgroup of inkling2_attention_pass, one SIMD group each, and the keys
// that it loads into threadgroup memory at a time.
#define MACINFER_INKLING2_PASS_TOKENS 8
#define MACINFER_INKLING2_PASS_KEYS 16
// The longest convolution of inkling2_conv_pass: its history holds taps - 1 inputs.
#define MACINFER_INKLING2_MAX_TAPS 8

// Y = X W^T for the `tokens` tokens of a pass. X holds a row of `cols` inputs per token,
// x_stride values apart. W is [rows][cols]: BF16, or a part of an expert record. Y holds a
// row of `rows` floats per token, y_stride values apart. factor multiplies every output: the
// NVFP4 factor of an expert, 1 elsewhere.
struct Inkling2MatmulParams {
    u32 tokens;
    u32 rows;
    u32 cols;
    u32 x_stride;
    u32 y_stride;
    float factor;
};

// `rows` rows of `cols` values from rows src_stride values apart to rows dst_stride apart.
// As a gather: row i of the output comes from row index[i] of the input.
struct Inkling2CopyRowsParams {
    u32 rows;
    u32 cols;
    u32 src_stride;
    u32 dst_stride;
};

// The block mix of Inkling2BlockMixParams for each of `tokens` tokens. Source s of token t
// is the row blocks + s * block_stride + t * dim. The extra source is row t of extra.
// The output holds a row per query and token: out + (q * tokens + t) * dim.
struct Inkling2BlockMixPassParams {
    u32 dim;
    u32 blocks;
    u32 has_extra;
    u32 queries;
    u32 tokens;
    u32 block_stride; // values between source s and source s + 1 of a token
    float eps;
    u32 pad;
};

// The short convolutions of Inkling2ConvParams for the `tokens` tokens of a pass, on x
// [tokens][channels] in place. With dynamic, token t's taps are token_taps
// [tokens][heads][taps].
struct Inkling2ConvPassParams {
    u32 channels;
    u32 taps;
    u32 heads;
    u32 dynamic;
    u32 tokens;
    float norm;
};

// The length limits of Inkling2HeadLimitParams on rows = tokens * per_token rows of dim
// values. The scale has per_token rows, the same for every token. With has_factors, mode 0
// multiplies row r by factors[r / per_token], the log scaling of its token.
struct Inkling2HeadLimitPassParams {
    u32 rows;
    u32 dim;
    u32 mode;
    u32 has_scale;
    u32 per_token;
    u32 has_factors;
    float limit;
    float eps;
};

// The attention of the `tokens` tokens of a pass, at positions start to start + tokens - 1.
// A key before start comes from the cache: row position % ring of a window layer, or row
// position of a global layer (ring 0). A key of the pass comes from the pass's own rows. A
// token sees the last `window` positions up to its own, or all of them with window 0.
struct Inkling2AttentionPassParams {
    u32 heads;
    u32 kv_heads;
    u32 head_dim;
    u32 rel_dim;
    u32 extent;
    u32 tokens;
    u32 start;
    u32 ring;
    u32 window;
    float scaling;
};

// After the attention of a pass: the pass's key and value rows of dim values into the cache.
// A window layer keeps only the last ring of them, in rows position % ring.
struct Inkling2KvStoreParams {
    u32 dim;
    u32 tokens;
    u32 start;
    u32 ring;
};

// The router of Inkling2RouteParams for each of `tokens` tokens, without the cache bonus.
struct Inkling2RoutePassParams {
    u32 experts;
    u32 k;
    float route_scale;
    u32 tokens;
};

// The expert outputs of one chunk of a pass into each token's sum (inkling2_prompt.h). The
// chunk holds the grouped rows first to first + rows - 1.
struct Inkling2ExpertAccumulateParams {
    u32 k;
    u32 hidden;
    u32 tokens;
    u32 first;
    u32 rows;
    u32 pad;
};

// ----- Attention of a prompt pass on the matrix units (ADR-075) --------------------------

// inkling2_attention_tiled: a threadgroup takes this many consecutive tokens of one query
// head, one SIMD group per 32 of them. It walks the keys in tiles of this many positions.
// The heads have this many values, and the relative states at most this many.
#define MACINFER_INKLING2_TILED_ROWS 128
#define MACINFER_INKLING2_TILED_SIMDGROUPS 4
#define MACINFER_INKLING2_TILED_KEYS 64
#define MACINFER_INKLING2_TILED_DIM 128
#define MACINFER_INKLING2_TILED_MAX_REL 16

// The attention of the `tokens` tokens of a pass at positions start to start + tokens - 1, as
// Inkling2AttentionPassParams. The keys and values are one buffer of `capacity` rows: row r
// holds the position base + r. A token sees the last `window` positions up to its own, or all
// of them with window 0.
struct Inkling2TiledAttentionParams {
    u32 heads;
    u32 kv_heads;
    u32 rel_dim;
    u32 extent;
    u32 tokens;
    u32 start;
    u32 window;
    u32 base; // a multiple of MACINFER_INKLING2_TILED_KEYS
    u32 capacity;
    float scaling;
};

// The keys and values that the pass of a window layer sees: `rows` rows of dim values, for
// the positions base to base + rows - 1. A position before start comes from the ring, which
// holds the last ring positions before the pass. A position of the pass comes from its own
// rows. Any other position gets zeros.
struct Inkling2StageParams {
    u32 dim;
    u32 rows;
    u32 base;
    u32 start;
    u32 ring;
    u32 tokens;
};

MACINFER_KERNEL_NAMESPACE_END
