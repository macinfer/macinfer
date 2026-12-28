// Parameter structs for the GLM-5.3-Flash Metal kernels (design doc: Kernels; issue #26 Stage 4).
//
// Both src/kernels/glm5_next_*.h and src/model/glm5_next/gpu_runner.cpp include this file. Every
// struct follows params.h: only 32-bit and 64-bit fields, with each 64-bit field at a multiple of
// 8 bytes.
#pragma once

#include "params.h"

#define MACINFER_GLM5_NEXT_THREADS 256
#define MACINFER_GLM5_NEXT_ROWS_PER_GROUP 8
#define MACINFER_GLM5_NEXT_HC_STREAMS 4
#define MACINFER_GLM5_NEXT_ROUTER_THREADS 512
#define MACINFER_GLM5_NEXT_MAX_TOP_K 16
#define MACINFER_GLM5_NEXT_MAX_KDA_DIM 128
#define MACINFER_GLM5_NEXT_KDA_PARTS 4
#define MACINFER_GLM5_NEXT_MAX_KV_LORA 512
#define MACINFER_GLM5_NEXT_MAX_QK_DIM 256
#define MACINFER_GLM5_NEXT_MAX_KPOOL 16
#define MACINFER_GLM5_NEXT_TOPK_THREADS 1024
#define MACINFER_GLM5_NEXT_ATTN_SIMDGROUPS 8

#define MACINFER_GLM5_NEXT_MATMUL_TILE_TOKENS 32
#define MACINFER_GLM5_NEXT_MATMUL_TILE_OUTPUTS 128
#define MACINFER_GLM5_NEXT_MATMUL_SIMDGROUPS 4
#define MACINFER_GLM5_NEXT_MATMUL_THREADS (MACINFER_GLM5_NEXT_MATMUL_SIMDGROUPS * 32)

// Function constant indices for Metal pipeline specialization.
// Indices are shared across engine.metallib, so GLM-5.3-Flash uses the 150..189 range.
#define MACINFER_GLM5_NEXT_FC_HIDDEN 150
#define MACINFER_GLM5_NEXT_FC_HC 151
#define MACINFER_GLM5_NEXT_FC_SINKHORN_ITERS 152
#define MACINFER_GLM5_NEXT_FC_KDA_HEADS 153
#define MACINFER_GLM5_NEXT_FC_KDA_DIM 154
#define MACINFER_GLM5_NEXT_FC_KDA_HAS_LOWER_BOUND 155
#define MACINFER_GLM5_NEXT_FC_CONV_TAPS 156
#define MACINFER_GLM5_NEXT_FC_CONV_STATE_ROWS 157
#define MACINFER_GLM5_NEXT_FC_ATTN_HEADS 158
#define MACINFER_GLM5_NEXT_FC_QK_DIM 159
#define MACINFER_GLM5_NEXT_FC_V_DIM 160
#define MACINFER_GLM5_NEXT_FC_KV_LORA_RANK 161
#define MACINFER_GLM5_NEXT_FC_INDEX_HEADS 162
#define MACINFER_GLM5_NEXT_FC_INDEX_DIM 163
#define MACINFER_GLM5_NEXT_FC_INDEX_KPOOL 164
#define MACINFER_GLM5_NEXT_FC_INDEX_PICK 165
#define MACINFER_GLM5_NEXT_FC_INDEX_TAIL 166
#define MACINFER_GLM5_NEXT_FC_MOE_INTER 167
#define MACINFER_GLM5_NEXT_FC_EXPERTS_K 168
#define MACINFER_GLM5_NEXT_FC_NUM_EXPERTS 169
#define MACINFER_GLM5_NEXT_FC_N_GROUP 170
#define MACINFER_GLM5_NEXT_FC_TOPK_GROUP 171
#define MACINFER_GLM5_NEXT_FC_NORM_TOPK 172
#define MACINFER_GLM5_NEXT_FC_FP8_BLOCK 173
#define MACINFER_GLM5_NEXT_FC_MATVEC_COLS 174
#define MACINFER_GLM5_NEXT_FC_NORM_SIZE 175

MACINFER_KERNEL_NAMESPACE_BEGIN

struct Glm5NextCountParams {
    u32 count;
    u32 pad;
};

// y = W x for a BF16 matrix W [rows][cols] and float32 vector x. cols is a multiple of 4.
struct Glm5NextMatvecParams {
    u32 rows;
    u32 cols;
};

struct Glm5NextMatmulParams {
    u32 rows;
    u32 cols;
    u32 tokens;
    u32 x_stride;
    u32 y_stride;
    u32 pad;
};

struct Glm5NextFp8MatmulParams {
    u32 rows;
    u32 cols;
    u32 tokens;
    u32 x_stride;
    u32 y_stride;
    u32 scale_cols;
};

struct Glm5NextSwigluParams {
    u32 count;
    float limit;
};

struct Glm5NextGatherParams {
    u32 rows;
    u32 cols;
};

// y = W x for an FP8 E4M3 matrix W [rows][cols] with float32 block scales [scale_rows][scale_cols].
// cols is a multiple of 4.
struct Glm5NextFp8MatvecParams {
    u32 rows;
    u32 cols;
    u32 block_rows;
    u32 block_cols;
    u32 scale_cols;
    u32 pad;
};

// Standard RMSNorm: out[c] = x[c] * rsqrt(mean(x^2) + eps) * weight[c].
struct Glm5NextRmsNormParams {
    u32 size;
    float eps;
};

// Standard LayerNorm: out[c] = (x[c] - mean) * rsqrt(var + eps) * weight[c] + bias[c].
struct Glm5NextLayerNormParams {
    u32 size;
    float eps;
};

// Sinkhorn hyper-connections pre-step (hc_mixes and hc_pre).
struct Glm5NextHcPreParams {
    u32 dim;
    u32 hc;
    u32 mixes;
    u32 sinkhorn_iters;
    float norm_eps;
    float hc_eps;
};

// Sinkhorn hyper-connections post-step (hc_post) and unweighted stream mean (hc_head).
struct Glm5NextHcPostParams {
    u32 dim;
    u32 hc;
};

// Clamped SwiGLU on a single FP8 MLP (dense MLP or shared expert):
// h[row] = silu(min(gate[row] . x, limit)) * clamp(up[row] . x, -limit, limit).
struct Glm5NextGateUpFp8Params {
    u32 rows;
    u32 cols;
    u32 block_rows;
    u32 block_cols;
    u32 scale_cols;
    float limit;
};

// Sigmoid + bias + optional group top-k router (moe.cpp).
struct Glm5NextRouterParams {
    u32 experts;
    u32 top_k;
    u32 n_group;
    u32 topk_group;
    u32 norm_topk_prob;
    float routed_scaling_factor;
};

// The parts of one routed expert in its ExpertStore slot.
struct Glm5NextExpertProduct {
    MACINFER_DEVICE_POINTER(uchar) gate;
    MACINFER_DEVICE_POINTER(float) gate_scales;
    MACINFER_DEVICE_POINTER(uchar) up;
    MACINFER_DEVICE_POINTER(float) up_scales;
    MACINFER_DEVICE_POINTER(uchar) down;
    MACINFER_DEVICE_POINTER(float) down_scales;
};

// Routed experts gate/up (with clamped SwiGLU) and down+shared sum.
struct Glm5NextExpertParams {
    u32 hidden;
    u32 inter;
    u32 products;
    u32 groups_per_product;
    u32 block_rows;
    u32 block_cols;
    float limit;
    u32 pad;
};

// One grouped (token, expert-slot) row in a batched prompt pass chunk.
struct Glm5NextPassRow {
    u32 token;
    u32 product;
};

// Batched prompt pass expert gate/up and down projections.
struct Glm5NextPassExpertParams {
    u32 hidden;
    u32 inter;
    u32 rows;
    u32 groups_per_row;
    u32 block_rows;
    u32 block_cols;
    float limit;
    u32 pad;
};

// Batched prompt pass weighted expert sum added to shared_y on the first chunk.
struct Glm5NextPassSumParams {
    u32 tokens;
    u32 hidden;
    u32 k;
    u32 row0;
    u32 rows;
    u32 pad;
};

// Causal depthwise conv1d + SiLU on q, k, v packed as [q | k | v].
struct Glm5NextConvParams {
    u32 qkv_dim;
    u32 taps;
    u32 state_rows;
    u32 head;
};

// One token of Kimi Delta Attention (kda.cpp).
struct Glm5NextKdaParams {
    u32 heads;
    u32 dim;
    u32 has_lower_bound;
    float lower_bound;
    float eps;
    u32 pad;
};

// Store indexer key and compression gate into open-group slot.
struct Glm5NextStoreOpenParams {
    u32 dim;
    u32 slot;
};

// Compress one finished kpool group into group_keys[group].
struct Glm5NextCompressGroupParams {
    u32 dim;
    u32 kpool;
    u32 group;
    u32 pad;
};

// Score all finished groups with the DSA indexer.
struct Glm5NextIndexScoreParams {
    u32 groups;
    u32 heads;
    u32 dim;
    u32 pad;
};

// Pick top-k groups (handling signed scores) and write token positions + unfinished tail.
struct Glm5NextTopkParams {
    u32 groups;
    u32 pick;
    u32 kpool;
    u32 position;
    u32 always_select_tail;
    u32 pad;
};

// Store kv_latent into the latent cache at row position.
struct Glm5NextStoreLatentParams {
    u32 kv_lora_rank;
    u32 position;
};

// MLA absorption: q_abs[h] = W_k[h]^T q[h] and out[h] = W_v[h] o_latent[h].
struct Glm5NextMlaParams {
    u32 heads;
    u32 qk_dim;
    u32 v_dim;
    u32 kv_lora_rank;
};

// Absorbed NoPE sparse attention over latent cache c_cache[positions[i]].
struct Glm5NextDsaAttentionParams {
    u32 heads;
    u32 kv_lora_rank;
    u32 count;
    float scale;
};

MACINFER_KERNEL_NAMESPACE_END
