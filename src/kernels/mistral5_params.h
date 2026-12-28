// Shared parameter structs for the Mistral 5 Metal 4 kernels (design doc: Kernels).
// Both C++ host code and Metal Shading Language include this file.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define MACINFER_M5_U32 uint
#define MACINFER_M5_U64 ulong
#else
#include <cstdint>
#define MACINFER_M5_U32 std::uint32_t
#define MACINFER_M5_U64 std::uint64_t
namespace macinfer::kernels {
#endif

#define MACINFER_MISTRAL5_THREADS 256u
#define MACINFER_MISTRAL5_ROWS_PER_GROUP 8u
#define MACINFER_MISTRAL5_GDP_THREADS 128u
#define MACINFER_MISTRAL5_TOPK_THREADS 1024u
#define MACINFER_MISTRAL5_MAX_STREAMS 8u
#define MACINFER_MISTRAL5_MAX_GDP_KDIM 256u
#define MACINFER_MISTRAL5_MAX_GDP_VDIM 128u
#define MACINFER_MISTRAL5_MAX_HOUSEHOLDER 4u
#define MACINFER_MISTRAL5_MAX_HEAD_DIM 256u
#define MACINFER_MISTRAL5_MAX_EXPERTS 1024u
#define MACINFER_MISTRAL5_MAX_TOPK_EXPERTS 32u

#define MACINFER_MISTRAL5_SPLIT_HEAD_GROUP 4u
#define MACINFER_MISTRAL5_SPLIT_CHUNK 128u
#define MACINFER_MISTRAL5_SPLIT_MAX_CHUNKS 16u
#define MACINFER_MISTRAL5_SPLIT_DIM 256u
#define MACINFER_MISTRAL5_SPLIT_STRIDE (MACINFER_MISTRAL5_SPLIT_DIM + 2u)

#define MACINFER_MISTRAL5_MATMUL_TILE_TOKENS 32
#define MACINFER_MISTRAL5_MATMUL_TILE_OUTPUTS 128
#define MACINFER_MISTRAL5_MATMUL_SIMDGROUPS 4
#define MACINFER_MISTRAL5_MATMUL_THREADS (MACINFER_MISTRAL5_MATMUL_SIMDGROUPS * 32)

struct Mistral5MatvecParams {
    MACINFER_M5_U32 rows;
    MACINFER_M5_U32 cols;
};

struct Mistral5MatmulParams {
    MACINFER_M5_U32 rows;
    MACINFER_M5_U32 cols;
    MACINFER_M5_U32 tokens;
    MACINFER_M5_U32 x_stride;
    MACINFER_M5_U32 y_stride;
    MACINFER_M5_U32 pad;
};

struct Mistral5NormParams {
    MACINFER_M5_U32 size;
    float eps;
};

struct Mistral5WideReadNormParams {
    MACINFER_M5_U32 hidden;
    MACINFER_M5_U32 num_streams;
    float eps;
    MACINFER_M5_U32 pad;
};

struct Mistral5WideWriteParams {
    MACINFER_M5_U32 hidden;
    MACINFER_M5_U32 num_streams;
    float max_forget;
    MACINFER_M5_U32 has_extra;
};

struct Mistral5ClampedRelu2Params {
    MACINFER_M5_U32 count;
    float clamp_scale;
};

struct Mistral5AddParams {
    MACINFER_M5_U32 count;
};

struct Mistral5RouterParams {
    MACINFER_M5_U32 num_experts;
    MACINFER_M5_U32 topk;
    MACINFER_M5_U32 has_bias;
    MACINFER_M5_U32 bias_on_logits;
    float routed_scale;
    float cache_bonus;
    MACINFER_M5_U32 has_cached_bits;
    MACINFER_M5_U32 tokens;
};

struct Mistral5ExpertProduct {
    MACINFER_M5_U64 w1_codes;
    MACINFER_M5_U64 w1_scales;
    MACINFER_M5_U64 w2_codes;
    MACINFER_M5_U64 w2_scales;
};

struct Mistral5ExpertW1Params {
    MACINFER_M5_U32 rows; // moe_intermediate
    MACINFER_M5_U32 cols; // moe_latent (multiple of 32)
    MACINFER_M5_U32 k;    // experts_per_token
    float clamp_scale;
};

struct Mistral5ExpertW2Params {
    MACINFER_M5_U32 rows; // moe_latent
    MACINFER_M5_U32 cols; // moe_intermediate (multiple of 32)
    MACINFER_M5_U32 k;    // experts_per_token
    MACINFER_M5_U32 pad;
};

struct Mistral5ExpertReduceNormParams {
    MACINFER_M5_U32 rows; // moe_latent
    MACINFER_M5_U32 k;    // experts_per_token
    float eps;
    MACINFER_M5_U32 pad;
};

struct Mistral5ConvParams {
    MACINFER_M5_U32 q_width;
    MACINFER_M5_U32 k_width;
    MACINFER_M5_U32 v_width;
    MACINFER_M5_U32 taps;
    MACINFER_M5_U32 state_rows;
    MACINFER_M5_U32 head;
};

struct Mistral5GdpParams {
    MACINFER_M5_U32 heads;
    MACINFER_M5_U32 k_dim;
    MACINFER_M5_U32 v_dim;
    MACINFER_M5_U32 num_householder;
    MACINFER_M5_U32 has_lower_bound;
    float lower_bound;
    float eps;
    MACINFER_M5_U32 pad;
};

struct Mistral5StoreKvParams {
    MACINFER_M5_U32 head_dim;
    MACINFER_M5_U32 index_dim;
    MACINFER_M5_U32 position;
    MACINFER_M5_U32 has_indexer;
    MACINFER_M5_U32 tokens;
    MACINFER_M5_U32 pad;
};

struct Mistral5IndexScoreParams {
    MACINFER_M5_U32 positions; // position + 1
    MACINFER_M5_U32 index_heads;
    MACINFER_M5_U32 index_dim;
    MACINFER_M5_U32 pad;
};

struct Mistral5TopkParams {
    MACINFER_M5_U32 positions; // position + 1
    MACINFER_M5_U32 topk;
};

struct Mistral5AttnParams {
    MACINFER_M5_U32 heads;
    MACINFER_M5_U32 head_dim;
    MACINFER_M5_U32 count; // min(position + 1, topk)
    float scale;
    MACINFER_M5_U32 use_picked;
    MACINFER_M5_U32 pad;
};

struct Mistral5AttnSplitParams {
    MACINFER_M5_U32 heads;
    MACINFER_M5_U32 count;
    MACINFER_M5_U32 chunks;
    MACINFER_M5_U32 chunk;
    float scale;
    MACINFER_M5_U32 use_picked;
};

struct Mistral5AttnMergeParams {
    MACINFER_M5_U32 heads;
    MACINFER_M5_U32 chunks;
};

struct Mistral5EmbedPassParams {
    MACINFER_M5_U32 hidden;
    MACINFER_M5_U32 num_streams;
    MACINFER_M5_U32 tokens;
    MACINFER_M5_U32 pad;
};

struct Mistral5ConvertParams {
    MACINFER_M5_U32 count;
    MACINFER_M5_U32 pad;
};

struct Mistral5WideReadNormPassParams {
    MACINFER_M5_U32 hidden;
    MACINFER_M5_U32 num_streams;
    MACINFER_M5_U32 tokens;
    float eps;
    MACINFER_M5_U32 write_f32;
    MACINFER_M5_U32 write_f16;
};

struct Mistral5WideWritePassParams {
    MACINFER_M5_U32 hidden;
    MACINFER_M5_U32 num_streams;
    MACINFER_M5_U32 tokens;
    float max_forget;
    MACINFER_M5_U32 has_extra;
    MACINFER_M5_U32 pad;
};

struct Mistral5NormPassParams {
    MACINFER_M5_U32 size;
    MACINFER_M5_U32 tokens;
    float eps;
    MACINFER_M5_U32 write_f32;
    MACINFER_M5_U32 write_f16;
    MACINFER_M5_U32 pad;
};

struct Mistral5ConvPassParams {
    MACINFER_M5_U32 q_width;
    MACINFER_M5_U32 k_width;
    MACINFER_M5_U32 v_width;
    MACINFER_M5_U32 taps;
    MACINFER_M5_U32 state_rows;
    MACINFER_M5_U32 start_pos;
    MACINFER_M5_U32 tokens;
    MACINFER_M5_U32 pad;
};

struct Mistral5GdpPassParams {
    MACINFER_M5_U32 heads;
    MACINFER_M5_U32 k_dim;
    MACINFER_M5_U32 v_dim;
    MACINFER_M5_U32 num_householder;
    MACINFER_M5_U32 tokens;
    MACINFER_M5_U32 has_lower_bound;
    float lower_bound;
    float eps;
};

struct Mistral5MqaPassParams {
    MACINFER_M5_U32 heads;
    MACINFER_M5_U32 head_dim;
    MACINFER_M5_U32 start_pos;
    MACINFER_M5_U32 tokens;
    float scale;
    MACINFER_M5_U32 pad;
};

struct Mistral5IndexScorePassParams {
    MACINFER_M5_U32 start_pos;
    MACINFER_M5_U32 max_positions;
    MACINFER_M5_U32 tokens;
    MACINFER_M5_U32 scores_stride;
    MACINFER_M5_U32 index_heads;
    MACINFER_M5_U32 index_dim;
};

struct Mistral5TopkPassParams {
    MACINFER_M5_U32 start_pos;
    MACINFER_M5_U32 tokens;
    MACINFER_M5_U32 scores_stride;
    MACINFER_M5_U32 topk;
};

struct Mistral5AttnSparsePassParams {
    MACINFER_M5_U32 heads;
    MACINFER_M5_U32 head_dim;
    MACINFER_M5_U32 tokens;
    MACINFER_M5_U32 topk;
    float scale;
    MACINFER_M5_U32 pad;
};

struct Mistral5GatherParams {
    MACINFER_M5_U32 cols;
    MACINFER_M5_U32 count;
};

struct Mistral5AccumExpertsParams {
    MACINFER_M5_U32 cols;
    MACINFER_M5_U32 tokens;
    MACINFER_M5_U32 topk;
    float eps;
};

#ifndef __METAL_VERSION__
} // namespace macinfer::kernels
#endif

#undef MACINFER_M5_U32
#undef MACINFER_M5_U64
