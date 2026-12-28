// Parameter structs shared by the Gemma 4 Metal kernels and the C++ GPU runner
// (design doc: Kernels; ADR-099).
#pragma once

#ifndef __METAL_VERSION__
#include <cstdint>
#endif

#define MACINFER_GEMMA4_THREADS 256u
#define MACINFER_GEMMA4_ROWS_PER_GROUP 8u
#define MACINFER_GEMMA4_MAX_HEAD_DIM 512u
#define MACINFER_GEMMA4_MAX_EXPERTS 128u
#define MACINFER_GEMMA4_MAX_TOP_K 8u
#define MACINFER_GEMMA4_SPLIT_MAX_CHUNKS 16u
// 4-float header (top, total, pad, pad) keeps the float4 accumulator rows 16-byte aligned.
#define MACINFER_GEMMA4_SPLIT_STRIDE (4u + MACINFER_GEMMA4_MAX_HEAD_DIM)

#define MACINFER_GEMMA4_MATMUL_TILE_TOKENS 32
#define MACINFER_GEMMA4_MATMUL_TILE_OUTPUTS 128
#define MACINFER_GEMMA4_MATMUL_SIMDGROUPS 4
#define MACINFER_GEMMA4_MATMUL_THREADS (MACINFER_GEMMA4_MATMUL_SIMDGROUPS * 32)

#ifdef __METAL_VERSION__
using g4_u32 = uint;
using g4_i32 = int;
using g4_u64 = ulong;
#else
using g4_u32 = std::uint32_t;
using g4_i32 = std::int32_t;
using g4_u64 = std::uint64_t;
#endif

struct Gemma4EmbedParams {
    g4_u32 tokens;
    g4_u32 hidden;
    float scale;
    g4_u32 _pad;
};

struct Gemma4NormParams {
    g4_u32 rows;
    g4_u32 dim;
    float eps;
    g4_u32 has_weight;
};

struct Gemma4RopeParams {
    g4_u32 tokens;
    g4_u32 heads;
    g4_u32 head_dim;
    g4_u32 rotated;
    g4_u32 start_pos;
    g4_u32 _pad;
};

struct Gemma4MatvecParams {
    g4_u32 rows;
    g4_u32 cols;
    g4_u32 tokens;
    g4_u32 _pad;
};

struct Gemma4MatmulParams {
    g4_u32 rows;
    g4_u32 cols;
    g4_u32 tokens;
    g4_u32 x_stride;
    g4_u32 y_stride;
    g4_u32 pad;
};

struct Gemma4CountParams {
    g4_u32 count;
    float scale;
    g4_u32 _pad0;
    g4_u32 _pad1;
};

struct Gemma4RouterPrepParams {
    g4_u32 tokens;
    g4_u32 hidden;
    float eps;
    float inv_root;
};

struct Gemma4RouterTopKParams {
    g4_u32 tokens;
    g4_u32 num_experts;
    g4_u32 top_k;
    g4_u32 _pad;
};

struct Gemma4ExpertSlot {
    g4_u64 gate_up_addr;
    g4_u64 down_addr;
    float weight;
    g4_u32 rank;
};

struct Gemma4ExpertDecodeParams {
    g4_u32 hidden;
    g4_u32 inter;
    g4_u32 top_k;
    g4_u32 groups_per_expert;
};

struct Gemma4ChunkedGeGluParams {
    g4_u32 tokens;
    g4_u32 inter;
    g4_u32 _pad0;
    g4_u32 _pad1;
};

struct Gemma4ScatterParams {
    g4_u32 count;
    g4_u32 hidden;
    g4_u32 _pad0;
    g4_u32 _pad1;
};

struct Gemma4KvStoreParams {
    g4_u32 tokens;
    g4_u32 kv_dim;
    g4_u32 start_pos;
    g4_u32 ring;
};

struct Gemma4AttentionParams {
    g4_u32 tokens;
    g4_u32 heads;
    g4_u32 kv_heads;
    g4_u32 head_dim;
    g4_u32 start_pos;
    g4_u32 window; // 0 for full global attention, >0 for sliding window
    g4_u32 ring;   // 0 for linear cache, >0 for ring buffer
    g4_u32 _pad;
};

struct Gemma4SplitAttentionParams {
    g4_u32 heads;
    g4_u32 kv_heads;
    g4_u32 head_dim;
    g4_u32 start_pos;
    g4_u32 window; // 0 for full global attention, >0 for sliding window
    g4_u32 ring;   // 0 for linear cache, >0 for ring buffer
    g4_u32 chunks;
    g4_u32 chunk_size;
};
