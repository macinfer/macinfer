// Helper functions for the GLM-5.3-Flash Metal kernels (design doc: Kernels; issue #26 Stage 4).
// Self-contained copy so GLM-5.3-Flash never shares or modifies another family's kernel code.
#pragma once

#include <metal_stdlib>

#include "glm5_next_params.h"

constant constexpr uint kGlm5Threads = MACINFER_GLM5_NEXT_THREADS;
constant constexpr uint kGlm5SimdGroups = kGlm5Threads / 32;
constant constexpr uint kGlm5RowsPerGroup = MACINFER_GLM5_NEXT_ROWS_PER_GROUP;

// Compile-time specialization constants bound when pipelines compile for a loaded model.
// Unspecialized pipelines fall back to the runtime parameter structs.
#define GLM5_FC_UINT(name, idx)                                                                    \
    constant uint name [[function_constant(idx)]];                                                 \
    constant bool name##_defined = is_function_constant_defined(name)

#define GLM5_FC_BOOL(name, idx)                                                                    \
    constant bool name [[function_constant(idx)]];                                                 \
    constant bool name##_defined = is_function_constant_defined(name)

#define GLM5_CONST_OR(fc, fallback) ((fc##_defined) ? (fc) : (fallback))

GLM5_FC_UINT(kGlm5FcHidden, MACINFER_GLM5_NEXT_FC_HIDDEN);
GLM5_FC_UINT(kGlm5FcHc, MACINFER_GLM5_NEXT_FC_HC);
GLM5_FC_UINT(kGlm5FcSinkhornIters, MACINFER_GLM5_NEXT_FC_SINKHORN_ITERS);
GLM5_FC_UINT(kGlm5FcKdaHeads, MACINFER_GLM5_NEXT_FC_KDA_HEADS);
GLM5_FC_UINT(kGlm5FcKdaDim, MACINFER_GLM5_NEXT_FC_KDA_DIM);
GLM5_FC_BOOL(kGlm5FcKdaHasLowerBound, MACINFER_GLM5_NEXT_FC_KDA_HAS_LOWER_BOUND);
GLM5_FC_UINT(kGlm5FcConvTaps, MACINFER_GLM5_NEXT_FC_CONV_TAPS);
GLM5_FC_UINT(kGlm5FcConvStateRows, MACINFER_GLM5_NEXT_FC_CONV_STATE_ROWS);
GLM5_FC_UINT(kGlm5FcAttnHeads, MACINFER_GLM5_NEXT_FC_ATTN_HEADS);
GLM5_FC_UINT(kGlm5FcQkDim, MACINFER_GLM5_NEXT_FC_QK_DIM);
GLM5_FC_UINT(kGlm5FcVDim, MACINFER_GLM5_NEXT_FC_V_DIM);
GLM5_FC_UINT(kGlm5FcKvLoraRank, MACINFER_GLM5_NEXT_FC_KV_LORA_RANK);
GLM5_FC_UINT(kGlm5FcIndexHeads, MACINFER_GLM5_NEXT_FC_INDEX_HEADS);
GLM5_FC_UINT(kGlm5FcIndexDim, MACINFER_GLM5_NEXT_FC_INDEX_DIM);
GLM5_FC_UINT(kGlm5FcIndexKpool, MACINFER_GLM5_NEXT_FC_INDEX_KPOOL);
GLM5_FC_UINT(kGlm5FcIndexPick, MACINFER_GLM5_NEXT_FC_INDEX_PICK);
GLM5_FC_BOOL(kGlm5FcIndexTail, MACINFER_GLM5_NEXT_FC_INDEX_TAIL);
GLM5_FC_UINT(kGlm5FcMoeInter, MACINFER_GLM5_NEXT_FC_MOE_INTER);
GLM5_FC_UINT(kGlm5FcExpertsK, MACINFER_GLM5_NEXT_FC_EXPERTS_K);
GLM5_FC_UINT(kGlm5FcNumExperts, MACINFER_GLM5_NEXT_FC_NUM_EXPERTS);
GLM5_FC_UINT(kGlm5FcNGroup, MACINFER_GLM5_NEXT_FC_N_GROUP);
GLM5_FC_UINT(kGlm5FcTopkGroup, MACINFER_GLM5_NEXT_FC_TOPK_GROUP);
GLM5_FC_BOOL(kGlm5FcNormTopk, MACINFER_GLM5_NEXT_FC_NORM_TOPK);
GLM5_FC_UINT(kGlm5FcFp8Block, MACINFER_GLM5_NEXT_FC_FP8_BLOCK);
GLM5_FC_UINT(kGlm5FcMatvecCols, MACINFER_GLM5_NEXT_FC_MATVEC_COLS);
GLM5_FC_UINT(kGlm5FcNormSize, MACINFER_GLM5_NEXT_FC_NORM_SIZE);

inline float4 glm5_bf16x4(ushort4 v) {
    return as_type<float4>(uint4(v) << 16);
}

inline float glm5_bf16(ushort v) {
    return as_type<float>(uint(v) << 16);
}

// Four FP8 E4M3 codes decoded to float32. Shifting into half preserves sign and mantissa with an
// exponent 8 too small, so multiplying by 256 restores the exact E4M3 value.
inline float4 glm5_e4m3x4(uchar4 code) {
    const ushort4 c = ushort4(code);
    const ushort4 bits = ((c & ushort4(0x80)) << 8) | ((c & ushort4(0x7F)) << 7);
    return float4(as_type<half4>(bits)) * 256.0f;
}

inline float glm5_silu(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

inline float glm5_sigmoid(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float glm5_softplus(float x) {
    return x > 20.0f ? x : metal::precise::log(1.0f + metal::precise::exp(x));
}

inline float glm5_clamped_swiglu(float gate, float up, float limit) {
    const float g = metal::min(gate, limit);
    const float u = metal::clamp(up, -limit, limit);
    return glm5_silu(g) * u;
}

// Order-preserving float32 to uint32 key so signed scores sort cleanly bit by bit.
inline uint glm5_float_order_key(float x) {
    const uint bits = as_type<uint>(x);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
}

inline float glm5_group_sum(float value, threadgroup float* partial, uint threads, uint simdgroup,
                            uint lane) {
    value = metal::simd_sum(value);
    if (lane == 0) {
        partial[simdgroup] = value;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < (threads + 31) / 32; ++g) {
        total += partial[g];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return total;
}
