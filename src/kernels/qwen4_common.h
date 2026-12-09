// Helpers of the Qwen 4 kernels (design doc: Kernels, milestone 11): the threadgroup sizes and
// the conversions of bfloat16 and FP8 E4M3 values. A copy of the Inkling-2-Mini helpers, so
// that the model families keep their own kernel code.
#pragma once

#include <metal_stdlib>

#include "qwen4_params.h"

constant constexpr uint kQwen4Threads = MACINFER_QWEN4_THREADS;
constant constexpr uint kQwen4SimdGroups = kQwen4Threads / 32;
constant constexpr uint kQwen4RowsPerGroup = MACINFER_QWEN4_ROWS_PER_GROUP;

// Compile-time specialization constants bound when pipelines compile for a loaded model.
// When a test builds a pipeline without constants, is_function_constant_defined() is false
// and each kernel falls back to its runtime parameter struct.
#define QWEN4_FC_UINT(name, idx)                                                                   \
    constant uint name [[function_constant(idx)]];                                                 \
    constant bool name##_defined = is_function_constant_defined(name)

#define QWEN4_FC_BOOL(name, idx)                                                                   \
    constant bool name [[function_constant(idx)]];                                                 \
    constant bool name##_defined = is_function_constant_defined(name)

#define QWEN4_CONST_OR(fc, fallback) ((fc##_defined) ? (fc) : (fallback))

QWEN4_FC_UINT(kQwen4FcKeyHeads, MACINFER_QWEN4_FC_KEY_HEADS);
QWEN4_FC_UINT(kQwen4FcValueHeads, MACINFER_QWEN4_FC_VALUE_HEADS);
QWEN4_FC_UINT(kQwen4FcKeyDim, MACINFER_QWEN4_FC_KEY_DIM);
QWEN4_FC_UINT(kQwen4FcValueDim, MACINFER_QWEN4_FC_VALUE_DIM);
QWEN4_FC_UINT(kQwen4FcAttnHeads, MACINFER_QWEN4_FC_ATTN_HEADS);
QWEN4_FC_UINT(kQwen4FcKvHeads, MACINFER_QWEN4_FC_KV_HEADS);
QWEN4_FC_UINT(kQwen4FcHeadDim, MACINFER_QWEN4_FC_HEAD_DIM);
QWEN4_FC_UINT(kQwen4FcRotaryDim, MACINFER_QWEN4_FC_ROTARY_DIM);
QWEN4_FC_UINT(kQwen4FcIndexHeads, MACINFER_QWEN4_FC_INDEX_HEADS);
QWEN4_FC_UINT(kQwen4FcIndexDim, MACINFER_QWEN4_FC_INDEX_DIM);
QWEN4_FC_UINT(kQwen4FcCompressRatio, MACINFER_QWEN4_FC_COMPRESS_RATIO);
QWEN4_FC_UINT(kQwen4FcIndexPick, MACINFER_QWEN4_FC_INDEX_PICK);
QWEN4_FC_UINT(kQwen4FcHidden, MACINFER_QWEN4_FC_HIDDEN);
QWEN4_FC_UINT(kQwen4FcInter, MACINFER_QWEN4_FC_INTER);
QWEN4_FC_UINT(kQwen4FcExpertsK, MACINFER_QWEN4_FC_EXPERTS_K);
QWEN4_FC_UINT(kQwen4FcNumExperts, MACINFER_QWEN4_FC_NUM_EXPERTS);
QWEN4_FC_BOOL(kQwen4FcNormTopk, MACINFER_QWEN4_FC_NORM_TOPK);
QWEN4_FC_UINT(kQwen4FcInBlockRows, MACINFER_QWEN4_FC_IN_BLOCK_ROWS);
QWEN4_FC_UINT(kQwen4FcInBlockCols, MACINFER_QWEN4_FC_IN_BLOCK_COLS);
QWEN4_FC_UINT(kQwen4FcOutBlockRows, MACINFER_QWEN4_FC_OUT_BLOCK_ROWS);
QWEN4_FC_UINT(kQwen4FcOutBlockCols, MACINFER_QWEN4_FC_OUT_BLOCK_COLS);
QWEN4_FC_UINT(kQwen4FcStreams, MACINFER_QWEN4_FC_STREAMS);
QWEN4_FC_UINT(kQwen4FcHcRank, MACINFER_QWEN4_FC_HC_RANK);
QWEN4_FC_UINT(kQwen4FcConvTaps, MACINFER_QWEN4_FC_CONV_TAPS);
QWEN4_FC_UINT(kQwen4FcConvDilation, MACINFER_QWEN4_FC_CONV_DILATION);
QWEN4_FC_UINT(kQwen4FcConvStateRows, MACINFER_QWEN4_FC_CONV_STATE_ROWS);
QWEN4_FC_UINT(kQwen4FcConvChannels, MACINFER_QWEN4_FC_CONV_CHANNELS);
QWEN4_FC_UINT(kQwen4FcMatvecCols, MACINFER_QWEN4_FC_MATVEC_COLS);
QWEN4_FC_UINT(kQwen4FcNormGroup, MACINFER_QWEN4_FC_NORM_GROUP);
QWEN4_FC_UINT(kQwen4FcNormWeightSize, MACINFER_QWEN4_FC_NORM_WEIGHT_SIZE);
QWEN4_FC_UINT(kQwen4FcSharedInter, MACINFER_QWEN4_FC_SHARED_INTER);
QWEN4_FC_BOOL(kQwen4FcUseGate, MACINFER_QWEN4_FC_USE_GATE);

inline float4 qwen4_bf16x4(ushort4 v) {
    return as_type<float4>(uint4(v) << 16);
}

inline float qwen4_bf16(ushort v) {
    return as_type<float>(uint(v) << 16);
}

// float32 to bfloat16, to nearest, ties to even, as the CPU's round_to_bf16 (ops.cpp).
inline ushort qwen4_to_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        bits = (bits & 0x007fffffu) != 0 ? (bits | 0x00400000u) : bits;
    } else {
        bits += 0x7fffu + ((bits >> 16) & 1u);
    }
    return ushort(bits >> 16);
}

// Four E4M3 codes as floats scaled by 2^-8. Shifting the code into a half preserves the
// mantissa with an exponent 8 too small; callers can multiply once by 256.0f after reducing.
// E4M3 has no infinity and its NaN codes (0x7F, 0xFF) do not occur in the weights.
inline float4 qwen4_e4m3x4_raw(uchar4 code) {
    const ushort4 c = ushort4(code);
    const ushort4 bits = ((c & ushort4(0x80)) << 8) | ((c & ushort4(0x7F)) << 7);
    return float4(as_type<half4>(bits));
}

inline float4 qwen4_e4m3x4(uchar4 code) {
    return qwen4_e4m3x4_raw(code) * 256.0f;
}

inline float qwen4_silu(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

inline float qwen4_sigmoid(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float qwen4_softplus(float x) {
    return x > 20.0f ? x : metal::precise::log(1.0f + metal::precise::exp(x));
}
