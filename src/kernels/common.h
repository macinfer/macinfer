// Helpers that several kernel families share.
// Design doc: Kernels. engine.metal includes this file through the family headers.
//
// The Metal compiler uses fast math by default: it may reorder float operations and use
// approximate functions. That is fine for sums and products, which the tests compare with a
// tolerance. For sin and cos of large angles (RoPE at position 100,000 turns by up to
// 100,000 radians) and for exp in a softmax, the kernels call the metal::precise versions.
#pragma once

#include <metal_stdlib>

#include "params.h"

#define MACINFER_FC_UINT(name, idx)                                                                \
    constant uint name [[function_constant(idx)]];                                                 \
    constant bool name##_defined = is_function_constant_defined(name)

#define MACINFER_FC_BOOL(name, idx)                                                                \
    constant bool name [[function_constant(idx)]];                                                 \
    constant bool name##_defined = is_function_constant_defined(name)

#define MACINFER_CONST_OR(fc, fallback) ((fc##_defined) ? (fc) : (fallback))

// DeepSeek-V4 function constants (indices 200..217).
MACINFER_FC_BOOL(kV4FcMatmulHasLow, MACINFER_V4_FC_MATMUL_HAS_LOW);
MACINFER_FC_UINT(kV4FcAttnHeads, MACINFER_V4_FC_ATTN_HEADS);
MACINFER_FC_UINT(kV4FcHeadDim, MACINFER_V4_FC_HEAD_DIM);
MACINFER_FC_UINT(kV4FcWindow, MACINFER_V4_FC_WINDOW);
MACINFER_FC_UINT(kV4FcIndexTopk, MACINFER_V4_FC_INDEX_TOPK);
MACINFER_FC_UINT(kV4FcCompressRatio, MACINFER_V4_FC_COMPRESS_RATIO);
MACINFER_FC_BOOL(kV4FcUseChosen, MACINFER_V4_FC_USE_CHOSEN);
MACINFER_FC_UINT(kV4FcHidden, MACINFER_V4_FC_HIDDEN);
MACINFER_FC_UINT(kV4FcNumExperts, MACINFER_V4_FC_NUM_EXPERTS);
MACINFER_FC_UINT(kV4FcExpertsK, MACINFER_V4_FC_EXPERTS_K);
MACINFER_FC_UINT(kV4FcScoreFn, MACINFER_V4_FC_SCORE_FN);
MACINFER_FC_BOOL(kV4FcRouteHash, MACINFER_V4_FC_ROUTE_HASH);
MACINFER_FC_BOOL(kV4FcRouteHasBias, MACINFER_V4_FC_ROUTE_HAS_BIAS);
MACINFER_FC_BOOL(kV4FcRouteHasBonus, MACINFER_V4_FC_ROUTE_HAS_BONUS);
MACINFER_FC_UINT(kV4FcInter, MACINFER_V4_FC_INTER);
MACINFER_FC_BOOL(kV4FcSwigluHasWeights, MACINFER_V4_FC_SWIGLU_HAS_WEIGHTS);
MACINFER_FC_UINT(kV4FcRoundBlock, MACINFER_V4_FC_ROUND_BLOCK);
MACINFER_FC_UINT(kV4FcRoundFormat, MACINFER_V4_FC_ROUND_FORMAT);

// GPT-OSS and shared kernel function constants (indices 300..310).
MACINFER_FC_UINT(kGptOssFcHeads, MACINFER_GPTOSS_FC_HEADS);
MACINFER_FC_UINT(kGptOssFcKvHeads, MACINFER_GPTOSS_FC_KV_HEADS);
MACINFER_FC_UINT(kGptOssFcHeadDim, MACINFER_GPTOSS_FC_HEAD_DIM);
MACINFER_FC_UINT(kGptOssFcCapacity, MACINFER_GPTOSS_FC_CAPACITY);
MACINFER_FC_UINT(kGptOssFcWindow, MACINFER_GPTOSS_FC_WINDOW);
MACINFER_FC_UINT(kGptOssFcKvRowFloats, MACINFER_GPTOSS_FC_KV_ROW_FLOATS);
MACINFER_FC_UINT(kGptOssFcNumExperts, MACINFER_GPTOSS_FC_NUM_EXPERTS);
MACINFER_FC_UINT(kGptOssFcExpertsK, MACINFER_GPTOSS_FC_EXPERTS_K);
MACINFER_FC_UINT(kGptOssFcNormCols, MACINFER_GPTOSS_FC_NORM_COLS);
MACINFER_FC_BOOL(kGptOssFcNormNoWeight, MACINFER_GPTOSS_FC_NORM_NO_WEIGHT);
MACINFER_FC_BOOL(kGptOssFcHasBias, MACINFER_GPTOSS_FC_HAS_BIAS);

// Four BF16 values to float32. A BF16 value is the upper half of a float32, so a shift by
// 16 decodes it exactly.
inline float4 bf16x4(ushort4 v) {
    return as_type<float4>(uint4(v) << 16);
}

inline float bf16(ushort v) {
    return as_type<float>(uint(v) << 16);
}

// An E2M1 code (a sign bit, 2 exponent bits with bias 1, 1 mantissa bit) has the layout of
// the top of a half: put the sign at bit 15 and the other 3 bits at bits 11 to 9, and the
// half's value is the E2M1 value times 2^-14. That holds for the subnormal code 0.5 too,
// because a half has subnormals of its own. So four codes decode with a few bit operations
// on a vector, with no table. A table in constant memory was the first version: when the 32
// lanes read different entries, the constant cache serves them one after another, and the
// kernel reached only 66 to 68% of the RAM limit on real weights (milestone 4).
inline float4 e2m1x4_scaled(ushort4 code) {
    const ushort4 bits = ((code & ushort4(8)) << 12) | ((code & ushort4(7)) << 9);
    return float4(as_type<half4>(bits)); // the values times 2^-14
}

// 2^14 undoes the scale of e2m1x4_scaled. A power of two changes no digit of the sums.
constant constexpr float kE2M1Unscale = 16384.0f;

// An E8M0 scale byte s is 2^(s - 127): the bits of a float32 exponent with no mantissa.
// s = 0 is 2^-127, a subnormal float32, and s = 255 is NaN, as in core/quant.
inline float e8m0(uchar s) {
    if (s == 0) {
        return as_type<float>(0x00400000u);
    }
    return s == 255 ? NAN : as_type<float>(uint(s) << 23);
}
