// Helpers of the Inkling-2-Mini kernels (design doc: Kernels, milestone 10).
//
// The Inkling kernels keep their own copies of these helpers instead of the ones in
// common.h. So a change for another model cannot move Inkling's results, and the other way
// round. The Metal compiler uses fast math, so the softmaxes, sigmoids and softcaps call the
// metal::precise functions, as the CPU reference uses std::exp and std::tanh.
#pragma once

#include <metal_stdlib>

#include "inkling2_params.h"

constant constexpr uint kInkling2Threads = 256; // threadgroup size of the element-wise kernels
constant constexpr uint kInkling2SimdGroups = kInkling2Threads / 32;
constant constexpr uint kInkling2MaxSources = MACINFER_INKLING2_MAX_SOURCES;
constant constexpr uint kInkling2MaxHeadDim = MACINFER_INKLING2_MAX_HEAD_DIM;
constant constexpr uint kInkling2LaneValues = kInkling2MaxHeadDim / 32;

// Compile-time specialization constants bound when pipelines compile for a loaded model.
#define INKLING2_FC_UINT(name, idx)                                                                \
    constant uint name [[function_constant(idx)]];                                                 \
    constant bool name##_defined = is_function_constant_defined(name)

#define INKLING2_FC_BOOL(name, idx)                                                                \
    constant bool name [[function_constant(idx)]];                                                 \
    constant bool name##_defined = is_function_constant_defined(name)

#define INKLING2_CONST_OR(fc, fallback) ((fc##_defined) ? (fc) : (fallback))

INKLING2_FC_UINT(kInkling2FcHeads, MACINFER_INKLING2_FC_HEADS);
INKLING2_FC_UINT(kInkling2FcKvHeads, MACINFER_INKLING2_FC_KV_HEADS);
INKLING2_FC_UINT(kInkling2FcRelDim, MACINFER_INKLING2_FC_REL_DIM);
INKLING2_FC_UINT(kInkling2FcExtent, MACINFER_INKLING2_FC_EXTENT);
INKLING2_FC_UINT(kInkling2FcRing, MACINFER_INKLING2_FC_RING);
INKLING2_FC_UINT(kInkling2FcHidden, MACINFER_INKLING2_FC_HIDDEN);
INKLING2_FC_BOOL(kInkling2FcNormNoWeight, MACINFER_INKLING2_FC_NORM_NO_WEIGHT);
INKLING2_FC_UINT(kInkling2FcExpertsK, MACINFER_INKLING2_FC_EXPERTS_K);
INKLING2_FC_UINT(kInkling2FcHeadDim, MACINFER_INKLING2_FC_HEAD_DIM);

// Four BF16 values to float32. A BF16 value is the upper half of a float32.
inline float4 inkling2_bf16x4(ushort4 v) {
    return as_type<float4>(uint4(v) << 16);
}

inline float inkling2_bf16(ushort v) {
    return as_type<float>(uint(v) << 16);
}

// Four E2M1 codes (sign, 2 exponent bits with bias 1, 1 mantissa bit) to float32, times
// 2^-14: the code's bits are the top of a half. Subnormal codes work too, because a half
// has subnormals of its own. kInkling2E2M1Unscale undoes the factor once per sum.
inline float4 inkling2_e2m1x4_scaled(ushort4 code) {
    const ushort4 bits = ((code & ushort4(8)) << 12) | ((code & ushort4(7)) << 9);
    return float4(as_type<half4>(bits));
}

constant constexpr float kInkling2E2M1Unscale = 16384.0f; // 2^14

// Four E4M3 codes to float32, times 2^-8: without its sign, an E4M3 code is the top of a
// half with an exponent 8 lower, subnormals included. A NaN code (0x7F, 0xFF) becomes 480 *
// 2^-8 here. The release holds none: 0 of the 4.08 billion MXFP8 values and 0 of the 1.27
// billion NVFP4 scales (checked on 2026-11-27). kInkling2E4M3Unscale undoes the factor.
inline float4 inkling2_e4m3x4_scaled(ushort4 code) {
    const ushort4 bits = ((code & ushort4(0x80)) << 8) | ((code & ushort4(0x7F)) << 7);
    return float4(as_type<half4>(bits));
}

constant constexpr float kInkling2E4M3Unscale = 256.0f; // 2^8

inline float inkling2_e4m3(uchar code) {
    return float(as_type<half>(ushort(((code & 0x80) << 8) | ((code & 0x7F) << 7)))) *
           kInkling2E4M3Unscale;
}

// An E8M0 scale byte s is 2^(s - 127). s = 0 is the subnormal float32 2^-127, and s = 255
// is NaN, as in core/quant.
inline float inkling2_e8m0(uchar s) {
    if (s == 0) {
        return as_type<float>(0x00400000u);
    }
    return s == 255 ? NAN : as_type<float>(uint(s) << 23);
}

inline float inkling2_sigmoid(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float inkling2_softcap(float x, float cap) {
    return metal::precise::tanh(x / cap) * cap;
}
