// Helpers of the Qwen 4 kernels (design doc: Kernels, milestone 11): the threadgroup sizes and
// the conversions of bfloat16 and FP8 E4M3 values. A copy of the Inkling-2-Mini helpers, so
// that the model families keep their own kernel code.
#pragma once

#include <metal_stdlib>

#include "qwen4_params.h"

constant constexpr uint kQwen4Threads = MACINFER_QWEN4_THREADS;
constant constexpr uint kQwen4SimdGroups = kQwen4Threads / 32;
constant constexpr uint kQwen4RowsPerGroup = MACINFER_QWEN4_ROWS_PER_GROUP;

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

// Four E4M3 codes as floats. The code shifted into a half has the right mantissa and an
// exponent 8 too small, so the value comes out 2^-8 too small: kQwen4E4M3Unscale fixes it.
// E4M3 has no infinity and its NaN codes (0x7F, 0xFF) do not occur in the weights.
inline float4 qwen4_e4m3x4(uchar4 code) {
    const ushort4 c = ushort4(code);
    const ushort4 bits = ((c & ushort4(0x80)) << 8) | ((c & ushort4(0x7F)) << 7);
    return float4(as_type<half4>(bits)) * 256.0f;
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
