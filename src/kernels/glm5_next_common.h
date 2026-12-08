// Helper functions for the GLM-5.3-Flash Metal kernels (design doc: Kernels; issue #26 Stage 4).
// Self-contained copy so GLM-5.3-Flash never shares or modifies another family's kernel code.
#pragma once

#include <metal_stdlib>

#include "glm5_next_params.h"

constant constexpr uint kGlm5Threads = MACINFER_GLM5_NEXT_THREADS;
constant constexpr uint kGlm5SimdGroups = kGlm5Threads / 32;
constant constexpr uint kGlm5RowsPerGroup = MACINFER_GLM5_NEXT_ROWS_PER_GROUP;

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
