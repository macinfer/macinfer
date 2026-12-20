// Helper functions for the Mistral 5 Metal 4 kernels (design doc: Kernels).
// Self-contained copy so Mistral 5 never shares or modifies another family's kernel code.
#pragma once

#include <metal_stdlib>

#include "mistral5_params.h"

constant constexpr uint kM5Threads = MACINFER_MISTRAL5_THREADS;
constant constexpr uint kM5SimdGroups = kM5Threads / 32;
constant constexpr uint kM5RowsPerGroup = MACINFER_MISTRAL5_ROWS_PER_GROUP;

inline float4 m5_bf16x4(ushort4 v) {
    return as_type<float4>(uint4(v) << 16);
}

inline float m5_bf16(ushort v) {
    return as_type<float>(uint(v) << 16);
}

// Four OCP FP4 E2M1 codes decoded to float32, scaled by 2^-14 (matching half subnormal layout).
// Multiplying the accumulated block sum by kM5E2M1Unscale restores the exact float32 value.
inline float4 m5_e2m1x4_scaled(ushort4 code) {
    const ushort4 bits = ((code & ushort4(8)) << 12) | ((code & ushort4(7)) << 9);
    return float4(as_type<half4>(bits));
}

constant constexpr float kM5E2M1Unscale = 16384.0f; // 2^14

// E8M0 power-of-two scale (biased exponent e -> 2^(e - 127), 255 -> NaN).
inline float m5_e8m0(uchar code) {
    if (code == 0) {
        return as_type<float>(0x00400000u); // 2^-127
    }
    return code == 255 ? NAN : as_type<float>(uint(code) << 23);
}

inline float m5_silu(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

inline float m5_sigmoid(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float m5_softplus(float x) {
    return x > 20.0f ? x : metal::precise::log(1.0f + metal::precise::exp(x));
}

inline float m5_clamped_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * metal::precise::tanh(x / clamp_scale);
    const float r = metal::max(0.0f, c);
    return r * r;
}

inline uint m5_float_order_key(float x) {
    const uint bits = as_type<uint>(x);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
}

inline float m5_group_sum(float value, threadgroup float* partial, uint threads, uint simdgroup,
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
