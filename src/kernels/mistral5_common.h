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

// Rounds float32 to bfloat16 (round to nearest, ties to even), preserving quiet NaNs.
inline ushort m5_to_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        bits = (bits & 0x007fffffu) != 0 ? (bits | 0x00400000u) : bits;
    } else {
        bits += 0x7fffu + ((bits >> 16) & 1u);
    }
    return ushort(bits >> 16);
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

// Dot product of one 32-element MXFP4 block (16 packed code bytes loaded as one uint4) with x4[0..7].
inline float m5_mxfp4_block32_dot(uint4 packed, device const float4* x4, uchar scale_code) {
    float block_sum = 0.0f;
    const uint words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const ushort4 bytes = ushort4(as_type<uchar4>(words[j]));
        const float4 a = x4[2 * j];
        const float4 c = x4[2 * j + 1];
        block_sum +=
            metal::dot(m5_e2m1x4_scaled(bytes & ushort4(15)), float4(a.x, a.z, c.x, c.z));
        block_sum += metal::dot(m5_e2m1x4_scaled(bytes >> 4), float4(a.y, a.w, c.y, c.w));
    }
    return block_sum * kM5E2M1Unscale * m5_e8m0(scale_code);
}

// Dot product of two rows' 32-element MXFP4 blocks against the same x4[0..7], loading x4 once.
inline void m5_mxfp4_block32_dot2(uint4 packed0, uint4 packed1, device const float4* x4,
                                  uchar scale0, uchar scale1, thread float& out0,
                                  thread float& out1) {
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    const uint w0[4] = {packed0.x, packed0.y, packed0.z, packed0.w};
    const uint w1[4] = {packed1.x, packed1.y, packed1.z, packed1.w};
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const float4 a = x4[2 * j];
        const float4 c = x4[2 * j + 1];
        const float4 even(a.x, a.z, c.x, c.z);
        const float4 odd(a.y, a.w, c.y, c.w);
        const ushort4 b0 = ushort4(as_type<uchar4>(w0[j]));
        const ushort4 b1 = ushort4(as_type<uchar4>(w1[j]));
        sum0 += metal::dot(m5_e2m1x4_scaled(b0 & ushort4(15)), even);
        sum0 += metal::dot(m5_e2m1x4_scaled(b0 >> 4), odd);
        sum1 += metal::dot(m5_e2m1x4_scaled(b1 & ushort4(15)), even);
        sum1 += metal::dot(m5_e2m1x4_scaled(b1 >> 4), odd);
    }
    out0 += sum0 * kM5E2M1Unscale * m5_e8m0(scale0);
    out1 += sum1 * kM5E2M1Unscale * m5_e8m0(scale1);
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
