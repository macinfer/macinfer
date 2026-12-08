// The linear family of DeepSeek-V4 for decode: the FP8 and FP4 round trips, the FP8 matrix
// times a vector, and the Hadamard transform. Design doc: Kernels; milestone 9. engine.metal
// includes this file. The CPU reference is src/model/deepseek_v4 (quant.hpp, linear.hpp).
//
// The reference rounds the input of every FP8 and FP4 product to FP8 in blocks of 128
// (round_trip), then multiplies (fp8_matvec, or matvec_mxfp4 for the experts). The round
// trips work on float32 with power-of-two scales, so the GPU gets the CPU's values bit for
// bit: a division by a power of two and metal::rint are exact.
#pragma once

#include "common.h"

constant constexpr uint kRoundTripThreads = 256; // 8 SIMD groups: one block each
constant constexpr uint kFp8MatvecRowsPerGroup = 8;
constant constexpr uint kHadamardDim = 128;

// 2^ceil(log2(x)) for a positive float, from its bits: the reference's fast_round_scale.
inline float pow2_ceil(float x) {
    const uint bits = as_type<uint>(x);
    const int exponent = int((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0 ? 1 : 0);
    return as_type<float>(uint(exponent + 127) << 23);
}

// The nearest value of a float format to a >= 0, ties to even: mantissa_bits bits of
// mantissa, smallest normal 2^min_exponent, subnormal steps below it. a / step is exact
// because step is a power of two.
inline float round_to_grid(float a, int mantissa_bits, int min_exponent) {
    const int exponent = metal::max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127, min_exponent);
    const float step = as_type<float>(uint(exponent - mantissa_bits + 127) << 23);
    return metal::rint(a / step) * step;
}

// The round trip of one block per SIMD group. Lane l takes the values l, l + 32, ... of the
// block. FP8: scale = pow2_ceil(max(amax, 1e-4) / 448), FP4: the same with 6 * 2^-126 and 6.
// The reference multiplies by the float constant 1 / limit; it does not divide.
kernel void round_trip(device float* x [[buffer(0)]],
                       constant RoundTripParams& p [[buffer(1)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint simdgroup [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint block_size = MACINFER_CONST_OR(kV4FcRoundBlock, p.block);
    const uint format = MACINFER_CONST_OR(kV4FcRoundFormat, p.format);
    const uint blocks_per_row = p.count / block_size;
    const uint block = group * (kRoundTripThreads / 32) + simdgroup;
    if (block >= p.rows * blocks_per_row) {
        return;
    }
    device float* values =
        x + ulong(block / blocks_per_row) * p.row_stride + (block % blocks_per_row) * block_size;
    float amax = 0.0f;
    for (uint i = lane; i < block_size; i += 32) {
        amax = metal::max(amax, metal::abs(values[i]));
    }
    amax = metal::simd_max(amax);
    const bool fp8 = format == 0;
    const float min_amax = fp8 ? 1e-4f : 6.0f * as_type<float>(0x00800000u); // 6 * 2^-126
    const float inverse_limit = fp8 ? 1.0f / 448.0f : 1.0f / 6.0f;
    const float limit = fp8 ? 448.0f : 6.0f;
    const float scale = pow2_ceil(metal::max(amax, min_amax) * inverse_limit);
    for (uint i = lane; i < block_size; i += 32) {
        const float v = metal::clamp(values[i] / scale, -limit, limit);
        const float a =
            fp8 ? round_to_grid(metal::abs(v), 3, -6) : round_to_grid(metal::abs(v), 1, 0);
        values[i] = metal::copysign(metal::min(a, limit), v) * scale;
    }
}

// Four E4M3 codes to float32. Without its sign bit, an E4M3 code is the top of a half with
// the exponent 8 lower: put the sign at bit 15 and the other 7 bits at bits 13 to 7, and the
// half's value is the E4M3 value times 2^-8, subnormals included. The checkpoint holds no
// NaN codes (0x7F, 0xFF).
inline float4 e4m3x4(ushort4 code) {
    const ushort4 bits = ((code & ushort4(0x80)) << 8) | ((code & ushort4(0x7F)) << 7);
    return float4(as_type<half4>(bits)) * 256.0f;
}

// y[r] = W[r] . x for an FP8 matrix with 128 x 128 block scales. One SIMD group per row;
// lane l reads the 16-byte chunks l, l + 32, ... of the row, and each chunk lies in one
// 128-wide tile, so its partial sum takes the tile's scale once.
kernel void fp8_matvec(device const float* x [[buffer(0)]],
                       device float* y [[buffer(1)]],
                       device const uint4* codes [[buffer(2)]],
                       device const uchar* scales [[buffer(3)]],
                       constant Fp8MatvecParams& p [[buffer(4)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint simdgroup [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * kFp8MatvecRowsPerGroup + simdgroup;
    if (row >= p.rows) {
        return;
    }
    const uint chunks = p.cols / 16;
    const uint tile_cols = p.cols / 128;
    device const uint4* row_codes = codes + ulong(row) * chunks;
    device const uchar* row_scales = scales + ulong(row / 128) * tile_cols;
    device const float4* xr =
        reinterpret_cast<device const float4*>(x + ulong(row / p.rows_per_input) * p.cols);
    float sum = 0.0f;
    for (uint c = lane; c < chunks; c += 32) {
        const uint4 packed = row_codes[c];
        float chunk = 0.0f;
        for (uint q = 0; q < 4; ++q) {
            const uint word = packed[q];
            const ushort4 bytes = ushort4(uint4(word, word >> 8, word >> 16, word >> 24) & 0xFF);
            chunk += metal::dot(e4m3x4(bytes), xr[c * 4 + q]);
        }
        sum += chunk * e8m0(row_scales[c / 8]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

// The Hadamard transform of rows of 128 values, one SIMD group per row. Lane l holds values
// 4l to 4l + 3. Steps 1 and 2 pair values inside a lane; steps 4 to 64 pair value j with
// value j + h of lane l ^ (h / 4). Each step does the CPU's a + b and a - b on the same
// pairs, so the results are the same bits.
kernel void hadamard(device float* x [[buffer(0)]],
                     constant HadamardParams& p [[buffer(1)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint simdgroup [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 8 + simdgroup;
    if (row >= p.rows) {
        return;
    }
    device float4* values = reinterpret_cast<device float4*>(x + ulong(row) * p.row_stride);
    float4 v = values[lane];
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
    for (uint h = 4; h < kHadamardDim; h *= 2) {
        const ushort partner = ushort(lane ^ (h / 4));
        const float4 other = metal::simd_shuffle(v, partner);
        // The lane with the lower values keeps the sums, the other one the differences.
        v = (lane & (h / 4)) == 0 ? v + other : other - v;
    }
    values[lane] = v * p.scale;
}
