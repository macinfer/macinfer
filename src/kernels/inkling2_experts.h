// The expert products of Inkling-2-Mini for one token (design doc: Kernels, milestone 10):
// NVFP4 in layers 0 to 19, MXFP8 in layers 20 to 23 (ADR-066). engine.metal includes this
// file.
//
// Each dispatch runs several products of one shape: y_p = W_p x_p for each product p, with
// the GPU addresses of W_p's parts in products[] (Inkling2ExpertProduct). Each product reads
// one expert's record in a slot of the expert pool. One SIMD group computes one output row.
// Lane l takes the scale groups l, l + 32, ... of the row, sums the group's products, and
// multiplies the sum by the group's scale once.
//
// The repack puts every part at a multiple of 4 KiB in its record, and a row of a part
// holds whole groups. So a group's bytes are aligned to their size: 8 bytes for 16 NVFP4
// codes, 32 bytes for 32 MXFP8 values.
#pragma once

#include "inkling2_common.h"

// NVFP4: two E2M1 codes per byte, low nibble first, and one E4M3 scale per 16 values. The
// expert's factor multiplies the row's sum, not each weight (ADR-066).
kernel void inkling2_matvec_nvfp4(device const float* x [[buffer(0)]],
                                  device float* y [[buffer(1)]],
                                  device const Inkling2ExpertProduct* products [[buffer(2)]],
                                  constant Inkling2ExpertParams& p [[buffer(3)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint simdgroup [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint product_index = group / p.groups_per_product;
    const uint row = (group % p.groups_per_product) * MACINFER_INKLING2_ROWS_PER_GROUP + simdgroup;
    if (product_index >= p.products || row >= p.rows) {
        return;
    }
    device const Inkling2ExpertProduct& product = products[product_index];
    const uint groups = p.cols / 16;
    device const uint2* row_codes =
        reinterpret_cast<device const uint2*>(product.values) + ulong(row) * groups;
    device const uchar* row_scales = product.scales + ulong(row) * groups;
    device const float4* xp = reinterpret_cast<device const float4*>(x + product.x);
    float sum = 0.0f;
    for (uint g = lane; g < groups; g += 32) {
        const uint2 packed = row_codes[g];
        device const float4* xg = xp + g * 4; // the group's 16 inputs
        float group_sum = 0.0f;
        for (uint w = 0; w < 2; ++w) {
            // Byte j of the word holds value 2j in its low nibble and value 2j + 1 in its high
            // nibble. So the low nibbles are values 0, 2, 4 and 6 of these 8, and the high
            // nibbles are values 1, 3, 5 and 7.
            const uint word = packed[w];
            const ushort4 bytes = ushort4(uint4(word, word >> 8, word >> 16, word >> 24) & 0xFF);
            const float4 a = xg[2 * w];
            const float4 c = xg[2 * w + 1];
            group_sum += metal::dot(inkling2_e2m1x4_scaled(bytes & ushort4(15)),
                                    float4(a.x, a.z, c.x, c.z));
            group_sum += metal::dot(inkling2_e2m1x4_scaled(bytes >> 4), float4(a.y, a.w, c.y, c.w));
        }
        sum += group_sum * kInkling2E2M1Unscale * inkling2_e4m3(row_scales[g]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        y[product.y + row] = sum * product.factor;
    }
}

// MXFP8: one E4M3 value per byte, and one E8M0 scale per 32 values.
kernel void inkling2_matvec_mxfp8(device const float* x [[buffer(0)]],
                                  device float* y [[buffer(1)]],
                                  device const Inkling2ExpertProduct* products [[buffer(2)]],
                                  constant Inkling2ExpertParams& p [[buffer(3)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint simdgroup [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint product_index = group / p.groups_per_product;
    const uint row = (group % p.groups_per_product) * MACINFER_INKLING2_ROWS_PER_GROUP + simdgroup;
    if (product_index >= p.products || row >= p.rows) {
        return;
    }
    device const Inkling2ExpertProduct& product = products[product_index];
    const uint groups = p.cols / 32;
    device const uint4* row_values =
        reinterpret_cast<device const uint4*>(product.values) + ulong(row) * groups * 2;
    device const uchar* row_scales = product.scales + ulong(row) * groups;
    device const float4* xp = reinterpret_cast<device const float4*>(x + product.x);
    float sum = 0.0f;
    for (uint g = lane; g < groups; g += 32) {
        device const float4* xg = xp + g * 8; // the group's 32 inputs
        float group_sum = 0.0f;
        for (uint half_index = 0; half_index < 2; ++half_index) {
            const uint4 packed = row_values[2 * g + half_index];
            for (uint w = 0; w < 4; ++w) {
                const uint word = packed[w];
                const ushort4 bytes =
                    ushort4(uint4(word, word >> 8, word >> 16, word >> 24) & 0xFF);
                group_sum += metal::dot(inkling2_e4m3x4_scaled(bytes), xg[4 * half_index + w]);
            }
        }
        sum += group_sum * kInkling2E4M3Unscale * inkling2_e8m0(row_scales[g]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        y[product.y + row] = sum;
    }
}
