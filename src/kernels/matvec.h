// Matrix times vector for decode: BF16 and MXFP4 weights.
// Design doc: Kernels. These are the simple kernels of milestone 3; milestone 4 makes them
// fast. engine.metal includes this file.
//
// At one token per step, each weight is read once and used for one multiply-add, so these
// kernels wait on memory, not on math. Both give each output row to one SIMD group of 32
// threads. The 32 lanes read neighboring weights at each step, and simd_sum adds their 32
// partial sums at the end. Eight SIMD groups make one threadgroup of 256 threads.
#pragma once

#include "common.h"

constant constexpr uint kMatvecRowsPerGroup = MACINFER_MATVEC_ROWS_PER_GROUP;

// y[r] = W[r] . x + bias[r], with W BF16 [rows][cols] in row-major order, the layout of a
// PyTorch nn.Linear weight. Lane l reads the groups of 4 values l, l + 32, l + 64, ..., so
// at each step the SIMD group reads 256 neighboring bytes of its row.
kernel void matvec_bf16(device const ushort4* w [[buffer(0)]],
                        device const float4* x [[buffer(1)]],
                        device const ushort* bias [[buffer(2)]],
                        device float* y [[buffer(3)]],
                        constant MatvecParams& p [[buffer(4)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint simdgroup [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * kMatvecRowsPerGroup + simdgroup;
    if (row >= p.rows) {
        return; // the whole SIMD group leaves together, so simd_sum below sees every lane
    }
    const uint quads = p.cols / 4;
    device const ushort4* w_row = w + ulong(row) * quads;
    float sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        sum += metal::dot(bf16x4(w_row[q]), x[q]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        const bool has_bias = MACINFER_CONST_OR(kGptOssFcHasBias, p.has_bias != 0);
        y[row] = has_bias ? sum + bf16(bias[row]) : sum;
    }
}

// A batch of MXFP4 products of one shape: y_p = W_p x_p + bias_p for each product p, with
// the GPU addresses of each p's parts in products[] (kernels/params.h). The experts of a
// layer use it: each product reads its expert's slot in the pool. A 32-value block has one
// scale, so each lane sums its block's 32 products first and multiplies by the scale once,
// the order of the CPU reference. Lane l takes the blocks l, l + 32, ... of the row, and
// reads each block's 16 bytes in one load.
kernel void matvec_mxfp4(device const float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         device const Mxfp4Product* products [[buffer(2)]],
                         constant Mxfp4Params& p [[buffer(3)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint simdgroup [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint product_index = group / p.groups_per_product;
    const uint row = (group % p.groups_per_product) * kMatvecRowsPerGroup + simdgroup;
    if (product_index >= p.products || row >= p.rows) {
        return;
    }
    device const Mxfp4Product& product = products[product_index];
    const uint blocks = p.cols / 32;
    // A block is 16 bytes, and every part of a slot starts at a multiple of 4 KiB, so the
    // blocks are 16-byte aligned.
    device const uint4* row_blocks =
        reinterpret_cast<device const uint4*>(product.blocks) + ulong(row) * blocks;
    device const uchar* row_scales = product.scales + ulong(row) * blocks;
    device const float4* xp = reinterpret_cast<device const float4*>(x + product.x);
    float sum = 0.0f;
    for (uint b = lane; b < blocks; b += 32) {
        const uint4 packed = row_blocks[b];
        device const float4* xb = xp + b * 8; // the block's 32 inputs
        float block_sum = 0.0f;
        for (uint q = 0; q < 4; ++q) {
            // Byte j of the word holds value 2j in its low nibble and 2j + 1 in its high one,
            // so the word's low nibbles are values 0, 2, 4, 6 of these 8, the high ones 1, 3,
            // 5, 7. The 8 inputs split the same way.
            const uint word = packed[q];
            const ushort4 bytes = ushort4(uint4(word, word >> 8, word >> 16, word >> 24) & 0xFF);
            const float4 a = xb[2 * q];
            const float4 c = xb[2 * q + 1];
            block_sum += metal::dot(e2m1x4_scaled(bytes & ushort4(15)), float4(a.x, a.z, c.x, c.z));
            block_sum += metal::dot(e2m1x4_scaled(bytes >> 4), float4(a.y, a.w, c.y, c.w));
        }
        sum += block_sum * kE2M1Unscale * e8m0(row_scales[b]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        if (product.bias != nullptr) {
            sum += bf16(product.bias[row]);
        }
        y[product.y + row] = sum;
    }
}
