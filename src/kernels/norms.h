// RMS norm.
// Design doc: Kernels, "Small ops". Milestone 3. engine.metal includes this file.
#pragma once

#include "common.h"

constant constexpr uint kNormThreads = 256; // one threadgroup per token row

// out = x / sqrt(mean(x^2) + eps) * weight, for one token row per threadgroup. Each thread
// adds the squares of every 256th value, simd_sum adds the 32 sums of a SIMD group, and
// the first SIMD group's results in threadgroup memory give the total. Every thread then
// reads the same 8 partial sums in the same order, so all threads use the same scale.
kernel void rms_norm(device const float* x [[buffer(0)]], device const ushort* weight [[buffer(1)]],
                     device float* out [[buffer(2)]], constant RmsNormParams& p [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint thread_index [[thread_index_in_threadgroup]],
                     uint simdgroup [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.tokens) {
        return; // the whole threadgroup leaves before the barrier below
    }
    const uint cols = MACINFER_CONST_OR(kGptOssFcNormCols, p.cols);
    const bool no_weight = MACINFER_CONST_OR(kGptOssFcNormNoWeight, p.no_weight != 0);
    device const float* xr = x + ulong(row) * cols;
    float squares = 0.0f;
    for (uint c = thread_index; c < cols; c += kNormThreads) {
        squares += xr[c] * xr[c];
    }
    threadgroup float partial[kNormThreads / 32];
    squares = metal::simd_sum(squares);
    if (lane == 0) {
        partial[simdgroup] = squares;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < kNormThreads / 32; ++g) {
        total += partial[g];
    }
    const float scale = 1.0f / metal::precise::sqrt(total / float(cols) + p.eps);
    device float* outr = out + ulong(row) * cols;
    for (uint c = thread_index; c < cols; c += kNormThreads) {
        // The CPU's order: (x * scale) * weight. Without a weight, the factor 1 changes no bit.
        outr[c] = xr[c] * scale * (no_weight ? 1.0f : bf16(weight[c]));
    }
}
