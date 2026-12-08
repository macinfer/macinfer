// The attention of Inkling-2-Mini for one token (design doc: Kernels, milestone 10). It
// computes the scores, the softmax with the sink, the mix of the values and the output gate
// of attention.cpp. The projections, the convolutions and the length limits run before it,
// in their own kernels. engine.metal includes this file.
//
// One threadgroup of 256 threads per query head. SIMD group g takes the keys g, g + 8, ...
// and keeps a running softmax: the largest score so far, the sum of the exponentials, and
// the weighted sum of the values. Lane l holds the values l, l + 32, ... of a head. At the
// end, SIMD group 0 merges the 8 running softmaxes and the sink. The result is the CPU's
// softmax, with the sums in another order.
//
// The relative bias of a key at distance d < extent is rel . rel_proj[:, d]: the lanes below
// rel_dim each take one product, and simd_sum adds them.
//
// The KV cache holds bfloat16, as the reference's cache does (ADR-080). The kernel converts
// each key and value to float32, and all arithmetic stays float32.
#pragma once

#include "inkling2_common.h"

kernel void inkling2_attention(device const float* q [[buffer(0)]],
                               device const bfloat* keys [[buffer(1)]],
                               device const bfloat* values [[buffer(2)]],
                               device const float* rel [[buffer(3)]],
                               device const float* rel_proj [[buffer(4)]],
                               device const float* sinks [[buffer(5)]],
                               device const float* gate [[buffer(6)]],
                               device float* out [[buffer(7)]],
                               constant Inkling2AttentionParams& p [[buffer(8)]],
                               uint h [[threadgroup_position_in_grid]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint heads = INKLING2_CONST_OR(kInkling2FcHeads, p.heads);
    const uint kv_heads = INKLING2_CONST_OR(kInkling2FcKvHeads, p.kv_heads);
    const uint head_dim = INKLING2_CONST_OR(kInkling2FcHeadDim, p.head_dim);
    const uint rel_dim = INKLING2_CONST_OR(kInkling2FcRelDim, p.rel_dim);
    const uint extent = INKLING2_CONST_OR(kInkling2FcExtent, p.extent);
    const uint ring = INKLING2_CONST_OR(kInkling2FcRing, p.ring);
    if (h >= heads) {
        return;
    }
    const uint kv = h / (heads / kv_heads);
    const uint row_size = kv_heads * head_dim;
    float query[kInkling2LaneValues];
    for (uint k = 0; k < kInkling2LaneValues; ++k) {
        const uint i = lane + 32 * k;
        query[k] = i < head_dim ? q[h * head_dim + i] : 0.0f;
    }
    const float rel_value = lane < rel_dim ? rel[h * rel_dim + lane] : 0.0f;

    float top = -FLT_MAX;
    float total = 0.0f;
    float acc[kInkling2LaneValues] = {0.0f};
    const uint first = p.position + 1 - p.count;
    for (uint j = simdgroup; j < p.count; j += kInkling2SimdGroups) {
        const uint position = first + j;
        const ulong row = ring > 0 ? position % ring : position;
        device const bfloat* key = keys + row * row_size + kv * head_dim;
        device const bfloat* value = values + row * row_size + kv * head_dim;
        float dot = 0.0f;
        for (uint k = 0; k < kInkling2LaneValues; ++k) {
            const uint i = lane + 32 * k;
            if (i < head_dim) {
                dot += query[k] * float(key[i]);
            }
        }
        dot = metal::simd_sum(dot);
        const uint distance = p.position - position;
        float bias = 0.0f;
        if (distance < extent) {
            bias = metal::simd_sum(lane < rel_dim
                                       ? rel_value * rel_proj[lane * extent + distance]
                                       : 0.0f);
        }
        const float score = dot * p.scaling + bias;
        const float new_top = metal::max(top, score);
        const float keep = metal::precise::exp(top - new_top);
        const float weight = metal::precise::exp(score - new_top);
        total = total * keep + weight;
        for (uint k = 0; k < kInkling2LaneValues; ++k) {
            const uint i = lane + 32 * k;
            acc[k] = acc[k] * keep + (i < head_dim ? weight * float(value[i]) : 0.0f);
        }
        top = new_top;
    }

    threadgroup float tops[kInkling2SimdGroups];
    threadgroup float totals[kInkling2SimdGroups];
    threadgroup float sums[kInkling2SimdGroups][kInkling2MaxHeadDim];
    if (lane == 0) {
        tops[simdgroup] = top;
        totals[simdgroup] = total;
    }
    for (uint k = 0; k < kInkling2LaneValues; ++k) {
        const uint i = lane + 32 * k;
        if (i < head_dim) {
            sums[simdgroup][i] = acc[k];
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (simdgroup != 0) {
        return;
    }
    // The sink is one more score with no value. A SIMD group without keys has top -FLT_MAX,
    // so its factor is 0.
    const float sink = sinks[h];
    float best = sink;
    for (uint g = 0; g < kInkling2SimdGroups; ++g) {
        best = metal::max(best, tops[g]);
    }
    float factors[kInkling2SimdGroups];
    float sum = metal::precise::exp(sink - best);
    for (uint g = 0; g < kInkling2SimdGroups; ++g) {
        factors[g] = metal::precise::exp(tops[g] - best);
        sum += totals[g] * factors[g];
    }
    for (uint k = 0; k < kInkling2LaneValues; ++k) {
        const uint i = lane + 32 * k;
        if (i < head_dim) {
            float mixed = 0.0f;
            for (uint g = 0; g < kInkling2SimdGroups; ++g) {
                mixed += sums[g][i] * factors[g];
            }
            const uint at = h * head_dim + i;
            out[at] = mixed / sum * inkling2_sigmoid(gate[at]);
        }
    }
}
