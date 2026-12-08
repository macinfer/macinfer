// Attention over the KV cache, with the sinks and the sliding window of gpt-oss, and the
// write of new keys and values into the cache.
// Design doc: Kernels, "Attention". Milestone 3. engine.metal includes this file.
//
// The cache of one layer keeps the keys and the values of every position in float32, as
// [capacity][kv_heads][head_dim]. Position p lives in row p mod capacity
// (model/kv_cache.hpp).
#pragma once

#include "common.h"

// k and v of each token into the cache row of its position. One thread per value.
kernel void kv_write(device const float* k [[buffer(0)]],
                     device const float* v [[buffer(1)]],
                     device float* keys [[buffer(2)]],
                     device float* values [[buffer(3)]],
                     constant KvWriteParams& p [[buffer(4)]],
                     uint i [[thread_position_in_grid]]) {
    const uint row_floats = MACINFER_CONST_OR(kGptOssFcKvRowFloats, p.row_floats);
    const ulong capacity = kGptOssFcCapacity_defined ? ulong(kGptOssFcCapacity) : p.capacity;
    const uint t = i / row_floats;
    if (t >= p.tokens) {
        return;
    }
    const uint c = i % row_floats;
    const ulong row = (p.start_position + t) % capacity;
    keys[row * row_floats + c] = k[i];
    values[row * row_floats + c] = v[i];
}

constant constexpr uint kAttentionSimdGroups = 8;
constant constexpr uint kAttentionMaxDim = 128;

// One threadgroup of 8 SIMD groups per (token, head). The token at position P sees the
// positions from first to P: first is 0 for full attention, and P - window + 1 for a
// sliding window, as in transformers. SIMD group g takes the positions first + g,
// first + g + 8, ...
//
// For each position, the 32 lanes split the head's dot product q . k (each lane holds
// head_dim / 32 dimensions), and simd_sum gives the score. A long context does not fit in
// threadgroup memory, so each SIMD group keeps a running softmax: m is the largest score
// so far, l the sum of exp(score - m), and acc the sum of exp(score - m) * v. When a larger
// score comes, the old l and acc shrink by exp(old m - new m).
//
// At the end, SIMD group 0 merges the 8 running sums. The sink of the head joins the
// softmax denominator but has no value, so it lowers every weight without adding to the
// output, as in gpt-oss.
kernel void attention(device const float* q [[buffer(0)]],
                      device const float* keys [[buffer(1)]],
                      device const float* values [[buffer(2)]],
                      device const ushort* sinks [[buffer(3)]],
                      device float* out [[buffer(4)]],
                      constant AttentionParams& p [[buffer(5)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint heads = MACINFER_CONST_OR(kGptOssFcHeads, p.heads);
    const uint kv_heads = MACINFER_CONST_OR(kGptOssFcKvHeads, p.kv_heads);
    const uint head_dim = MACINFER_CONST_OR(kGptOssFcHeadDim, p.head_dim);
    const ulong capacity = kGptOssFcCapacity_defined ? ulong(kGptOssFcCapacity) : p.capacity;
    const ulong window = kGptOssFcWindow_defined ? ulong(kGptOssFcWindow) : p.window;
    const uint head = group % heads;
    const uint t = group / heads;
    if (t >= p.tokens) {
        return; // the whole threadgroup leaves before the barrier below
    }
    const ulong position = p.start_position + t;
    const ulong first = window == 0 || position + 1 <= window ? 0 : position + 1 - window;
    const uint dims = head_dim / 32; // per lane
    const uint row_floats = kv_heads * head_dim;
    const uint kv_head = head / (heads / kv_heads);

    device const float* qh = q + (ulong(t) * heads + head) * head_dim;
    float qv[kAttentionMaxDim / 32];
    float acc[kAttentionMaxDim / 32];
    for (uint d = 0; d < dims; ++d) {
        qv[d] = qh[lane + 32 * d];
        acc[d] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    for (ulong pos = first + simdgroup; pos <= position; pos += kAttentionSimdGroups) {
        const ulong offset = pos % capacity * row_floats + kv_head * head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < dims; ++d) {
            dot += qv[d] * keys[offset + lane + 32 * d];
        }
        const float score = metal::simd_sum(dot) * p.scale;
        const float m_new = metal::max(m, score);
        const float shrink = metal::precise::exp(m - m_new); // 0 at the first position
        const float weight = metal::precise::exp(score - m_new);
        for (uint d = 0; d < dims; ++d) {
            acc[d] = acc[d] * shrink + weight * values[offset + lane + 32 * d];
        }
        l = l * shrink + weight;
        m = m_new;
    }

    threadgroup float group_m[kAttentionSimdGroups];
    threadgroup float group_l[kAttentionSimdGroups];
    threadgroup float group_acc[kAttentionSimdGroups][kAttentionMaxDim];
    if (lane == 0) {
        group_m[simdgroup] = m;
        group_l[simdgroup] = l;
    }
    for (uint d = 0; d < dims; ++d) {
        group_acc[simdgroup][lane + 32 * d] = acc[d];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (simdgroup != 0) {
        return;
    }
    // A SIMD group that saw no position keeps m = -inf, so its factor below is 0.
    const float sink = bf16(sinks[head]);
    float top = sink;
    for (uint g = 0; g < kAttentionSimdGroups; ++g) {
        top = metal::max(top, group_m[g]);
    }
    float total = metal::precise::exp(sink - top);
    float result[kAttentionMaxDim / 32];
    for (uint d = 0; d < dims; ++d) {
        result[d] = 0.0f;
    }
    for (uint g = 0; g < kAttentionSimdGroups; ++g) {
        const float factor = metal::precise::exp(group_m[g] - top);
        total += group_l[g] * factor;
        for (uint d = 0; d < dims; ++d) {
            result[d] += group_acc[g][lane + 32 * d] * factor;
        }
    }
    device float* oh = out + (ulong(t) * heads + head) * head_dim;
    for (uint d = 0; d < dims; ++d) {
        oh[lane + 32 * d] = result[d] / total;
    }
}
