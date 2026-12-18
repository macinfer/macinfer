// NoPE Sparse Multi-Query Attention (MQA) and DSA lightning indexer kernels for Mistral 5 decode
// (design doc: Kernels). engine.metal includes this file.
#pragma once

#include "mistral5_common.h"

// Appends one token's K, V, and optional normalized indexer key into the layer's caches.
kernel void mistral5_store_kv_idx(device const float* k [[buffer(0)]],
                                  device const float* v [[buffer(1)]],
                                  device const float* idx_k [[buffer(2)]],
                                  device float* k_cache [[buffer(3)]],
                                  device float* v_cache [[buffer(4)]],
                                  device float* idx_k_cache [[buffer(5)]],
                                  constant Mistral5StoreKvParams& p [[buffer(6)]],
                                  uint i [[thread_position_in_grid]]) {
    if (i < p.head_dim) {
        const ulong dst = ulong(p.position) * p.head_dim + i;
        k_cache[dst] = k[i];
        v_cache[dst] = v[i];
    }
    if (p.has_indexer != 0 && i < p.index_dim) {
        idx_k_cache[ulong(p.position) * p.index_dim + i] = idx_k[i];
    }
}

// Computes DSA lightning indexer scores for positions j = 0 .. p.positions - 1.
// One SIMD group per position (8 positions per 256-thread threadgroup).
kernel void mistral5_indexer_scores(device const float* idx_q [[buffer(0)]],
                                    device const float* idx_w [[buffer(1)]],
                                    device const float* idx_k_cache [[buffer(2)]],
                                    device float* scores [[buffer(3)]],
                                    constant Mistral5IndexScoreParams& p [[buffer(4)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    uint simdgroup [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint pos = tg * kM5SimdGroups + simdgroup;
    if (pos >= p.positions) {
        return;
    }
    const float w_scale = (1.0f / metal::precise::sqrt(float(p.index_dim))) *
                          (1.0f / metal::precise::sqrt(float(p.index_heads)));
    device const float* key = idx_k_cache + ulong(pos) * p.index_dim;
    float total = 0.0f;
    for (uint h = 0; h < p.index_heads; ++h) {
        device const float* q = idx_q + h * p.index_dim;
        float dot = 0.0f;
        for (uint d = lane; d < p.index_dim; d += 32) {
            dot += q[d] * key[d];
        }
        const float relu = metal::max(metal::simd_sum(dot), 0.0f);
        total += (idx_w[h] * w_scale) * relu;
    }
    if (lane == 0) {
        scores[pos] = total;
    }
}

inline uint m5_scan_1024(uint value, threadgroup uint* sums, uint simdgroup, uint lane,
                         thread uint& total) {
    const uint before = metal::simd_prefix_exclusive_sum(value);
    if (lane == 31) {
        sums[simdgroup] = before + value;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
        const uint group_total = sums[lane];
        sums[32 + lane] = metal::simd_prefix_exclusive_sum(group_total);
        if (lane == 31) {
            sums[64] = sums[32 + lane] + group_total;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint result = sums[32 + simdgroup] + before;
    total = sums[64];
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return result;
}

// Selects the top min(positions, topk) indices using a 32-bit radix threshold scan over
// order-preserving signed float keys with deterministic lower-index tie-breaking.
kernel void mistral5_topk(device const float* scores [[buffer(0)]],
                          device int* picked [[buffer(1)]],
                          constant Mistral5TopkParams& p [[buffer(2)]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint simdgroup [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kThreads = MACINFER_MISTRAL5_TOPK_THREADS;
    threadgroup uint sums[65];

    if (p.positions <= p.topk) {
        for (uint j = tid; j < p.positions; j += kThreads) {
            picked[j] = int(j);
        }
        return;
    }

    uint prefix = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const uint candidate = prefix | (1u << uint(bit));
        uint count = 0;
        for (uint j = tid; j < p.positions; j += kThreads) {
            count += m5_float_order_key(scores[j]) >= candidate ? 1u : 0u;
        }
        uint total = 0;
        m5_scan_1024(count, sums, simdgroup, lane, total);
        if (total >= p.topk) {
            prefix = candidate;
        }
    }
    const uint threshold = prefix;

    const uint run = (p.positions + kThreads - 1) / kThreads;
    const uint begin = metal::min(tid * run, p.positions);
    const uint end = metal::min(begin + run, p.positions);
    uint above = 0;
    uint equal = 0;
    for (uint j = begin; j < end; ++j) {
        const uint key = m5_float_order_key(scores[j]);
        above += key > threshold ? 1u : 0u;
        equal += key == threshold ? 1u : 0u;
    }
    uint above_total = 0;
    uint equal_total = 0;
    uint above_at = m5_scan_1024(above, sums, simdgroup, lane, above_total);
    uint equal_at = m5_scan_1024(equal, sums, simdgroup, lane, equal_total);
    const uint equal_room = p.topk - above_total;

    for (uint j = begin; j < end; ++j) {
        const uint key = m5_float_order_key(scores[j]);
        uint slot = ~0u;
        if (key > threshold) {
            slot = above_at++;
        } else if (key == threshold) {
            if (equal_at < equal_room) {
                slot = above_total + equal_at;
            }
            ++equal_at;
        }
        if (slot != ~0u) {
            picked[slot] = int(j);
        }
    }
}

// Sparse NoPE MQA attention: one 256-thread threadgroup per query head.
// Online softmax over `p.count` selected positions in k_cache/v_cache (n_kv_heads = 1).
kernel void mistral5_sparse_mqa_attention(device const float* q [[buffer(0)]],
                                          device const float* k_cache [[buffer(1)]],
                                          device const float* v_cache [[buffer(2)]],
                                          device const int* picked [[buffer(3)]],
                                          device float* out [[buffer(4)]],
                                          constant Mistral5AttnParams& p [[buffer(5)]],
                                          uint head [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint threads [[threads_per_threadgroup]],
                                          uint simdgroup [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    if (head >= p.heads) {
        return;
    }
    threadgroup float q_sh[MACINFER_MISTRAL5_MAX_HEAD_DIM];
    threadgroup float partial[32];

    device const float* qh = q + ulong(head) * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += threads) {
        q_sh[d] = qh[d];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    float max_s = -FLT_MAX;
    float denom = 0.0f;
    float acc = 0.0f;
    const bool active = tid < p.head_dim;

    for (uint idx = 0; idx < p.count; ++idx) {
        const uint pos = uint(picked[idx]);
        device const float* kh = k_cache + ulong(pos) * p.head_dim;
        device const float* vh = v_cache + ulong(pos) * p.head_dim;

        const float prod = active ? (q_sh[tid] * kh[tid]) : 0.0f;
        const float score = m5_group_sum(prod, partial, threads, simdgroup, lane) * p.scale;

        const float new_max = metal::max(max_s, score);
        const float old_scale = max_s == -FLT_MAX ? 0.0f : metal::precise::exp(max_s - new_max);
        const float w = metal::precise::exp(score - new_max);
        denom = denom * old_scale + w;
        if (active) {
            acc = acc * old_scale + w * vh[tid];
        }
        max_s = new_max;
    }

    if (active) {
        out[ulong(head) * p.head_dim + tid] = denom > 0.0f ? (acc / denom) : 0.0f;
    }
}
