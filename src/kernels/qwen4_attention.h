// The sparse attention kernels of Qwen 4 decode (design doc: Kernels, milestone 11): one
// token of attention.cpp. engine.metal includes this file.
//
// For each sparse attention layer and token, the host runs:
//   1. qwen4_store_row: the token's raw indexer key into the unfinished group's rows.
//   2. qwen4_group_key, when the token finishes a group: the group's key.
//   3. qwen4_index_scores: the score of every finished group.
//   4. qwen4_topk: the positions that the token reads.
//   5. qwen4_sparse_attention: the attention over those positions, with the output gate.
#pragma once

#include "qwen4_common.h"

// out[row][i] = x[i] for `size` values, rounded to bfloat16 first with round_bf16.
kernel void qwen4_store_row(device const float* x [[buffer(0)]],
                            device float* out [[buffer(1)]],
                            constant Qwen4StoreRowParams& p [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    if (i < p.size) {
        const float value = x[i];
        out[ulong(p.row) * p.size + i] = p.round_bf16 != 0 ? qwen4_bf16(qwen4_to_bf16(value)) : value;
    }
}

// The key of a finished group (attention.cpp): the mean of its `ratio` raw keys, the norm
// with weight (1 + w), and RoPE at the group's first position. One threadgroup of 256 threads.
kernel void qwen4_group_key(device const float* open [[buffer(0)]],
                            device const float* weight [[buffer(1)]],
                            device const float* inv_freq [[buffer(2)]],
                            device float* group_keys [[buffer(3)]],
                            constant Qwen4GroupKeyParams& p [[buffer(4)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simdgroup [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint dim = QWEN4_CONST_OR(kQwen4FcIndexDim, p.dim);
    const uint ratio = QWEN4_CONST_OR(kQwen4FcCompressRatio, p.ratio);
    const uint rotary_dim = QWEN4_CONST_OR(kQwen4FcRotaryDim, p.rotary_dim);
    threadgroup float key[MACINFER_QWEN4_MAX_HEAD_DIM];
    threadgroup float partial[kQwen4SimdGroups];
    float squares = 0.0f;
    for (uint i = tid; i < dim; i += kQwen4Threads) {
        float sum = 0.0f;
        for (uint r = 0; r < ratio; ++r) {
            sum += open[r * dim + i];
        }
        key[i] = sum / float(ratio);
        squares += key[i] * key[i];
    }
    squares = metal::simd_sum(squares);
    if (lane == 0) {
        partial[simdgroup] = squares;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < kQwen4SimdGroups; ++g) {
        total += partial[g];
    }
    const float scale = 1.0f / metal::precise::sqrt(total / float(dim) + p.eps);
    for (uint i = tid; i < dim; i += kQwen4Threads) {
        key[i] = key[i] * scale * (1.0f + weight[i]);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint half_dim = rotary_dim / 2;
    if (tid < half_dim) {
        const float angle = float(p.first_position) * inv_freq[tid];
        const float c = metal::precise::cos(angle);
        const float s = metal::precise::sin(angle);
        const float x = key[tid];
        const float y = key[tid + half_dim];
        key[tid] = x * c - y * s;
        key[tid + half_dim] = y * c + x * s;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    device float* out = group_keys + ulong(p.group) * dim;
    for (uint i = tid; i < dim; i += kQwen4Threads) {
        out[i] = p.round_bf16 != 0 ? qwen4_bf16(qwen4_to_bf16(key[i])) : key[i];
    }
}

// The score of each finished group (attention.cpp: pick): the sum over the index heads of
// relu(query . key), divided by sqrt(dim). One SIMD group per group, 8 per threadgroup.
kernel void qwen4_index_scores(device const float* queries [[buffer(0)]],
                               device const float* group_keys [[buffer(1)]],
                               device float* scores [[buffer(2)]],
                               constant Qwen4IndexScoreParams& p [[buffer(3)]],
                               uint threadgroup_index [[threadgroup_position_in_grid]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint g = threadgroup_index * kQwen4SimdGroups + simdgroup;
    if (g >= p.groups) {
        return;
    }
    const uint heads = QWEN4_CONST_OR(kQwen4FcIndexHeads, p.heads);
    const uint dim = QWEN4_CONST_OR(kQwen4FcIndexDim, p.dim);
    device const float* key = group_keys + ulong(g) * dim;
    float total = 0.0f;
    for (uint h = 0; h < heads; ++h) {
        device const float* q = queries + h * dim;
        float dot = 0.0f;
        for (uint i = lane; i < dim; i += 32) {
            dot += q[i] * key[i];
        }
        total += metal::max(metal::simd_sum(dot), 0.0f);
    }
    if (lane == 0) {
        scores[g] = total / metal::precise::sqrt(float(dim));
    }
}

// An exclusive prefix sum over the 1024 threads of qwen4_topk, and the total.
inline uint qwen4_scan(uint value, threadgroup uint* sums, uint tid, uint simdgroup, uint lane,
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

// The positions that the token reads (attention.cpp: pick), one threadgroup of 1024 threads.
// It finds the pick-th largest score bit by bit (the scores are not negative, so their bits
// sort as the floats do), then takes every group above it, and the lowest groups that equal
// it until it has `pick` groups. It writes each picked group's `ratio` positions, then right
// after them the unfinished group's positions up to the token's position. So the first
// min(pick, groups) * ratio + (position + 1) % ratio entries are the positions, with no gap,
// and the host passes that count to qwen4_sparse_attention. Later entries are not written.
// The body of qwen4_topk for one token, which qwen4_topk_pass shares. sums holds 65 values.
inline void qwen4_topk_one(device const float* scores, device int* positions, uint groups,
                           uint pick, uint ratio, uint position, threadgroup uint* sums, uint tid,
                           uint simdgroup, uint lane) {
    constexpr uint threads = MACINFER_QWEN4_TOPK_THREADS;
    const uint c_pick = QWEN4_CONST_OR(kQwen4FcIndexPick, pick);
    const uint c_ratio = QWEN4_CONST_OR(kQwen4FcCompressRatio, ratio);
    const Qwen4TopkParams p{
        .groups = groups, .pick = c_pick, .ratio = c_ratio, .position = position};
    const uint chosen_count = metal::min(p.pick, p.groups);
    uint threshold = 0; // every group is picked when there are no more than `pick`
    if (p.groups > p.pick) {
        // The largest threshold with at least `pick` scores at or above it.
        uint prefix = 0;
        for (int bit = 31; bit >= 0; --bit) {
            const uint candidate = prefix | (1u << uint(bit));
            uint count = 0;
            for (uint g = tid; g < p.groups; g += threads) {
                count += as_type<uint>(scores[g]) >= candidate ? 1u : 0u;
            }
            uint total = 0;
            qwen4_scan(count, sums, tid, simdgroup, lane, total);
            if (total >= p.pick) {
                prefix = candidate;
            }
        }
        // Every thread saw the same totals, so every thread has the same threshold.
        threshold = prefix;
    }

    // Each thread owns a run of neighboring groups, so the equal scores come in group order.
    const uint run = (p.groups + threads - 1) / threads;
    const uint begin = metal::min(tid * run, p.groups);
    const uint end = metal::min(begin + run, p.groups);
    uint above = 0;
    uint equal = 0;
    for (uint g = begin; g < end; ++g) {
        const uint bits = as_type<uint>(scores[g]);
        above += p.groups > p.pick && bits > threshold ? 1u : 0u;
        equal += p.groups <= p.pick || bits == threshold ? 1u : 0u;
    }
    uint above_total = 0;
    uint equal_total = 0;
    uint above_at = qwen4_scan(above, sums, tid, simdgroup, lane, above_total);
    uint equal_at = qwen4_scan(equal, sums, tid, simdgroup, lane, equal_total);
    const uint equal_room = chosen_count - above_total;
    for (uint g = begin; g < end; ++g) {
        const uint bits = as_type<uint>(scores[g]);
        uint slot = ~0u;
        if (p.groups > p.pick && bits > threshold) {
            slot = above_at++;
        } else if (p.groups <= p.pick || bits == threshold) {
            if (equal_at < equal_room) {
                slot = above_total + equal_at;
            }
            ++equal_at;
        }
        if (slot != ~0u) {
            for (uint o = 0; o < p.ratio; ++o) {
                positions[slot * p.ratio + o] = int(g * p.ratio + o);
            }
        }
    }
    // The unfinished group, after the picks.
    const uint finished = (p.position + 1) / p.ratio;
    if (tid < (p.position + 1) % p.ratio) {
        positions[chosen_count * p.ratio + tid] = int(finished * p.ratio + tid);
    }
}

kernel void qwen4_topk(device const float* scores [[buffer(0)]],
                       device int* positions [[buffer(1)]],
                       constant Qwen4TopkParams& p [[buffer(2)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint simdgroup [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[65];
    qwen4_topk_one(scores, positions, p.groups, p.pick, p.ratio, p.position, sums, tid,
                   simdgroup, lane);
}

// The attention of one token over its positions (attention.cpp), one threadgroup of
// MACINFER_QWEN4_ATTENTION_SIMDGROUPS SIMD groups per query head. The SIMD groups split the
// positions: SIMD group s reads positions s, s + S, ... with an online softmax of its own,
// which keeps its largest score so far. Lane l holds values l, l + 32, ... of the head. At the
// end the threadgroup joins the SIMD groups: it scales each one's sum and output to the
// largest score of all, adds them, and multiplies the output by sigmoid(gate) per value. The
// keys and values are bfloat16. A negative position is skipped.
//
// One SIMD group per head, reading the positions one after another, left most of the GPU idle:
// each position waits for its key's load, and a sparse attention layer took 0.5 ms.
// The body of qwen4_sparse_attention for one head of one token, which
// qwen4_sparse_attention_pass shares: queries, gate and out point at the token's rows, and p
// is a copy with the token's count. tops and sums hold one value per SIMD group, partial one
// head per SIMD group.
inline void qwen4_attend(device const float* queries, device const ushort* keys,
                         device const ushort* values, device const int* positions,
                         device const float* gate, device float* out,
                         const Qwen4AttentionParams p, uint head, threadgroup float* tops,
                         threadgroup float* sums, threadgroup float* partial, uint tid,
                         uint simdgroup, uint lane) {
    constexpr uint kGroups = MACINFER_QWEN4_ATTENTION_SIMDGROUPS;
    constexpr uint kLaneValues = MACINFER_QWEN4_MAX_HEAD_DIM / 32;
    const uint heads = QWEN4_CONST_OR(kQwen4FcAttnHeads, p.heads);
    const uint kv_heads = QWEN4_CONST_OR(kQwen4FcKvHeads, p.kv_heads);
    const uint head_dim = QWEN4_CONST_OR(kQwen4FcHeadDim, p.head_dim);
    const uint per_lane = head_dim / 32;
    const uint kv = head / (heads / kv_heads);
    const uint row = kv_heads * head_dim;
    float q[kLaneValues];
    float acc[kLaneValues];
    for (uint v = 0; v < per_lane; ++v) {
        q[v] = queries[head * head_dim + lane + 32 * v];
        acc[v] = 0.0f;
    }
    float top = -INFINITY;
    float sum = 0.0f;
    for (uint i = simdgroup; i < p.count; i += kGroups) {
        const int position = positions[i];
        if (position < 0) {
            continue;
        }
        device const ushort* k = keys + ulong(position) * row + kv * head_dim;
        float dot = 0.0f;
        for (uint v = 0; v < per_lane; ++v) {
            dot += q[v] * qwen4_bf16(k[lane + 32 * v]);
        }
        const float score = metal::simd_sum(dot) * p.scale;
        const float new_top = metal::max(top, score);
        const float rescale = metal::precise::exp(top - new_top);
        const float weight = metal::precise::exp(score - new_top);
        device const ushort* value = values + ulong(position) * row + kv * head_dim;
        for (uint v = 0; v < per_lane; ++v) {
            acc[v] = acc[v] * rescale + weight * qwen4_bf16(value[lane + 32 * v]);
        }
        sum = sum * rescale + weight;
        top = new_top;
    }

    // Join the SIMD groups. A SIMD group without a position has no weight.
    if (lane == 0) {
        tops[simdgroup] = top;
        sums[simdgroup] = sum;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float best = -INFINITY;
    for (uint g = 0; g < kGroups; ++g) {
        best = metal::max(best, tops[g]);
    }
    const float mine = top == -INFINITY ? 0.0f : metal::precise::exp(top - best);
    for (uint v = 0; v < per_lane; ++v) {
        partial[simdgroup * head_dim + lane + 32 * v] = acc[v] * mine;
    }
    float total = 0.0f;
    for (uint g = 0; g < kGroups; ++g) {
        total += tops[g] == -INFINITY ? 0.0f : sums[g] * metal::precise::exp(tops[g] - best);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint i = tid; i < head_dim; i += kGroups * 32) {
        float value = 0.0f;
        for (uint g = 0; g < kGroups; ++g) {
            value += partial[g * head_dim + i];
        }
        const uint at = head * head_dim + i;
        out[at] = value / total * qwen4_sigmoid(gate[at]);
    }
}

kernel void qwen4_sparse_attention(device const float* queries [[buffer(0)]],
                                   device const ushort* keys [[buffer(1)]],
                                   device const ushort* values [[buffer(2)]],
                                   device const int* positions [[buffer(3)]],
                                   device const float* gate [[buffer(4)]],
                                   device float* out [[buffer(5)]],
                                   constant Qwen4AttentionParams& p [[buffer(6)]],
                                   uint head [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint simdgroup [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tops[MACINFER_QWEN4_ATTENTION_SIMDGROUPS];
    threadgroup float sums[MACINFER_QWEN4_ATTENTION_SIMDGROUPS];
    threadgroup float partial[MACINFER_QWEN4_ATTENTION_SIMDGROUPS * MACINFER_QWEN4_MAX_HEAD_DIM];
    const Qwen4AttentionParams copy = p;
    qwen4_attend(queries, keys, values, positions, gate, out, copy, head, tops, sums, partial,
                 tid, simdgroup, lane);
}
