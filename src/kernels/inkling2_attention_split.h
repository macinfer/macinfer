// The attention of Inkling-2-Mini for one token, split over the positions (design doc:
// Kernels, milestone 10, ADR-079). It computes what inkling2_attention computes: the scores,
// the softmax with the sink, the mix of the values and the output gate of attention.cpp. The
// current kernel stays as the reference of the tests. engine.metal includes this file.
//
// Why a split. inkling2_attention gives one threadgroup to each query head, and each of its
// SIMD groups walks every eighth position, one at a time. Each step waits for its key and
// value reads. So at 31K positions the kernel reads RAM at about 32 GB/s, and a global layer
// run takes 8 ms on the M5 Pro. Here many threadgroups share the positions of one token:
//
//   - inkling2_attention_split gives a threadgroup one key head and one chunk of positions.
//     The threadgroup computes all query heads that share the key head, so it reads each key
//     and value row once. Each SIMD group loads the rows of UNROLL consecutive positions
//     before it uses them, so that several reads are in flight. The threadgroup writes a
//     partial result for each query head: the largest score, the sum of the exponentials,
//     and the weighted sums of the values.
//   - inkling2_attention_merge joins the partial results of the chunks with the sink, as the
//     end of inkling2_attention joins its SIMD groups. Then it applies the output gate.
//
// Lane l holds the values 4l to 4l + 3 of a head, so the heads have 128 values. The scaling
// multiplies the query once. The bias of a key at distance d < extent joins the lane's part
// of the dot product. For it, the lanes below rel_dim each add rel . profile[d], from the
// transposed profiles of the tiled attention (ADR-075). One simd_sum then gives the score.
// All sums are float32, in another order than the CPU's. The KV cache holds bfloat16
// (ADR-080): a lane reads its 4 values of a row as one bfloat4, 8 bytes, and converts them.
#pragma once

#include "inkling2_common.h"

constant constexpr uint kInkling2SplitGroups = MACINFER_INKLING2_SPLIT_SIMDGROUPS;
constant constexpr uint kInkling2SplitUnroll = MACINFER_INKLING2_SPLIT_UNROLL;
constant constexpr uint kInkling2SplitMaxGroup = MACINFER_INKLING2_SPLIT_MAX_GROUP;
constant constexpr uint kInkling2SplitDim = MACINFER_INKLING2_SPLIT_DIM;
constant constexpr uint kInkling2SplitStride = MACINFER_INKLING2_SPLIT_STRIDE;

// Threadgroup (key head kv, chunk c), with kInkling2SplitGroups SIMD groups. SIMD group s
// takes the positions of the chunk in blocks of kInkling2SplitUnroll: blocks s, s + 8, ...
kernel void inkling2_attention_split(device const float* q [[buffer(0)]],
                                     device const bfloat* keys [[buffer(1)]],
                                     device const bfloat* values [[buffer(2)]],
                                     device const float* rel [[buffer(3)]],
                                     device const float* rel_profiles [[buffer(4)]],
                                     device float* partials [[buffer(5)]],
                                     constant Inkling2SplitAttentionParams& p [[buffer(6)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint simdgroup [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint heads = INKLING2_CONST_OR(kInkling2FcHeads, p.heads);
    const uint kv_heads = INKLING2_CONST_OR(kInkling2FcKvHeads, p.kv_heads);
    const uint rel_dim = INKLING2_CONST_OR(kInkling2FcRelDim, p.rel_dim);
    const uint extent = INKLING2_CONST_OR(kInkling2FcExtent, p.extent);
    const uint ring = INKLING2_CONST_OR(kInkling2FcRing, p.ring);
    const uint kv = tg.x;
    const uint chunk = tg.y;
    if (kv >= kv_heads || chunk >= p.chunks) {
        return;
    }
    const uint group = heads / kv_heads;
    const uint row_size = kv_heads * kInkling2SplitDim;

    // The running softmax of each query head of the group. The arrays have a fixed size, so
    // they stay in registers. A group of fewer heads skips the rest.
    float4 query[kInkling2SplitMaxGroup];
    float rel_value[kInkling2SplitMaxGroup];
    float top[kInkling2SplitMaxGroup];
    float total[kInkling2SplitMaxGroup];
    float4 acc[kInkling2SplitMaxGroup];
    for (uint g = 0; g < kInkling2SplitMaxGroup; ++g) {
        const uint h = kv * group + g;
        query[g] = g < group
                       ? *(device const float4*)(q + h * kInkling2SplitDim + 4 * lane) * p.scaling
                       : float4(0.0f);
        rel_value[g] = g < group && lane < rel_dim ? rel[h * rel_dim + lane] : 0.0f;
        top[g] = -FLT_MAX;
        total[g] = 0.0f;
        acc[g] = float4(0.0f);
    }

    const uint first = p.position + 1 - p.count;
    const uint begin = chunk * p.chunk;
    const uint end = metal::min(begin + p.chunk, p.count);
    for (uint j = begin + simdgroup * kInkling2SplitUnroll; j < end;
         j += kInkling2SplitGroups * kInkling2SplitUnroll) {
        // A key past the chunk reads the chunk's last row again, so every load is valid. All of
        // them can then start before the first one returns. The kernel skips its weight.
        float4 key[kInkling2SplitUnroll];
        float4 value[kInkling2SplitUnroll];
        uint distance[kInkling2SplitUnroll];
        bool valid[kInkling2SplitUnroll];
        for (uint u = 0; u < kInkling2SplitUnroll; ++u) {
            const uint index = j + u;
            valid[u] = index < end;
            const uint position = first + metal::min(index, end - 1);
            const ulong row = ring > 0 ? position % ring : position;
            const ulong at = row * row_size + kv * kInkling2SplitDim + 4 * lane;
            key[u] = float4(*(device const bfloat4*)(keys + at));
            value[u] = float4(*(device const bfloat4*)(values + at));
            distance[u] = p.position - position;
        }
        for (uint g = 0; g < kInkling2SplitMaxGroup; ++g) {
            if (g >= group) {
                break;
            }
            float score[kInkling2SplitUnroll];
            float best = top[g];
            for (uint u = 0; u < kInkling2SplitUnroll; ++u) {
                float part = metal::dot(query[g], key[u]);
                if (distance[u] < extent && lane < rel_dim) {
                    part += rel_value[g] * rel_profiles[distance[u] * rel_dim + lane];
                }
                score[u] = metal::simd_sum(part);
                if (valid[u]) {
                    best = metal::max(best, score[u]);
                }
            }
            // One rescale for the block, then one exponential per key.
            const float keep = metal::precise::exp(top[g] - best);
            float sum = total[g] * keep;
            float4 mixed = acc[g] * keep;
            for (uint u = 0; u < kInkling2SplitUnroll; ++u) {
                if (valid[u]) {
                    const float weight = metal::precise::exp(score[u] - best);
                    sum += weight;
                    mixed += weight * value[u];
                }
            }
            top[g] = best;
            total[g] = sum;
            acc[g] = mixed;
        }
    }

    // SIMD group g merges the 8 running softmaxes of query head g into the chunk's partial
    // result. A SIMD group without keys has top -FLT_MAX, so its factor is 0.
    threadgroup float tops[kInkling2SplitGroups][kInkling2SplitMaxGroup];
    threadgroup float totals[kInkling2SplitGroups][kInkling2SplitMaxGroup];
    threadgroup float4 sums[kInkling2SplitGroups][kInkling2SplitMaxGroup][kInkling2SplitDim / 4];
    for (uint g = 0; g < kInkling2SplitMaxGroup; ++g) {
        if (g < group) {
            if (lane == 0) {
                tops[simdgroup][g] = top[g];
                totals[simdgroup][g] = total[g];
            }
            sums[simdgroup][g][lane] = acc[g];
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (simdgroup >= group) {
        return;
    }
    const uint g = simdgroup;
    float best = -FLT_MAX;
    for (uint s = 0; s < kInkling2SplitGroups; ++s) {
        best = metal::max(best, tops[s][g]);
    }
    float sum = 0.0f;
    float4 mixed = float4(0.0f);
    for (uint s = 0; s < kInkling2SplitGroups; ++s) {
        const float factor = metal::precise::exp(tops[s][g] - best);
        sum += totals[s][g] * factor;
        mixed += sums[s][g][lane] * factor;
    }
    const uint h = kv * group + g;
    device float* out = partials + (ulong(h) * p.chunks + chunk) * kInkling2SplitStride;
    *(device float4*)(out + 4 * lane) = mixed;
    if (lane == 0) {
        out[kInkling2SplitDim] = best;
        out[kInkling2SplitDim + 1] = sum;
    }
}

// One SIMD group per query head. The sink is one more score with no value, as in
// inkling2_attention.
kernel void inkling2_attention_merge(device const float* partials [[buffer(0)]],
                                     device const float* sinks [[buffer(1)]],
                                     device const float* gate [[buffer(2)]],
                                     device float* out [[buffer(3)]],
                                     constant Inkling2AttentionMergeParams& p [[buffer(4)]],
                                     uint h [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint heads = INKLING2_CONST_OR(kInkling2FcHeads, p.heads);
    if (h >= heads) {
        return;
    }
    device const float* head = partials + ulong(h) * p.chunks * kInkling2SplitStride;
    const float sink = sinks[h];
    float best = sink;
    for (uint c = 0; c < p.chunks; ++c) {
        best = metal::max(best, head[c * kInkling2SplitStride + kInkling2SplitDim]);
    }
    float sum = metal::precise::exp(sink - best);
    float4 mixed = float4(0.0f);
    for (uint c = 0; c < p.chunks; ++c) {
        device const float* part = head + c * kInkling2SplitStride;
        const float factor = metal::precise::exp(part[kInkling2SplitDim] - best);
        sum += part[kInkling2SplitDim + 1] * factor;
        mixed += *(device const float4*)(part + 4 * lane) * factor;
    }
    const uint at = h * kInkling2SplitDim + 4 * lane;
    const float4 g = *(device const float4*)(gate + at);
    const float4 opened = float4(inkling2_sigmoid(g.x), inkling2_sigmoid(g.y),
                                 inkling2_sigmoid(g.z), inkling2_sigmoid(g.w));
    *(device float4*)(out + at) = mixed / sum * opened;
}
