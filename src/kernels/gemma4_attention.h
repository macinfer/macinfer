// Sliding-window and global GQA attention kernels for Gemma 4 with bfloat16 KV cache
// (design doc: Kernels; ADR-099). engine.metal includes this file.
//
// Supports both head_dim = 256 (sliding layers, 8 KV heads, window 1,024 ring) and
// head_dim = 512 (global layers, 2 KV heads, full context, k_eq_v). Attention score scale is
// 1.0 because q_norm and k_norm normalize every head.
//
// One 256-thread (8 SIMD group) threadgroup per (head, token). Each lane holds up to 16
// values (512 / 32), and SIMD group 0 merges the 8 online-softmax partials through 16 KiB
// of threadgroup memory (sums[8][512]).
#pragma once

#include <metal_stdlib>

#include "gemma4_params.h"

constant constexpr uint kG4AttnSimdGroups = MACINFER_GEMMA4_THREADS / 32;
constant constexpr uint kG4AttnMaxHeadDim = MACINFER_GEMMA4_MAX_HEAD_DIM;
constant constexpr uint kG4AttnLaneValues = kG4AttnMaxHeadDim / 32;

// Writes float32 k and v rows into the bfloat16 KV cache (linear or sliding ring).
kernel void gemma4_kv_store(device const float* k_in [[buffer(0)]],
                            device const float* v_in [[buffer(1)]],
                            device bfloat* k_cache [[buffer(2)]],
                            device bfloat* v_cache [[buffer(3)]],
                            constant Gemma4KvStoreParams& p [[buffer(4)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint t = gid.y;
    if (col >= p.kv_dim || t >= p.tokens) {
        return;
    }
    const uint pos = p.start_pos + t;
    const ulong dst_row = p.ring > 0 ? ulong(pos % p.ring) : ulong(pos);
    const ulong src = ulong(t) * p.kv_dim + col;
    const ulong dst = dst_row * p.kv_dim + col;
    k_cache[dst] = bfloat(k_in[src]);
    v_cache[dst] = bfloat(v_in[src]);
}

// Causal sliding-window or global GQA attention over bfloat16 KV cache.
// Grid: (heads, tokens) threadgroups of 256 threads.
kernel void gemma4_attention(device const float* q [[buffer(0)]],
                             device const bfloat* k_cache [[buffer(1)]],
                             device const bfloat* v_cache [[buffer(2)]],
                             device float* out [[buffer(3)]],
                             constant Gemma4AttentionParams& p [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x;
    const uint t = tg.y;
    if (h >= p.heads || t >= p.tokens) {
        return;
    }
    const uint kv_h = h / (p.heads / p.kv_heads);
    const uint kv_dim = p.kv_heads * p.head_dim;
    const uint q_pos = p.start_pos + t;
    const uint first = (p.window > 0 && q_pos + 1 > p.window) ? (q_pos + 1 - p.window) : 0u;
    const uint count = q_pos + 1 - first;

    device const float* q_ptr = q + (ulong(t) * p.heads + h) * p.head_dim;
    float query[kG4AttnLaneValues];
    float acc[kG4AttnLaneValues];
    for (uint k = 0; k < kG4AttnLaneValues; ++k) {
        const uint i = lane + 32 * k;
        query[k] = i < p.head_dim ? q_ptr[i] : 0.0f;
        acc[k] = 0.0f;
    }

    float top = -FLT_MAX;
    float total = 0.0f;
    for (uint j = simdgroup; j < count; j += kG4AttnSimdGroups) {
        const uint pos = first + j;
        const ulong row = p.ring > 0 ? ulong(pos % p.ring) : ulong(pos);
        device const bfloat* k_ptr = k_cache + row * kv_dim + kv_h * p.head_dim;
        device const bfloat* v_ptr = v_cache + row * kv_dim + kv_h * p.head_dim;

        float dot = 0.0f;
        for (uint k = 0; k < kG4AttnLaneValues; ++k) {
            const uint i = lane + 32 * k;
            if (i < p.head_dim) {
                dot += query[k] * float(k_ptr[i]);
            }
        }
        // Attention scaling is 1.0 in Gemma 4.
        const float score = metal::simd_sum(dot);
        const float new_top = metal::max(top, score);
        const float keep = metal::precise::exp(top - new_top);
        const float weight = metal::precise::exp(score - new_top);
        total = total * keep + weight;
        for (uint k = 0; k < kG4AttnLaneValues; ++k) {
            const uint i = lane + 32 * k;
            acc[k] = acc[k] * keep + (i < p.head_dim ? weight * float(v_ptr[i]) : 0.0f);
        }
        top = new_top;
    }

    threadgroup float tops[kG4AttnSimdGroups];
    threadgroup float totals[kG4AttnSimdGroups];
    threadgroup float sums[kG4AttnSimdGroups][kG4AttnMaxHeadDim];
    if (lane == 0) {
        tops[simdgroup] = top;
        totals[simdgroup] = total;
    }
    for (uint k = 0; k < kG4AttnLaneValues; ++k) {
        const uint i = lane + 32 * k;
        if (i < p.head_dim) {
            sums[simdgroup][i] = acc[k];
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (simdgroup != 0) {
        return;
    }

    float best = -FLT_MAX;
    for (uint g = 0; g < kG4AttnSimdGroups; ++g) {
        best = metal::max(best, tops[g]);
    }
    float factors[kG4AttnSimdGroups];
    float sum = 0.0f;
    for (uint g = 0; g < kG4AttnSimdGroups; ++g) {
        factors[g] = tops[g] > -FLT_MAX * 0.5f ? metal::precise::exp(tops[g] - best) : 0.0f;
        sum += totals[g] * factors[g];
    }
    const float inv_sum = 1.0f / sum;
    device float* dst = out + (ulong(t) * p.heads + h) * p.head_dim;
    for (uint k = 0; k < kG4AttnLaneValues; ++k) {
        const uint i = lane + 32 * k;
        if (i < p.head_dim) {
            float mixed = 0.0f;
            for (uint g = 0; g < kG4AttnSimdGroups; ++g) {
                mixed += sums[g][i] * factors[g];
            }
            dst[i] = mixed * inv_sum;
        }
    }
}

// Vectorized split-KV decode attention (ADR-079 pattern adapted for Gemma 4 head_dim 256 and 512).
// Grid: (kv_heads, chunks) threadgroups of 256 threads (8 SIMD groups).
// Requires head_dim in {128, 256, 384, 512} and group = heads / kv_heads dividing 8 (1, 2, 4, 8).
// All 256 threads cooperatively load a tile of K and V rows via 8-byte bfloat4 loads into 8 KiB
// of threadgroup memory, sharing each KV row across all query heads in the GQA group (2x fewer
// DRAM reads on sliding layers, 8x fewer on global layers).
kernel void gemma4_attention_split(device const float* q [[buffer(0)]],
                                   device const bfloat* k_cache [[buffer(1)]],
                                   device const bfloat* v_cache [[buffer(2)]],
                                   device float* partials [[buffer(3)]],
                                   constant Gemma4SplitAttentionParams& p [[buffer(4)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint simdgroup [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint kv = tg.x;
    const uint chunk = tg.y;
    if (kv >= p.kv_heads || chunk >= p.chunks) {
        return;
    }
    const uint group = p.heads / p.kv_heads;
    const uint stripes = kG4AttnSimdGroups / group;
    const uint h_local = simdgroup % group;
    const uint stripe = simdgroup / group;
    const uint h = kv * group + h_local;

    const uint head_quads = p.head_dim / 4; // 64 for dim=256, 128 for dim=512
    const uint quads_per_lane = head_quads / 32; // 2 for dim=256, 4 for dim=512
    const uint kv_dim = p.kv_heads * p.head_dim;
    const uint first = (p.window > 0 && p.start_pos + 1 > p.window) ? (p.start_pos + 1 - p.window) : 0u;
    const uint count = p.start_pos + 1 - first;
    const uint begin = chunk * p.chunk_size;
    const uint end = metal::min(begin + p.chunk_size, count);

    device const float4* q_ptr = reinterpret_cast<device const float4*>(q + ulong(h) * p.head_dim);
    float4 query[4];
    float4 acc[4];
    for (uint qk = 0; qk < 4; ++qk) {
        query[qk] = qk < quads_per_lane ? q_ptr[lane + 32 * qk] : float4(0.0f);
        acc[qk] = float4(0.0f);
    }

    // 8 KiB tile buffer for cooperative bfloat4 KV loads: 8 rows for dim<=256, 4 rows for dim>256.
    const uint tile_rows = p.head_dim <= 256 ? 8u : 4u;
    const uint rows_per_stripe = tile_rows / stripes;
    const uint tile_quads = tile_rows * head_quads; // <= 512 bfloat4s
    threadgroup bfloat4 tg_k[512];
    threadgroup bfloat4 tg_v[512];
    const uint tid = simdgroup * 32 + lane;

    float top = -FLT_MAX;
    float total = 0.0f;

    for (uint base = begin; base < end; base += tile_rows) {
        const uint valid_rows = metal::min(tile_rows, end - base);
        for (uint idx = tid; idx < tile_quads; idx += MACINFER_GEMMA4_THREADS) {
            const uint r = idx / head_quads;
            const uint q_off = idx % head_quads;
            if (r < valid_rows) {
                const uint pos = first + base + r;
                const ulong row = p.ring > 0 ? ulong(pos % p.ring) : ulong(pos);
                const ulong kv_base = (row * kv_dim + kv * p.head_dim) / 4;
                tg_k[idx] = reinterpret_cast<device const bfloat4*>(k_cache)[kv_base + q_off];
                tg_v[idx] = reinterpret_cast<device const bfloat4*>(v_cache)[kv_base + q_off];
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint r_begin = stripe * rows_per_stripe;
        const uint r_end = metal::min(r_begin + rows_per_stripe, valid_rows);
        if (r_begin < r_end) {
            float scores[8];
            float best = top;
            for (uint r = r_begin; r < r_end; ++r) {
                const uint row_off = r * head_quads;
                float dot = 0.0f;
                for (uint qk = 0; qk < 4; ++qk) {
                    if (qk < quads_per_lane) {
                        dot += metal::dot(query[qk], float4(tg_k[row_off + lane + 32 * qk]));
                    }
                }
                const float s = metal::simd_sum(dot);
                scores[r - r_begin] = s;
                best = metal::max(best, s);
            }
            const float keep = top > -FLT_MAX * 0.5f ? metal::precise::exp(top - best) : 0.0f;
            total *= keep;
            for (uint qk = 0; qk < 4; ++qk) {
                acc[qk] *= keep;
            }
            for (uint r = r_begin; r < r_end; ++r) {
                const float w = metal::precise::exp(scores[r - r_begin] - best);
                total += w;
                const uint row_off = r * head_quads;
                for (uint qk = 0; qk < 4; ++qk) {
                    if (qk < quads_per_lane) {
                        acc[qk] += w * float4(tg_v[row_off + lane + 32 * qk]);
                    }
                }
            }
            top = best;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    device float* dst = partials + ulong(h * p.chunks + chunk) * MACINFER_GEMMA4_SPLIT_STRIDE;
    if (stripes == 1) {
        if (lane == 0) {
            dst[0] = top;
            dst[1] = total;
        }
        device float4* dst_vec = reinterpret_cast<device float4*>(dst + 4);
        for (uint qk = 0; qk < 4; ++qk) {
            if (qk < quads_per_lane) {
                dst_vec[lane + 32 * qk] = acc[qk];
            }
        }
        return;
    }

    // Merge the `stripes` SIMD groups that share this query head inside the threadgroup.
    threadgroup float tg_tops[kG4AttnSimdGroups];
    threadgroup float tg_totals[kG4AttnSimdGroups];
    threadgroup float4 tg_sums[kG4AttnSimdGroups][128]; // 16 KiB (total TG <= 24.1 KiB)
    if (lane == 0) {
        tg_tops[simdgroup] = top;
        tg_totals[simdgroup] = total;
    }
    for (uint qk = 0; qk < 4; ++qk) {
        if (qk < quads_per_lane) {
            tg_sums[simdgroup][lane + 32 * qk] = acc[qk];
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (stripe != 0) {
        return;
    }

    float best = -FLT_MAX;
    for (uint s = 0; s < stripes; ++s) {
        best = metal::max(best, tg_tops[s * group + h_local]);
    }
    float factors[kG4AttnSimdGroups];
    float sum = 0.0f;
    for (uint s = 0; s < stripes; ++s) {
        const uint sg = s * group + h_local;
        const float f = tg_tops[sg] > -FLT_MAX * 0.5f ? metal::precise::exp(tg_tops[sg] - best) : 0.0f;
        factors[s] = f;
        sum += tg_totals[sg] * f;
    }
    if (lane == 0) {
        dst[0] = best;
        dst[1] = sum;
    }
    device float4* dst_vec = reinterpret_cast<device float4*>(dst + 4);
    for (uint qk = 0; qk < 4; ++qk) {
        if (qk < quads_per_lane) {
            const uint q_off = lane + 32 * qk;
            float4 mixed(0.0f);
            for (uint s = 0; s < stripes; ++s) {
                mixed += tg_sums[s * group + h_local][q_off] * factors[s];
            }
            dst_vec[q_off] = mixed;
        }
    }
}

// Merges split-KV attention partials across chunks for each query head.
// Grid: heads threadgroups of 256 threads.
kernel void gemma4_attention_merge(device const float* partials [[buffer(0)]],
                                   device float* out [[buffer(1)]],
                                   constant Gemma4SplitAttentionParams& p [[buffer(2)]],
                                   uint h [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    if (h >= p.heads) {
        return;
    }
    threadgroup float chunk_top[MACINFER_GEMMA4_SPLIT_MAX_CHUNKS];
    threadgroup float chunk_factor[MACINFER_GEMMA4_SPLIT_MAX_CHUNKS];
    threadgroup float inv_sum_shared[1];

    if (tid < p.chunks) {
        chunk_top[tid] = partials[ulong(h * p.chunks + tid) * MACINFER_GEMMA4_SPLIT_STRIDE];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid == 0) {
        float best = -FLT_MAX;
        for (uint c = 0; c < p.chunks; ++c) {
            best = metal::max(best, chunk_top[c]);
        }
        float sum = 0.0f;
        for (uint c = 0; c < p.chunks; ++c) {
            const float t = chunk_top[c];
            const float f = t > -FLT_MAX * 0.5f ? metal::precise::exp(t - best) : 0.0f;
            chunk_factor[c] = f;
            sum += partials[ulong(h * p.chunks + c) * MACINFER_GEMMA4_SPLIT_STRIDE + 1] * f;
        }
        inv_sum_shared[0] = sum > 0.0f ? (1.0f / sum) : 0.0f;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const float inv_sum = inv_sum_shared[0];
    device float* dst = out + ulong(h) * p.head_dim;
    for (uint i = tid; i < p.head_dim; i += MACINFER_GEMMA4_THREADS) {
        float mixed = 0.0f;
        for (uint c = 0; c < p.chunks; ++c) {
            mixed += partials[ulong(h * p.chunks + c) * MACINFER_GEMMA4_SPLIT_STRIDE + 4 + i] *
                     chunk_factor[c];
        }
        dst[i] = mixed * inv_sum;
    }
}
