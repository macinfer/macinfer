// NoPE Sparse Multi-Query Attention (MQA) and DSA lightning indexer kernels for Mistral 5
// (design doc: Kernels). Stores K, V, and normalized indexer keys as bfloat16 (ADR-080).
// engine.metal includes this file.
#pragma once

#include "mistral5_common.h"

// Appends p.tokens tokens of K, V, and optional normalized indexer keys into bfloat16 caches.
kernel void mistral5_store_kv_idx(device const float* k [[buffer(0)]],
                                  device const float* v [[buffer(1)]],
                                  device const float* idx_k [[buffer(2)]],
                                  device ushort* k_cache [[buffer(3)]],
                                  device ushort* v_cache [[buffer(4)]],
                                  device ushort* idx_k_cache [[buffer(5)]],
                                  constant Mistral5StoreKvParams& p [[buffer(6)]],
                                  uint gid [[thread_position_in_grid]]) {
    const uint stride = p.has_indexer != 0 ? metal::max(p.head_dim, p.index_dim) : p.head_dim;
    const uint tok = gid / stride;
    const uint d = gid % stride;
    if (tok >= p.tokens) {
        return;
    }
    const ulong pos = ulong(p.position + tok);
    if (d < p.head_dim) {
        const ulong src = ulong(tok) * p.head_dim + d;
        const ulong dst = pos * p.head_dim + d;
        k_cache[dst] = m5_to_bf16(k[src]);
        v_cache[dst] = m5_to_bf16(v[src]);
    }
    if (p.has_indexer != 0 && d < p.index_dim) {
        idx_k_cache[pos * p.index_dim + d] = m5_to_bf16(idx_k[ulong(tok) * p.index_dim + d]);
    }
}

// Computes DSA lightning indexer scores for positions j = 0 .. p.positions - 1.
// Caches scaled head weights and query vectors in threadgroup memory across all 8 SIMD groups.
kernel void mistral5_indexer_scores(device const float* idx_q [[buffer(0)]],
                                    device const float* idx_w [[buffer(1)]],
                                    device const ushort* idx_k_cache [[buffer(2)]],
                                    device float* scores [[buffer(3)]],
                                    constant Mistral5IndexScoreParams& p [[buffer(4)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint threads [[threads_per_threadgroup]],
                                    uint simdgroup [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kMaxHeads = 64;
    constexpr uint kMaxQ = 1024;
    threadgroup float w_sh[kMaxHeads];
    threadgroup float q_sh[kMaxQ];

    const float w_scale = (1.0f / metal::precise::sqrt(float(p.index_dim))) *
                          (1.0f / metal::precise::sqrt(float(p.index_heads)));
    const uint q_total = p.index_heads * p.index_dim;
    const bool shared_w = p.index_heads <= kMaxHeads;
    const bool shared_q = q_total <= kMaxQ;

    if (shared_w) {
        for (uint h = tid; h < p.index_heads; h += threads) {
            w_sh[h] = idx_w[h] * w_scale;
        }
    }
    if (shared_q) {
        for (uint i = tid; i < q_total; i += threads) {
            q_sh[i] = idx_q[i];
        }
    }
    if (shared_w || shared_q) {
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    const uint pos = tg * kM5SimdGroups + simdgroup;
    if (pos >= p.positions) {
        return;
    }

    device const ushort* key = idx_k_cache + ulong(pos) * p.index_dim;
    device const metal::packed_ushort4* key4 =
        reinterpret_cast<device const metal::packed_ushort4*>(key);
    const uint vecs = p.index_dim / 4;
    float total = 0.0f;

    for (uint h = 0; h < p.index_heads; ++h) {
        float dot = 0.0f;
        if (shared_q && (p.index_dim & 3u) == 0) {
            threadgroup const float4* q4 =
                reinterpret_cast<threadgroup const float4*>(q_sh + h * p.index_dim);
            for (uint i = lane; i < vecs; i += 32) {
                dot += metal::dot(q4[i], m5_bf16x4(ushort4(key4[i])));
            }
        } else {
            device const float* q = idx_q + h * p.index_dim;
            for (uint i = lane; i < vecs; i += 32) {
                const float4 qv(q[i * 4], q[i * 4 + 1], q[i * 4 + 2], q[i * 4 + 3]);
                dot += metal::dot(qv, m5_bf16x4(ushort4(key4[i])));
            }
            for (uint d = vecs * 4 + lane; d < p.index_dim; d += 32) {
                dot += q[d] * m5_bf16(key[d]);
            }
        }
        const float relu = metal::max(metal::simd_sum(dot), 0.0f);
        const float hw = shared_w ? w_sh[h] : (idx_w[h] * w_scale);
        total += hw * relu;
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

// Selects the top min(positions, topk) indices using a 4-pass 8-bit radix histogram select over
// order-preserving signed float keys with deterministic lower-index tie-breaking.
// Emits picked in strictly ascending position order so downstream KV gathers stride forward.
inline void m5_topk_select_row(device const float* scores, device int* picked, uint positions,
                               uint topk, threadgroup metal::atomic_uint* hist,
                               threadgroup uint* sums, threadgroup uint& chosen_bucket,
                               threadgroup uint& chosen_above, uint tid, uint simdgroup,
                               uint lane) {
    constexpr uint kThreads = MACINFER_MISTRAL5_TOPK_THREADS;

    if (positions <= topk) {
        for (uint j = tid; j < positions; j += kThreads) {
            picked[j] = int(j);
        }
        return;
    }

    uint prefix = 0;
    uint mask = 0;
    uint k_rem = topk;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) {
            metal::atomic_store_explicit(&hist[tid], 0u, metal::memory_order_relaxed);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint j = tid; j < positions; j += kThreads) {
            const uint key = m5_float_order_key(scores[j]);
            if ((key & mask) == prefix) {
                const uint bucket = (key >> uint(shift)) & 0xFFu;
                metal::atomic_fetch_add_explicit(&hist[bucket], 1u, metal::memory_order_relaxed);
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint cum = 0;
            uint found = 0;
            for (int b = 255; b >= 0; --b) {
                const uint c =
                    metal::atomic_load_explicit(&hist[uint(b)], metal::memory_order_relaxed);
                if (cum + c >= k_rem) {
                    found = uint(b);
                    break;
                }
                cum += c;
            }
            chosen_bucket = found;
            chosen_above = cum;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        prefix |= (chosen_bucket << uint(shift));
        mask |= (0xFFu << uint(shift));
        k_rem -= chosen_above;
    }
    const uint threshold = prefix;

    const uint run = (positions + kThreads - 1) / kThreads;
    const uint begin = metal::min(tid * run, positions);
    const uint end = metal::min(begin + run, positions);
    uint above = 0;
    uint equal = 0;
    for (uint j = begin; j < end; ++j) {
        const uint key = m5_float_order_key(scores[j]);
        above += key > threshold ? 1u : 0u;
        equal += key == threshold ? 1u : 0u;
    }
    uint above_total = 0;
    uint equal_total = 0;
    (void)m5_scan_1024(above, sums, simdgroup, lane, above_total);
    const uint equal_base = m5_scan_1024(equal, sums, simdgroup, lane, equal_total);
    const uint equal_room = topk - above_total;

    const uint my_equal_taken =
        equal_base < equal_room ? metal::min(equal, equal_room - equal_base) : 0u;
    const uint my_taken = above + my_equal_taken;
    uint taken_total = 0;
    uint out_at = m5_scan_1024(my_taken, sums, simdgroup, lane, taken_total);

    uint eq_rank = equal_base;
    for (uint j = begin; j < end; ++j) {
        const uint key = m5_float_order_key(scores[j]);
        bool take = false;
        if (key > threshold) {
            take = true;
        } else if (key == threshold) {
            take = eq_rank < equal_room;
            ++eq_rank;
        }
        if (take) {
            picked[out_at++] = int(j);
        }
    }
}

kernel void mistral5_topk(device const float* scores [[buffer(0)]],
                          device int* picked [[buffer(1)]],
                          constant Mistral5TopkParams& p [[buffer(2)]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint simdgroup [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup metal::atomic_uint hist[256];
    threadgroup uint sums[65];
    threadgroup uint chosen_bucket;
    threadgroup uint chosen_above;
    m5_topk_select_row(scores, picked, p.positions, p.topk, hist, sums, chosen_bucket,
                       chosen_above, tid, simdgroup, lane);
}

inline float4 m5_load_bf16_vec4(device const ushort* ptr, uint base, uint limit) {
    if (base + 4 <= limit) {
        return m5_bf16x4(
            ushort4(*reinterpret_cast<device const metal::packed_ushort4*>(ptr + base)));
    }
    float4 out(0.0f);
    if (base < limit) {
        out.x = m5_bf16(ptr[base]);
        if (base + 1 < limit) {
            out.y = m5_bf16(ptr[base + 1]);
        }
        if (base + 2 < limit) {
            out.z = m5_bf16(ptr[base + 2]);
        }
    }
    return out;
}

inline float4 m5_load_f32_vec4(device const float* ptr, uint base, uint limit) {
    if (base + 4 <= limit) {
        return *reinterpret_cast<device const float4*>(ptr + base);
    }
    float4 out(0.0f);
    if (base < limit) {
        out.x = ptr[base];
        if (base + 1 < limit) {
            out.y = ptr[base + 1];
        }
        if (base + 2 < limit) {
            out.z = ptr[base + 2];
        }
    }
    return out;
}

// Sparse NoPE MQA attention: one 256-thread threadgroup (8 SIMD groups) per query head.
// All 8 SIMD groups stride independently across p.count positions using zero-barrier simd_sum
// online softmax, then merge their partial states with one threadgroup barrier.
kernel void mistral5_sparse_mqa_attention(device const float* q [[buffer(0)]],
                                          device const ushort* k_cache [[buffer(1)]],
                                          device const ushort* v_cache [[buffer(2)]],
                                          device const int* picked [[buffer(3)]],
                                          device float* out [[buffer(4)]],
                                          constant Mistral5AttnParams& p [[buffer(5)]],
                                          uint head [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint simdgroup [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    if (head >= p.heads) {
        return;
    }
    constexpr uint kMaxDim = MACINFER_MISTRAL5_MAX_HEAD_DIM;
    threadgroup float sg_max[kM5SimdGroups];
    threadgroup float sg_denom[kM5SimdGroups];
    threadgroup float sg_acc[kM5SimdGroups * kMaxDim];

    device const float* qh = q + ulong(head) * p.head_dim;
    const uint base0 = lane * 4;
    const uint base1 = (32 + lane) * 4;
    const float4 q0 = m5_load_f32_vec4(qh, base0, p.head_dim);
    const float4 q1 = m5_load_f32_vec4(qh, base1, p.head_dim);

    float max_s = -FLT_MAX;
    float denom = 0.0f;
    float4 acc0(0.0f);
    float4 acc1(0.0f);

    for (uint idx = simdgroup; idx < p.count; idx += kM5SimdGroups) {
        const uint pos = p.use_picked != 0 ? uint(picked[idx]) : idx;
        device const ushort* kh = k_cache + ulong(pos) * p.head_dim;
        device const ushort* vh = v_cache + ulong(pos) * p.head_dim;

        const float4 k0 = m5_load_bf16_vec4(kh, base0, p.head_dim);
        const float4 k1 = m5_load_bf16_vec4(kh, base1, p.head_dim);
        const float score = metal::simd_sum(metal::dot(q0, k0) + metal::dot(q1, k1)) * p.scale;

        const float new_max = metal::max(max_s, score);
        const float old_scale = max_s == -FLT_MAX ? 0.0f : metal::precise::exp(max_s - new_max);
        const float w = metal::precise::exp(score - new_max);
        denom = denom * old_scale + w;

        const float4 v0 = m5_load_bf16_vec4(vh, base0, p.head_dim);
        const float4 v1 = m5_load_bf16_vec4(vh, base1, p.head_dim);
        acc0 = acc0 * old_scale + w * v0;
        acc1 = acc1 * old_scale + w * v1;
        max_s = new_max;
    }

    if (lane == 0) {
        sg_max[simdgroup] = max_s;
        sg_denom[simdgroup] = denom;
    }
    threadgroup float* my_acc = sg_acc + simdgroup * kMaxDim;
    const float a0[4] = {acc0.x, acc0.y, acc0.z, acc0.w};
    const float a1[4] = {acc1.x, acc1.y, acc1.z, acc1.w};
    for (uint m = 0; m < 4; ++m) {
        if (base0 + m < p.head_dim) {
            my_acc[base0 + m] = a0[m];
        }
        if (base1 + m < p.head_dim) {
            my_acc[base1 + m] = a1[m];
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (tid < p.head_dim) {
        float global_max = -FLT_MAX;
        for (uint g = 0; g < kM5SimdGroups; ++g) {
            if (sg_denom[g] > 0.0f) {
                global_max = metal::max(global_max, sg_max[g]);
            }
        }
        float total_denom = 0.0f;
        float total_acc = 0.0f;
        if (global_max > -FLT_MAX) {
            for (uint g = 0; g < kM5SimdGroups; ++g) {
                if (sg_denom[g] > 0.0f) {
                    const float s = metal::precise::exp(sg_max[g] - global_max);
                    total_denom += sg_denom[g] * s;
                    total_acc += sg_acc[g * kMaxDim + tid] * s;
                }
            }
        }
        out[ulong(head) * p.head_dim + tid] = total_denom > 0.0f ? (total_acc / total_denom) : 0.0f;
    }
}

// Split-KV shared-MQA decode attention for head_dim == 256 and (heads % 4) == 0.
// Grid: (heads / 4, chunks) threadgroups of 256 threads (8 SIMD groups).
// Each threadgroup computes 4 query heads over one chunk of positions, loading each bfloat16 K and
// V row once into registers and reusing it across all 4 query heads.
kernel void mistral5_sparse_mqa_split(device const float* q [[buffer(0)]],
                                      device const ushort* k_cache [[buffer(1)]],
                                      device const ushort* v_cache [[buffer(2)]],
                                      device const int* picked [[buffer(3)]],
                                      device float* partials [[buffer(4)]],
                                      constant Mistral5AttnSplitParams& p [[buffer(5)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kHeadGroup = MACINFER_MISTRAL5_SPLIT_HEAD_GROUP;
    constexpr uint kDim = MACINFER_MISTRAL5_SPLIT_DIM;
    constexpr uint kStride = MACINFER_MISTRAL5_SPLIT_STRIDE;
    constexpr uint kUnroll = 2u;

    const uint hg = tg.x;
    const uint chunk = tg.y;
    if (hg * kHeadGroup >= p.heads || chunk >= p.chunks) {
        return;
    }

    const uint base0 = lane * 4u;
    const uint base1 = 128u + lane * 4u;

    float4 q0[kHeadGroup];
    float4 q1[kHeadGroup];
    float max_s[kHeadGroup];
    float denom[kHeadGroup];
    float4 acc0[kHeadGroup];
    float4 acc1[kHeadGroup];

    for (uint g = 0; g < kHeadGroup; ++g) {
        device const float* qh = q + ulong(hg * kHeadGroup + g) * kDim;
        q0[g] = *reinterpret_cast<device const float4*>(qh + base0) * p.scale;
        q1[g] = *reinterpret_cast<device const float4*>(qh + base1) * p.scale;
        max_s[g] = -FLT_MAX;
        denom[g] = 0.0f;
        acc0[g] = float4(0.0f);
        acc1[g] = float4(0.0f);
    }

    const uint begin = chunk * p.chunk;
    const uint end = metal::min(begin + p.chunk, p.count);
    for (uint idx = begin + simdgroup * kUnroll; idx < end; idx += kM5SimdGroups * kUnroll) {
        float4 k0[kUnroll];
        float4 k1[kUnroll];
        float4 v0[kUnroll];
        float4 v1[kUnroll];
        bool valid[kUnroll];

        for (uint u = 0; u < kUnroll; ++u) {
            const uint i = idx + u;
            valid[u] = i < end;
            const uint clamped = metal::min(i, end - 1u);
            const uint pos = p.use_picked != 0 ? uint(picked[clamped]) : clamped;
            device const ushort* kh = k_cache + ulong(pos) * kDim;
            device const ushort* vh = v_cache + ulong(pos) * kDim;
            k0[u] = m5_bf16x4(
                ushort4(*reinterpret_cast<device const metal::packed_ushort4*>(kh + base0)));
            k1[u] = m5_bf16x4(
                ushort4(*reinterpret_cast<device const metal::packed_ushort4*>(kh + base1)));
            v0[u] = m5_bf16x4(
                ushort4(*reinterpret_cast<device const metal::packed_ushort4*>(vh + base0)));
            v1[u] = m5_bf16x4(
                ushort4(*reinterpret_cast<device const metal::packed_ushort4*>(vh + base1)));
        }

        for (uint g = 0; g < kHeadGroup; ++g) {
            float score[kUnroll];
            float best = max_s[g];
            for (uint u = 0; u < kUnroll; ++u) {
                score[u] = metal::simd_sum(metal::dot(q0[g], k0[u]) + metal::dot(q1[g], k1[u]));
                if (valid[u]) {
                    best = metal::max(best, score[u]);
                }
            }
            const float keep = max_s[g] == -FLT_MAX ? 0.0f : metal::precise::exp(max_s[g] - best);
            float d = denom[g] * keep;
            float4 a0 = acc0[g] * keep;
            float4 a1 = acc1[g] * keep;
            for (uint u = 0; u < kUnroll; ++u) {
                if (valid[u]) {
                    const float w = metal::precise::exp(score[u] - best);
                    d += w;
                    a0 += w * v0[u];
                    a1 += w * v1[u];
                }
            }
            max_s[g] = best;
            denom[g] = d;
            acc0[g] = a0;
            acc1[g] = a1;
        }
    }

    threadgroup float tops[kM5SimdGroups][kHeadGroup];
    threadgroup float denoms[kM5SimdGroups][kHeadGroup];
    threadgroup float4 sums[kM5SimdGroups][kHeadGroup][32];

    for (uint g = 0; g < kHeadGroup; ++g) {
        if (lane == 0) {
            tops[simdgroup][g] = max_s[g];
            denoms[simdgroup][g] = denom[g];
        }
        sums[simdgroup][g][lane] = acc0[g];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    float best = -FLT_MAX;
    float total_d = 0.0f;
    device float* dst = nullptr;
    if (simdgroup < kHeadGroup) {
        const uint g = simdgroup;
        for (uint s = 0; s < kM5SimdGroups; ++s) {
            if (denoms[s][g] > 0.0f) {
                best = metal::max(best, tops[s][g]);
            }
        }
        float4 mixed0(0.0f);
        if (best > -FLT_MAX) {
            for (uint s = 0; s < kM5SimdGroups; ++s) {
                if (denoms[s][g] > 0.0f) {
                    const float factor = metal::precise::exp(tops[s][g] - best);
                    total_d += denoms[s][g] * factor;
                    mixed0 += sums[s][g][lane] * factor;
                }
            }
        }
        const uint h = hg * kHeadGroup + g;
        dst = partials + (ulong(h) * p.chunks + chunk) * kStride;
        *reinterpret_cast<device float4*>(dst + base0) = mixed0;
        if (lane == 0) {
            dst[kDim] = best;
            dst[kDim + 1u] = total_d;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint g = 0; g < kHeadGroup; ++g) {
        sums[simdgroup][g][lane] = acc1[g];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (simdgroup < kHeadGroup) {
        const uint g = simdgroup;
        float4 mixed1(0.0f);
        if (best > -FLT_MAX) {
            for (uint s = 0; s < kM5SimdGroups; ++s) {
                if (denoms[s][g] > 0.0f) {
                    const float factor = metal::precise::exp(tops[s][g] - best);
                    mixed1 += sums[s][g][lane] * factor;
                }
            }
        }
        *reinterpret_cast<device float4*>(dst + base1) = mixed1;
    }
}

// Merges chunk partials written by mistral5_sparse_mqa_split.
// Grid: p.heads threadgroups of 32 threads (one SIMD group per query head).
kernel void mistral5_sparse_mqa_merge(device const float* partials [[buffer(0)]],
                                      device float* out [[buffer(1)]],
                                      constant Mistral5AttnMergeParams& p [[buffer(2)]],
                                      uint h [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kDim = MACINFER_MISTRAL5_SPLIT_DIM;
    constexpr uint kStride = MACINFER_MISTRAL5_SPLIT_STRIDE;

    if (h >= p.heads) {
        return;
    }
    const uint base0 = lane * 4u;
    const uint base1 = 128u + lane * 4u;
    device const float* head = partials + ulong(h) * p.chunks * kStride;

    float best = -FLT_MAX;
    for (uint c = 0; c < p.chunks; ++c) {
        device const float* part = head + ulong(c) * kStride;
        if (part[kDim + 1u] > 0.0f) {
            best = metal::max(best, part[kDim]);
        }
    }
    float total_d = 0.0f;
    float4 mixed0(0.0f);
    float4 mixed1(0.0f);
    if (best > -FLT_MAX) {
        for (uint c = 0; c < p.chunks; ++c) {
            device const float* part = head + ulong(c) * kStride;
            if (part[kDim + 1u] > 0.0f) {
                const float factor = metal::precise::exp(part[kDim] - best);
                total_d += part[kDim + 1u] * factor;
                mixed0 += *reinterpret_cast<device const float4*>(part + base0) * factor;
                mixed1 += *reinterpret_cast<device const float4*>(part + base1) * factor;
            }
        }
    }
    device float* dst = out + ulong(h) * kDim;
    const float inv = total_d > 0.0f ? (1.0f / total_d) : 0.0f;
    *reinterpret_cast<device float4*>(dst + base0) = mixed0 * inv;
    *reinterpret_cast<device float4*>(dst + base1) = mixed1 * inv;
}
