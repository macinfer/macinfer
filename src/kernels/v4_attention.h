// The attention family of DeepSeek-V4 for decode: the compressor's state and entries, the
// Lightning Indexer's scores and its top-k choice, and the attention over the window and
// the compressed entries with the sink. Design doc: Kernels, "V4 attention extras";
// milestone 9. engine.metal includes this file. The CPU reference is src/model/deepseek_v4
// (compressor.hpp, indexer.hpp, attention.hpp).
//
// A decode pass holds one token, so the host knows where each chunk ends: it encodes
// compressor_emit only for the token that completes a chunk. The other steps of an entry
// (RMS norm, RoPE, FP8 or FP4 round trip) reuse rms_norm, rope_pairs, hadamard and
// round_trip.
//
// The window ring and the compressed entries hold bfloat16, the format of the reference's
// cache (ADR-082). The steps above build a row in a float32 scratch row, and v4_store_bf16
// converts it into the cache. The FP8 and FP4 round trips give values that bfloat16 holds
// exactly, so only the RoPE values of a row round. The readers convert to float32, and all
// arithmetic stays float32.
#pragma once

#include "common.h"

constant constexpr uint kTopKThreads = 1024;
constant constexpr uint kAttentionThreads = 256;
constant constexpr uint kAttentionKeysPerStep = 64;
// The top bit of a key's row index marks a compressed entry, not a row of the window ring.
constant constexpr uint kAttentionEntryBit = 0x80000000u;
// Keys whose values one thread loads before it adds them up.
constant constexpr uint kAttentionLoadsAhead = 8;

// A finished row into a bfloat16 cache row, one thread per value. The conversion rounds to
// the nearest bfloat16 value, ties to even.
kernel void v4_store_bf16(device const float* x [[buffer(0)]],
                          device bfloat* out [[buffer(1)]],
                          constant CountParams& p [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = bfloat(x[i]);
    }
}

// The same rounding in place, for rows that stay float32: the kv rows of a prompt pass, which
// its attention reads before v4_ring_store copies them into the ring.
kernel void v4_round_bf16(device float* x [[buffer(0)]],
                          constant CountParams& p [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        x[i] = float(bfloat(x[i]));
    }
}

// One token into the state, one thread per value: the candidate and its score plus the
// learned score of its place in the chunk ("ape").
kernel void compressor_update(device const float* kv [[buffer(0)]],
                              device const float* score [[buffer(1)]],
                              device const float* ape [[buffer(2)]],
                              device float* state_kv [[buffer(3)]],
                              device float* state_score [[buffer(4)]],
                              constant CompressorUpdateParams& p [[buffer(5)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= p.width) {
        return;
    }
    state_kv[ulong(p.row) * p.width + i] = kv[i];
    state_score[ulong(p.row) * p.width + i] = score[i] + ape[ulong(p.slot) * p.width + i];
}

// The entry of a completed chunk, one thread per value c: the softmax over the rows of
// value c, then the weighted sum of the candidates, in the CPU's order. With overlap, the
// thread then moves values c and dim + c of the open chunk's rows down, so the open chunk
// becomes the previous chunk of the next one. Every thread moves only its own values.
kernel void compressor_emit(device float* state_kv [[buffer(0)]],
                            device float* state_score [[buffer(1)]],
                            device float* entry [[buffer(2)]],
                            constant CompressorEmitParams& p [[buffer(3)]],
                            uint c [[thread_position_in_grid]]) {
    if (c >= p.dim) {
        return;
    }
    const auto index = [&](uint r) {
        return ulong(r) * p.width + ((p.overlap != 0 && r >= p.ratio) ? p.dim : 0) + c;
    };
    float best = -INFINITY;
    for (uint r = 0; r < p.rows; ++r) {
        best = metal::max(best, state_score[index(r)]);
    }
    float sum = 0.0f;
    for (uint r = 0; r < p.rows; ++r) {
        sum += metal::precise::exp(state_score[index(r)] - best);
    }
    float value = 0.0f;
    for (uint r = 0; r < p.rows; ++r) {
        const float weight = metal::precise::exp(state_score[index(r)] - best);
        value += state_kv[index(r)] * (weight / sum);
    }
    entry[c] = value;
    if (p.overlap != 0) {
        for (uint r = 0; r < p.ratio; ++r) {
            const ulong to = ulong(r) * p.width + c;
            const ulong from = ulong(p.ratio + r) * p.width + c;
            state_kv[to] = state_kv[from];
            state_kv[to + p.dim] = state_kv[from + p.dim];
            state_score[to] = state_score[from];
            state_score[to + p.dim] = state_score[from + p.dim];
        }
    }
}

// The indexer's scores, one SIMD group per key. Lane l holds values 4l to 4l + 3 of the
// key and of each head's query. The heads add up in the order h = 0, 1, ..., as on the CPU.
kernel void indexer_scores(device const float* q [[buffer(0)]],
                           device const bfloat* keys [[buffer(1)]],
                           device const float* head_weights [[buffer(2)]],
                           device float* scores [[buffer(3)]],
                           constant IndexerScoresParams& p [[buffer(4)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint e = group * 8 + simdgroup;
    if (e >= p.entries) {
        return;
    }
    const float4 key =
        float4(reinterpret_cast<device const bfloat4*>(keys + ulong(e) * p.dim)[lane]);
    device const float4* qh = reinterpret_cast<device const float4*>(q);
    float score = 0.0f;
    for (uint h = 0; h < p.heads; ++h) {
        const float dot = metal::simd_sum(metal::dot(qh[h * p.dim / 4 + lane], key));
        score += metal::max(dot, 0.0f) * (head_weights[h] * p.weight_scale);
    }
    if (lane == 0) {
        scores[e] = score;
    }
}

// A float's order as an unsigned key: negative values reversed below the positive ones.
// -0 becomes +0 first, because the CPU sorts them as equal.
inline uint order_key(float f) {
    uint bits = as_type<uint>(f);
    if ((bits & 0x7FFFFFFFu) == 0) {
        bits = 0;
    }
    return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

// The exclusive prefix sum of one flag per thread over a threadgroup of kTopKThreads, and
// the total. partial holds kTopKThreads / 32 values.
inline uint threadgroup_prefix(uint flag, uint simdgroup, uint lane,
                               threadgroup uint* partial, thread uint& total) {
    const uint inside = metal::simd_prefix_exclusive_sum(flag);
    if (lane == 31) {
        partial[simdgroup] = inside + flag;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint before = 0;
    total = 0;
    for (uint g = 0; g < kTopKThreads / 32; ++g) {
        before += g < simdgroup ? partial[g] : 0;
        total += partial[g];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return before + inside;
}

// The k largest of count scores, in one threadgroup: a radix select finds the key of the
// k-th largest, 8 bits at a time from the top, with a histogram of the keys that share the
// bits found so far. Then one pass in index order writes the indexes of the larger keys and
// of the first equal keys that fill k, so equal scores go to the lower index, as on the CPU.
// top_k and top_k_pass (v4_prompt.h) declare the threadgroup arrays and call it.
inline void select_top_k(device const float* scores, uint count, uint k, device int* chosen,
                         uint tid, uint simdgroup, uint lane,
                         threadgroup metal::atomic_uint* histogram, threadgroup uint* found,
                         threadgroup uint* partial) {
    if (count <= k) {
        for (uint i = tid; i < count; i += kTopKThreads) {
            chosen[i] = int(i);
        }
        return;
    }
    uint prefix = 0;
    uint mask = 0;
    uint need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint b = tid; b < 256; b += kTopKThreads) {
            metal::atomic_store_explicit(&histogram[b], 0, metal::memory_order_relaxed);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint i = tid; i < count; i += kTopKThreads) {
            const uint key = order_key(scores[i]);
            if ((key & mask) == prefix) {
                metal::atomic_fetch_add_explicit(&histogram[(key >> uint(shift)) & 0xFFu], 1,
                                          metal::memory_order_relaxed);
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint above = 0;
            uint bin = 255;
            for (;; --bin) {
                const uint here =
                    metal::atomic_load_explicit(&histogram[bin], metal::memory_order_relaxed);
                if (above + here >= need || bin == 0) {
                    break;
                }
                above += here;
            }
            found[0] = prefix | (bin << uint(shift));
            found[1] = need - above;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        prefix = found[0];
        need = found[1];
        mask |= 0xFFu << uint(shift);
    }
    // prefix is now the k-th largest key, and need the number of keys equal to it to take.
    uint written = 0;
    uint equal_seen = 0;
    for (uint start = 0; start < count; start += kTopKThreads) {
        const uint i = start + tid;
        const uint key = i < count ? order_key(scores[i]) : 0;
        const uint larger = i < count && key > prefix ? 1 : 0;
        const uint equal = i < count && key == prefix ? 1 : 0;
        uint equal_total = 0;
        const uint equal_rank = equal_seen + threadgroup_prefix(equal, simdgroup, lane, partial,
                                                                 equal_total);
        const uint take = larger | (equal != 0 && equal_rank < need ? 1 : 0);
        uint take_total = 0;
        const uint slot = written + threadgroup_prefix(take, simdgroup, lane, partial, take_total);
        if (take != 0) {
            chosen[slot] = int(i);
        }
        written += take_total;
        equal_seen += equal_total;
    }
}

kernel void top_k(device const float* scores [[buffer(0)]],
                  device int* chosen [[buffer(1)]],
                  constant TopKParams& p [[buffer(2)]],
                  uint tid [[thread_index_in_threadgroup]],
                  uint simdgroup [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup metal::atomic_uint histogram[256];
    threadgroup uint found[2]; // the key bits found so far, and how many equal keys to take
    threadgroup uint partial[kTopKThreads / 32];
    select_top_k(scores, p.count, p.k, chosen, tid, simdgroup, lane, histogram, found, partial);
}

// Decode attention, one threadgroup per query head. The keys go in steps of 64 with an
// online softmax that starts at the sink: m = sink, l = 1, o = 0. Each step computes its
// scores (SIMD group g takes keys g, g + 8, ...), raises m to the step's largest score,
// scales l and o by exp(old m - new m), and adds the step's weights. Thread t keeps values
// t and t + 256 of o. The keys are both keys and values (multi-query attention with one kv
// head). The result differs from the CPU's single softmax by float32 rounding.
//
// Each step keeps its keys' rows and weights in threadgroup memory: the thread of key j
// computes its weight once, and the sum over the keys reads it from there. Before, every
// thread computed all 64 weights of a step and looked up each row again, a dependent device
// read of `chosen` inside the sum. The values and the order of every sum stay the same, so
// the bits stay those of the prompt pass's kernel (v4_prompt.h).
kernel void v4_attention(device const float* q [[buffer(0)]],
                         device const bfloat* ring [[buffer(1)]],
                         device const bfloat* entries [[buffer(2)]],
                         device const int* chosen [[buffer(3)]],
                         device const float* sink [[buffer(4)]],
                         device float* out [[buffer(5)]],
                         constant V4AttentionParams& p [[buffer(6)]],
                         uint head [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint simdgroup [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint heads = MACINFER_CONST_OR(kV4FcAttnHeads, p.heads);
    const uint dim = MACINFER_CONST_OR(kV4FcHeadDim, p.dim);
    const uint window = MACINFER_CONST_OR(kV4FcWindow, p.window);
    const bool use_chosen = MACINFER_CONST_OR(kV4FcUseChosen, p.use_chosen != 0);
    if (head >= heads) {
        return;
    }
    const uint first = p.position + 1 > window ? p.position + 1 - window : 0;
    const uint window_keys = p.position + 1 - first;
    const uint total = window_keys + p.compressed;
    device const float* qh = q + ulong(head) * dim;
    // A key's row: in the window ring, or among the compressed entries (the top bit set).
    const auto key_row_index = [&](uint j) -> uint {
        if (j < window_keys) {
            return (first + j) % window;
        }
        const uint entry = use_chosen ? uint(chosen[j - window_keys]) : j - window_keys;
        return entry | kAttentionEntryBit;
    };
    const auto row = [&](uint index) -> device const bfloat* {
        return (index & kAttentionEntryBit) != 0
                   ? entries + ulong(index & ~kAttentionEntryBit) * dim
                   : ring + ulong(index) * dim;
    };

    threadgroup float step_scores[kAttentionKeysPerStep];
    threadgroup float step_weights[kAttentionKeysPerStep];
    threadgroup uint step_rows[kAttentionKeysPerStep];
    float m = sink[head];
    float l = 1.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    for (uint start = 0; start < total; start += kAttentionKeysPerStep) {
        const uint count = metal::min(kAttentionKeysPerStep, total - start);
        for (uint j = simdgroup; j < count; j += kAttentionThreads / 32) {
            const uint index = key_row_index(start + j);
            // Lane l reads values 4l to 4l + 3 of every 128 as one bfloat4 (ADR-082), and adds
            // them in the order of v4_attention_pass.
            device const bfloat* k = row(index);
            float dot = 0.0f;
            for (uint d = 4 * lane; d < dim; d += 128) {
                const float4 kv = float4(*(device const bfloat4*)(k + d));
                const float4 qv = *(device const float4*)(qh + d);
                dot += qv.x * kv.x;
                dot += qv.y * kv.y;
                dot += qv.z * kv.z;
                dot += qv.w * kv.w;
            }
            dot = metal::simd_sum(dot);
            if (lane == 0) {
                step_scores[j] = dot * p.softmax_scale;
                step_rows[j] = index;
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        float best = m;
        for (uint j = 0; j < count; ++j) {
            best = metal::max(best, step_scores[j]);
        }
        if (tid < count) {
            step_weights[tid] = metal::precise::exp(step_scores[tid] - best);
        }
        const float factor = metal::precise::exp(m - best);
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        l *= factor;
        o0 *= factor;
        o1 *= factor;
        // The values of 8 keys load first, then add up in key order: the loads wait for
        // memory together instead of one after the other. Thread i takes values 2i and 2i + 1
        // as one bfloat2 (ADR-082). Each value adds its keys in the same order as before.
        const bool has0 = 2 * tid < dim;
        const bool has1 = has0;
        uint j = 0;
        for (; j + kAttentionLoadsAhead <= count; j += kAttentionLoadsAhead) {
            float a[kAttentionLoadsAhead];
            float b[kAttentionLoadsAhead];
            for (uint u = 0; u < kAttentionLoadsAhead; ++u) {
                const float2 v = has0 ? float2(*(device const bfloat2*)(row(step_rows[j + u]) +
                                                                       2 * tid))
                                      : float2(0.0f);
                a[u] = v.x;
                b[u] = v.y;
            }
            for (uint u = 0; u < kAttentionLoadsAhead; ++u) {
                const float weight = step_weights[j + u];
                l += weight;
                if (has0) {
                    o0 += weight * a[u];
                }
                if (has1) {
                    o1 += weight * b[u];
                }
            }
        }
        for (; j < count; ++j) {
            const float weight = step_weights[j];
            l += weight;
            if (has0) {
                const float2 v = float2(*(device const bfloat2*)(row(step_rows[j]) + 2 * tid));
                o0 += weight * v.x;
                o1 += weight * v.y;
            }
        }
        m = best;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    device float* oh = out + ulong(head) * dim;
    if (2 * tid < dim) {
        oh[2 * tid] = o0 / l;
        oh[2 * tid + 1] = o1 / l;
    }
}
