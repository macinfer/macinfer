// The attention steps of DeepSeek-V4 for prompt passes: the compressors, the Lightning
// Indexer, the attention, and the sum of the routed experts (design doc: Kernels; ADR-053).
// engine.metal includes this file after v4_attention.h, whose decode kernels these extend
// from one token to the `tokens` tokens of a pass. The CPU reference is src/model/deepseek_v4
// (compressor.hpp, indexer.hpp, attention.hpp, moe.hpp), which runs passes of any size.
#pragma once

#include "common.h"

// ----- Compressor -----------------------------------------------------------------------
//
// Token by token, the compressor writes each token into its state and, when a token ends a
// chunk, makes the chunk's entry from the state (compressor_update, compressor_emit). A pass
// knows all its tokens at once, so compressor_pass_emit makes the entries of every chunk that
// the pass completes in parallel. Each row of a chunk is a position. Its candidate and score
// come from the pass if the position is in the pass, and else from the state that the pass
// starts with:
//
//   - the rows of the chunk that is open when the pass starts: rows (overlap ? ratio : 0) +
//     slot, as compressor_update wrote them;
//   - with overlap, the chunk before it: rows 0 to ratio - 1, where compressor_emit moved
//     them. Before chunk 0 these rows hold candidates 0 with scores -infinity, the state's
//     first values, which take no weight in the softmax.
//
// compressor_pass_state then writes the state that the tokens of the pass one by one leave:
// the open chunk's rows, and with overlap the last completed chunk in rows 0 to ratio - 1. A
// row that keeps an old value on the CPU keeps an old value here too. The next emit never
// reads such a row, because each token writes its row before its chunk ends.

// One thread per value c of one completed chunk. The softmax and the weighted sum run over the
// rows in the order of compressor_emit, so an entry is the same bits as token by token. Row j
// of `entries` is chunk first_chunk + j: a float32 scratch row that the runner finishes and
// then converts into the bfloat16 cache (ADR-082).
kernel void compressor_pass_emit(device const float* kv [[buffer(0)]],
                                 device const float* score [[buffer(1)]],
                                 device const float* ape [[buffer(2)]],
                                 device const float* state_kv [[buffer(3)]],
                                 device const float* state_score [[buffer(4)]],
                                 device float* entries [[buffer(5)]],
                                 constant CompressorPassParams& p [[buffer(6)]],
                                 uint i [[thread_position_in_grid]]) {
    const uint j = i / p.dim;
    if (j >= p.chunks) {
        return;
    }
    const uint c = i % p.dim;
    const int ratio = int(p.ratio);
    const int start = int(p.start);
    const int chunk = int(p.first_chunk + j);
    const int open = start / ratio; // the chunk that is open when the pass starts
    // Row r of the chunk is position first + r: with overlap, rows below ratio are the
    // previous chunk.
    const int first = (chunk - (p.overlap != 0 ? 1 : 0)) * ratio;
    const auto value_index = [&](uint r) {
        return ((p.overlap != 0 && r >= p.ratio) ? p.dim : 0) + c;
    };
    const auto score_of = [&](uint r) {
        const int position = first + int(r);
        const uint v = value_index(r);
        if (position >= start) {
            const ulong t = ulong(position - start);
            return score[t * p.width + v] + ape[ulong(position % ratio) * p.width + v];
        }
        const int row = position >= open * ratio
                            ? (p.overlap != 0 ? ratio : 0) + (position - open * ratio)
                            : position - (open - 1) * ratio;
        return state_score[ulong(row) * p.width + v];
    };
    const auto kv_of = [&](uint r) {
        const int position = first + int(r);
        const uint v = value_index(r);
        if (position >= start) {
            return kv[ulong(position - start) * p.width + v];
        }
        const int row = position >= open * ratio
                            ? (p.overlap != 0 ? ratio : 0) + (position - open * ratio)
                            : position - (open - 1) * ratio;
        return state_kv[ulong(row) * p.width + v];
    };
    float best = -INFINITY;
    for (uint r = 0; r < p.rows; ++r) {
        best = metal::max(best, score_of(r));
    }
    float sum = 0.0f;
    for (uint r = 0; r < p.rows; ++r) {
        sum += metal::precise::exp(score_of(r) - best);
    }
    float value = 0.0f;
    for (uint r = 0; r < p.rows; ++r) {
        const float weight = metal::precise::exp(score_of(r) - best);
        value += kv_of(r) * (weight / sum);
    }
    entries[ulong(j) * p.dim + c] = value;
}

// One thread per slot r < ratio and value v < width, after compressor_pass_emit. The thread
// owns the open chunk's row of slot r and, with overlap, row r below it, so it can read the
// old open row before it writes either one.
kernel void compressor_pass_state(device const float* kv [[buffer(0)]],
                                  device const float* score [[buffer(1)]],
                                  device const float* ape [[buffer(2)]],
                                  device float* state_kv [[buffer(3)]],
                                  device float* state_score [[buffer(4)]],
                                  constant CompressorPassParams& p [[buffer(5)]],
                                  uint i [[thread_position_in_grid]]) {
    const uint r = i / p.width;
    if (r >= p.ratio) {
        return;
    }
    const uint v = i % p.width;
    const int ratio = int(p.ratio);
    const int start = int(p.start);
    const int end = start + int(p.tokens);
    const int open = start / ratio;
    const int open_after = end / ratio; // the chunk that is open when the pass ends
    const ulong open_row = (ulong(p.overlap != 0 ? p.ratio : 0) + r) * p.width + v;
    const float old_kv = state_kv[open_row];
    const float old_score = state_score[open_row];
    const auto from_pass = [&](int position, thread float& k, thread float& s) {
        const ulong t = ulong(position - start);
        k = kv[t * p.width + v];
        s = score[t * p.width + v] + ape[ulong(position % ratio) * p.width + v];
    };
    if (p.overlap != 0 && open_after > open) {
        // The last completed chunk moves to rows 0 to ratio - 1. A position before the pass
        // belongs to the chunk that was open, whose row the thread read above.
        const int position = (open_after - 1) * ratio + int(r);
        float k = old_kv;
        float s = old_score;
        if (position >= start) {
            from_pass(position, k, s);
        }
        state_kv[ulong(r) * p.width + v] = k;
        state_score[ulong(r) * p.width + v] = s;
    }
    const int position = open_after * ratio + int(r);
    if (position >= start && position < end) {
        float k = 0.0f;
        float s = 0.0f;
        from_pass(position, k, s);
        state_kv[open_row] = k;
        state_score[open_row] = s;
    }
}

// ----- Lightning Indexer ----------------------------------------------------------------
//
// indexer_scores and top_k of decode, with one more grid dimension for the token. Token t
// sees the first (start + t + 1) / ratio entries, because a chunk's entry exists once its
// last position is in the past. The pass's own chunks count too: the compressor of the pass
// made their entries before the indexer runs.

// One SIMD group per entry e of token t (the grid's y), as indexer_scores: the heads add up
// in the order h = 0, 1, ..., so each score is the same bits as token by token.
kernel void indexer_pass_scores(device const float* q [[buffer(0)]],
                                device const bfloat* keys [[buffer(1)]],
                                device const float* head_weights [[buffer(2)]],
                                device float* scores [[buffer(3)]],
                                constant IndexerPassParams& p [[buffer(4)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint simdgroup [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint t = group.y;
    const uint e = group.x * 8 + simdgroup;
    if (t >= p.tokens || e >= (p.start + t + 1) / p.ratio) {
        return;
    }
    const float4 key =
        float4(reinterpret_cast<device const bfloat4*>(keys + ulong(e) * p.dim)[lane]);
    device const float4* qh = reinterpret_cast<device const float4*>(q + ulong(t) * p.heads * p.dim);
    device const float* w = head_weights + ulong(t) * p.heads;
    float score = 0.0f;
    for (uint h = 0; h < p.heads; ++h) {
        const float dot = metal::simd_sum(metal::dot(qh[h * p.dim / 4 + lane], key));
        score += metal::max(dot, 0.0f) * (w[h] * p.weight_scale);
    }
    if (lane == 0) {
        scores[ulong(t) * p.stride + e] = score;
    }
}

// One threadgroup of kTopKThreads per token: the k largest of the token's visible scores,
// as top_k picks them.
kernel void top_k_pass(device const float* scores [[buffer(0)]],
                       device int* chosen [[buffer(1)]],
                       constant IndexerPassParams& p [[buffer(2)]],
                       uint t [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint simdgroup [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup metal::atomic_uint histogram[256];
    threadgroup uint found[2];
    threadgroup uint partial[kTopKThreads / 32];
    if (t >= p.tokens) {
        return;
    }
    select_top_k(scores + ulong(t) * p.stride, (p.start + t + 1) / p.ratio, p.k,
                 chosen + ulong(t) * p.k, tid, simdgroup, lane, histogram, found, partial);
}

// ----- Attention ------------------------------------------------------------------------

// The keys of a token are the same for all its heads (multi-query attention with one kv head),
// so one threadgroup takes up to 64 heads of one token. Each SIMD group computes
// kPassHeadsPerSimdgroup heads, so each key value that it reads from threadgroup memory feeds
// one product of each head. The threads load each key into threadgroup memory once for all
// heads. v4_attention of decode reads every key again for each head, which is fine for one
// token but not for thousands.
constant constexpr uint kPassHeadsPerSimdgroup = 2;
constant constexpr uint kPassSimdgroups = 32;
constant constexpr uint kPassHeadsPerGroup = kPassHeadsPerSimdgroup * kPassSimdgroups;
constant constexpr uint kPassKeysPerTile = 8;       // keys in threadgroup memory at a time
constant constexpr uint kPassMaxValuesPerLane = 16; // head_dim / 32, at most 512 / 32

// v4_attention for each token of a pass. The grid's x picks a group of heads, its y the token.
// SIMD group g takes heads g and g + kPassSimdgroups of the group. Lane l holds the values
// 4l to 4l + 3 of every 128 of each head's q and output (ADR-082), the values that
// v4_attention's lane l adds in the same order. The steps of 64 keys, the online softmax and the order of every sum are those of
// v4_attention, so each token gets the same bits as token by token. Each step reads its keys
// twice, once for the scores and once for the weighted sum, kPassKeysPerTile keys at a time.
kernel void v4_attention_pass(device const float* q [[buffer(0)]],
                              device const bfloat* ring [[buffer(1)]],
                              device const float* pass_kv [[buffer(2)]],
                              device const bfloat* entries [[buffer(3)]],
                              device const int* chosen [[buffer(4)]],
                              device const float* sink [[buffer(5)]],
                              device float* out [[buffer(6)]],
                              constant V4AttentionPassParams& p [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 group_size [[threads_per_threadgroup]],
                              uint simdgroup [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint hs = kPassHeadsPerSimdgroup;
    const uint t = group.y;
    if (t >= p.tokens) {
        return; // the whole threadgroup returns
    }
    uint head[hs];
    const uint heads = MACINFER_CONST_OR(kV4FcAttnHeads, p.heads);
    const uint dim = MACINFER_CONST_OR(kV4FcHeadDim, p.dim);
    const uint window = MACINFER_CONST_OR(kV4FcWindow, p.window);
    const uint topk = MACINFER_CONST_OR(kV4FcIndexTopk, p.topk);
    const uint ratio = MACINFER_CONST_OR(kV4FcCompressRatio, p.ratio);
    const bool use_chosen = MACINFER_CONST_OR(kV4FcUseChosen, p.use_chosen != 0);
    bool active[hs];
    for (uint h = 0; h < hs; ++h) {
        head[h] = group.x * kPassHeadsPerGroup + h * kPassSimdgroups + simdgroup;
        active[h] = head[h] < heads; // the other SIMD groups only help to load keys
    }
    const uint position = p.start + p.first + t;
    const uint first_key = position + 1 > window ? position + 1 - window : 0;
    const uint window_keys = position + 1 - first_key;
    uint compressed = 0;
    if (ratio != 0) {
        compressed = (position + 1) / ratio;
        if (use_chosen) {
            compressed = metal::min(compressed, topk);
        }
    }
    const uint total = window_keys + compressed;
    device const int* token_chosen = chosen + ulong(t) * topk;
    const uint per_lane = dim / 32;
    // Value i of this lane: values 4 * lane to 4 * lane + 3 of every 128, as v4_attention reads
    // them with one bfloat4.
    const auto lane_value = [&](uint i) { return (i / 4) * 128 + 4 * lane + i % 4; };
    float qv[hs][kPassMaxValuesPerLane];
    float o[hs][kPassMaxValuesPerLane];
    for (uint h = 0; h < hs; ++h) {
        device const float* qh = q + (ulong(t) * heads + (active[h] ? head[h] : 0)) * dim;
        for (uint i = 0; i < kPassMaxValuesPerLane; ++i) {
            qv[h][i] = i < per_lane ? qh[lane_value(i)] : 0.0f;
            o[h][i] = 0.0f;
        }
    }
    // float4 storage, so that the loader's 16-byte stores are aligned.
    threadgroup float4 tile4[kPassKeysPerTile * 512 / 4];
    threadgroup float* tile = reinterpret_cast<threadgroup float*>(tile4);
    threadgroup float step_scores[kPassHeadsPerGroup * kAttentionKeysPerStep];
    const auto scores = [&](uint h) {
        return step_scores + (h * kPassSimdgroups + simdgroup) * kAttentionKeysPerStep;
    };
    // Keys from..from + n - 1 into the tile, 4 values per thread. A key's row is a kv row of the
    // pass (float32, rounded to bfloat16 values already), or a row of the bfloat16 ring or
    // entries (ADR-082). A row has dim / 4 groups of 4, at least 32, so the threads of a SIMD
    // group share one row and take the same branch.
    const auto load_tile = [&](uint from, uint n) {
        const uint quads = dim / 4;
        for (uint i = tid; i < n * quads; i += group_size.x) {
            const uint row = i / quads;
            const uint d = (i % quads) * 4;
            const uint j = from + row;
            float4 v;
            if (j < window_keys) {
                const uint at = first_key + j;
                v = at >= p.start
                        ? *(device const float4*)(pass_kv + ulong(at - p.start) * dim + d)
                        : float4(*(device const bfloat4*)(ring + ulong(at % window) * dim + d));
            } else {
                const uint entry = use_chosen ? uint(token_chosen[j - window_keys])
                                              : j - window_keys;
                v = float4(*(device const bfloat4*)(entries + ulong(entry) * dim + d));
            }
            *(threadgroup float4*)(tile + row * dim + d) = v;
        }
    };

    float m[hs];
    float l[hs];
    for (uint h = 0; h < hs; ++h) {
        m[h] = active[h] ? sink[head[h]] : 0.0f;
        l[h] = 1.0f;
    }
    for (uint start = 0; start < total; start += kAttentionKeysPerStep) {
        const uint count = metal::min(kAttentionKeysPerStep, total - start);
        for (uint sub = 0; sub < count; sub += kPassKeysPerTile) {
            const uint n = metal::min(kPassKeysPerTile, count - sub);
            load_tile(start + sub, n);
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint j = 0; j < n; ++j) {
                float dot[hs];
                for (uint h = 0; h < hs; ++h) {
                    dot[h] = 0.0f;
                }
                for (uint i = 0; i < kPassMaxValuesPerLane; ++i) {
                    if (i < per_lane) {
                        const float k = tile[j * dim + lane_value(i)];
                        for (uint h = 0; h < hs; ++h) {
                            dot[h] += qv[h][i] * k;
                        }
                    }
                }
                for (uint h = 0; h < hs; ++h) {
                    const float d = metal::simd_sum(dot[h]);
                    if (active[h] && lane == 0) {
                        scores(h)[sub + j] = d * p.softmax_scale;
                    }
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        float best[hs];
        for (uint h = 0; h < hs; ++h) {
            best[h] = m[h];
            if (active[h]) {
                for (uint j = 0; j < count; ++j) {
                    best[h] = metal::max(best[h], scores(h)[j]);
                }
            }
            const float factor = metal::precise::exp(m[h] - best[h]);
            l[h] *= factor;
            for (uint i = 0; i < kPassMaxValuesPerLane; ++i) {
                o[h][i] *= factor;
            }
        }
        for (uint sub = 0; sub < count; sub += kPassKeysPerTile) {
            const uint n = metal::min(kPassKeysPerTile, count - sub);
            load_tile(start + sub, n);
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint j = 0; j < n; ++j) {
                float weight[hs];
                for (uint h = 0; h < hs; ++h) {
                    weight[h] = active[h] ? metal::precise::exp(scores(h)[sub + j] - best[h]) : 0.0f;
                    l[h] += weight[h];
                }
                for (uint i = 0; i < kPassMaxValuesPerLane; ++i) {
                    if (i < per_lane) {
                        const float k = tile[j * dim + lane_value(i)];
                        for (uint h = 0; h < hs; ++h) {
                            o[h][i] += weight[h] * k;
                        }
                    }
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        for (uint h = 0; h < hs; ++h) {
            m[h] = best[h];
        }
    }
    for (uint h = 0; h < hs; ++h) {
        if (active[h]) {
            device float* oh = out + (ulong(t) * heads + head[h]) * dim;
            for (uint i = 0; i < kPassMaxValuesPerLane; ++i) {
                if (i < per_lane) {
                    oh[lane_value(i)] = o[h][i] / l[h];
                }
            }
        }
    }
}

// After the attention of a pass: the kv rows of its last `window` tokens into the ring, one
// thread per value. The attention read the ring's old rows first, so this runs after it. The
// pass's rows hold bfloat16 values already (v4_round_bf16), so the conversion is exact.
kernel void v4_ring_store(device const float* pass_kv [[buffer(0)]],
                          device bfloat* ring [[buffer(1)]],
                          constant V4RingStoreParams& p [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    const uint dim = MACINFER_CONST_OR(kV4FcHeadDim, p.dim);
    const uint window = MACINFER_CONST_OR(kV4FcWindow, p.window);
    const uint kept = metal::min(p.tokens, window);
    const uint j = i / dim;
    if (j >= kept) {
        return;
    }
    const uint t = p.tokens - kept + j;
    ring[ulong((p.start + t) % window) * dim + i % dim] =
        bfloat(pass_kv[ulong(t) * dim + i % dim]);
}

// ----- Experts ---------------------------------------------------------------------------

// The routed experts of a pass run in chunks of consecutive groups, and each chunk adds its
// outputs into a running sum per token, one thread per value: choice r of token t has the
// grouped row rows[t * k + r], and the chunk holds rows first .. first + rows - 1 in down.
// The groups are in order of expert id, so a token's choices in earlier chunks have lower ids,
// and its choices in this chunk add in the order of their ids. The chunks run one after the
// other, so every sum adds in the order of v4_expert_sum, and the same bits come out once the
// layer end adds the shared expert. A token's first chunk writes its sum instead of adding to
// the old value.
kernel void v4_expert_accumulate(device const int* ids [[buffer(0)]],
                                 device const uint* rows [[buffer(1)]],
                                 device const float* down [[buffer(2)]],
                                 device float* sum [[buffer(3)]],
                                 constant V4ExpertAccumulateParams& p [[buffer(4)]],
                                 uint i [[thread_position_in_grid]]) {
    const uint t = i / p.hidden;
    if (t >= p.tokens) {
        return;
    }
    const uint d = i % p.hidden;
    device const int* token_ids = ids + ulong(t) * p.k;
    device const uint* token_rows = rows + ulong(t) * p.k;
    uint order[kV4RouterMaxK];
    for (uint r = 0; r < p.k; ++r) {
        order[r] = r;
    }
    for (uint a = 1; a < p.k; ++a) {
        for (uint b = a; b > 0 && token_ids[order[b - 1]] > token_ids[order[b]]; --b) {
            const uint swap = order[b];
            order[b] = order[b - 1];
            order[b - 1] = swap;
        }
    }
    bool earlier = false;
    bool here = false;
    for (uint r = 0; r < p.k; ++r) {
        earlier = earlier || token_rows[r] < p.first;
        here = here || (token_rows[r] >= p.first && token_rows[r] < p.first + p.rows);
    }
    if (!here) {
        return;
    }
    float value = earlier ? sum[i] : 0.0f;
    for (uint r = 0; r < p.k; ++r) {
        const uint row = token_rows[order[r]];
        if (row >= p.first && row < p.first + p.rows) {
            value += down[ulong(row - p.first) * p.hidden + d];
        }
    }
    sum[i] = value;
}
