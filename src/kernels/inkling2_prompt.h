// The steps of Inkling-2-Mini's prompt passes outside the matrix products (design doc:
// Kernels, milestone 10, ADR-074). engine.metal includes this file after inkling2_ops.h and
// inkling2_attention.h, whose decode kernels these extend from one token to the `tokens`
// tokens of a pass. The CPU reference (src/model/inkling2) runs passes of any length.
//
// The kernels of a step that each token computes alone keep the decode kernel's order of
// operations. In the tests, the block mix, the length limits and the router give each token
// the same bits as token by token. The convolutions can differ in the last bit, because with
// fast math the compiler fuses the products of two kernels in other ways. The attention adds
// its keys in another order than decode. Both match decode to float32 rounding.
#pragma once

#include "inkling2_common.h"

constant constexpr uint kInkling2PassTokens = MACINFER_INKLING2_PASS_TOKENS;
constant constexpr uint kInkling2PassKeys = MACINFER_INKLING2_PASS_KEYS;
constant constexpr uint kInkling2MaxTaps = MACINFER_INKLING2_MAX_TAPS;

// ----- Copies -----------------------------------------------------------------------------

// out = half(x) for count values: the inputs of the half matrix products.
kernel void inkling2_to_half(device const float* x [[buffer(0)]],
                             device half* out [[buffer(1)]],
                             constant Inkling2CountParams& p [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = half(x[i]);
    }
}

// Rows between buffers whose rows lie at other distances, one thread per value: for example
// the two halves of a message gate's input side by side.
kernel void inkling2_copy_rows(device const float* src [[buffer(0)]],
                               device float* dst [[buffer(1)]],
                               constant Inkling2CopyRowsParams& p [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    const uint row = i / p.cols;
    if (row >= p.rows) {
        return;
    }
    const uint c = i % p.cols;
    dst[ulong(row) * p.dst_stride + c] = src[ulong(row) * p.src_stride + c];
}

// Row i of out is row index[i] of x, as half: the input rows of an expert group.
kernel void inkling2_gather_half(device const float* x [[buffer(0)]],
                                 device const uint* index [[buffer(1)]],
                                 device half* out [[buffer(2)]],
                                 constant Inkling2CopyRowsParams& p [[buffer(3)]],
                                 uint i [[thread_position_in_grid]]) {
    const uint row = i / p.cols;
    if (row >= p.rows) {
        return;
    }
    const uint c = i % p.cols;
    out[ulong(row) * p.dst_stride + c] = half(x[ulong(index[row]) * p.src_stride + c]);
}

// ----- Block residuals --------------------------------------------------------------------

// inkling2_block_mix for each token of a pass: one threadgroup per token (the grid's x) and
// query (its y). The steps and their order are those of inkling2_block_mix.
kernel void inkling2_block_mix_pass(device const float* blocks [[buffer(0)]],
                                    device const float* extra [[buffer(1)]],
                                    device const float* queries [[buffer(2)]],
                                    device float* out [[buffer(3)]],
                                    constant Inkling2BlockMixPassParams& p [[buffer(4)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint simdgroup [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint t = group.x;
    const uint q = group.y;
    if (t >= p.tokens || q >= p.queries) {
        return;
    }
    const uint count = p.blocks + p.has_extra;
    threadgroup float squares[kInkling2MaxSources][kInkling2SimdGroups];
    threadgroup float dots[kInkling2MaxSources][kInkling2SimdGroups];
    threadgroup float weights[kInkling2MaxSources];
    device const float* query = queries + ulong(q) * p.dim;
    device const float* token_blocks = blocks + ulong(t) * p.dim;
    device const float* token_extra = extra + ulong(t) * p.dim;
    for (uint s = 0; s < count; ++s) {
        device const float* source =
            s < p.blocks ? token_blocks + ulong(s) * p.block_stride : token_extra;
        float sq = 0.0f;
        float dot = 0.0f;
        for (uint i = tid; i < p.dim; i += kInkling2Threads) {
            const float v = source[i];
            sq += v * v;
            dot += query[i] * v;
        }
        sq = metal::simd_sum(sq);
        dot = metal::simd_sum(dot);
        if (lane == 0) {
            squares[s][simdgroup] = sq;
            dots[s][simdgroup] = dot;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid == 0) {
        const float scaling = 1.0f / metal::precise::sqrt(float(p.dim));
        float inverse[kInkling2MaxSources];
        float scores[kInkling2MaxSources];
        float top = -FLT_MAX;
        for (uint s = 0; s < count; ++s) {
            float sq = 0.0f;
            float dot = 0.0f;
            for (uint g = 0; g < kInkling2SimdGroups; ++g) {
                sq += squares[s][g];
                dot += dots[s][g];
            }
            inverse[s] = 1.0f / metal::precise::sqrt(sq / float(p.dim) + p.eps);
            scores[s] = dot * inverse[s] * scaling;
            top = metal::max(top, scores[s]);
        }
        float total = 0.0f;
        for (uint s = 0; s < count; ++s) {
            scores[s] = metal::precise::exp(scores[s] - top);
            total += scores[s];
        }
        for (uint s = 0; s < count; ++s) {
            weights[s] = scores[s] / total * inverse[s];
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    device float* dst = out + (ulong(q) * p.tokens + t) * p.dim;
    for (uint i = tid; i < p.dim; i += kInkling2Threads) {
        float sum = 0.0f;
        for (uint s = 0; s < count; ++s) {
            const float v = s < p.blocks ? token_blocks[ulong(s) * p.block_stride + i]
                                         : token_extra[i];
            sum += weights[s] * v;
        }
        dst[i] = sum;
    }
}

// ----- Convolutions -----------------------------------------------------------------------

// inkling2_short_conv and inkling2_dynamic_conv for the tokens of a pass, one thread per
// channel. The thread walks the tokens in order. Its history starts as the state's rows, and
// then it takes the pass's own inputs. So each token reads the inputs that it reads token by
// token, and the sums add in the same order. At the end, the history is the state that the
// tokens one by one leave, bit for bit.
kernel void inkling2_conv_pass(device float* x [[buffer(0)]],
                               device float* state [[buffer(1)]],
                               device const float* weight [[buffer(2)]],
                               device const float* token_taps [[buffer(3)]],
                               constant Inkling2ConvPassParams& p [[buffer(4)]],
                               uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) {
        return;
    }
    const uint history_rows = p.taps - 1;
    float history[kInkling2MaxTaps]; // row j: the input taps - 1 - j tokens back
    for (uint j = 0; j < history_rows; ++j) {
        history[j] = state[ulong(j) * p.channels + c];
    }
    const uint head = p.dynamic != 0 ? c / (p.channels / p.heads) : 0;
    for (uint t = 0; t < p.tokens; ++t) {
        device float* xt = x + ulong(t) * p.channels;
        const float input = xt[c];
        float sum = 0.0f;
        if (p.dynamic == 0) {
            device const float* w = weight + ulong(c) * p.taps;
            for (uint j = 0; j < history_rows; ++j) {
                sum += w[j] * history[j];
            }
            sum += w[p.taps - 1] * input;
        } else {
            device const float* taps = token_taps + (ulong(t) * p.heads + head) * p.taps;
            for (uint lag = 0; lag < p.taps; ++lag) {
                const float tap = weight[ulong(lag) * p.channels + c] + taps[lag];
                const float value = lag == 0 ? input : history[p.taps - 1 - lag];
                sum += value * tap;
            }
        }
        xt[c] = (sum + input) / p.norm;
        for (uint j = 0; j + 1 < history_rows; ++j) {
            history[j] = history[j + 1];
        }
        if (history_rows > 0) {
            history[history_rows - 1] = input;
        }
    }
    for (uint j = 0; j < history_rows; ++j) {
        state[ulong(j) * p.channels + c] = history[j];
    }
}

// ----- Attention --------------------------------------------------------------------------

// inkling2_head_limit for the rows of a pass, one SIMD group per row. Row r belongs to token
// r / per_token and reads row r % per_token of the scale. With has_factors, mode 0 multiplies
// by the token's log scaling from factors[]. The keys and values of a pass take
// inkling2_head_limit_pass_rounded: it rounds each value to bfloat16 and keeps it as float32.
// The pass's attention then reads the values that the cache keeps (ADR-080), and the store
// into the cache is exact.
template <bool kRound>
inline void inkling2_head_limit_pass_rows(device const float* in, device const float* scale,
                                          device const float* factors, device float* out,
                                          constant Inkling2HeadLimitPassParams& p, uint row,
                                          uint lane) {
    if (row >= p.rows) {
        return;
    }
    const ulong base = ulong(row) * p.dim;
    const ulong scale_base = ulong(row % p.per_token) * p.dim;
    float v[kInkling2LaneValues];
    float sq = 0.0f;
    for (uint k = 0; k < kInkling2LaneValues; ++k) {
        const uint i = lane + 32 * k;
        v[k] = 0.0f;
        if (i < p.dim) {
            v[k] = p.has_scale != 0 ? in[base + i] * scale[scale_base + i] : in[base + i];
            sq += v[k] * v[k];
        }
    }
    sq = metal::simd_sum(sq);
    float factor = 1.0f;
    if (p.mode == 0) {
        factor = metal::min(p.limit / (metal::precise::sqrt(sq) + 1e-6f), 1.0f);
    } else {
        factor = 1.0f / metal::precise::sqrt(sq / float(p.dim) + p.eps);
    }
    const float log_factor = p.has_factors != 0 ? factors[row / p.per_token] : 1.0f;
    for (uint k = 0; k < kInkling2LaneValues; ++k) {
        const uint i = lane + 32 * k;
        if (i < p.dim) {
            const float value = p.mode == 0 ? v[k] * factor * log_factor : v[k] * factor;
            out[base + i] = kRound ? float(bfloat(value)) : value;
        }
    }
}

kernel void inkling2_head_limit_pass(device const float* in [[buffer(0)]],
                                     device const float* scale [[buffer(1)]],
                                     device const float* factors [[buffer(2)]],
                                     device float* out [[buffer(3)]],
                                     constant Inkling2HeadLimitPassParams& p [[buffer(4)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    inkling2_head_limit_pass_rows<false>(in, scale, factors, out, p, row, lane);
}

kernel void inkling2_head_limit_pass_rounded(device const float* in [[buffer(0)]],
                                             device const float* scale [[buffer(1)]],
                                             device const float* factors [[buffer(2)]],
                                             device float* out [[buffer(3)]],
                                             constant Inkling2HeadLimitPassParams& p [[buffer(4)]],
                                             uint row [[threadgroup_position_in_grid]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    inkling2_head_limit_pass_rows<true>(in, scale, factors, out, p, row, lane);
}

// The attention of the tokens of a pass (attention.cpp). One threadgroup takes 8 tokens and
// the query heads of one key-value head (the grid's x: the key-value head, y: the group of
// tokens). SIMD group s takes token s of the group and all those heads. The threads load each
// tile of 16 keys and values into threadgroup memory once for all of them. A key before the
// pass comes from the cache, which holds bfloat16 (ADR-080), a key of the pass from its own
// rows.
//
// For each key, each head computes the score of inkling2_attention: the dot product times the
// scaling, plus the relative bias at distances below the extent. A running softmax per head
// keeps the largest score, the sum of the exponentials and the weighted sum of the values.
// At the end, the sink joins the softmax, and the output gate multiplies the result.
kernel void inkling2_attention_pass(device const float* q [[buffer(0)]],
                                    device const bfloat* cache_keys [[buffer(1)]],
                                    device const bfloat* cache_values [[buffer(2)]],
                                    device const float* pass_keys [[buffer(3)]],
                                    device const float* pass_values [[buffer(4)]],
                                    device const float* rel [[buffer(5)]],
                                    device const float* rel_proj [[buffer(6)]],
                                    device const float* sinks [[buffer(7)]],
                                    device const float* gate [[buffer(8)]],
                                    device float* out [[buffer(9)]],
                                    constant Inkling2AttentionPassParams& p [[buffer(10)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint simdgroup [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kMaxHeadsPerKv = 4;
    const uint kv = group.x;
    const uint group_size = p.heads / p.kv_heads;
    const uint t0 = group.y * kInkling2PassTokens;
    const uint t = t0 + simdgroup;
    const bool active = t < p.tokens && group_size <= kMaxHeadsPerKv;
    const uint row_size = p.kv_heads * p.head_dim;

    threadgroup float key_tile[kInkling2PassKeys][kInkling2MaxHeadDim];
    threadgroup float value_tile[kInkling2PassKeys][kInkling2MaxHeadDim];

    // This SIMD group's queries and relative states, one value of each in each lane.
    float query[kMaxHeadsPerKv][kInkling2LaneValues];
    float rel_value[kMaxHeadsPerKv];
    float top[kMaxHeadsPerKv];
    float total[kMaxHeadsPerKv];
    float acc[kMaxHeadsPerKv][kInkling2LaneValues];
    for (uint g = 0; g < kMaxHeadsPerKv; ++g) {
        const uint h = kv * group_size + g;
        const bool head = active && g < group_size;
        for (uint k = 0; k < kInkling2LaneValues; ++k) {
            const uint i = lane + 32 * k;
            query[g][k] = head && i < p.head_dim ? q[(ulong(t) * p.heads + h) * p.head_dim + i]
                                                 : 0.0f;
            acc[g][k] = 0.0f;
        }
        rel_value[g] =
            head && lane < p.rel_dim ? rel[(ulong(t) * p.heads + h) * p.rel_dim + lane] : 0.0f;
        top[g] = -FLT_MAX;
        total[g] = 0.0f;
    }

    // The positions that some token of the group sees: from the first visible one of its
    // first token to its last token.
    const uint position = p.start + t;
    const uint last_t = metal::min(t0 + kInkling2PassTokens, p.tokens) - 1;
    const uint first_seen = p.window > 0 && p.start + t0 + 1 > p.window
                                ? p.start + t0 + 1 - p.window
                                : 0;
    const uint my_first = p.window > 0 && position + 1 > p.window ? position + 1 - p.window : 0;
    const uint last_seen = p.start + last_t;
    for (uint j0 = first_seen; j0 <= last_seen; j0 += kInkling2PassKeys) {
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint i = tid; i < kInkling2PassKeys * p.head_dim; i += kInkling2Threads) {
            const uint key = i / p.head_dim;
            const uint d = i % p.head_dim;
            const uint j = j0 + key;
            float k_value = 0.0f;
            float v_value = 0.0f;
            if (j <= last_seen) {
                if (j < p.start) {
                    const ulong r = p.ring > 0 ? j % p.ring : j;
                    k_value = float(cache_keys[r * row_size + kv * p.head_dim + d]);
                    v_value = float(cache_values[r * row_size + kv * p.head_dim + d]);
                } else {
                    const ulong r = j - p.start;
                    k_value = pass_keys[r * row_size + kv * p.head_dim + d];
                    v_value = pass_values[r * row_size + kv * p.head_dim + d];
                }
            }
            key_tile[key][d] = k_value;
            value_tile[key][d] = v_value;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (!active) {
            continue;
        }
        for (uint key = 0; key < kInkling2PassKeys; ++key) {
            const uint j = j0 + key;
            if (j < my_first || j > position) {
                continue;
            }
            const uint distance = position - j;
            for (uint g = 0; g < group_size; ++g) {
                float dot = 0.0f;
                for (uint k = 0; k < kInkling2LaneValues; ++k) {
                    const uint i = lane + 32 * k;
                    if (i < p.head_dim) {
                        dot += query[g][k] * key_tile[key][i];
                    }
                }
                dot = metal::simd_sum(dot);
                float bias = 0.0f;
                if (distance < p.extent) {
                    bias = metal::simd_sum(lane < p.rel_dim
                                               ? rel_value[g] * rel_proj[lane * p.extent + distance]
                                               : 0.0f);
                }
                const float score = dot * p.scaling + bias;
                const float new_top = metal::max(top[g], score);
                const float keep = metal::precise::exp(top[g] - new_top);
                const float weight = metal::precise::exp(score - new_top);
                total[g] = total[g] * keep + weight;
                for (uint k = 0; k < kInkling2LaneValues; ++k) {
                    const uint i = lane + 32 * k;
                    acc[g][k] = acc[g][k] * keep + (i < p.head_dim ? weight * value_tile[key][i] : 0.0f);
                }
                top[g] = new_top;
            }
        }
    }
    if (!active) {
        return;
    }
    // The sink is one more score with no value.
    for (uint g = 0; g < group_size; ++g) {
        const uint h = kv * group_size + g;
        const float sink = sinks[ulong(t) * p.heads + h];
        const float best = metal::max(sink, top[g]);
        const float factor = metal::precise::exp(top[g] - best);
        const float sum = total[g] * factor + metal::precise::exp(sink - best);
        for (uint k = 0; k < kInkling2LaneValues; ++k) {
            const uint i = lane + 32 * k;
            if (i < p.head_dim) {
                const ulong at = (ulong(t) * p.heads + h) * p.head_dim + i;
                out[at] = acc[g][k] * factor / sum * inkling2_sigmoid(gate[at]);
            }
        }
    }
}

// After the attention of a pass: its key and value rows into the cache, one thread per
// value. A window layer stores only the last ring rows, which the ring keeps. The attention
// read the cache's old rows first, so this runs after it. The pass's rows hold bfloat16
// values already (inkling2_head_limit_pass_rounded), so the conversion is exact.
kernel void inkling2_kv_store_pass(device const float* pass_keys [[buffer(0)]],
                                   device const float* pass_values [[buffer(1)]],
                                   device bfloat* cache_keys [[buffer(2)]],
                                   device bfloat* cache_values [[buffer(3)]],
                                   constant Inkling2KvStoreParams& p [[buffer(4)]],
                                   uint i [[thread_position_in_grid]]) {
    const uint kept = p.ring > 0 ? metal::min(p.tokens, p.ring) : p.tokens;
    const uint t = p.tokens - kept + i / p.dim;
    if (t >= p.tokens) {
        return;
    }
    const uint d = i % p.dim;
    const uint position = p.start + t;
    const ulong row = p.ring > 0 ? position % p.ring : position;
    cache_keys[row * p.dim + d] = bfloat(pass_keys[ulong(t) * p.dim + d]);
    cache_values[row * p.dim + d] = bfloat(pass_values[ulong(t) * p.dim + d]);
}

// ----- Experts ----------------------------------------------------------------------------

// inkling2_route for each token of a pass, one threadgroup of 256 threads per token, with
// the same steps and order.
kernel void inkling2_route_pass(device const float* logits [[buffer(0)]],
                                device const float* bias [[buffer(1)]],
                                device int* ids [[buffer(2)]],
                                device float* weights [[buffer(3)]],
                                constant Inkling2RoutePassParams& p [[buffer(4)]],
                                uint t [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint simdgroup [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kGroups = MACINFER_INKLING2_ROUTER_THREADS / 32;
    if (t >= p.tokens) {
        return;
    }
    threadgroup float scores[MACINFER_INKLING2_ROUTER_THREADS];
    threadgroup int chosen[MACINFER_INKLING2_MAX_TOP_K];
    threadgroup float best_values[kGroups];
    threadgroup int best_ids[kGroups];
    device const float* token_logits = logits + ulong(t) * p.experts;
    const bool mine = tid < p.experts;
    float ranked = -FLT_MAX;
    if (mine) {
        scores[tid] = inkling2_sigmoid(token_logits[tid]);
        ranked = scores[tid] + bias[tid];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint r = 0; r < p.k; ++r) {
        bool taken = !mine;
        for (uint s = 0; s < r; ++s) {
            taken = taken || chosen[s] == int(tid);
        }
        const float value = taken ? -FLT_MAX : ranked;
        const int id = taken ? INT_MAX : int(tid);
        const float group_best = metal::simd_max(value);
        const int group_id = metal::simd_min(value == group_best ? id : INT_MAX);
        if (lane == 0) {
            best_values[simdgroup] = group_best;
            best_ids[simdgroup] = group_id;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (tid == 0) {
            float v = best_values[0];
            int e = best_ids[0];
            for (uint g = 1; g < kGroups; ++g) {
                if (best_values[g] > v || (best_values[g] == v && best_ids[g] < e)) {
                    v = best_values[g];
                    e = best_ids[g];
                }
            }
            chosen[r] = e;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float total = 0.0f;
        for (uint r = 0; r < p.k; ++r) {
            total += scores[chosen[r]];
        }
        for (uint r = 0; r < p.k; ++r) {
            ids[ulong(t) * p.k + r] = chosen[r];
            weights[ulong(t) * p.k + r] = scores[chosen[r]] / (total + 1e-20f) * p.route_scale;
        }
    }
}

// The expert outputs of one chunk into each token's sum, one thread per value. Choice r of
// token t has the grouped row rows[t * k + r]. The chunk holds the rows first to
// first + rows - 1 of down. The chunks run in order of expert id, and a token's choices in
// one chunk add in order of id. So every sum adds in the order of inkling2_expert_sum, each
// output times its routing weight. A token's first chunk writes its sum instead of adding to
// the old value.
kernel void inkling2_expert_accumulate(device const int* ids [[buffer(0)]],
                                       device const uint* rows [[buffer(1)]],
                                       device const float* weights [[buffer(2)]],
                                       device const float* down [[buffer(3)]],
                                       device float* sum [[buffer(4)]],
                                       constant Inkling2ExpertAccumulateParams& p [[buffer(5)]],
                                       uint i [[thread_position_in_grid]]) {
    const uint t = i / p.hidden;
    if (t >= p.tokens) {
        return;
    }
    const uint d = i % p.hidden;
    device const int* token_ids = ids + ulong(t) * p.k;
    device const uint* token_rows = rows + ulong(t) * p.k;
    device const float* token_weights = weights + ulong(t) * p.k;
    uint order[MACINFER_INKLING2_MAX_TOP_K];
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
            value += down[ulong(row - p.first) * p.hidden + d] * token_weights[order[r]];
        }
    }
    sum[i] = value;
}
