// The kernels of the Qwen 4 prompt passes besides the matrix products (design doc: Kernels,
// milestone 11). engine.metal includes this file. A pass computes a layer for all its tokens
// at once, so each kernel here is a decode kernel with a token dimension: the token is the
// slow index of each buffer, as [tokens][values]. The products are in qwen4_matmul.h.
//
// The kernels that decode runs on rows already, such as qwen4_rms_norm, qwen4_add and
// qwen4_split_query, serve a pass as they are, with the tokens' rows as more rows. The top-k,
// the attention and the router share their decode kernels' bodies (qwen4_topk_one,
// qwen4_attend, qwen4_route), so a pass and decode compute the same values.
#pragma once

#include "qwen4_attention.h"
#include "qwen4_common.h"
#include "qwen4_deltanet.h"

// out = half(x), `count` values: the inputs of the large products.
kernel void qwen4_to_half(device const float* x [[buffer(0)]],
                          device half* out [[buffer(1)]],
                          constant Qwen4CountParams& p [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = half(x[i]);
    }
}

// Row i of out = row index[i] of x, as float or as half: the rows of an expert group.
kernel void qwen4_gather_rows(device const float* x [[buffer(0)]],
                              device const uint* index [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant Qwen4RowsParams& p [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    if (i < p.rows * p.cols) {
        const uint row = i / p.cols;
        const uint col = i % p.cols;
        out[ulong(row) * p.dst_stride + col] = x[ulong(index[row]) * p.src_stride + col];
    }
}

kernel void qwen4_gather_rows_half(device const float* x [[buffer(0)]],
                                   device const uint* index [[buffer(1)]],
                                   device half* out [[buffer(2)]],
                                   constant Qwen4RowsParams& p [[buffer(3)]],
                                   uint i [[thread_position_in_grid]]) {
    if (i < p.rows * p.cols) {
        const uint row = i / p.cols;
        const uint col = i % p.cols;
        out[ulong(row) * p.dst_stride + col] = half(x[ulong(index[row]) * p.src_stride + col]);
    }
}

// x = silu(x * scale), one thread per value: the low-rank gate of the gated residual.
kernel void qwen4_silu_scale(device float* x [[buffer(0)]],
                             constant Qwen4SiluScaleParams& p [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        x[i] = qwen4_silu(x[i] * p.scale);
    }
}

// The block input of the gated residual for each token (residual.cpp: gated_mix): the mean
// over the streams of sigmoid(gate) * normed, the streams summed in order.
kernel void qwen4_stream_mix_pass(device const float* normed [[buffer(0)]],
                                  device const float* gate [[buffer(1)]],
                                  device float* mixed [[buffer(2)]],
                                  constant Qwen4StreamMixPassParams& p [[buffer(3)]],
                                  uint i [[thread_position_in_grid]]) {
    if (i >= p.tokens * p.hidden) {
        return;
    }
    const uint t = i / p.hidden;
    const uint j = i % p.hidden;
    const ulong row = ulong(t) * p.streams * p.hidden;
    float sum = 0.0f;
    for (uint s = 0; s < p.streams; ++s) {
        const ulong at = row + s * p.hidden + j;
        sum += qwen4_sigmoid(gate[at]) * normed[at];
    }
    mixed[i] = sum / float(p.streams);
}

// streams[t][s][j] += 2 * sigmoid(inject[t][s] / streams) * out[t][j] (residual.cpp:
// add_injection), one thread per stream value.
kernel void qwen4_inject_pass(device float* streams [[buffer(0)]],
                              device const float* out [[buffer(1)]],
                              device const float* inject [[buffer(2)]],
                              constant Qwen4StreamsPassParams& p [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    const uint width = p.streams * p.hidden;
    if (i >= p.tokens * width) {
        return;
    }
    const uint t = i / width;
    const uint s = (i % width) / p.hidden;
    const uint j = i % p.hidden;
    const float weight = 2.0f * qwen4_sigmoid(inject[t * p.streams + s] / float(p.streams));
    streams[i] += weight * out[ulong(t) * p.hidden + j];
}

// qwen4_ple_gate for each token: threadgroup g is stream g % streams of token g / streams.
// key and query are [tokens][streams][hidden], value [tokens][hidden].
kernel void qwen4_ple_gate_pass(device const float* key [[buffer(0)]],
                                device const float* query [[buffer(1)]],
                                device const float* value [[buffer(2)]],
                                device float* gated [[buffer(3)]],
                                constant Qwen4StreamsPassParams& p [[buffer(4)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint simdgroup [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    if (group >= p.tokens * p.streams) {
        return;
    }
    const uint t = group / p.streams;
    device const float* k = key + ulong(group) * p.hidden;
    device const float* q = query + ulong(group) * p.hidden;
    device const float* v = value + ulong(t) * p.hidden;
    float dot = 0.0f;
    for (uint j = tid; j < p.hidden; j += kQwen4Threads) {
        dot += k[j] * q[j];
    }
    threadgroup float partial[kQwen4SimdGroups];
    dot = metal::simd_sum(dot);
    if (lane == 0) {
        partial[simdgroup] = dot;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < kQwen4SimdGroups; ++g) {
        total += partial[g];
    }
    total /= metal::precise::sqrt(float(p.hidden));
    const float sign = total > 0.0f ? 1.0f : (total < 0.0f ? -1.0f : 0.0f);
    const float gate =
        qwen4_sigmoid(metal::precise::sqrt(metal::max(metal::abs(total), 1e-6f)) * sign);
    device float* out = gated + ulong(group) * p.hidden;
    for (uint j = tid; j < p.hidden; j += kQwen4Threads) {
        out[j] = gate * v[j];
    }
}

// qwen4_rope for each token at its own position, one thread per rotated pair.
kernel void qwen4_rope_pass(device float* x [[buffer(0)]],
                            device const float* inv_freq [[buffer(1)]],
                            constant Qwen4RopePassParams& p [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    const uint half_dim = p.rotary_dim / 2;
    if (i >= p.tokens * p.heads * half_dim) {
        return;
    }
    const uint row = i / half_dim; // token * heads + head
    const uint t = row / p.heads;
    const uint k = i % half_dim;
    const float angle = float(p.first + t) * inv_freq[k];
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);
    device float* h = x + ulong(row) * p.head_dim;
    const float a = h[k];
    const float b = h[k + half_dim];
    h[k] = a * c - b * s;
    h[k + half_dim] = b * c + a * s;
}

// qwen4_conv_step for each token, one thread per token and channel: out = silu(the sum over the
// taps). A tap that reads before the pass reads the ring state. qwen4_conv_state_pass then
// writes the pass's last inputs into the ring, after every token read it.
kernel void qwen4_conv_pass(device const float* x [[buffer(0)]],
                            device const float* state [[buffer(1)]],
                            device const float* weight [[buffer(2)]],
                            device float* out [[buffer(3)]],
                            constant Qwen4ConvPassParams& p [[buffer(4)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= p.tokens * p.channels) {
        return;
    }
    const uint t = i / p.channels;
    const uint c = i % p.channels;
    float sum = weight[c * p.taps + p.taps - 1] * x[i];
    for (uint k = 0; k + 1 < p.taps; ++k) {
        const uint back = (p.taps - 1 - k) * p.dilation;
        // back <= state_rows, so adding state_rows keeps the row index from going below 0.
        const float input =
            t >= back
                ? x[ulong(t - back) * p.channels + c]
                : state[ulong((p.first + t + p.state_rows - back) % p.state_rows) * p.channels + c];
        sum += weight[c * p.taps + k] * input;
    }
    out[i] = qwen4_silu(sum);
}

// The ring state after a pass: the input of position q at row q % state_rows, for the pass's
// last min(tokens, state_rows) positions. One thread per written value.
kernel void qwen4_conv_state_pass(device const float* x [[buffer(0)]],
                                  device float* state [[buffer(1)]],
                                  constant Qwen4ConvPassParams& p [[buffer(2)]],
                                  uint i [[thread_position_in_grid]]) {
    const uint kept = metal::min(p.tokens, p.state_rows);
    if (i >= kept * p.channels) {
        return;
    }
    const uint t = p.tokens - kept + i / p.channels;
    const uint c = i % p.channels;
    state[ulong((p.first + t) % p.state_rows) * p.channels + c] = x[ulong(t) * p.channels + c];
}

// qwen4_deltanet_step for each token in order, one threadgroup per value head. The threads hold
// the head's state in registers for the whole pass, as the decode step holds it for a token, so
// the state is read and written once per pass.
kernel void qwen4_deltanet_pass(device const float* qkv [[buffer(0)]],
                                device const float* a [[buffer(1)]],
                                device const float* b [[buffer(2)]],
                                device const float* z [[buffer(3)]],
                                device const float* a_log [[buffer(4)]],
                                device const float* dt_bias [[buffer(5)]],
                                device const float* norm [[buffer(6)]],
                                device float* state [[buffer(7)]],
                                device float* out [[buffer(8)]],
                                constant Qwen4DeltaNetPassParams& p [[buffer(9)]],
                                uint h [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint threads [[threads_per_threadgroup]],
                                uint simdgroup [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kParts = MACINFER_QWEN4_DELTANET_PARTS;
    constexpr uint kMaxRows = MACINFER_QWEN4_MAX_KEY_DIM / kParts;
    threadgroup float q[MACINFER_QWEN4_MAX_KEY_DIM];
    threadgroup float k[MACINFER_QWEN4_MAX_KEY_DIM];
    threadgroup float partial[32];
    threadgroup float sums[kParts * MACINFER_QWEN4_MAX_KEY_DIM];
    const uint key_size = p.key_heads * p.key_dim;
    const uint value_size = p.value_heads * p.value_dim;
    const uint channels = 2 * key_size + value_size;
    const uint kh = h / (p.value_heads / p.key_heads);
    const uint j = tid % p.value_dim;
    const uint part = tid / p.value_dim;
    const uint rows = p.key_dim / kParts;
    const uint first = part * rows;
    device float* s = state + ulong(h) * p.key_dim * p.value_dim + ulong(first) * p.value_dim + j;
    float held[kMaxRows];
    for (uint r = 0; r < rows; ++r) {
        held[r] = s[r * p.value_dim];
    }
    const float a_scale = -metal::precise::exp(a_log[h]);
    const float bias = dt_bias[h];
    const float q_scale = 1.0f / metal::precise::sqrt(float(p.key_dim));

    for (uint t = 0; t < p.tokens; ++t) {
        device const float* row = qkv + ulong(t) * channels;
        device const float* q_in = row + kh * p.key_dim;
        device const float* k_in = row + key_size + kh * p.key_dim;
        device const float* v_in = row + 2 * key_size + h * p.value_dim;
        float q_squares = 0.0f;
        float k_squares = 0.0f;
        for (uint i = tid; i < p.key_dim; i += threads) {
            q[i] = q_in[i];
            k[i] = k_in[i];
            q_squares += q[i] * q[i];
            k_squares += k[i] * k[i];
        }
        const float q_total = qwen4_group_sum(q_squares, partial, threads, simdgroup, lane);
        const float k_total = qwen4_group_sum(k_squares, partial, threads, simdgroup, lane);
        const float q_inv = 1.0f / metal::precise::sqrt(q_total + 1e-6f);
        const float k_inv = 1.0f / metal::precise::sqrt(k_total + 1e-6f);
        for (uint i = tid; i < p.key_dim; i += threads) {
            q[i] = q[i] * q_inv * q_scale;
            k[i] = k[i] * k_inv;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const float beta = qwen4_sigmoid(b[t * p.value_heads + h]);
        const float decay =
            metal::precise::exp(a_scale * qwen4_softplus(a[t * p.value_heads + h] + bias));
        float kv = 0.0f;
        for (uint r = 0; r < rows; ++r) {
            held[r] *= decay;
            kv += held[r] * k[first + r];
        }
        sums[part * p.value_dim + j] = kv;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        kv = 0.0f;
        for (uint other = 0; other < kParts; ++other) {
            kv += sums[other * p.value_dim + j];
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        const float delta = (v_in[j] - kv) * beta;
        float value = 0.0f;
        for (uint r = 0; r < rows; ++r) {
            held[r] += k[first + r] * delta;
            value += held[r] * q[first + r];
        }
        sums[part * p.value_dim + j] = value;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        value = 0.0f;
        for (uint other = 0; other < kParts; ++other) {
            value += sums[other * p.value_dim + j];
        }
        const float total =
            qwen4_group_sum(part == 0 ? value * value : 0.0f, partial, threads, simdgroup, lane);
        if (part == 0) {
            const float inv = 1.0f / metal::precise::sqrt(total / float(p.value_dim) + p.eps);
            const ulong at = ulong(t) * value_size + h * p.value_dim + j;
            out[at] = norm[j] * (value * inv) * qwen4_sigmoid(z[at]);
        }
    }
    for (uint r = 0; r < rows; ++r) {
        s[r * p.value_dim] = held[r];
    }
}

// qwen4_store_row and qwen4_group_key for the groups that finish in a pass, one threadgroup of
// 256 threads per group. A raw key from before the pass comes from `open`, which holds it
// rounded to bfloat16 already. A raw key of the pass is rounded here, as qwen4_store_row
// rounds it.
kernel void qwen4_group_key_pass(device const float* open [[buffer(0)]],
                                 device const float* raw [[buffer(1)]],
                                 device const float* weight [[buffer(2)]],
                                 device const float* inv_freq [[buffer(3)]],
                                 device float* group_keys [[buffer(4)]],
                                 constant Qwen4GroupKeyPassParams& p [[buffer(5)]],
                                 uint g [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simdgroup [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (g >= p.groups) {
        return;
    }
    threadgroup float key[MACINFER_QWEN4_MAX_HEAD_DIM];
    threadgroup float partial[kQwen4SimdGroups];
    const uint group = p.first_group + g;
    const uint first_position = group * p.ratio;
    float squares = 0.0f;
    for (uint i = tid; i < p.dim; i += kQwen4Threads) {
        float sum = 0.0f;
        for (uint r = 0; r < p.ratio; ++r) {
            const uint position = first_position + r;
            sum += position < p.first
                       ? open[(position % p.ratio) * p.dim + i]
                       : qwen4_bf16(qwen4_to_bf16(raw[ulong(position - p.first) * p.dim + i]));
        }
        key[i] = sum / float(p.ratio);
        squares += key[i] * key[i];
    }
    squares = metal::simd_sum(squares);
    if (lane == 0) {
        partial[simdgroup] = squares;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < kQwen4SimdGroups; ++s) {
        total += partial[s];
    }
    const float scale = 1.0f / metal::precise::sqrt(total / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += kQwen4Threads) {
        key[i] = key[i] * scale * (1.0f + weight[i]);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint half_dim = p.rotary_dim / 2;
    if (tid < half_dim) {
        const float angle = float(first_position) * inv_freq[tid];
        const float c = metal::precise::cos(angle);
        const float s = metal::precise::sin(angle);
        const float x = key[tid];
        const float y = key[tid + half_dim];
        key[tid] = x * c - y * s;
        key[tid + half_dim] = y * c + x * s;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    device float* out = group_keys + ulong(group) * p.dim;
    for (uint i = tid; i < p.dim; i += kQwen4Threads) {
        out[i] = qwen4_bf16(qwen4_to_bf16(key[i]));
    }
}

// The raw keys of the group that is still open after a pass, rounded to bfloat16 into `open`,
// one thread per value. It runs after qwen4_group_key_pass, which reads the rows before.
kernel void qwen4_open_pass(device const float* raw [[buffer(0)]],
                            device float* open [[buffer(1)]],
                            constant Qwen4OpenPassParams& p [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    const uint end = p.first + p.tokens;
    if (p.from >= end || i >= (end - p.from) * p.dim) {
        return;
    }
    const uint position = p.from + i / p.dim;
    const uint d = i % p.dim;
    open[(position % p.ratio) * p.dim + d] =
        qwen4_bf16(qwen4_to_bf16(raw[ulong(position - p.first) * p.dim + d]));
}

// qwen4_index_scores for each token, one SIMD group per (token, group): the token at position
// first + t scores the groups that its position finished, when they are more than `pick`.
// Otherwise qwen4_topk_pass takes them all and reads no score. Threadgroup (x, t) holds 8
// groups of token t.
kernel void qwen4_index_scores_pass(device const float* queries [[buffer(0)]],
                                    device const float* group_keys [[buffer(1)]],
                                    device float* scores [[buffer(2)]],
                                    constant Qwen4IndexScorePassParams& p [[buffer(3)]],
                                    uint2 at [[threadgroup_position_in_grid]],
                                    uint simdgroup [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint t = at.y;
    const uint g = at.x * kQwen4SimdGroups + simdgroup;
    const uint groups = (p.first + t + 1) / p.ratio;
    if (t >= p.tokens || groups <= p.pick || g >= groups) {
        return;
    }
    device const float* key = group_keys + ulong(g) * p.dim;
    device const float* token_queries = queries + ulong(t) * p.heads * p.dim;
    float total = 0.0f;
    for (uint h = 0; h < p.heads; ++h) {
        device const float* q = token_queries + h * p.dim;
        float dot = 0.0f;
        for (uint i = lane; i < p.dim; i += 32) {
            dot += q[i] * key[i];
        }
        total += metal::max(metal::simd_sum(dot), 0.0f);
    }
    if (lane == 0) {
        scores[ulong(t) * p.stride + g] = total / metal::precise::sqrt(float(p.dim));
    }
}

// qwen4_topk for each token, one threadgroup of 1024 threads per token.
kernel void qwen4_topk_pass(device const float* scores [[buffer(0)]],
                            device int* positions [[buffer(1)]],
                            constant Qwen4TopkPassParams& p [[buffer(2)]],
                            uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simdgroup [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[65];
    if (t >= p.tokens) {
        return;
    }
    const uint position = p.first + t;
    qwen4_topk_one(scores + ulong(t) * p.score_stride, positions + ulong(t) * p.stride,
                   (position + 1) / p.ratio, p.pick, p.ratio, position, sums, tid, simdgroup,
                   lane);
}

// qwen4_sparse_attention for each token: threadgroup (head, t), the token's count of positions
// from its position, as the host computes it in decode.
kernel void qwen4_sparse_attention_pass(device const float* queries [[buffer(0)]],
                                        device const ushort* keys [[buffer(1)]],
                                        device const ushort* values [[buffer(2)]],
                                        device const int* positions [[buffer(3)]],
                                        device const float* gate [[buffer(4)]],
                                        device float* out [[buffer(5)]],
                                        constant Qwen4AttentionPassParams& p [[buffer(6)]],
                                        uint2 at [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint simdgroup [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tops[MACINFER_QWEN4_ATTENTION_SIMDGROUPS];
    threadgroup float sums[MACINFER_QWEN4_ATTENTION_SIMDGROUPS];
    threadgroup float partial[MACINFER_QWEN4_ATTENTION_SIMDGROUPS * MACINFER_QWEN4_MAX_HEAD_DIM];
    const uint head = at.x;
    const uint t = at.y;
    if (t >= p.tokens) {
        return;
    }
    const uint position = p.first + t;
    const Qwen4AttentionParams one{
        .heads = p.heads,
        .kv_heads = p.kv_heads,
        .head_dim = p.head_dim,
        .count = metal::min((position + 1) / p.ratio, p.pick) * p.ratio + (position + 1) % p.ratio,
        .scale = p.scale,
        .pad = 0};
    const ulong row = ulong(t) * p.heads * p.head_dim;
    qwen4_attend(queries + row, keys, values, positions + ulong(t) * p.stride, gate + row,
                 out + row, one, head, tops, sums, partial, tid, simdgroup, lane);
}

// qwen4_router for each token, one threadgroup per token.
kernel void qwen4_router_pass(device const float* logits [[buffer(0)]],
                              device uint* experts [[buffer(1)]],
                              device float* weights [[buffer(2)]],
                              constant Qwen4RouterPassParams& p [[buffer(3)]],
                              uint t [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint simdgroup [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float values[MACINFER_QWEN4_ROUTER_THREADS / 32];
    threadgroup uint indexes[MACINFER_QWEN4_ROUTER_THREADS / 32];
    threadgroup uint picked[MACINFER_QWEN4_MAX_TOP_K];
    threadgroup float picked_prob[MACINFER_QWEN4_MAX_TOP_K];
    if (t >= p.tokens) {
        return;
    }
    const Qwen4RouterParams one{
        .experts = p.experts, .top_k = p.top_k, .normalize = p.normalize, .pad = 0};
    qwen4_route(logits + ulong(t) * p.experts, experts + t * p.top_k, weights + t * p.top_k, one,
                values, indexes, picked, picked_prob, tid, simdgroup, lane);
}

// The start of each token's expert output: sigmoid(gate[t]) * shared[t][j], the shared expert
// times its gate (moe.cpp). One thread per value.
kernel void qwen4_expert_start_pass(device const float* shared [[buffer(0)]],
                                    device const float* gate [[buffer(1)]],
                                    device float* out [[buffer(2)]],
                                    constant Qwen4ExpertSumParams& p [[buffer(3)]],
                                    uint i [[thread_position_in_grid]]) {
    if (i < p.tokens * p.hidden) {
        out[i] = qwen4_sigmoid(gate[i / p.hidden]) * shared[i];
    }
}

// Each token adds the outputs of a chunk of expert groups times their routing weights, in the
// router's order. rows[t * k + r] is the grouped row of choice r of token t (token_groups.hpp),
// and down holds the chunk's rows from row `first` on. One thread per value.
kernel void qwen4_expert_sum_pass(device const uint* rows [[buffer(0)]],
                                  device const float* weights [[buffer(1)]],
                                  device const float* down [[buffer(2)]],
                                  device float* out [[buffer(3)]],
                                  constant Qwen4ExpertSumParams& p [[buffer(4)]],
                                  uint i [[thread_position_in_grid]]) {
    if (i >= p.tokens * p.hidden) {
        return;
    }
    const uint t = i / p.hidden;
    const uint j = i % p.hidden;
    float sum = out[i];
    for (uint r = 0; r < p.k; ++r) {
        const uint row = rows[t * p.k + r];
        if (row >= p.first && row < p.first + p.rows) {
            sum += weights[t * p.k + r] * down[ulong(row - p.first) * p.hidden + j];
        }
    }
    out[i] = sum;
}
