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
    const uint hidden = QWEN4_CONST_OR(kQwen4FcHidden, p.hidden);
    const uint streams = QWEN4_CONST_OR(kQwen4FcStreams, p.streams);
    if (i >= p.tokens * hidden) {
        return;
    }
    const uint t = i / hidden;
    const uint j = i % hidden;
    const ulong row = ulong(t) * streams * hidden;
    float sum = 0.0f;
    for (uint s = 0; s < streams; ++s) {
        const ulong at = row + s * hidden + j;
        sum += qwen4_sigmoid(gate[at]) * normed[at];
    }
    mixed[i] = sum / float(streams);
}

// streams[t][s][j] += 2 * sigmoid(inject[t][s] / streams) * out[t][j] (residual.cpp:
// add_injection), one thread per stream value.
kernel void qwen4_inject_pass(device float* streams [[buffer(0)]],
                              device const float* out [[buffer(1)]],
                              device const float* inject [[buffer(2)]],
                              constant Qwen4StreamsPassParams& p [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    const uint hidden = QWEN4_CONST_OR(kQwen4FcHidden, p.hidden);
    const uint stream_count = QWEN4_CONST_OR(kQwen4FcStreams, p.streams);
    const uint width = stream_count * hidden;
    if (i >= p.tokens * width) {
        return;
    }
    const uint t = i / width;
    const uint s = (i % width) / hidden;
    const uint j = i % hidden;
    const float weight = 2.0f * qwen4_sigmoid(inject[t * stream_count + s] / float(stream_count));
    streams[i] += weight * out[ulong(t) * hidden + j];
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
    const uint hidden = QWEN4_CONST_OR(kQwen4FcHidden, p.hidden);
    const uint streams = QWEN4_CONST_OR(kQwen4FcStreams, p.streams);
    if (group >= p.tokens * streams) {
        return;
    }
    const uint t = group / streams;
    device const float* k = key + ulong(group) * hidden;
    device const float* q = query + ulong(group) * hidden;
    device const float* v = value + ulong(t) * hidden;
    float dot = 0.0f;
    for (uint j = tid; j < hidden; j += kQwen4Threads) {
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
    total /= metal::precise::sqrt(float(hidden));
    const float sign = total > 0.0f ? 1.0f : (total < 0.0f ? -1.0f : 0.0f);
    const float gate =
        qwen4_sigmoid(metal::precise::sqrt(metal::max(metal::abs(total), 1e-6f)) * sign);
    device float* out = gated + ulong(group) * hidden;
    for (uint j = tid; j < hidden; j += kQwen4Threads) {
        out[j] = gate * v[j];
    }
}

// qwen4_rope for each token at its own position, one thread per rotated pair.
kernel void qwen4_rope_pass(device float* x [[buffer(0)]],
                            device const float* inv_freq [[buffer(1)]],
                            constant Qwen4RopePassParams& p [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    const uint rotary_dim = QWEN4_CONST_OR(kQwen4FcRotaryDim, p.rotary_dim);
    const uint half_dim = rotary_dim / 2;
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
    const uint channels = QWEN4_CONST_OR(kQwen4FcConvChannels, p.channels);
    const uint taps = QWEN4_CONST_OR(kQwen4FcConvTaps, p.taps);
    const uint dilation = QWEN4_CONST_OR(kQwen4FcConvDilation, p.dilation);
    const uint state_rows = QWEN4_CONST_OR(kQwen4FcConvStateRows, p.state_rows);
    if (i >= p.tokens * channels) {
        return;
    }
    const uint t = i / channels;
    const uint c = i % channels;
    float sum = weight[c * taps + taps - 1] * x[i];
    for (uint k = 0; k + 1 < taps; ++k) {
        const uint back = (taps - 1 - k) * dilation;
        // back <= state_rows, so adding state_rows keeps the row index from going below 0.
        const float input =
            t >= back
                ? x[ulong(t - back) * channels + c]
                : state[ulong((p.first + t + state_rows - back) % state_rows) * channels + c];
        sum += weight[c * taps + k] * input;
    }
    out[i] = qwen4_silu(sum);
}

// The ring state after a pass: the input of position q at row q % state_rows, for the pass's
// last min(tokens, state_rows) positions. One thread per written value.
kernel void qwen4_conv_state_pass(device const float* x [[buffer(0)]],
                                  device float* state [[buffer(1)]],
                                  constant Qwen4ConvPassParams& p [[buffer(2)]],
                                  uint i [[thread_position_in_grid]]) {
    const uint channels = QWEN4_CONST_OR(kQwen4FcConvChannels, p.channels);
    const uint state_rows = QWEN4_CONST_OR(kQwen4FcConvStateRows, p.state_rows);
    const uint kept = metal::min(p.tokens, state_rows);
    if (i >= kept * channels) {
        return;
    }
    const uint t = p.tokens - kept + i / channels;
    const uint c = i % channels;
    state[ulong((p.first + t) % state_rows) * channels + c] = x[ulong(t) * channels + c];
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
    const uint key_heads = QWEN4_CONST_OR(kQwen4FcKeyHeads, p.key_heads);
    const uint value_heads = QWEN4_CONST_OR(kQwen4FcValueHeads, p.value_heads);
    const uint key_dim = QWEN4_CONST_OR(kQwen4FcKeyDim, p.key_dim);
    const uint value_dim = QWEN4_CONST_OR(kQwen4FcValueDim, p.value_dim);
    const uint tg_threads = kQwen4FcValueDim_defined ? (value_dim * kParts) : threads;
    threadgroup float q[MACINFER_QWEN4_MAX_KEY_DIM];
    threadgroup float k[MACINFER_QWEN4_MAX_KEY_DIM];
    threadgroup float partial[32];
    threadgroup float sums[kParts * MACINFER_QWEN4_MAX_KEY_DIM];
    const uint key_size = key_heads * key_dim;
    const uint value_size = value_heads * value_dim;
    const uint channels = 2 * key_size + value_size;
    const uint kh = h / (value_heads / key_heads);
    const uint j = tid % value_dim;
    const uint part = tid / value_dim;
    const uint rows = key_dim / kParts;
    const uint first = part * rows;
    device float* s = state + ulong(h) * key_dim * value_dim + ulong(first) * value_dim + j;
    float held[kMaxRows];
    for (uint r = 0; r < rows; ++r) {
        held[r] = s[r * value_dim];
    }
    const float a_scale = -metal::precise::exp(a_log[h]);
    const float bias = dt_bias[h];
    const float q_scale = 1.0f / metal::precise::sqrt(float(key_dim));

    for (uint t = 0; t < p.tokens; ++t) {
        device const float* row = qkv + ulong(t) * channels;
        device const float* q_in = row + kh * key_dim;
        device const float* k_in = row + key_size + kh * key_dim;
        device const float* v_in = row + 2 * key_size + h * value_dim;
        float q_squares = 0.0f;
        float k_squares = 0.0f;
        for (uint i = tid; i < key_dim; i += tg_threads) {
            q[i] = q_in[i];
            k[i] = k_in[i];
            q_squares += q[i] * q[i];
            k_squares += k[i] * k[i];
        }
        const float q_total = qwen4_group_sum(q_squares, partial, tg_threads, simdgroup, lane);
        const float k_total = qwen4_group_sum(k_squares, partial, tg_threads, simdgroup, lane);
        const float q_inv = 1.0f / metal::precise::sqrt(q_total + 1e-6f);
        const float k_inv = 1.0f / metal::precise::sqrt(k_total + 1e-6f);
        for (uint i = tid; i < key_dim; i += tg_threads) {
            q[i] = q[i] * q_inv * q_scale;
            k[i] = k[i] * k_inv;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const float beta = qwen4_sigmoid(b[t * value_heads + h]);
        const float decay =
            metal::precise::exp(a_scale * qwen4_softplus(a[t * value_heads + h] + bias));
        float kv = 0.0f;
        for (uint r = 0; r < rows; ++r) {
            held[r] *= decay;
            kv += held[r] * k[first + r];
        }
        sums[part * value_dim + j] = kv;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        kv = 0.0f;
        for (uint other = 0; other < kParts; ++other) {
            kv += sums[other * value_dim + j];
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        const float delta = (v_in[j] - kv) * beta;
        float value = 0.0f;
        for (uint r = 0; r < rows; ++r) {
            held[r] += k[first + r] * delta;
            value += held[r] * q[first + r];
        }
        sums[part * value_dim + j] = value;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        value = 0.0f;
        for (uint other = 0; other < kParts; ++other) {
            value += sums[other * value_dim + j];
        }
        const float total =
            qwen4_group_sum(part == 0 ? value * value : 0.0f, partial, tg_threads, simdgroup, lane);
        if (part == 0) {
            const float inv = 1.0f / metal::precise::sqrt(total / float(value_dim) + p.eps);
            const ulong at = ulong(t) * value_size + h * value_dim + j;
            out[at] = norm[j] * (value * inv) * qwen4_sigmoid(z[at]);
        }
    }
    for (uint r = 0; r < rows; ++r) {
        s[r * value_dim] = held[r];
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
    const uint dim = QWEN4_CONST_OR(kQwen4FcIndexDim, p.dim);
    const uint ratio = QWEN4_CONST_OR(kQwen4FcCompressRatio, p.ratio);
    const uint rotary_dim = QWEN4_CONST_OR(kQwen4FcRotaryDim, p.rotary_dim);
    threadgroup float key[MACINFER_QWEN4_MAX_HEAD_DIM];
    threadgroup float partial[kQwen4SimdGroups];
    const uint group = p.first_group + g;
    const uint first_position = group * ratio;
    float squares = 0.0f;
    for (uint i = tid; i < dim; i += kQwen4Threads) {
        float sum = 0.0f;
        for (uint r = 0; r < ratio; ++r) {
            const uint position = first_position + r;
            sum += position < p.first
                       ? open[(position % ratio) * dim + i]
                       : qwen4_bf16(qwen4_to_bf16(raw[ulong(position - p.first) * dim + i]));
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
    for (uint s = 0; s < kQwen4SimdGroups; ++s) {
        total += partial[s];
    }
    const float scale = 1.0f / metal::precise::sqrt(total / float(dim) + p.eps);
    for (uint i = tid; i < dim; i += kQwen4Threads) {
        key[i] = key[i] * scale * (1.0f + weight[i]);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint half_dim = rotary_dim / 2;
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
    device float* out = group_keys + ulong(group) * dim;
    for (uint i = tid; i < dim; i += kQwen4Threads) {
        out[i] = qwen4_bf16(qwen4_to_bf16(key[i]));
    }
}

// The raw keys of the group that is still open after a pass, rounded to bfloat16 into `open`,
// one thread per value. It runs after qwen4_group_key_pass, which reads the rows before.
kernel void qwen4_open_pass(device const float* raw [[buffer(0)]],
                            device float* open [[buffer(1)]],
                            constant Qwen4OpenPassParams& p [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    const uint dim = QWEN4_CONST_OR(kQwen4FcIndexDim, p.dim);
    const uint ratio = QWEN4_CONST_OR(kQwen4FcCompressRatio, p.ratio);
    const uint end = p.first + p.tokens;
    if (p.from >= end || i >= (end - p.from) * dim) {
        return;
    }
    const uint position = p.from + i / dim;
    const uint d = i % dim;
    open[(position % ratio) * dim + d] =
        qwen4_bf16(qwen4_to_bf16(raw[ulong(position - p.first) * dim + d]));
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
    const uint heads = QWEN4_CONST_OR(kQwen4FcIndexHeads, p.heads);
    const uint dim = QWEN4_CONST_OR(kQwen4FcIndexDim, p.dim);
    const uint ratio = QWEN4_CONST_OR(kQwen4FcCompressRatio, p.ratio);
    const uint pick = QWEN4_CONST_OR(kQwen4FcIndexPick, p.pick);
    const uint t = at.y;
    const uint g = at.x * kQwen4SimdGroups + simdgroup;
    const uint groups = (p.first + t + 1) / ratio;
    if (t >= p.tokens || groups <= pick || g >= groups) {
        return;
    }
    device const float* key = group_keys + ulong(g) * dim;
    device const float* token_queries = queries + ulong(t) * heads * dim;
    float total = 0.0f;
    for (uint h = 0; h < heads; ++h) {
        device const float* q = token_queries + h * dim;
        float dot = 0.0f;
        for (uint i = lane; i < dim; i += 32) {
            dot += q[i] * key[i];
        }
        total += metal::max(metal::simd_sum(dot), 0.0f);
    }
    if (lane == 0) {
        scores[ulong(t) * p.stride + g] = total / metal::precise::sqrt(float(dim));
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
    threadgroup metal::atomic_uint hist[256];
    if (t >= p.tokens) {
        return;
    }
    const uint ratio = QWEN4_CONST_OR(kQwen4FcCompressRatio, p.ratio);
    const uint pick = QWEN4_CONST_OR(kQwen4FcIndexPick, p.pick);
    const uint position = p.first + t;
    qwen4_topk_one(scores + ulong(t) * p.score_stride, positions + ulong(t) * p.stride,
                   (position + 1) / ratio, pick, ratio, position, sums, hist, tid, simdgroup, lane);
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
    const uint heads = QWEN4_CONST_OR(kQwen4FcAttnHeads, p.heads);
    const uint kv_heads = QWEN4_CONST_OR(kQwen4FcKvHeads, p.kv_heads);
    const uint head_dim = QWEN4_CONST_OR(kQwen4FcHeadDim, p.head_dim);
    const uint position = p.first + t;
    // Keep p.ratio and p.pick runtime: when pick * ratio + ratio - 1 < kGroups,
    // specializing both lets the Metal compiler prove the attention loop runs at most
    // once and constant-fold -INFINITY under fast-math.
    const Qwen4AttentionParams one{
        .heads = heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
        .count = metal::min((position + 1) / p.ratio, p.pick) * p.ratio + (position + 1) % p.ratio,
        .scale = p.scale,
        .pad = 0};
    const ulong row = ulong(t) * heads * head_dim;
    qwen4_attend(queries + row, keys, values, positions + ulong(t) * p.stride, gate + row,
                 out + row, one, head, tops, sums, partial, tid, simdgroup, lane);
}

// GQA-shared sparse attention for a prompt pass: threadgroup (kv_head, t), `group_size * 32`
// threads. Shares each KV head's reads across all query heads in its group (8x fewer DRAM
// reads on Qwen 4).
kernel void qwen4_sparse_attention_gqa_pass(device const float* queries [[buffer(0)]],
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
    threadgroup ushort4 k_tg[4 * (MACINFER_QWEN4_MAX_HEAD_DIM / 4)];
    threadgroup ushort4 v_tg[4 * (MACINFER_QWEN4_MAX_HEAD_DIM / 4)];
    threadgroup int pos_tg[4];
    const uint kv = at.x;
    const uint t = at.y;
    if (t >= p.tokens) {
        return;
    }
    const uint heads = QWEN4_CONST_OR(kQwen4FcAttnHeads, p.heads);
    const uint kv_heads = QWEN4_CONST_OR(kQwen4FcKvHeads, p.kv_heads);
    const uint head_dim = QWEN4_CONST_OR(kQwen4FcHeadDim, p.head_dim);
    const uint group_size = heads / kv_heads;
    const uint quads = head_dim / 4;
    const uint per_lane_quads = quads / 32;
    const uint position = p.first + t;
    const uint count =
        metal::min((position + 1) / p.ratio, p.pick) * p.ratio + (position + 1) % p.ratio;
    const ulong row = ulong(t) * heads * head_dim;
    float4 acc[2];
    float top = -INFINITY;
    float sum = 0.0f;
    qwen4_attend_gqa_tile(queries + row, keys, values, positions + ulong(t) * p.stride, heads,
                          kv_heads, head_dim, count, p.scale, kv, 0, 1, k_tg, v_tg, pos_tg, tid,
                          simdgroup, lane, acc, top, sum);
    const uint head = kv * group_size + simdgroup;
    device const float4* gate4 =
        reinterpret_cast<device const float4*>(gate + row + ulong(head) * head_dim);
    device float4* out4 = reinterpret_cast<device float4*>(out + row + ulong(head) * head_dim);
    const float inv_sum = 1.0f / sum;
    for (uint v = 0; v < per_lane_quads; ++v) {
        const uint q_idx = lane + 32 * v;
        const float4 g_val = gate4[q_idx];
        const float4 sig = float4(qwen4_sigmoid(g_val.x), qwen4_sigmoid(g_val.y),
                                  qwen4_sigmoid(g_val.z), qwen4_sigmoid(g_val.w));
        out4[q_idx] = (acc[v] * inv_sum) * sig;
    }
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
    const uint num_experts = QWEN4_CONST_OR(kQwen4FcNumExperts, p.experts);
    const uint top_k = QWEN4_CONST_OR(kQwen4FcExpertsK, p.top_k);
    const Qwen4RouterParams one{
        .experts = num_experts, .top_k = top_k, .normalize = p.normalize, .pad = 0};
    qwen4_route(logits + ulong(t) * num_experts, experts + t * top_k, weights + t * top_k, nullptr,
                false, one, values, indexes, picked, picked_prob, tid, simdgroup, lane);
}

// The start of each token's expert output: sigmoid(gate[t]) * shared[t][j], the shared expert
// times its gate (moe.cpp). One thread per value.
kernel void qwen4_expert_start_pass(device const float* shared [[buffer(0)]],
                                    device const float* gate [[buffer(1)]],
                                    device float* out [[buffer(2)]],
                                    constant Qwen4ExpertSumParams& p [[buffer(3)]],
                                    uint i [[thread_position_in_grid]]) {
    const uint hidden = QWEN4_CONST_OR(kQwen4FcHidden, p.hidden);
    if (i < p.tokens * hidden) {
        out[i] = qwen4_sigmoid(gate[i / hidden]) * shared[i];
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
    const uint hidden = QWEN4_CONST_OR(kQwen4FcHidden, p.hidden);
    const uint k = QWEN4_CONST_OR(kQwen4FcExpertsK, p.k);
    if (i >= p.tokens * hidden) {
        return;
    }
    const uint t = i / hidden;
    const uint j = i % hidden;
    float sum = out[i];
    for (uint r = 0; r < k; ++r) {
        const uint row = rows[t * k + r];
        if (row >= p.first && row < p.first + p.rows) {
            sum += weights[t * k + r] * down[ulong(row - p.first) * hidden + j];
        }
    }
    out[i] = sum;
}
