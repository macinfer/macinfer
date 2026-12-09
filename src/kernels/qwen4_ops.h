// The small kernels of Qwen 4 decode (design doc: Kernels, milestone 11). Each one computes a
// step of the CPU reference in src/model/qwen4, and the comments name it. engine.metal
// includes this file.
//
// They keep the CPU's order of operations where that is cheap, so that the GPU stays close
// to the reference: for example x * scale * (1 + weight) in the norm.
#pragma once

#include "qwen4_common.h"

// out = x, one thread per value.
kernel void qwen4_copy(device const float* x [[buffer(0)]],
                       device float* out [[buffer(1)]],
                       constant Qwen4CountParams& p [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = x[i];
    }
}

// out = a + b, one thread per value. out can be a or b.
kernel void qwen4_add(device const float* a [[buffer(0)]],
                      device const float* b [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant Qwen4CountParams& p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = a[i] + b[i];
    }
}

// y = W x, W BF16 [rows][cols], one SIMD group per row (linear.cpp). Lane l reads the groups of
// 4 values l, l + 32, and so on, so each step of the SIMD group reads 256 neighboring bytes.
kernel void qwen4_matvec_bf16(device const ushort4* w [[buffer(0)]],
                              device const float4* x [[buffer(1)]],
                              device float* y [[buffer(2)]],
                              constant Qwen4MatvecParams& p [[buffer(3)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint simdgroup [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * kQwen4RowsPerGroup + simdgroup;
    if (row >= p.rows) {
        return; // the whole SIMD group leaves together, so simd_sum sees every lane
    }
    const uint cols = QWEN4_CONST_OR(kQwen4FcMatvecCols, p.cols);
    const uint quads = cols / 4;
    device const ushort4* w_row = w + ulong(row) * quads;
    float sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        sum += metal::dot(qwen4_bf16x4(w_row[q]), x[q]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

// y = W x, W FP8 E4M3 [rows][cols] with float32 block scales, one SIMD group per row
// (linear.cpp). A weight is code * scale, as transformers decodes it, then the products sum.
kernel void qwen4_matvec_fp8(device const uchar4* w [[buffer(0)]],
                             device const float* scales [[buffer(1)]],
                             device const float4* x [[buffer(2)]],
                             device float* y [[buffer(3)]],
                             constant Qwen4Fp8MatvecParams& p [[buffer(4)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * kQwen4RowsPerGroup + simdgroup;
    if (row >= p.rows) {
        return;
    }
    const uint block_rows = QWEN4_CONST_OR(kQwen4FcInBlockRows, p.block_rows);
    const uint block_cols = QWEN4_CONST_OR(kQwen4FcInBlockCols, p.block_cols);
    const uint quads = p.cols / 4;
    const uint quads_per_block = block_cols / 4;
    device const uchar4* w_row = w + ulong(row) * quads;
    device const float* row_scales = scales + ulong(row / block_rows) * p.scale_cols;
    float sum = 0.0f;
    // Hoist the 256x E4M3 unscale out of the loop and multiply each quad's dot product by its
    // scalar block scale instead of scaling all four vector lanes before dot().
    if (quads_per_block == 32) {
        for (uint q = lane, b = 0; q < quads; q += 32, ++b) {
            sum = metal::fma(metal::dot(qwen4_e4m3x4_raw(w_row[q]), x[q]), row_scales[b], sum);
        }
    } else {
        for (uint q = lane; q < quads; q += 32) {
            const float scale = row_scales[q / quads_per_block];
            sum = metal::fma(metal::dot(qwen4_e4m3x4_raw(w_row[q]), x[q]), scale, sum);
        }
    }
    sum = metal::simd_sum(sum) * 256.0f;
    if (lane == 0) {
        y[row] = sum;
    }
}

// The RMS norm with weight (1 + w), one threadgroup of 256 threads per group of values
// (ops.cpp: rms_norm). Every thread reads the 8 partial sums in the same order, so all threads
// use the same scale. out can be x.
kernel void qwen4_rms_norm(device const float* x [[buffer(0)]],
                           device const float* weight [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant Qwen4RmsNormParams& p [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) {
        return;
    }
    const uint group = QWEN4_CONST_OR(kQwen4FcNormGroup, p.group);
    const uint weight_size = QWEN4_CONST_OR(kQwen4FcNormWeightSize, p.weight_size);
    device const float* xr = x + ulong(row) * group;
    float squares = 0.0f;
    if ((group & 3u) == 0) {
        const uint quads = group / 4;
        device const float4* xr4 = reinterpret_cast<device const float4*>(xr);
        for (uint q = tid; q < quads; q += kQwen4Threads) {
            const float4 v = xr4[q];
            squares += metal::dot(v, v);
        }
    } else {
        for (uint c = tid; c < group; c += kQwen4Threads) {
            squares += xr[c] * xr[c];
        }
    }
    threadgroup float partial[kQwen4SimdGroups];
    squares = metal::simd_sum(squares);
    if (lane == 0) {
        partial[simdgroup] = squares;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < kQwen4SimdGroups; ++g) {
        total += partial[g];
    }
    const float scale = 1.0f / metal::precise::sqrt(total / float(group) + p.eps);
    const ulong weight_offset = weight_size == group ? 0 : (ulong(row) * group) % weight_size;
    device const float* wr = weight + weight_offset;
    device float* outr = out + ulong(row) * group;
    if ((group & 3u) == 0) {
        const uint quads = group / 4;
        device const float4* xr4 = reinterpret_cast<device const float4*>(xr);
        device const float4* wr4 = reinterpret_cast<device const float4*>(wr);
        device float4* outr4 = reinterpret_cast<device float4*>(outr);
        for (uint q = tid; q < quads; q += kQwen4Threads) {
            outr4[q] = xr4[q] * scale * (1.0f + wr4[q]);
        }
    } else {
        for (uint c = tid; c < group; c += kQwen4Threads) {
            outr[c] = xr[c] * scale * (1.0f + wr[c]);
        }
    }
}

// streams[s][j] += 2 * sigmoid(inject[s] / streams) * out[j], one thread per stream value
// (residual.cpp: the injection weights and add_injection).
kernel void qwen4_inject(device float* streams [[buffer(0)]],
                         device const float* out [[buffer(1)]],
                         device const float* inject [[buffer(2)]],
                         constant Qwen4InjectParams& p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    const uint hidden = QWEN4_CONST_OR(kQwen4FcHidden, p.hidden);
    const uint stream_count = QWEN4_CONST_OR(kQwen4FcStreams, p.streams);
    if (i >= hidden * stream_count) {
        return;
    }
    const uint s = i / hidden;
    const float weight = 2.0f * qwen4_sigmoid(inject[s] / float(stream_count));
    streams[i] += weight * out[i % hidden];
}

// RoPE on the first rotary_dim values of each head, value i paired with value i + rotary_dim
// / 2 (ops.cpp: Rope::apply), one thread per pair and head. The host gives the frequencies.
kernel void qwen4_rope(device float* x [[buffer(0)]],
                       device const float* inv_freq [[buffer(1)]],
                       constant Qwen4RopeParams& p [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    const uint rotary_dim = QWEN4_CONST_OR(kQwen4FcRotaryDim, p.rotary_dim);
    const uint half_dim = rotary_dim / 2;
    if (i >= p.heads * half_dim) {
        return;
    }
    const uint head = i / half_dim;
    const uint k = i % half_dim;
    const float angle = float(p.position) * inv_freq[k];
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);
    device float* h = x + ulong(head) * p.head_dim;
    const float a = h[k];
    const float b = h[k + half_dim];
    h[k] = a * c - b * s;
    h[k + half_dim] = b * c + a * s;
}

// The router (moe.cpp): a softmax over the logits, then the top_k best experts, the lower
// expert first on equal probabilities, with weights that sum to 1 when normalize is set. One
// threadgroup of 256 threads, one thread per expert. The maximum, the sum and each pick are
// reductions over the threadgroup; a pick keeps the lowest expert among the largest values.
// The body of qwen4_router for one token, which qwen4_router_pass shares. values and indexes
// hold one value per SIMD group, picked and picked_prob MACINFER_QWEN4_MAX_TOP_K.
inline void qwen4_route(device const float* logits, device uint* experts, device float* weights,
                        device const float* bonus, bool has_bonus, const Qwen4RouterParams p,
                        threadgroup float* values, threadgroup uint* indexes,
                        threadgroup uint* picked, threadgroup float* picked_prob, uint tid,
                        uint simdgroup, uint lane) {
    constexpr uint kGroups = MACINFER_QWEN4_ROUTER_THREADS / 32;
    const uint num_experts = QWEN4_CONST_OR(kQwen4FcNumExperts, p.experts);
    const uint top_k = QWEN4_CONST_OR(kQwen4FcExpertsK, p.top_k);
    const bool normalize = QWEN4_CONST_OR(kQwen4FcNormTopk, p.normalize != 0);
    const bool valid = tid < num_experts;
    const float logit = valid ? logits[tid] : -INFINITY;

    float peak = metal::simd_max(logit);
    if (lane == 0) {
        values[simdgroup] = peak;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    peak = values[0];
    for (uint g = 1; g < kGroups; ++g) {
        peak = metal::max(peak, values[g]);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const float e = valid ? metal::precise::exp(logit - peak) : 0.0f;
    const float group_sum = metal::simd_sum(e);
    if (lane == 0) {
        values[simdgroup] = group_sum;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint g = 0; g < kGroups; ++g) {
        sum += values[g];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const float prob = e / sum;
    // Cache-aware routing adds bonus to the selection score only; weights keep the exact prob.
    const float rank_score = has_bonus ? (logit + (valid ? bonus[tid] : 0.0f)) : prob;
    const float empty_score = has_bonus ? -INFINITY : -1.0f;

    bool taken = !valid;
    for (uint k = 0; k < top_k; ++k) {
        // The largest score that is not taken, and the lowest expert that has it.
        const float candidate = taken ? empty_score : rank_score;
        const float best = metal::simd_max(candidate);
        const uint index = metal::simd_min(candidate == best ? tid : 0xffffffffu);
        if (lane == 0) {
            values[simdgroup] = best;
            indexes[simdgroup] = index;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        float top = values[0];
        uint winner = indexes[0];
        for (uint g = 1; g < kGroups; ++g) {
            if (values[g] > top || (values[g] == top && indexes[g] < winner)) {
                top = values[g];
                winner = indexes[g];
            }
        }
        if (tid == winner) {
            taken = true;
            picked[k] = winner;
            picked_prob[k] = prob;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float chosen = 0.0f;
        for (uint k = 0; k < top_k; ++k) {
            chosen += picked_prob[k];
        }
        for (uint k = 0; k < top_k; ++k) {
            experts[k] = picked[k];
            weights[k] = normalize ? picked_prob[k] / chosen : picked_prob[k];
        }
    }
}

kernel void qwen4_router(device const float* logits [[buffer(0)]],
                         device uint* experts [[buffer(1)]],
                         device float* weights [[buffer(2)]],
                         constant Qwen4RouterParams& p [[buffer(3)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint simdgroup [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float values[MACINFER_QWEN4_ROUTER_THREADS / 32];
    threadgroup uint indexes[MACINFER_QWEN4_ROUTER_THREADS / 32];
    threadgroup uint picked[MACINFER_QWEN4_MAX_TOP_K];
    threadgroup float picked_prob[MACINFER_QWEN4_MAX_TOP_K];
    const Qwen4RouterParams copy = p;
    qwen4_route(logits, experts, weights, nullptr, false, copy, values, indexes, picked,
                picked_prob, tid, simdgroup, lane);
}

// Cache-aware Qwen 4 router: adds per-expert bonus to logits for top-k selection while keeping
// the chosen experts' exact softmax probabilities as weights.
kernel void qwen4_router_bonus(device const float* logits [[buffer(0)]],
                               device uint* experts [[buffer(1)]],
                               device float* weights [[buffer(2)]],
                               device const float* bonus [[buffer(3)]],
                               constant Qwen4RouterParams& p [[buffer(4)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float values[MACINFER_QWEN4_ROUTER_THREADS / 32];
    threadgroup uint indexes[MACINFER_QWEN4_ROUTER_THREADS / 32];
    threadgroup uint picked[MACINFER_QWEN4_MAX_TOP_K];
    threadgroup float picked_prob[MACINFER_QWEN4_MAX_TOP_K];
    const Qwen4RouterParams copy = p;
    qwen4_route(logits, experts, weights, bonus, true, copy, values, indexes, picked, picked_prob,
                tid, simdgroup, lane);
}

// y = W x, W BF16 [rows][cols], one threadgroup of 256 threads per row: for matrices with few
// rows and long rows, such as the gated residual's down and injection matrices, where one SIMD
// group per row leaves most of the GPU idle. The 8 SIMD groups' sums add in order.
kernel void qwen4_matvec_bf16_wide(device const ushort4* w [[buffer(0)]],
                                   device const float4* x [[buffer(1)]],
                                   device float* y [[buffer(2)]],
                                   constant Qwen4MatvecParams& p [[buffer(3)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint simdgroup [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) {
        return;
    }
    const uint cols = QWEN4_CONST_OR(kQwen4FcMatvecCols, p.cols);
    const uint quads = cols / 4;
    device const ushort4* w_row = w + ulong(row) * quads;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint q = tid;
    for (; q + kQwen4Threads < quads; q += kQwen4Threads * 2) {
        const ushort4 w0 = w_row[q];
        const ushort4 w1 = w_row[q + kQwen4Threads];
        sum0 += metal::dot(qwen4_bf16x4(w0), x[q]);
        sum1 += metal::dot(qwen4_bf16x4(w1), x[q + kQwen4Threads]);
    }
    if (q < quads) {
        sum0 += metal::dot(qwen4_bf16x4(w_row[q]), x[q]);
    }
    float sum = sum0 + sum1;
    threadgroup float partial[kQwen4SimdGroups];
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        partial[simdgroup] = sum;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint g = 0; g < kQwen4SimdGroups; ++g) {
            total += partial[g];
        }
        y[row] = total;
    }
}

// out = silu(gate) * up, one thread per value (moe.cpp: expert).
kernel void qwen4_swiglu(device const float* gate [[buffer(0)]],
                         device const float* up [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant Qwen4SwigluParams& p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = qwen4_silu(gate[i]) * up[i];
    }
}

// out = scale * y (first) or out += scale * y, one thread per value (moe.cpp). The scale is a
// router weight, or sigmoid(gate) for the shared expert. With use_gate, out = scale * y.
kernel void qwen4_accumulate(device const float* y [[buffer(0)]],
                             device const float* weights [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant Qwen4AccumulateParams& p [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= p.count) {
        return;
    }
    const bool use_gate = QWEN4_CONST_OR(kQwen4FcUseGate, p.use_gate != 0);
    if (use_gate) {
        out[i] = qwen4_sigmoid(weights[0]) * y[i];
    } else {
        out[i] += weights[p.index] * y[i];
    }
}

// One step of a depthwise causal convolution with SiLU (ops.cpp: CausalConv::run), one thread
// per channel. The state ring has state_rows rows of the last inputs, oldest at row `head`;
// the step reads it, then writes the new input over the oldest row. The host moves `head` on.
kernel void qwen4_conv_step(device const float* x [[buffer(0)]],
                            device float* state [[buffer(1)]],
                            device const float* weight [[buffer(2)]],
                            device float* out [[buffer(3)]],
                            constant Qwen4ConvParams& p [[buffer(4)]],
                            uint c [[thread_position_in_grid]]) {
    const uint channels = QWEN4_CONST_OR(kQwen4FcConvChannels, p.channels);
    const uint taps = QWEN4_CONST_OR(kQwen4FcConvTaps, p.taps);
    const uint dilation = QWEN4_CONST_OR(kQwen4FcConvDilation, p.dilation);
    const uint state_rows = QWEN4_CONST_OR(kQwen4FcConvStateRows, p.state_rows);
    if (c >= channels) {
        return;
    }
    // Tap k reads (taps - 1 - k) * dilation tokens back. Back d is ring row head + rows - d.
    float sum = weight[c * taps + taps - 1] * x[c];
    for (uint k = 0; k + 1 < taps; ++k) {
        const uint back = (taps - 1 - k) * dilation;
        const uint row = (p.head + state_rows - back) % state_rows;
        sum += weight[c * taps + k] * state[ulong(row) * channels + c];
    }
    out[c] = qwen4_silu(sum);
    state[ulong(p.head) * channels + c] = x[c];
}

// Writes one token's keys and values into the bfloat16 cache at row `position`.
kernel void qwen4_store_kv(device const float* k [[buffer(0)]],
                           device const float* v [[buffer(1)]],
                           device ushort* keys [[buffer(2)]],
                           device ushort* values [[buffer(3)]],
                           constant Qwen4StoreKvParams& p [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
    if (i < p.size) {
        keys[ulong(p.position) * p.size + i] = qwen4_to_bf16(k[i]);
        values[ulong(p.position) * p.size + i] = qwen4_to_bf16(v[i]);
    }
}

// Splits the query projection: q_full [heads][query | gate] into queries [heads][head_dim]
// and gates [heads][head_dim], one thread per value (attention.cpp).
kernel void qwen4_split_query(device const float* q_full [[buffer(0)]],
                              device float* queries [[buffer(1)]],
                              device float* gates [[buffer(2)]],
                              constant Qwen4SplitQueryParams& p [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    const uint head_dim = QWEN4_CONST_OR(kQwen4FcHeadDim, p.head_dim);
    if (i >= p.heads * head_dim) {
        return;
    }
    const uint head = i / head_dim;
    const uint d = i % head_dim;
    queries[i] = q_full[head * 2 * head_dim + d];
    gates[i] = q_full[head * 2 * head_dim + head_dim + d];
}

// The gate of the n-gram layer (ple.cpp), one threadgroup of 256 threads per stream: the
// stream's normed key and query give one gate, which scales the value into the stream's row.
kernel void qwen4_ple_gate(device const float* key [[buffer(0)]],
                           device const float* query [[buffer(1)]],
                           device const float* value [[buffer(2)]],
                           device float* gated [[buffer(3)]],
                           constant Qwen4PleGateParams& p [[buffer(4)]],
                           uint stream [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint hidden = QWEN4_CONST_OR(kQwen4FcHidden, p.hidden);
    const uint streams = QWEN4_CONST_OR(kQwen4FcStreams, p.streams);
    if (stream >= streams) {
        return;
    }
    device const float* k = key + ulong(stream) * hidden;
    device const float* q = query + ulong(stream) * hidden;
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
    device float* out = gated + ulong(stream) * hidden;
    for (uint j = tid; j < hidden; j += kQwen4Threads) {
        out[j] = gate * value[j];
    }
}

// h = silu(gate x) * up x for BF16 matrices, one SIMD group per row: the shared expert's gate
// and up products and its SwiGLU in one dispatch (moe.cpp: expert).
kernel void qwen4_gate_up_bf16(device const ushort4* gate [[buffer(0)]],
                               device const ushort4* up [[buffer(1)]],
                               device const float4* x [[buffer(2)]],
                               device float* h [[buffer(3)]],
                               constant Qwen4GateUpParams& p [[buffer(4)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = QWEN4_CONST_OR(kQwen4FcSharedInter, p.rows);
    const uint cols = QWEN4_CONST_OR(kQwen4FcHidden, p.cols);
    const uint row = group * kQwen4RowsPerGroup + simdgroup;
    if (row >= rows) {
        return;
    }
    const uint quads = cols / 4;
    device const ushort4* g = gate + ulong(row) * quads;
    device const ushort4* u = up + ulong(row) * quads;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        const float4 xv = x[q];
        g_sum += metal::dot(qwen4_bf16x4(g[q]), xv);
        u_sum += metal::dot(qwen4_bf16x4(u[q]), xv);
    }
    g_sum = metal::simd_sum(g_sum);
    u_sum = metal::simd_sum(u_sum);
    if (lane == 0) {
        h[row] = qwen4_silu(g_sum) * u_sum;
    }
}

// The gate and up rows of every routed expert of the token, and their SwiGLU (moe.cpp:
// expert): h[k][row] = silu(gate_k x) * up_k x. One SIMD group per row of one expert;
// groups_per_product threadgroups per expert. A weight is code * scale, as in
// qwen4_matvec_fp8.
kernel void qwen4_experts_gate_up(device const float4* x [[buffer(0)]],
                                  device float* h [[buffer(1)]],
                                  device const Qwen4ExpertProduct* products [[buffer(2)]],
                                  constant Qwen4ExpertParams& p [[buffer(3)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint simdgroup [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint hidden = QWEN4_CONST_OR(kQwen4FcHidden, p.hidden);
    const uint inter = QWEN4_CONST_OR(kQwen4FcInter, p.inter);
    const uint products_count = QWEN4_CONST_OR(kQwen4FcExpertsK, p.products);
    const uint in_block_rows = QWEN4_CONST_OR(kQwen4FcInBlockRows, p.in_block_rows);
    const uint in_block_cols = QWEN4_CONST_OR(kQwen4FcInBlockCols, p.in_block_cols);
    const uint groups_per_product = kQwen4FcInter_defined
                                        ? ((inter + kQwen4RowsPerGroup - 1) / kQwen4RowsPerGroup)
                                        : p.groups_per_product;
    const uint k = group / groups_per_product;
    const uint row = (group % groups_per_product) * kQwen4RowsPerGroup + simdgroup;
    if (k >= products_count || row >= inter) {
        return;
    }
    const Qwen4ExpertProduct e = products[k];
    const uint quads = hidden / 4;
    const uint quads_per_block = in_block_cols / 4;
    const uint scale_cols = hidden / in_block_cols;
    device const uchar4* g = reinterpret_cast<device const uchar4*>(e.gate) + ulong(row) * quads;
    device const uchar4* u = reinterpret_cast<device const uchar4*>(e.up) + ulong(row) * quads;
    device const float* g_scales = e.gate_scales + (row / in_block_rows) * scale_cols;
    device const float* u_scales = e.up_scales + (row / in_block_rows) * scale_cols;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    // When block_cols == 128 (quads_per_block == 32), each SIMD iteration advances exactly one
    // scale block, removing integer division and hoisting the 256x unscale to once per row.
    if (quads_per_block == 32) {
        for (uint q = lane, b = 0; q < quads; q += 32, ++b) {
            const float4 xv = x[q];
            g_sum = metal::fma(metal::dot(qwen4_e4m3x4_raw(g[q]), xv), g_scales[b], g_sum);
            u_sum = metal::fma(metal::dot(qwen4_e4m3x4_raw(u[q]), xv), u_scales[b], u_sum);
        }
    } else {
        for (uint q = lane; q < quads; q += 32) {
            const float4 xv = x[q];
            const uint block = q / quads_per_block;
            g_sum = metal::fma(metal::dot(qwen4_e4m3x4_raw(g[q]), xv), g_scales[block], g_sum);
            u_sum = metal::fma(metal::dot(qwen4_e4m3x4_raw(u[q]), xv), u_scales[block], u_sum);
        }
    }
    g_sum = metal::simd_sum(g_sum) * 256.0f;
    u_sum = metal::simd_sum(u_sum) * 256.0f;
    if (lane == 0) {
        h[k * inter + row] = qwen4_silu(g_sum) * u_sum;
    }
}

// The output of the expert block (moe.cpp): out[row] = sigmoid(shared_gate) * shared_y[row]
// + the sum over the routed experts k of weights[k] * (down_k h_k)[row]. One SIMD group per
// output row.
kernel void qwen4_experts_down(device const float* h [[buffer(0)]],
                               device const float* weights [[buffer(1)]],
                               device const float* shared_y [[buffer(2)]],
                               device const float* shared_gate [[buffer(3)]],
                               device float* out [[buffer(4)]],
                               device const Qwen4ExpertProduct* products [[buffer(5)]],
                               constant Qwen4ExpertParams& p [[buffer(6)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint hidden = QWEN4_CONST_OR(kQwen4FcHidden, p.hidden);
    const uint inter = QWEN4_CONST_OR(kQwen4FcInter, p.inter);
    const uint products_count = QWEN4_CONST_OR(kQwen4FcExpertsK, p.products);
    const uint out_block_rows = QWEN4_CONST_OR(kQwen4FcOutBlockRows, p.out_block_rows);
    const uint out_block_cols = QWEN4_CONST_OR(kQwen4FcOutBlockCols, p.out_block_cols);
    const uint row = group * kQwen4RowsPerGroup + simdgroup;
    if (row >= hidden) {
        return;
    }
    const uint quads = inter / 4;
    const uint quads_per_block = out_block_cols / 4;
    const uint scale_cols = inter / out_block_cols;
    float total = 0.0f;
    for (uint k = 0; k < products_count; ++k) {
        const Qwen4ExpertProduct e = products[k];
        device const uchar4* d =
            reinterpret_cast<device const uchar4*>(e.down) + ulong(row) * quads;
        device const float* d_scales = e.down_scales + (row / out_block_rows) * scale_cols;
        device const float4* hk = reinterpret_cast<device const float4*>(h + k * inter);
        float sum = 0.0f;
        if (quads_per_block == 32) {
            for (uint q = lane, b = 0; q < quads; q += 32, ++b) {
                sum = metal::fma(metal::dot(qwen4_e4m3x4_raw(d[q]), hk[q]), d_scales[b], sum);
            }
        } else {
            for (uint q = lane; q < quads; q += 32) {
                sum = metal::fma(metal::dot(qwen4_e4m3x4_raw(d[q]), hk[q]),
                                 d_scales[q / quads_per_block], sum);
            }
        }
        total += (weights[k] * 256.0f) * metal::simd_sum(sum);
    }
    if (lane == 0) {
        out[row] = qwen4_sigmoid(shared_gate[0]) * shared_y[row] + total;
    }
}

// The down product of the gated residual and its inject product (residual.cpp), a threadgroup
// of 256 threads per output row: `rank` rows of D, whose outputs become silu(y * scale) for
// qwen4_mix_up, then `inject_rows` rows of I. Both read the same normed streams, so one
// dispatch does both, and the silu runs once per value.
kernel void qwen4_mix_down(device const ushort4* down [[buffer(0)]],
                           device const ushort4* inject_w [[buffer(1)]],
                           device const float4* x [[buffer(2)]],
                           device float* low [[buffer(3)]],
                           device float* inject [[buffer(4)]],
                           constant Qwen4MixDownParams& p [[buffer(5)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint rank = QWEN4_CONST_OR(kQwen4FcHcRank, p.rank);
    const uint cols = (kQwen4FcHidden_defined && kQwen4FcStreams_defined)
                          ? (kQwen4FcHidden * kQwen4FcStreams)
                          : p.cols;
    if (row >= rank + p.inject_rows) {
        return;
    }
    const uint quads = cols / 4;
    const bool is_down = row < rank;
    device const ushort4* w_row =
        is_down ? down + ulong(row) * quads : inject_w + ulong(row - rank) * quads;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint q = tid;
    for (; q + kQwen4Threads < quads; q += kQwen4Threads * 2) {
        const ushort4 w0 = w_row[q];
        const ushort4 w1 = w_row[q + kQwen4Threads];
        sum0 += metal::dot(qwen4_bf16x4(w0), x[q]);
        sum1 += metal::dot(qwen4_bf16x4(w1), x[q + kQwen4Threads]);
    }
    if (q < quads) {
        sum0 += metal::dot(qwen4_bf16x4(w_row[q]), x[q]);
    }
    float sum = sum0 + sum1;
    threadgroup float partial[kQwen4SimdGroups];
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        partial[simdgroup] = sum;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint g = 0; g < kQwen4SimdGroups; ++g) {
            total += partial[g];
        }
        if (is_down) {
            low[row] = qwen4_silu(total * p.scale);
        } else {
            inject[row - rank] = total;
        }
    }
}

// The up product and the stream mix of the gated residual (residual.cpp), one SIMD group per
// hidden value j. The SIMD group's lanes split into `streams` groups of 32 / streams lanes,
// and lane group s computes row s * hidden + j of U against `low`. A lane group adds up its
// row with shuffles, then the SIMD group adds sigmoid(row) * normed[s][j] over the streams.
// With qwen4_mix_down, two dispatches do what four did: the down product, the silu, the up
// product and the stream mix. 32 must be a multiple of streams, and rank of 4.
kernel void qwen4_mix_up(device const ushort4* up [[buffer(0)]],
                         device const float4* low [[buffer(1)]],
                         device const float* normed [[buffer(2)]],
                         device float* mixed [[buffer(3)]],
                         constant Qwen4MixUpParams& p [[buffer(4)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint simdgroup [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint hidden = QWEN4_CONST_OR(kQwen4FcHidden, p.hidden);
    const uint streams = QWEN4_CONST_OR(kQwen4FcStreams, p.streams);
    const uint rank = QWEN4_CONST_OR(kQwen4FcHcRank, p.rank);
    const uint j = group * kQwen4RowsPerGroup + simdgroup;
    if (j >= hidden) {
        return; // the whole SIMD group leaves together, so the shuffles see every lane
    }
    const uint width = 32 / streams; // lanes per row
    const uint s = lane / width;
    const uint sub = lane % width;
    const uint quads = rank / 4;
    device const ushort4* w_row = up + (ulong(s) * hidden + j) * quads;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint q = sub;
    for (; q + width < quads; q += width * 2) {
        const ushort4 w0 = w_row[q];
        const ushort4 w1 = w_row[q + width];
        sum0 += metal::dot(qwen4_bf16x4(w0), low[q]);
        sum1 += metal::dot(qwen4_bf16x4(w1), low[q + width]);
    }
    if (q < quads) {
        sum0 += metal::dot(qwen4_bf16x4(w_row[q]), low[q]);
    }
    float sum = sum0 + sum1;
    for (uint offset = width / 2; offset > 0; offset /= 2) {
        sum += metal::simd_shuffle_xor(sum, ushort(offset));
    }
    const float weighted = sub == 0 ? qwen4_sigmoid(sum) * normed[s * hidden + j] : 0.0f;
    const float total = metal::simd_sum(weighted);
    if (lane == 0) {
        mixed[j] = total / float(streams);
    }
}
