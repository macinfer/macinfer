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
    const uint quads = p.cols / 4;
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
    const uint quads = p.cols / 4;
    const uint quads_per_block = p.block_cols / 4;
    device const uchar4* w_row = w + ulong(row) * quads;
    device const float* row_scales = scales + ulong(row / p.block_rows) * p.scale_cols;
    float sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        const float scale = row_scales[q / quads_per_block];
        sum += metal::dot(qwen4_e4m3x4(w_row[q]) * scale, x[q]);
    }
    sum = metal::simd_sum(sum);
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
    device const float* xr = x + ulong(row) * p.group;
    float squares = 0.0f;
    for (uint c = tid; c < p.group; c += kQwen4Threads) {
        squares += xr[c] * xr[c];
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
    const float scale = 1.0f / metal::precise::sqrt(total / float(p.group) + p.eps);
    device const float* wr = weight + (ulong(row) * p.group) % p.weight_size;
    device float* outr = out + ulong(row) * p.group;
    for (uint c = tid; c < p.group; c += kQwen4Threads) {
        outr[c] = xr[c] * scale * (1.0f + wr[c]);
    }
}

// x = silu(x * scale), one thread per value (residual.cpp: the low-rank gate).
kernel void qwen4_silu_scale(device float* x [[buffer(0)]],
                             constant Qwen4SiluScaleParams& p [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        x[i] = qwen4_silu(x[i] * p.scale);
    }
}

// The block input of the gated residual (residual.cpp: gated_mix): the mean over the streams
// of sigmoid(gate) * normed, one thread per hidden value, the streams summed in order.
kernel void qwen4_stream_mix(device const float* normed [[buffer(0)]],
                             device const float* gate [[buffer(1)]],
                             device float* mixed [[buffer(2)]],
                             constant Qwen4StreamMixParams& p [[buffer(3)]],
                             uint j [[thread_position_in_grid]]) {
    if (j >= p.hidden) {
        return;
    }
    float sum = 0.0f;
    for (uint s = 0; s < p.streams; ++s) {
        const uint i = s * p.hidden + j;
        sum += qwen4_sigmoid(gate[i]) * normed[i];
    }
    mixed[j] = sum / float(p.streams);
}

// streams[s][j] += 2 * sigmoid(inject[s] / streams) * out[j], one thread per stream value
// (residual.cpp: the injection weights and add_injection).
kernel void qwen4_inject(device float* streams [[buffer(0)]],
                         device const float* out [[buffer(1)]],
                         device const float* inject [[buffer(2)]],
                         constant Qwen4InjectParams& p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= p.hidden * p.streams) {
        return;
    }
    const uint s = i / p.hidden;
    const float weight = 2.0f * qwen4_sigmoid(inject[s] / float(p.streams));
    streams[i] += weight * out[i % p.hidden];
}

// RoPE on the first rotary_dim values of each head, value i paired with value i + rotary_dim
// / 2 (ops.cpp: Rope::apply), one thread per pair and head. The host gives the frequencies.
kernel void qwen4_rope(device float* x [[buffer(0)]],
                       device const float* inv_freq [[buffer(1)]],
                       constant Qwen4RopeParams& p [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    const uint half_dim = p.rotary_dim / 2;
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
// threadgroup of 256 threads, one thread per expert; thread 0 picks.
kernel void qwen4_router(device const float* logits [[buffer(0)]],
                         device uint* experts [[buffer(1)]],
                         device float* weights [[buffer(2)]],
                         constant Qwen4RouterParams& p [[buffer(3)]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float probs[MACINFER_QWEN4_ROUTER_THREADS];
    if (tid < p.experts) {
        probs[tid] = logits[tid];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid != 0) {
        return;
    }
    float peak = probs[0];
    for (uint e = 1; e < p.experts; ++e) {
        peak = metal::max(peak, probs[e]);
    }
    float sum = 0.0f;
    for (uint e = 0; e < p.experts; ++e) {
        probs[e] = metal::precise::exp(probs[e] - peak);
        sum += probs[e];
    }
    for (uint e = 0; e < p.experts; ++e) {
        probs[e] /= sum;
    }
    uint picked[MACINFER_QWEN4_MAX_TOP_K];
    float chosen = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        uint best = 0;
        float best_prob = -1.0f;
        for (uint e = 0; e < p.experts; ++e) {
            bool taken = false;
            for (uint j = 0; j < k; ++j) {
                taken = taken || picked[j] == e;
            }
            if (!taken && probs[e] > best_prob) {
                best = e;
                best_prob = probs[e];
            }
        }
        picked[k] = best;
        chosen += best_prob;
    }
    for (uint k = 0; k < p.top_k; ++k) {
        experts[k] = picked[k];
        weights[k] = p.normalize != 0 ? probs[picked[k]] / chosen : probs[picked[k]];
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
    if (p.use_gate != 0) {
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
    if (c >= p.channels) {
        return;
    }
    // Tap k reads (taps - 1 - k) * dilation tokens back. Back d is ring row head + rows - d.
    float sum = weight[c * p.taps + p.taps - 1] * x[c];
    for (uint k = 0; k + 1 < p.taps; ++k) {
        const uint back = (p.taps - 1 - k) * p.dilation;
        const uint row = (p.head + p.state_rows - back) % p.state_rows;
        sum += weight[c * p.taps + k] * state[ulong(row) * p.channels + c];
    }
    out[c] = qwen4_silu(sum);
    state[ulong(p.head) * p.channels + c] = x[c];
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
    if (i >= p.heads * p.head_dim) {
        return;
    }
    const uint head = i / p.head_dim;
    const uint d = i % p.head_dim;
    queries[i] = q_full[head * 2 * p.head_dim + d];
    gates[i] = q_full[head * 2 * p.head_dim + p.head_dim + d];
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
    if (stream >= p.streams) {
        return;
    }
    device const float* k = key + ulong(stream) * p.hidden;
    device const float* q = query + ulong(stream) * p.hidden;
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
    device float* out = gated + ulong(stream) * p.hidden;
    for (uint j = tid; j < p.hidden; j += kQwen4Threads) {
        out[j] = gate * value[j];
    }
}
