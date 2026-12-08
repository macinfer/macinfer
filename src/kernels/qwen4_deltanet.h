// The Gated DeltaNet kernel of Qwen 4 decode (design doc: Kernels, milestone 11): one token
// of deltanet.cpp, after the causal convolution. engine.metal includes this file.
//
// One threadgroup per value head. The head's state is a float32 [key dim][value dim] matrix.
// MACINFER_QWEN4_DELTANET_PARTS threads share column j: part p holds rows
// p * key dim / 4 ... (p + 1) * key dim / 4 - 1 of the column in registers. The step is:
//   pass 1:  S[i][j] = S[i][j] * decay, and kv = sum of S[i][j] * k[i]
//   pass 2:  S[i][j] += k[i] * (v[j] - kv) * beta, and out = sum of S[i][j] * q[i]
// Each part sums its rows, and the parts' sums meet in threadgroup memory, so each thread reads
// and writes its state values once. The queries and keys of the head's key head have unit
// length first, and the queries are divided by sqrt(key dim). The gated norm of the output
// closes the step.
//
// One thread per column, walking all 128 rows twice, read the state twice and kept only 4,096
// threads busy: 1.4 ms per token for 30 layers, three times what the state's bytes need.
#pragma once

#include "qwen4_common.h"

// The sum of `value` over the threadgroup's threads, the same for every thread.
inline float qwen4_group_sum(float value, threadgroup float* partial, uint threads, uint simdgroup,
                             uint lane) {
    value = metal::simd_sum(value);
    if (lane == 0) {
        partial[simdgroup] = value;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < (threads + 31) / 32; ++g) {
        total += partial[g];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return total;
}

// qkv: [2 * key size + value size] after the convolution. a, b: [value heads] from in_proj_a
// and in_proj_b. z: [value size] from in_proj_z. out: [value size], before out_proj. The
// threadgroup has value dim * MACINFER_QWEN4_DELTANET_PARTS threads, and key dim is a multiple
// of MACINFER_QWEN4_DELTANET_PARTS.
kernel void qwen4_deltanet_step(device const float* qkv [[buffer(0)]],
                                device const float* a [[buffer(1)]],
                                device const float* b [[buffer(2)]],
                                device const float* z [[buffer(3)]],
                                device const float* a_log [[buffer(4)]],
                                device const float* dt_bias [[buffer(5)]],
                                device const float* norm [[buffer(6)]],
                                device float* state [[buffer(7)]],
                                device float* out [[buffer(8)]],
                                constant Qwen4DeltaNetParams& p [[buffer(9)]],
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
    const uint kh = h / (value_heads / key_heads);
    device const float* q_in = qkv + kh * key_dim;
    device const float* k_in = qkv + key_size + kh * key_dim;
    device const float* v_in = qkv + 2 * key_size + h * value_dim;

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
    // ops.cpp: l2_norm with eps 1e-6, then the queries times 1 / sqrt(key dim).
    const float q_inv = 1.0f / metal::precise::sqrt(q_total + 1e-6f);
    const float k_inv = 1.0f / metal::precise::sqrt(k_total + 1e-6f);
    const float q_scale = 1.0f / metal::precise::sqrt(float(key_dim));
    for (uint i = tid; i < key_dim; i += tg_threads) {
        q[i] = q[i] * q_inv * q_scale;
        k[i] = k[i] * k_inv;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const float beta = qwen4_sigmoid(b[h]);
    const float g = -metal::precise::exp(a_log[h]) * qwen4_softplus(a[h] + dt_bias[h]);
    const float decay = metal::precise::exp(g);
    const uint j = tid % value_dim;
    const uint part = tid / value_dim;
    const uint rows = key_dim / kParts;
    const uint first = part * rows;
    device float* s = state + ulong(h) * key_dim * value_dim + ulong(first) * value_dim + j;
    float held[kMaxRows];
    float kv = 0.0f;
    for (uint r = 0; r < rows; ++r) {
        held[r] = s[r * value_dim] * decay;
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
        const float updated = held[r] + k[first + r] * delta;
        s[r * value_dim] = updated;
        value += updated * q[first + r];
    }
    sums[part * value_dim + j] = value;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    value = 0.0f;
    for (uint other = 0; other < kParts; ++other) {
        value += sums[other * value_dim + j];
    }
    // The gated norm (ops.cpp: gated_rms_norm): weight * (x * inv) * sigmoid(z). Part 0 of
    // each column writes it.
    const float total =
        qwen4_group_sum(part == 0 ? value * value : 0.0f, partial, tg_threads, simdgroup, lane);
    if (part == 0) {
        const float inv = 1.0f / metal::precise::sqrt(total / float(value_dim) + p.eps);
        const uint at = h * value_dim + j;
        out[at] = norm[j] * (value * inv) * qwen4_sigmoid(z[at]);
    }
}
