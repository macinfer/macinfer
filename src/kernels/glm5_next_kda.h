// Kimi Delta Attention (KDA) kernel for GLM-5.3-Flash decode (design doc: Kernels; issue #26
// Stage 4). Ports kda.cpp after the causal conv1d step. engine.metal includes this file.
//
// One threadgroup per head, dim * MACINFER_GLM5_NEXT_KDA_PARTS threads. Unlike Gated DeltaNet's
// scalar decay per head, KDA applies a per-channel forget gate decay[i] along the key axis i of
// S[i, j].
#pragma once

#include "glm5_next_common.h"

kernel void glm5_next_kda_step(device const float* conv_qkv [[buffer(0)]],
                               device const float* f [[buffer(1)]],
                               device const float* b [[buffer(2)]],
                               device const float* gate [[buffer(3)]],
                               device const float* a_log [[buffer(4)]],
                               device const float* dt_bias [[buffer(5)]],
                               device const float* o_norm [[buffer(6)]],
                               device float* state [[buffer(7)]],
                               device float* out [[buffer(8)]],
                               constant Glm5NextKdaParams& p [[buffer(9)]],
                               uint h [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint threads [[threads_per_threadgroup]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kParts = MACINFER_GLM5_NEXT_KDA_PARTS;
    constexpr uint kMaxDim = MACINFER_GLM5_NEXT_MAX_KDA_DIM;
    constexpr uint kMaxRows = kMaxDim / kParts;

    const uint heads = GLM5_CONST_OR(kGlm5FcKdaHeads, p.heads);
    const uint dim = GLM5_CONST_OR(kGlm5FcKdaDim, p.dim);
    const bool has_lower_bound = GLM5_CONST_OR(kGlm5FcKdaHasLowerBound, p.has_lower_bound != 0);
    const uint tg_threads = kGlm5FcKdaDim_defined ? (dim * kParts) : threads;

    threadgroup float q[kMaxDim];
    threadgroup float k[kMaxDim];
    threadgroup float decay[kMaxDim];
    threadgroup float partial[32];
    threadgroup float sums[kParts * kMaxDim];

    const uint qkv_dim = heads * dim;
    device const float* q_in = conv_qkv + h * dim;
    device const float* k_in = conv_qkv + qkv_dim + h * dim;
    device const float* v_in = conv_qkv + 2 * qkv_dim + h * dim;
    device const float* fh = f + h * dim;
    device const float* dt = dt_bias + h * dim;

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    const float decay_rate = metal::precise::exp(a_log[h]);
    for (uint i = tid; i < dim; i += tg_threads) {
        q[i] = q_in[i];
        k[i] = k_in[i];
        q_sq += q[i] * q[i];
        k_sq += k[i] * k[i];
        const float g_in = fh[i] + dt[i];
        const float g_val = has_lower_bound ? p.lower_bound * glm5_sigmoid(decay_rate * g_in)
                                            : -decay_rate * glm5_softplus(g_in);
        decay[i] = metal::precise::exp(g_val);
    }
    const float q_total = glm5_group_sum(q_sq, partial, tg_threads, simdgroup, lane);
    const float k_total = glm5_group_sum(k_sq, partial, tg_threads, simdgroup, lane);
    const float q_inv = 1.0f / metal::precise::sqrt(q_total + 1e-6f);
    const float k_inv = 1.0f / metal::precise::sqrt(k_total + 1e-6f);
    const float q_scale = 1.0f / metal::precise::sqrt(float(dim));
    for (uint i = tid; i < dim; i += tg_threads) {
        q[i] = q[i] * q_inv * q_scale;
        k[i] = k[i] * k_inv;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const float beta = glm5_sigmoid(b[h]);
    const uint j = tid % dim;
    const uint part = tid / dim;
    const uint rows = dim / kParts;
    const uint first = part * rows;
    device float* s = state + ulong(h) * dim * dim + ulong(first) * dim + j;

    float held[kMaxRows];
    float kv = 0.0f;
    for (uint r = 0; r < rows; ++r) {
        const uint idx = first + r;
        held[r] = s[r * dim] * decay[idx];
        kv += held[r] * k[idx];
    }
    sums[part * dim + j] = kv;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    kv = 0.0f;
    for (uint other = 0; other < kParts; ++other) {
        kv += sums[other * dim + j];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const float delta = (v_in[j] - kv) * beta;
    float value = 0.0f;
    for (uint r = 0; r < rows; ++r) {
        const uint idx = first + r;
        const float updated = held[r] + k[idx] * delta;
        s[r * dim] = updated;
        value += updated * q[idx];
    }
    sums[part * dim + j] = value;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    value = 0.0f;
    for (uint other = 0; other < kParts; ++other) {
        value += sums[other * dim + j];
    }

    const float norm_sq =
        glm5_group_sum(part == 0 ? value * value : 0.0f, partial, tg_threads, simdgroup, lane);
    if (part == 0) {
        const float inv = 1.0f / metal::precise::sqrt(norm_sq / float(dim) + p.eps);
        const uint at = h * dim + j;
        out[at] = o_norm[j] * (value * inv) * glm5_sigmoid(gate[at]);
    }
}
