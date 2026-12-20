// Gated DeltaProduct (GDP) linear attention kernels for Mistral 5 decode (design doc: Kernels).
// engine.metal includes this file.
#pragma once

#include "mistral5_common.h"

// Width-4 causal depthwise conv1d + SiLU on concatenated [q, k, v], updating a circular state
// buffer of [state_rows][channels].
kernel void mistral5_conv_step(device const float* q_raw [[buffer(0)]],
                               device const float* k_raw [[buffer(1)]],
                               device const float* v_raw [[buffer(2)]],
                               device float* conv_state [[buffer(3)]],
                               device const float* conv_weight [[buffer(4)]],
                               device float* out [[buffer(5)]],
                               constant Mistral5ConvParams& p [[buffer(6)]],
                               uint c [[thread_position_in_grid]]) {
    const uint channels = p.q_width + p.k_width + p.v_width;
    if (c >= channels) {
        return;
    }
    float current = 0.0f;
    if (c < p.q_width) {
        current = q_raw[c];
    } else if (c < p.q_width + p.k_width) {
        current = k_raw[c - p.q_width];
    } else {
        current = v_raw[c - p.q_width - p.k_width];
    }

    device const float* w = conv_weight + ulong(c) * p.taps;
    float acc = 0.0f;
    for (uint t = 0; t < p.state_rows; ++t) {
        const uint row = (p.head + t) % p.state_rows;
        acc += conv_state[ulong(row) * channels + c] * w[t];
    }
    acc += current * w[p.taps - 1];
    out[c] = m5_silu(acc);
    conv_state[ulong(p.head) * channels + c] = current;
}

// Gated DeltaProduct recurrent step for one token: one 128-thread threadgroup (4 SIMD groups) per
// head. Each SIMD group holds its assigned rows of S[h][v_dim][k_dim] in registers across all
// num_householder updates, reading and writing device memory once per token.
kernel void mistral5_gdp_step(device const float* conv_qkv [[buffer(0)]],
                              device const float* gate [[buffer(1)]],
                              device const float* decay_raw [[buffer(2)]],
                              device const float* beta_raw [[buffer(3)]],
                              device const float* a_log [[buffer(4)]],
                              device const float* dt_bias [[buffer(5)]],
                              device const float* o_norm [[buffer(6)]],
                              device float* state [[buffer(7)]],
                              device float* out [[buffer(8)]],
                              constant Mistral5GdpParams& p [[buffer(9)]],
                              uint h [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint threads [[threads_per_threadgroup]],
                              uint simdgroup [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (h >= p.heads) {
        return;
    }
    constexpr uint kMaxK = MACINFER_MISTRAL5_MAX_GDP_KDIM;
    constexpr uint kMaxV = MACINFER_MISTRAL5_MAX_GDP_VDIM;
    constexpr uint kMaxHh = MACINFER_MISTRAL5_MAX_HOUSEHOLDER;

    threadgroup float q_sh[kMaxK];
    threadgroup float k_sh[kMaxHh * kMaxK];
    threadgroup float v_sh[kMaxHh * kMaxV];
    threadgroup float beta_sh[kMaxHh];
    threadgroup float out_sh[kMaxV];
    threadgroup float partial[32];

    const uint q_width = p.heads * p.k_dim;
    const uint k_width = p.heads * p.num_householder * p.k_dim;
    device const float* q_in = conv_qkv + h * p.k_dim;
    device const float* k_in = conv_qkv + q_width + h * p.num_householder * p.k_dim;
    device const float* v_in = conv_qkv + q_width + k_width + h * p.num_householder * p.v_dim;

    // Load and L2-normalize q[h] (scaled by k_dim^-0.5).
    float q_sq = 0.0f;
    for (uint i = tid; i < p.k_dim; i += threads) {
        const float val = q_in[i];
        q_sh[i] = val;
        q_sq += val * val;
    }
    const float q_inv = (1.0f / metal::precise::sqrt(m5_group_sum(q_sq, partial, threads, simdgroup,
                                                                  lane) +
                                                     1e-6f)) *
                        (1.0f / metal::precise::sqrt(float(p.k_dim)));
    for (uint i = tid; i < p.k_dim; i += threads) {
        q_sh[i] *= q_inv;
    }

    // Load and L2-normalize each Householder key k[h, p_idx], plus v[h, p_idx] and beta[h, p_idx].
    for (uint p_idx = 0; p_idx < p.num_householder; ++p_idx) {
        float k_sq = 0.0f;
        for (uint i = tid; i < p.k_dim; i += threads) {
            const float val = k_in[p_idx * p.k_dim + i];
            k_sh[p_idx * kMaxK + i] = val;
            k_sq += val * val;
        }
        const float k_inv =
            1.0f / metal::precise::sqrt(m5_group_sum(k_sq, partial, threads, simdgroup, lane) +
                                        1e-6f);
        for (uint i = tid; i < p.k_dim; i += threads) {
            k_sh[p_idx * kMaxK + i] *= k_inv;
        }
        for (uint i = tid; i < p.v_dim; i += threads) {
            v_sh[p_idx * kMaxV + i] = v_in[p_idx * p.v_dim + i];
        }
    }
    if (tid < p.num_householder) {
        beta_sh[tid] = m5_sigmoid(beta_raw[h * p.num_householder + tid]);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    // Scalar softplus decay per head.
    float log_decay = -metal::precise::exp(a_log[h]) * m5_softplus(decay_raw[h] + dt_bias[h]);
    if (p.has_lower_bound != 0) {
        log_decay = metal::max(log_decay, p.lower_bound);
    }
    const float decay = metal::precise::exp(log_decay);

    // Each SIMD group processes a strided subset of v_dim rows of S[h][v_dim][k_dim].
    const uint num_sg = threads / 32;
    const uint chunks = (p.k_dim + 31) / 32;
    device float* s_head = state + ulong(h) * p.v_dim * p.k_dim;

    for (uint dv = simdgroup; dv < p.v_dim; dv += num_sg) {
        device float* s_row = s_head + ulong(dv) * p.k_dim;
        float reg[kMaxK / 32];
        for (uint c = 0; c < chunks; ++c) {
            const uint dk = c * 32 + lane;
            reg[c] = dk < p.k_dim ? s_row[dk] * decay : 0.0f;
        }

        for (uint p_idx = 0; p_idx < p.num_householder; ++p_idx) {
            const uint k_off = p_idx * kMaxK;
            float dot = 0.0f;
            for (uint c = 0; c < chunks; ++c) {
                const uint dk = c * 32 + lane;
                if (dk < p.k_dim) {
                    dot += reg[c] * k_sh[k_off + dk];
                }
            }
            const float v_hat = metal::simd_sum(dot);
            const float delta = (v_sh[p_idx * kMaxV + dv] - v_hat) * beta_sh[p_idx];
            for (uint c = 0; c < chunks; ++c) {
                const uint dk = c * 32 + lane;
                if (dk < p.k_dim) {
                    reg[c] += delta * k_sh[k_off + dk];
                }
            }
        }

        float q_dot = 0.0f;
        for (uint c = 0; c < chunks; ++c) {
            const uint dk = c * 32 + lane;
            if (dk < p.k_dim) {
                s_row[dk] = reg[c];
                q_dot += reg[c] * q_sh[dk];
            }
        }
        const float o_val = metal::simd_sum(q_dot);
        if (lane == 0) {
            const uint at = h * p.v_dim + dv;
            out_sh[dv] = o_val * m5_silu(gate[at]);
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    // Mamba2 gate-first group RMSNorm over this head's v_dim channels.
    float sq = 0.0f;
    for (uint dv = tid; dv < p.v_dim; dv += threads) {
        sq += out_sh[dv] * out_sh[dv];
    }
    const float inv = 1.0f / metal::precise::sqrt(m5_group_sum(sq, partial, threads, simdgroup,
                                                               lane) /
                                                      float(p.v_dim) +
                                                  p.eps);
    for (uint dv = tid; dv < p.v_dim; dv += threads) {
        const uint at = h * p.v_dim + dv;
        out[at] = out_sh[dv] * inv * o_norm[at];
    }
}
