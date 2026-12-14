// Core elementwise, norm, RoPE, BF16 linear, router, and MoE kernels for Gemma 4
// (design doc: Kernels; ADR-099). engine.metal includes this file.
#pragma once

#include <metal_stdlib>

#include "gemma4_params.h"

constant constexpr uint kG4Threads = MACINFER_GEMMA4_THREADS;
constant constexpr uint kG4SimdGroups = kG4Threads / 32;
constant constexpr uint kG4RowsPerGroup = MACINFER_GEMMA4_ROWS_PER_GROUP;
constant constexpr float kG4Sqrt2OverPi = 0.7978845608028654f;

inline float4 g4_bf16x4(ushort4 v) {
    return as_type<float4>(uint4(v) << 16);
}

inline float g4_bf16(ushort v) {
    return as_type<float>(uint(v) << 16);
}

inline float g4_gelu(float x) {
    const float inner = kG4Sqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}

// Token embedding lookup from BF16 embed_tokens, scaled by sqrt(hidden_size).
kernel void gemma4_embed(device const ushort* embed [[buffer(0)]],
                         device const int* token_ids [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant Gemma4EmbedParams& p [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint tok = gid.y;
    if (col >= p.hidden || tok >= p.tokens) {
        return;
    }
    const ulong row = ulong(token_ids[tok]);
    out[ulong(tok) * p.hidden + col] = g4_bf16(embed[row * p.hidden + col]) * p.scale;
}

// Gemma4RMSNorm (plain weight, or weightless when p.has_weight == 0). One threadgroup of 256
// threads per row, in-place or out-of-place.
kernel void gemma4_rms_norm(device const float* x [[buffer(0)]],
                            device const float* weight [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            constant Gemma4NormParams& p [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simdgroup [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) {
        return;
    }
    device const float* src = x + ulong(row) * p.dim;
    device float* dst = out + ulong(row) * p.dim;
    float partial = 0.0f;
    for (uint i = tid; i < p.dim; i += kG4Threads) {
        const float v = src[i];
        partial += v * v;
    }
    partial = metal::simd_sum(partial);
    threadgroup float shared[kG4SimdGroups];
    if (lane == 0) {
        shared[simdgroup] = partial;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (simdgroup == 0) {
        total = lane < kG4SimdGroups ? shared[lane] : 0.0f;
        total = metal::simd_sum(total);
        if (lane == 0) {
            shared[0] = metal::precise::rsqrt(total / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const float inv_rms = shared[0];
    if (p.has_weight != 0) {
        for (uint i = tid; i < p.dim; i += kG4Threads) {
            dst[i] = (src[i] * inv_rms) * weight[i];
        }
    } else {
        for (uint i = tid; i < p.dim; i += kG4Threads) {
            dst[i] = src[i] * inv_rms;
        }
    }
}

// Split-half RoPE (rotate_half) on x[tokens][heads][head_dim], rotating only [0, p.rotated).
kernel void gemma4_rope(device float* x [[buffer(0)]],
                        device const float* inv_freq [[buffer(1)]],
                        constant Gemma4RopeParams& p [[buffer(2)]],
                        uint3 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (i >= p.rotated || h >= p.heads || t >= p.tokens) {
        return;
    }
    const float angle = float(p.start_pos + t) * inv_freq[i];
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);
    const uint half_dim = p.head_dim / 2;
    device float* head = x + (ulong(t) * p.heads + h) * p.head_dim;
    const float x1 = head[i];
    const float x2 = head[i + half_dim];
    head[i] = x1 * c - x2 * s;
    head[i + half_dim] = x2 * c + x1 * s;
}

// Decode BF16 matrix-vector product (tokens == 1): 8 SIMD groups per threadgroup, 1 row per
// SIMD group. Coalesced ushort4 reads give 256 contiguous bytes per SIMD step.
kernel void gemma4_matvec_bf16(device const ushort4* w [[buffer(0)]],
                               device const float4* x [[buffer(1)]],
                               device float* y [[buffer(2)]],
                               constant Gemma4MatvecParams& p [[buffer(3)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * kG4RowsPerGroup + simdgroup;
    if (row >= p.rows) {
        return;
    }
    const uint quads = p.cols / 4;
    device const ushort4* w_row = w + ulong(row) * quads;
    float sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        sum += metal::dot(g4_bf16x4(w_row[q]), x[q]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

// Batched BF16 matrix multiplication for prompt passes: each SIMD group reads one BF16 weight
// row once and dots it against up to 4 tokens in parallel, cutting weight bandwidth 4x.
// Grid: (ceil(rows / 8), ceil(tokens / 4)).
kernel void gemma4_matmul_bf16(device const ushort4* w [[buffer(0)]],
                               device const float4* x [[buffer(1)]],
                               device float* y [[buffer(2)]],
                               constant Gemma4MatvecParams& p [[buffer(3)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.x * kG4RowsPerGroup + simdgroup;
    const uint t0 = group.y * 4;
    if (row >= p.rows || t0 >= p.tokens) {
        return;
    }
    const uint n = metal::min(4u, p.tokens - t0);
    const uint quads = p.cols / 4;
    device const ushort4* w_row = w + ulong(row) * quads;
    device const float4* x0 = x + ulong(t0) * quads;
    device const float4* x1 = n > 1 ? x0 + quads : x0;
    device const float4* x2 = n > 2 ? x0 + 2 * quads : x0;
    device const float4* x3 = n > 3 ? x0 + 3 * quads : x0;

    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        const float4 wf = g4_bf16x4(w_row[q]);
        s0 += metal::dot(wf, x0[q]);
        if (n > 1) {
            s1 += metal::dot(wf, x1[q]);
        }
        if (n > 2) {
            s2 += metal::dot(wf, x2[q]);
        }
        if (n > 3) {
            s3 += metal::dot(wf, x3[q]);
        }
    }
    s0 = metal::simd_sum(s0);
    if (n > 1) {
        s1 = metal::simd_sum(s1);
    }
    if (n > 2) {
        s2 = metal::simd_sum(s2);
    }
    if (n > 3) {
        s3 = metal::simd_sum(s3);
    }
    if (lane == 0) {
        y[ulong(t0) * p.rows + row] = s0;
        if (n > 1) {
            y[ulong(t0 + 1) * p.rows + row] = s1;
        }
        if (n > 2) {
            y[ulong(t0 + 2) * p.rows + row] = s2;
        }
        if (n > 3) {
            y[ulong(t0 + 3) * p.rows + row] = s3;
        }
    }
}

// Elementwise GeGLU for the dense MLP: out[i] = gelu_pytorch_tanh(gate[i]) * up[i].
kernel void gemma4_geglu_separate(device const float* gate [[buffer(0)]],
                                  device const float* up [[buffer(1)]],
                                  device float* out [[buffer(2)]],
                                  constant Gemma4CountParams& p [[buffer(3)]],
                                  uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = g4_gelu(gate[i]) * up[i];
    }
}

// Chunked GeGLU for batched prompt expert output: gate_up[t][0..inter) and [inter..2*inter).
kernel void gemma4_geglu_chunked(device const float* gate_up [[buffer(0)]],
                                 device float* out [[buffer(1)]],
                                 constant Gemma4ChunkedGeGluParams& p [[buffer(2)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x;
    const uint t = gid.y;
    if (j >= p.inter || t >= p.tokens) {
        return;
    }
    const ulong base = ulong(t) * (2 * p.inter);
    out[ulong(t) * p.inter + j] = g4_gelu(gate_up[base + j]) * gate_up[base + p.inter + j];
}

// Router prep: weightless RMSNorm on residual * router.scale * (1 / sqrt(hidden)).
kernel void gemma4_router_prep(device const float* residual [[buffer(0)]],
                               device const float* scale [[buffer(1)]],
                               device float* out [[buffer(2)]],
                               constant Gemma4RouterPrepParams& p [[buffer(3)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.tokens) {
        return;
    }
    device const float* src = residual + ulong(row) * p.hidden;
    device float* dst = out + ulong(row) * p.hidden;
    float partial = 0.0f;
    for (uint i = tid; i < p.hidden; i += kG4Threads) {
        const float v = src[i];
        partial += v * v;
    }
    partial = metal::simd_sum(partial);
    threadgroup float shared[kG4SimdGroups];
    if (lane == 0) {
        shared[simdgroup] = partial;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
        float total = lane < kG4SimdGroups ? shared[lane] : 0.0f;
        total = metal::simd_sum(total);
        if (lane == 0) {
            shared[0] = metal::precise::rsqrt(total / float(p.hidden) + p.eps) * p.inv_root;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const float factor = shared[0];
    for (uint i = tid; i < p.hidden; i += kG4Threads) {
        dst[i] = src[i] * factor * scale[i];
    }
}

// Router softmax + top-k + renorm + per_expert_scale. One SIMD group (32 threads) per token,
// handling up to 128 experts (4 per lane).
kernel void gemma4_router_topk(device const float* logits [[buffer(0)]],
                               device const float* per_expert_scale [[buffer(1)]],
                               device int* out_idx [[buffer(2)]],
                               device float* out_weights [[buffer(3)]],
                               constant Gemma4RouterTopKParams& p [[buffer(4)]],
                               uint tok [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (tok >= p.tokens) {
        return;
    }
    device const float* row = logits + ulong(tok) * p.num_experts;
    float vals[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float local_max = -FLT_MAX;
    for (uint r = 0; r < 4; ++r) {
        const uint e = lane + 32 * r;
        if (e < p.num_experts) {
            vals[r] = row[e];
            local_max = metal::max(local_max, vals[r]);
        }
    }
    const float max_v = metal::simd_max(local_max);
    float local_sum = 0.0f;
    for (uint r = 0; r < 4; ++r) {
        const uint e = lane + 32 * r;
        if (e < p.num_experts) {
            vals[r] = metal::precise::exp(vals[r] - max_v);
            local_sum += vals[r];
        } else {
            vals[r] = 0.0f;
        }
    }
    const float denom = metal::simd_sum(local_sum);
    const float inv_sum = (denom > 0.0f && metal::isfinite(denom)) ? (1.0f / denom) : 0.0f;
    for (uint r = 0; r < 4; ++r) {
        const float v = vals[r] * inv_sum;
        vals[r] = metal::isfinite(v) ? v : 0.0f;
    }

    int chosen_idx[MACINFER_GEMMA4_MAX_TOP_K];
    float chosen_prob[MACINFER_GEMMA4_MAX_TOP_K];
    float top_sum = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        float best_p = -1.0f;
        uint best_e = p.num_experts;
        for (uint r = 0; r < 4; ++r) {
            const uint e = lane + 32 * r;
            if (e < p.num_experts && vals[r] > best_p) {
                best_p = vals[r];
                best_e = e;
            }
        }
        const float winner_p = metal::simd_max(best_p);
        // Tie-break by lowest expert index across lanes; fall back to lowest valid unchosen
        // expert if non-finite inputs left no candidate above -1.
        const uint cand = (best_p == winner_p) ? best_e : p.num_experts;
        uint winner_e = metal::simd_min(cand);
        if (winner_e >= p.num_experts) {
            winner_e = k < p.num_experts ? k : 0u;
        }
        chosen_idx[k] = int(winner_e);
        chosen_prob[k] = winner_p > 0.0f ? winner_p : 0.0f;
        top_sum += chosen_prob[k];
        // Mask out winner for next top-k round.
        for (uint r = 0; r < 4; ++r) {
            if (lane + 32 * r == winner_e) {
                vals[r] = -1.0f;
            }
        }
    }

    if (lane == 0) {
        const float inv_top = top_sum > 0.0f ? (1.0f / top_sum) : 0.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            const int idx = chosen_idx[k];
            out_idx[ulong(tok) * p.top_k + k] = idx;
            out_weights[ulong(tok) * p.top_k + k] =
                (chosen_prob[k] * inv_top) * per_expert_scale[idx];
        }
    }
}

// Fused decode expert gate_up_proj + GeGLU for p.top_k experts in slots[0..p.top_k).
// Writes each expert's activation row at its original router rank (slots[k].rank * inter) so
// hit and miss passes stay disjoint and bit-identical to a single pass.
kernel void gemma4_experts_gate_up_geglu(device const float4* x [[buffer(0)]],
                                         device const Gemma4ExpertSlot* slots [[buffer(1)]],
                                         device float* act [[buffer(2)]],
                                         constant Gemma4ExpertDecodeParams& p [[buffer(3)]],
                                         uint group [[threadgroup_position_in_grid]],
                                         uint simdgroup [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const uint k = group / p.groups_per_expert;
    const uint j = (group % p.groups_per_expert) * kG4RowsPerGroup + simdgroup;
    if (k >= p.top_k || j >= p.inter) {
        return;
    }
    const uint quads = p.hidden / 4;
    const uint rank = slots[k].rank;
    device const ushort4* w_base = reinterpret_cast<device const ushort4*>(slots[k].gate_up_addr);
    device const ushort4* w_gate = w_base + ulong(j) * quads;
    device const ushort4* w_up = w_base + ulong(p.inter + j) * quads;
    float sg = 0.0f;
    float su = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        const float4 xv = x[q];
        sg += metal::dot(g4_bf16x4(w_gate[q]), xv);
        su += metal::dot(g4_bf16x4(w_up[q]), xv);
    }
    sg = metal::simd_sum(sg);
    su = metal::simd_sum(su);
    if (lane == 0) {
        act[ulong(rank) * p.inter + j] = g4_gelu(sg) * su;
    }
}

// Parallel decode expert down_proj writing each expert's weighted output into its original
// router rank row: out_ranked[slots[k].rank * hidden + row].
// Grid: p.top_k * p.groups_per_expert threadgroups of 256 threads (where groups_per_expert =
// ceil(hidden / 8)).
kernel void gemma4_experts_down_ranked(device const float4* act [[buffer(0)]],
                                       device const Gemma4ExpertSlot* slots [[buffer(1)]],
                                       device float* out_ranked [[buffer(2)]],
                                       constant Gemma4ExpertDecodeParams& p [[buffer(3)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint simdgroup [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint k = group / p.groups_per_expert;
    const uint row = (group % p.groups_per_expert) * kG4RowsPerGroup + simdgroup;
    if (k >= p.top_k || row >= p.hidden) {
        return;
    }
    const uint quads = p.inter / 4;
    const uint rank = slots[k].rank;
    device const ushort4* w_down =
        reinterpret_cast<device const ushort4*>(slots[k].down_addr) + ulong(row) * quads;
    device const float4* ak = act + ulong(rank) * quads;
    float dot = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        dot += metal::dot(g4_bf16x4(w_down[q]), ak[q]);
    }
    dot = metal::simd_sum(dot);
    if (lane == 0) {
        out_ranked[ulong(rank) * p.hidden + row] = dot;
    }
}

// Deterministic weighted reduction over rank 0..p.top_k-1 of out_ranked into moe_out.
// Matches gemma4_experts_down_accum's FMA rounding bit-for-bit.
// Grid: ceil(hidden / 256) threadgroups of 256 threads.
kernel void gemma4_experts_reduce(device const float* out_ranked [[buffer(0)]],
                                  device const float* weights [[buffer(1)]],
                                  device float* out [[buffer(2)]],
                                  constant Gemma4ExpertDecodeParams& p [[buffer(3)]],
                                  uint row [[thread_position_in_grid]]) {
    if (row >= p.hidden) {
        return;
    }
    float total = 0.0f;
    for (uint r = 0; r < p.top_k; ++r) {
        total += out_ranked[ulong(r) * p.hidden + row] * weights[r];
    }
    out[row] = total;
}

// Fused decode expert down_proj + weighted sum across all top_k experts in one dispatch.
// Kept for compatibility with tests and non-split callers.
kernel void gemma4_experts_down_accum(device const float4* act [[buffer(0)]],
                                      device const Gemma4ExpertSlot* slots [[buffer(1)]],
                                      device float* out [[buffer(2)]],
                                      constant Gemma4ExpertDecodeParams& p [[buffer(3)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * kG4RowsPerGroup + simdgroup;
    if (row >= p.hidden) {
        return;
    }
    const uint quads = p.inter / 4;
    float total = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        const uint rank = slots[k].rank;
        device const ushort4* w_down =
            reinterpret_cast<device const ushort4*>(slots[k].down_addr) + ulong(row) * quads;
        device const float4* ak = act + ulong(rank) * quads;
        float dot = 0.0f;
        for (uint q = lane; q < quads; q += 32) {
            dot += metal::dot(g4_bf16x4(w_down[q]), ak[q]);
        }
        dot = metal::simd_sum(dot);
        total += dot * slots[k].weight;
    }
    if (lane == 0) {
        out[row] = total;
    }
}

// Gather rows of x for one expert's prompt token group: batch[i] = x[token_idx[i]].
kernel void gemma4_gather_rows(device const float* x [[buffer(0)]],
                               device const int* token_idx [[buffer(1)]],
                               device float* batch [[buffer(2)]],
                               constant Gemma4ScatterParams& p [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint i = gid.y;
    if (col >= p.hidden || i >= p.count) {
        return;
    }
    batch[ulong(i) * p.hidden + col] = x[ulong(token_idx[i]) * p.hidden + col];
}

// Scatter weighted rows into moe_out: out[token_idx[i]] += down[i] * weights[i].
// Tokens inside one expert's group are distinct, so no race across i.
kernel void gemma4_scatter_weighted_add(device const float* down [[buffer(0)]],
                                        device const int* token_idx [[buffer(1)]],
                                        device const float* weights [[buffer(2)]],
                                        device float* out [[buffer(3)]],
                                        constant Gemma4ScatterParams& p [[buffer(4)]],
                                        uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint i = gid.y;
    if (col >= p.hidden || i >= p.count) {
        return;
    }
    out[ulong(token_idx[i]) * p.hidden + col] += down[ulong(i) * p.hidden + col] * weights[i];
}

kernel void gemma4_zero(device float* dst [[buffer(0)]],
                        constant Gemma4CountParams& p [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        dst[i] = 0.0f;
    }
}

kernel void gemma4_add_inplace(device float* dst [[buffer(0)]],
                               device const float* src [[buffer(1)]],
                               constant Gemma4CountParams& p [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        dst[i] += src[i];
    }
}

kernel void gemma4_add_scale(device const float* a [[buffer(0)]],
                             device const float* b [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant Gemma4CountParams& p [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = (a[i] + b[i]) * p.scale;
    }
}

kernel void gemma4_softcap(device float* x [[buffer(0)]],
                           constant Gemma4CountParams& p [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        x[i] = metal::precise::tanh(x[i] / p.scale) * p.scale;
    }
}

// Minimal no-op kernel used on a secondary queue to keep GPU clocks awake during SSD waits
// (ADR-051).
kernel void gemma4_noop() {}
