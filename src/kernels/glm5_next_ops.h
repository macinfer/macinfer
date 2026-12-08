// Core matrix, norm, hyper-connection, conv1d, router, and MoE kernels for GLM-5.3-Flash decode
// (design doc: Kernels; issue #26 Stage 4). engine.metal includes this file.
#pragma once

#include "glm5_next_common.h"

// y = W x for BF16 [rows][cols], one SIMD group per output row.
kernel void glm5_next_matvec_bf16(device const ushort4* w [[buffer(0)]],
                                  device const float4* x [[buffer(1)]],
                                  device float* y [[buffer(2)]],
                                  constant Glm5NextMatvecParams& p [[buffer(3)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint simdgroup [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * kGlm5RowsPerGroup + simdgroup;
    if (row >= p.rows) {
        return;
    }
    const uint cols = GLM5_CONST_OR(kGlm5FcMatvecCols, p.cols);
    const uint quads = cols / 4;
    device const ushort4* w_row = w + ulong(row) * quads;
    float sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        sum += metal::dot(glm5_bf16x4(w_row[q]), x[q]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

// y = W x for BF16 [rows][cols], one threadgroup of 256 threads per output row (for short rows
// such as router, b_proj, f_a_proj, g_a_proj, weights_proj, wk, compress_gate).
kernel void glm5_next_matvec_bf16_wide(device const ushort4* w [[buffer(0)]],
                                       device const float4* x [[buffer(1)]],
                                       device float* y [[buffer(2)]],
                                       constant Glm5NextMatvecParams& p [[buffer(3)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint simdgroup [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) {
        return;
    }
    const uint cols = GLM5_CONST_OR(kGlm5FcMatvecCols, p.cols);
    const uint quads = cols / 4;
    device const ushort4* w_row = w + ulong(row) * quads;
    float sum = 0.0f;
    for (uint q = tid; q < quads; q += kGlm5Threads) {
        sum += metal::dot(glm5_bf16x4(w_row[q]), x[q]);
    }
    threadgroup float partial[kGlm5SimdGroups];
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        partial[simdgroup] = sum;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint g = 0; g < kGlm5SimdGroups; ++g) {
            total += partial[g];
        }
        y[row] = total;
    }
}

// y = W x for FP8 E4M3 [rows][cols] with float32 block scales, one SIMD group per row.
kernel void glm5_next_matvec_fp8(device const uchar4* w [[buffer(0)]],
                                 device const float* scales [[buffer(1)]],
                                 device const float4* x [[buffer(2)]],
                                 device float* y [[buffer(3)]],
                                 constant Glm5NextFp8MatvecParams& p [[buffer(4)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint simdgroup [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * kGlm5RowsPerGroup + simdgroup;
    if (row >= p.rows) {
        return;
    }
    const uint cols = GLM5_CONST_OR(kGlm5FcMatvecCols, p.cols);
    const uint block_rows = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_rows);
    const uint block_cols = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_cols);
    const uint scale_cols = (kGlm5FcMatvecCols_defined && kGlm5FcFp8Block_defined)
                                ? ((cols + block_cols - 1) / block_cols)
                                : p.scale_cols;
    const uint quads = cols / 4;
    const uint quads_per_block = block_cols / 4;
    device const uchar4* w_row = w + ulong(row) * quads;
    device const float* row_scales = scales + ulong(row / block_rows) * scale_cols;
    float sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        const float scale = row_scales[q / quads_per_block];
        sum += metal::dot(glm5_e4m3x4(w_row[q]) * scale, x[q]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

// y = W x for FP8 E4M3 [rows][cols] with float32 block scales, one threadgroup per row.
kernel void glm5_next_matvec_fp8_wide(device const uchar4* w [[buffer(0)]],
                                      device const float* scales [[buffer(1)]],
                                      device const float4* x [[buffer(2)]],
                                      device float* y [[buffer(3)]],
                                      constant Glm5NextFp8MatvecParams& p [[buffer(4)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) {
        return;
    }
    const uint cols = GLM5_CONST_OR(kGlm5FcMatvecCols, p.cols);
    const uint block_rows = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_rows);
    const uint block_cols = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_cols);
    const uint scale_cols = (kGlm5FcMatvecCols_defined && kGlm5FcFp8Block_defined)
                                ? ((cols + block_cols - 1) / block_cols)
                                : p.scale_cols;
    const uint quads = cols / 4;
    const uint quads_per_block = block_cols / 4;
    device const uchar4* w_row = w + ulong(row) * quads;
    device const float* row_scales = scales + ulong(row / block_rows) * scale_cols;
    float sum = 0.0f;
    for (uint q = tid; q < quads; q += kGlm5Threads) {
        const float scale = row_scales[q / quads_per_block];
        sum += metal::dot(glm5_e4m3x4(w_row[q]) * scale, x[q]);
    }
    threadgroup float partial[kGlm5SimdGroups];
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        partial[simdgroup] = sum;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint g = 0; g < kGlm5SimdGroups; ++g) {
            total += partial[g];
        }
        y[row] = total;
    }
}

// Standard RMSNorm: out[c] = x[c] * rsqrt(mean(x^2) + eps) * weight[c]. out can equal x.
kernel void glm5_next_rms_norm(device const float* x [[buffer(0)]],
                               device const float* weight [[buffer(1)]],
                               device float* out [[buffer(2)]],
                               constant Glm5NextRmsNormParams& p [[buffer(3)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint size = GLM5_CONST_OR(kGlm5FcNormSize, p.size);
    float squares = 0.0f;
    for (uint c = tid; c < size; c += kGlm5Threads) {
        squares += x[c] * x[c];
    }
    threadgroup float partial[kGlm5SimdGroups];
    const float total = glm5_group_sum(squares, partial, kGlm5Threads, simdgroup, lane);
    const float scale = 1.0f / metal::precise::sqrt(total / float(size) + p.eps);
    for (uint c = tid; c < size; c += kGlm5Threads) {
        out[c] = x[c] * scale * weight[c];
    }
}

// Standard LayerNorm: out[c] = (x[c] - mean) * rsqrt(var + eps) * weight[c] + bias[c].
kernel void glm5_next_layer_norm(device const float* x [[buffer(0)]],
                                 device const float* weight [[buffer(1)]],
                                 device const float* bias [[buffer(2)]],
                                 device float* out [[buffer(3)]],
                                 constant Glm5NextLayerNormParams& p [[buffer(4)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simdgroup [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint size = GLM5_CONST_OR(kGlm5FcNormSize, p.size);
    threadgroup float partial[kGlm5SimdGroups];
    float sum = 0.0f;
    for (uint c = tid; c < size; c += kGlm5Threads) {
        sum += x[c];
    }
    const float mean = glm5_group_sum(sum, partial, kGlm5Threads, simdgroup, lane) / float(size);
    float var = 0.0f;
    for (uint c = tid; c < size; c += kGlm5Threads) {
        const float d = x[c] - mean;
        var += d * d;
    }
    const float total_var = glm5_group_sum(var, partial, kGlm5Threads, simdgroup, lane);
    const float inv = 1.0f / metal::precise::sqrt(total_var / float(size) + p.eps);
    for (uint c = tid; c < size; c += kGlm5Threads) {
        out[c] = (x[c] - mean) * inv * weight[c] + bias[c];
    }
}

// Hyper-connections linear projection with BF16 fn [mixes][hc * dim]:
// mixes[m] = (fn[m] . streams) * rsqrt(mean(streams^2) + norm_eps).
kernel void glm5_next_hc_mixes(device const float* streams [[buffer(0)]],
                               device const ushort4* fn [[buffer(1)]],
                               device float* mixes [[buffer(2)]],
                               constant Glm5NextHcPreParams& p [[buffer(3)]],
                               uint m [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint hc = GLM5_CONST_OR(kGlm5FcHc, p.hc);
    const uint dim = GLM5_CONST_OR(kGlm5FcHidden, p.dim);
    const uint mix_count = kGlm5FcHc_defined ? ((2 + hc) * hc) : p.mixes;
    if (m >= mix_count) {
        return;
    }
    const uint width = hc * dim;
    const uint quads = width / 4;
    device const float4* x = reinterpret_cast<device const float4*>(streams);
    device const ushort4* row = fn + ulong(m) * quads;
    float squares = 0.0f;
    float dot = 0.0f;
    for (uint i = tid; i < quads; i += kGlm5Threads) {
        const float4 v = x[i];
        squares += metal::dot(v, v);
        dot += metal::dot(glm5_bf16x4(row[i]), v);
    }
    threadgroup float partial_sq[kGlm5SimdGroups];
    threadgroup float partial_dot[kGlm5SimdGroups];
    squares = metal::simd_sum(squares);
    dot = metal::simd_sum(dot);
    if (lane == 0) {
        partial_sq[simdgroup] = squares;
        partial_dot[simdgroup] = dot;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total_sq = 0.0f;
        float total_dot = 0.0f;
        for (uint g = 0; g < kGlm5SimdGroups; ++g) {
            total_sq += partial_sq[g];
            total_dot += partial_dot[g];
        }
        const float inv = 1.0f / metal::precise::sqrt(total_sq / float(width) + p.norm_eps);
        mixes[m] = total_dot * inv;
    }
}

// Sinkhorn-Knopp normalization and stream collapse (hc_mult == 4).
kernel void glm5_next_hc_pre(device const float* streams [[buffer(0)]],
                             device const float* mixes [[buffer(1)]],
                             device const float* scale [[buffer(2)]],
                             device const float* base [[buffer(3)]],
                             device float* collapsed [[buffer(4)]],
                             device float* post [[buffer(5)]],
                             device float* comb [[buffer(6)]],
                             constant Glm5NextHcPreParams& p [[buffer(7)]],
                             uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint hc = MACINFER_GLM5_NEXT_HC_STREAMS;
    threadgroup float pre[hc];
    if (tid == 0) {
        float c[hc * hc];
        for (uint j = 0; j < hc; ++j) {
            pre[j] = glm5_sigmoid(mixes[j] * scale[0] + base[j]) + p.hc_eps;
            post[j] = 2.0f * glm5_sigmoid(mixes[hc + j] * scale[1] + base[hc + j]);
        }
        for (uint i = 0; i < hc * hc; ++i) {
            c[i] = mixes[2 * hc + i] * scale[2] + base[2 * hc + i];
        }
        for (uint j = 0; j < hc; ++j) {
            float best = c[j * hc];
            for (uint k = 1; k < hc; ++k) {
                best = metal::max(best, c[j * hc + k]);
            }
            float sum = 0.0f;
            for (uint k = 0; k < hc; ++k) {
                c[j * hc + k] = metal::precise::exp(c[j * hc + k] - best);
                sum += c[j * hc + k];
            }
            for (uint k = 0; k < hc; ++k) {
                c[j * hc + k] = c[j * hc + k] / sum + p.hc_eps;
            }
        }
        const uint sinkhorn_iters = GLM5_CONST_OR(kGlm5FcSinkhornIters, p.sinkhorn_iters);
        for (uint it = 0; it < sinkhorn_iters; ++it) {
            if (it > 0) {
                for (uint j = 0; j < hc; ++j) {
                    float sum = 0.0f;
                    for (uint k = 0; k < hc; ++k) {
                        sum += c[j * hc + k];
                    }
                    for (uint k = 0; k < hc; ++k) {
                        c[j * hc + k] /= sum + p.hc_eps;
                    }
                }
            }
            for (uint k = 0; k < hc; ++k) {
                float sum = 0.0f;
                for (uint j = 0; j < hc; ++j) {
                    sum += c[j * hc + k];
                }
                for (uint j = 0; j < hc; ++j) {
                    c[j * hc + k] /= sum + p.hc_eps;
                }
            }
        }
        for (uint i = 0; i < hc * hc; ++i) {
            comb[i] = c[i];
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint dim = GLM5_CONST_OR(kGlm5FcHidden, p.dim);
    for (uint d = tid; d < dim; d += kGlm5Threads) {
        float sum = 0.0f;
        for (uint j = 0; j < hc; ++j) {
            sum += pre[j] * streams[j * dim + d];
        }
        collapsed[d] = sum;
    }
}

// Hyper-connections post-step: out[j][d] = post[j] * layer_out[d] + sum_k comb[k, j] * streams[k][d].
kernel void glm5_next_hc_post(device const float* layer_out [[buffer(0)]],
                              device const float* streams [[buffer(1)]],
                              device const float* post [[buffer(2)]],
                              device const float* comb [[buffer(3)]],
                              device float* out [[buffer(4)]],
                              constant Glm5NextHcPostParams& p [[buffer(5)]],
                              uint i [[thread_position_in_grid]]) {
    const uint hc = GLM5_CONST_OR(kGlm5FcHc, p.hc);
    const uint dim = GLM5_CONST_OR(kGlm5FcHidden, p.dim);
    const uint width = hc * dim;
    if (i >= width) {
        return;
    }
    const uint j = i / dim;
    const uint d = i % dim;
    float mixed = 0.0f;
    for (uint k = 0; k < hc; ++k) {
        mixed += comb[k * hc + j] * streams[k * dim + d];
    }
    out[i] = post[j] * layer_out[d] + mixed;
}

// Final GLM-5.3-Flash stream collapse: unweighted mean over hc streams.
kernel void glm5_next_hc_head(device const float* streams [[buffer(0)]],
                              device float* out [[buffer(1)]],
                              constant Glm5NextHcPostParams& p [[buffer(2)]],
                              uint d [[thread_position_in_grid]]) {
    const uint hc = GLM5_CONST_OR(kGlm5FcHc, p.hc);
    const uint dim = GLM5_CONST_OR(kGlm5FcHidden, p.dim);
    if (d >= dim) {
        return;
    }
    float sum = 0.0f;
    for (uint j = 0; j < hc; ++j) {
        sum += streams[j * dim + d];
    }
    out[d] = sum / float(hc);
}

// Fused FP8 gate_proj + up_proj + clamped SwiGLU (for dense MLPs and shared experts).
kernel void glm5_next_gate_up_fp8(device const uchar4* gate [[buffer(0)]],
                                  device const float* gate_scales [[buffer(1)]],
                                  device const uchar4* up [[buffer(2)]],
                                  device const float* up_scales [[buffer(3)]],
                                  device const float4* x [[buffer(4)]],
                                  device float* h [[buffer(5)]],
                                  constant Glm5NextGateUpFp8Params& p [[buffer(6)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint simdgroup [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * kGlm5RowsPerGroup + simdgroup;
    if (row >= p.rows) {
        return;
    }
    const uint cols = GLM5_CONST_OR(kGlm5FcMatvecCols, p.cols);
    const uint block_rows = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_rows);
    const uint block_cols = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_cols);
    const uint scale_cols = (kGlm5FcMatvecCols_defined && kGlm5FcFp8Block_defined)
                                ? ((cols + block_cols - 1) / block_cols)
                                : p.scale_cols;
    const uint quads = cols / 4;
    const uint quads_per_block = block_cols / 4;
    device const uchar4* g_row = gate + ulong(row) * quads;
    device const uchar4* u_row = up + ulong(row) * quads;
    device const float* gs = gate_scales + ulong(row / block_rows) * scale_cols;
    device const float* us = up_scales + ulong(row / block_rows) * scale_cols;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        const float4 xv = x[q];
        const uint b = q / quads_per_block;
        g_sum += metal::dot(glm5_e4m3x4(g_row[q]) * gs[b], xv);
        u_sum += metal::dot(glm5_e4m3x4(u_row[q]) * us[b], xv);
    }
    g_sum = metal::simd_sum(g_sum);
    u_sum = metal::simd_sum(u_sum);
    if (lane == 0) {
        h[row] = glm5_clamped_swiglu(g_sum, u_sum, p.limit);
    }
}

// MoE router: sigmoid(logits), biased selection (with optional group top-k), unbiased weight gather,
// normalization by sum + 1e-20, and multiplication by routed_scaling_factor. One threadgroup of
// MACINFER_GLM5_NEXT_ROUTER_THREADS (512) threads handles up to 512 routed experts.
kernel void glm5_next_router(device const float* logits [[buffer(0)]],
                             device const float* bias [[buffer(1)]],
                             device uint* experts [[buffer(2)]],
                             device float* weights [[buffer(3)]],
                             constant Glm5NextRouterParams& p [[buffer(4)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kThreads = MACINFER_GLM5_NEXT_ROUTER_THREADS;
    constexpr uint kGroups = kThreads / 32;
    threadgroup float scores[kThreads];
    threadgroup float biased[kThreads];
    threadgroup float best_val[kGroups];
    threadgroup uint best_idx[kGroups];
    threadgroup uint picked[MACINFER_GLM5_NEXT_MAX_TOP_K];

    const uint num_experts = GLM5_CONST_OR(kGlm5FcNumExperts, p.experts);
    const uint top_k = GLM5_CONST_OR(kGlm5FcExpertsK, p.top_k);
    const uint n_group = GLM5_CONST_OR(kGlm5FcNGroup, p.n_group);
    const uint topk_group = GLM5_CONST_OR(kGlm5FcTopkGroup, p.topk_group);
    const bool norm_topk = GLM5_CONST_OR(kGlm5FcNormTopk, p.norm_topk_prob != 0);

    const bool valid = tid < num_experts;
    if (valid) {
        const float s = glm5_sigmoid(logits[tid]);
        scores[tid] = s;
        biased[tid] = s + bias[tid];
    } else {
        scores[tid] = 0.0f;
        biased[tid] = -FLT_MAX;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    // Optional group top-k masking (matching moe.cpp when n_group > 1 and topk_group < n_group).
    if (tid == 0 && n_group > 1 && topk_group < n_group) {
        const uint gsize = num_experts / n_group;
        float gscore[64];
        bool gkeep[64];
        for (uint g = 0; g < n_group; ++g) {
            float top1 = -FLT_MAX;
            float top2 = -FLT_MAX;
            for (uint i = 0; i < gsize; ++i) {
                const float v = biased[g * gsize + i];
                if (v >= top1) {
                    top2 = top1;
                    top1 = v;
                } else if (v > top2) {
                    top2 = v;
                }
            }
            gscore[g] = gsize >= 2 ? (top1 + top2) : top1;
            gkeep[g] = false;
        }
        for (uint k = 0; k < topk_group; ++k) {
            float best = -FLT_MAX;
            uint win = 0;
            for (uint g = 0; g < n_group; ++g) {
                if (!gkeep[g] && gscore[g] > best) {
                    best = gscore[g];
                    win = g;
                }
            }
            gkeep[win] = true;
        }
        for (uint g = 0; g < n_group; ++g) {
            if (!gkeep[g]) {
                for (uint i = 0; i < gsize; ++i) {
                    biased[g * gsize + i] = -FLT_MAX;
                }
            }
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    bool taken = !valid;
    for (uint k = 0; k < top_k; ++k) {
        const float cand = taken ? -FLT_MAX : biased[tid];
        const float gbest = metal::simd_max(cand);
        const uint gidx = metal::simd_min(cand == gbest ? tid : 0xffffffffu);
        if (lane == 0) {
            best_val[simdgroup] = gbest;
            best_idx[simdgroup] = gidx;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        float top = best_val[0];
        uint winner = best_idx[0];
        for (uint g = 1; g < kGroups; ++g) {
            if (best_val[g] > top || (best_val[g] == top && best_idx[g] < winner)) {
                top = best_val[g];
                winner = best_idx[g];
            }
        }
        if (tid == winner) {
            taken = true;
            picked[k] = winner;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (uint k = 0; k < top_k; ++k) {
            sum += scores[picked[k]];
        }
        const float denom = norm_topk ? (sum + 1e-20f) : 1.0f;
        for (uint k = 0; k < top_k; ++k) {
            experts[k] = picked[k];
            weights[k] = (scores[picked[k]] / denom) * p.routed_scaling_factor;
        }
    }
}

// Routed experts gate + up + clamped SwiGLU in one dispatch.
kernel void glm5_next_experts_gate_up(device const float4* x [[buffer(0)]],
                                      device float* h [[buffer(1)]],
                                      device const Glm5NextExpertProduct* products [[buffer(2)]],
                                      constant Glm5NextExpertParams& p [[buffer(3)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint hidden = GLM5_CONST_OR(kGlm5FcHidden, p.hidden);
    const uint inter = GLM5_CONST_OR(kGlm5FcMoeInter, p.inter);
    const uint products_count = GLM5_CONST_OR(kGlm5FcExpertsK, p.products);
    const uint block_rows = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_rows);
    const uint block_cols = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_cols);
    const uint groups_per_product = kGlm5FcMoeInter_defined
                                        ? ((inter + kGlm5RowsPerGroup - 1) / kGlm5RowsPerGroup)
                                        : p.groups_per_product;
    const uint k = group / groups_per_product;
    const uint row = (group % groups_per_product) * kGlm5RowsPerGroup + simdgroup;
    if (k >= products_count || row >= inter) {
        return;
    }
    const Glm5NextExpertProduct e = products[k];
    const uint quads = hidden / 4;
    const uint quads_per_block = block_cols / 4;
    const uint scale_cols = (hidden + block_cols - 1) / block_cols;
    device const uchar4* g = reinterpret_cast<device const uchar4*>(e.gate) + ulong(row) * quads;
    device const uchar4* u = reinterpret_cast<device const uchar4*>(e.up) + ulong(row) * quads;
    device const float* gs = e.gate_scales + (row / block_rows) * scale_cols;
    device const float* us = e.up_scales + (row / block_rows) * scale_cols;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        const float4 xv = x[q];
        const uint b = q / quads_per_block;
        g_sum += metal::dot(glm5_e4m3x4(g[q]) * gs[b], xv);
        u_sum += metal::dot(glm5_e4m3x4(u[q]) * us[b], xv);
    }
    g_sum = metal::simd_sum(g_sum);
    u_sum = metal::simd_sum(u_sum);
    if (lane == 0) {
        h[k * inter + row] = glm5_clamped_swiglu(g_sum, u_sum, p.limit);
    }
}

// Routed experts down_proj weighted sum added directly to shared_y (no shared expert gate).
kernel void glm5_next_experts_down(device const float* h [[buffer(0)]],
                                   device const float* weights [[buffer(1)]],
                                   device const float* shared_y [[buffer(2)]],
                                   device float* out [[buffer(3)]],
                                   device const Glm5NextExpertProduct* products [[buffer(4)]],
                                   constant Glm5NextExpertParams& p [[buffer(5)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint simdgroup [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint hidden = GLM5_CONST_OR(kGlm5FcHidden, p.hidden);
    const uint inter = GLM5_CONST_OR(kGlm5FcMoeInter, p.inter);
    const uint products_count = GLM5_CONST_OR(kGlm5FcExpertsK, p.products);
    const uint block_rows = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_rows);
    const uint block_cols = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_cols);
    const uint row = group * kGlm5RowsPerGroup + simdgroup;
    if (row >= hidden) {
        return;
    }
    const uint quads = inter / 4;
    const uint quads_per_block = block_cols / 4;
    const uint scale_cols = (inter + block_cols - 1) / block_cols;
    float total = 0.0f;
    for (uint k = 0; k < products_count; ++k) {
        const Glm5NextExpertProduct e = products[k];
        device const uchar4* d =
            reinterpret_cast<device const uchar4*>(e.down) + ulong(row) * quads;
        device const float* ds = e.down_scales + (row / block_rows) * scale_cols;
        device const float4* hk = reinterpret_cast<device const float4*>(h + k * inter);
        float sum = 0.0f;
        for (uint q = lane; q < quads; q += 32) {
            sum += metal::dot(glm5_e4m3x4(d[q]) * ds[q / quads_per_block], hk[q]);
        }
        total += weights[k] * metal::simd_sum(sum);
    }
    if (lane == 0) {
        out[row] = shared_y[row] + total;
    }
}

// Prompt pass routed experts gate + up + clamped SwiGLU over grouped (token, expert) rows.
kernel void glm5_next_expert_gate_up_pass(device const float4* x_all [[buffer(0)]],
                                          device float* h_out [[buffer(1)]],
                                          device const Glm5NextExpertProduct* products
                                          [[buffer(2)]],
                                          device const Glm5NextPassRow* pass_rows [[buffer(3)]],
                                          constant Glm5NextPassExpertParams& p [[buffer(4)]],
                                          uint group [[threadgroup_position_in_grid]],
                                          uint simdgroup [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint hidden = GLM5_CONST_OR(kGlm5FcHidden, p.hidden);
    const uint inter = GLM5_CONST_OR(kGlm5FcMoeInter, p.inter);
    const uint block_rows = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_rows);
    const uint block_cols = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_cols);
    const uint groups_per_row = kGlm5FcMoeInter_defined
                                    ? ((inter + kGlm5RowsPerGroup - 1) / kGlm5RowsPerGroup)
                                    : p.groups_per_row;
    const uint row_idx = group / groups_per_row;
    const uint row = (group % groups_per_row) * kGlm5RowsPerGroup + simdgroup;
    if (row_idx >= p.rows || row >= inter) {
        return;
    }
    const Glm5NextPassRow r = pass_rows[row_idx];
    const Glm5NextExpertProduct e = products[r.product];
    const uint quads = hidden / 4;
    const uint quads_per_block = block_cols / 4;
    const uint scale_cols = (hidden + block_cols - 1) / block_cols;
    device const float4* x = x_all + ulong(r.token) * quads;
    device const uchar4* g = reinterpret_cast<device const uchar4*>(e.gate) + ulong(row) * quads;
    device const uchar4* u = reinterpret_cast<device const uchar4*>(e.up) + ulong(row) * quads;
    device const float* gs = e.gate_scales + (row / block_rows) * scale_cols;
    device const float* us = e.up_scales + (row / block_rows) * scale_cols;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        const float4 xv = x[q];
        const uint b = q / quads_per_block;
        g_sum += metal::dot(glm5_e4m3x4(g[q]) * gs[b], xv);
        u_sum += metal::dot(glm5_e4m3x4(u[q]) * us[b], xv);
    }
    g_sum = metal::simd_sum(g_sum);
    u_sum = metal::simd_sum(u_sum);
    if (lane == 0) {
        h_out[ulong(row_idx) * inter + row] = glm5_clamped_swiglu(g_sum, u_sum, p.limit);
    }
}

// Prompt pass routed experts down_proj over grouped (token, expert) rows.
kernel void glm5_next_expert_down_pass(device const float4* h_all [[buffer(0)]],
                                       device float* ed_out [[buffer(1)]],
                                       device const Glm5NextExpertProduct* products [[buffer(2)]],
                                       device const Glm5NextPassRow* pass_rows [[buffer(3)]],
                                       constant Glm5NextPassExpertParams& p [[buffer(4)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint simdgroup [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint hidden = GLM5_CONST_OR(kGlm5FcHidden, p.hidden);
    const uint inter = GLM5_CONST_OR(kGlm5FcMoeInter, p.inter);
    const uint block_rows = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_rows);
    const uint block_cols = GLM5_CONST_OR(kGlm5FcFp8Block, p.block_cols);
    const uint groups_per_row = kGlm5FcHidden_defined
                                    ? ((hidden + kGlm5RowsPerGroup - 1) / kGlm5RowsPerGroup)
                                    : p.groups_per_row;
    const uint row_idx = group / groups_per_row;
    const uint row = (group % groups_per_row) * kGlm5RowsPerGroup + simdgroup;
    if (row_idx >= p.rows || row >= hidden) {
        return;
    }
    const Glm5NextPassRow r = pass_rows[row_idx];
    const Glm5NextExpertProduct e = products[r.product];
    const uint quads = inter / 4;
    const uint quads_per_block = block_cols / 4;
    const uint scale_cols = (inter + block_cols - 1) / block_cols;
    device const float4* h = h_all + ulong(row_idx) * quads;
    device const uchar4* d = reinterpret_cast<device const uchar4*>(e.down) + ulong(row) * quads;
    device const float* ds = e.down_scales + (row / block_rows) * scale_cols;
    float sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        sum += metal::dot(glm5_e4m3x4(d[q]) * ds[q / quads_per_block], h[q]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        ed_out[ulong(row_idx) * hidden + row] = sum;
    }
}

// Prompt pass weighted expert sum: accumulates chunk rows into block_out[tok][d] in router order.
kernel void glm5_next_expert_sum_pass(device const uint* erow [[buffer(0)]],
                                      device const float* weights [[buffer(1)]],
                                      device const float* ed [[buffer(2)]],
                                      device const float* shared_y [[buffer(3)]],
                                      device float* out [[buffer(4)]],
                                      constant Glm5NextPassSumParams& p [[buffer(5)]],
                                      uint i [[thread_position_in_grid]]) {
    const uint hidden = GLM5_CONST_OR(kGlm5FcHidden, p.hidden);
    const uint k = GLM5_CONST_OR(kGlm5FcExpertsK, p.k);
    const uint total_elems = p.tokens * hidden;
    if (i >= total_elems) {
        return;
    }
    const uint tok = i / hidden;
    const uint d = i % hidden;
    float acc = p.row0 == 0 ? shared_y[i] : out[i];
    const uint base = tok * k;
    for (uint j = 0; j < k; ++j) {
        const uint r = erow[base + j];
        if (r >= p.row0 && r < p.row0 + p.rows) {
            acc += weights[base + j] * ed[ulong(r - p.row0) * hidden + d];
        }
    }
    out[i] = acc;
}

// Depthwise causal conv1d + SiLU over [q_raw | k_raw | v_raw], updating the ring state.
kernel void glm5_next_conv_step(device const float* q_raw [[buffer(0)]],
                                device const float* k_raw [[buffer(1)]],
                                device const float* v_raw [[buffer(2)]],
                                device float* state [[buffer(3)]],
                                device const float* weight [[buffer(4)]],
                                device float* out [[buffer(5)]],
                                constant Glm5NextConvParams& p [[buffer(6)]],
                                uint c [[thread_position_in_grid]]) {
    const uint qkv_dim = (kGlm5FcKdaHeads_defined && kGlm5FcKdaDim_defined)
                             ? (kGlm5FcKdaHeads * kGlm5FcKdaDim)
                             : p.qkv_dim;
    const uint taps = GLM5_CONST_OR(kGlm5FcConvTaps, p.taps);
    const uint state_rows = GLM5_CONST_OR(kGlm5FcConvStateRows, p.state_rows);
    const uint channels = 3 * qkv_dim;
    if (c >= channels) {
        return;
    }
    float x_val = 0.0f;
    if (c < qkv_dim) {
        x_val = q_raw[c];
    } else if (c < 2 * qkv_dim) {
        x_val = k_raw[c - qkv_dim];
    } else {
        x_val = v_raw[c - 2 * qkv_dim];
    }
    float sum = weight[c * taps + taps - 1] * x_val;
    for (uint k = 0; k + 1 < taps; ++k) {
        const uint back = taps - 1 - k;
        const uint row = (p.head + state_rows - back) % state_rows;
        sum += weight[c * taps + k] * state[ulong(row) * channels + c];
    }
    out[c] = glm5_silu(sum);
    state[ulong(p.head) * channels + c] = x_val;
}
