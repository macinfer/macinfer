// Matrix-vector, normalization, wide residual, router, and MXFP4 MoE kernels for Mistral 5
// (design doc: Kernels). engine.metal includes this file.
#pragma once

#include "mistral5_common.h"

// BF16 matrix-vector multiply: y[rows] = W[rows][cols] * x[cols].
// Uses 2-byte aligned packed_ushort4 loads so zero-copy mmap tensors at any 2-byte offset and
// matrices with odd column counts run without alignment faults.
kernel void mistral5_matvec_bf16(device const ushort* w [[buffer(0)]],
                                 device const float* x [[buffer(1)]],
                                 device float* y [[buffer(2)]],
                                 constant Mistral5MatvecParams& p [[buffer(3)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint simdgroup [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * kM5RowsPerGroup + simdgroup;
    if (row >= p.rows) {
        return;
    }
    device const ushort* wr = w + ulong(row) * p.cols;
    float sum = 0.0f;
    const uint vecs = p.cols / 4;
    device const metal::packed_ushort4* wr4 =
        reinterpret_cast<device const metal::packed_ushort4*>(wr);
    device const float4* x4 = reinterpret_cast<device const float4*>(x);
    for (uint i = lane; i < vecs; i += 32) {
        sum += metal::dot(m5_bf16x4(ushort4(wr4[i])), x4[i]);
    }
    for (uint i = vecs * 4 + lane; i < p.cols; i += 32) {
        sum += m5_bf16(wr[i]) * x[i];
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

// 4-row register-reuse BF16 matrix-vector multiply: each SIMD group computes 4 consecutive output
// rows per pass, loading each float4 slice of x once across all 4 rows.
kernel void mistral5_matvec_bf16_4row(device const ushort* w [[buffer(0)]],
                                      device const float* x [[buffer(1)]],
                                      device float* y [[buffer(2)]],
                                      constant Mistral5MatvecParams& p [[buffer(3)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg * kM5RowsPerGroup + simdgroup) * 4u;
    if (row0 >= p.rows) {
        return;
    }
    const uint vecs = p.cols / 4u;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    if (row0 + 4u <= p.rows && (p.cols & 3u) == 0u) {
        device const metal::packed_ushort4* wr0 =
            reinterpret_cast<device const metal::packed_ushort4*>(w + ulong(row0) * p.cols);
        device const metal::packed_ushort4* wr1 =
            reinterpret_cast<device const metal::packed_ushort4*>(w + ulong(row0 + 1u) * p.cols);
        device const metal::packed_ushort4* wr2 =
            reinterpret_cast<device const metal::packed_ushort4*>(w + ulong(row0 + 2u) * p.cols);
        device const metal::packed_ushort4* wr3 =
            reinterpret_cast<device const metal::packed_ushort4*>(w + ulong(row0 + 3u) * p.cols);
        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
        for (uint i = lane; i < vecs; i += 32u) {
            const float4 xv = x4[i];
            s0 += metal::dot(m5_bf16x4(ushort4(wr0[i])), xv);
            s1 += metal::dot(m5_bf16x4(ushort4(wr1[i])), xv);
            s2 += metal::dot(m5_bf16x4(ushort4(wr2[i])), xv);
            s3 += metal::dot(m5_bf16x4(ushort4(wr3[i])), xv);
        }
        s0 = metal::simd_sum(s0);
        s1 = metal::simd_sum(s1);
        s2 = metal::simd_sum(s2);
        s3 = metal::simd_sum(s3);
        if (lane == 0) {
            y[row0] = s0;
            y[row0 + 1u] = s1;
            y[row0 + 2u] = s2;
            y[row0 + 3u] = s3;
        }
        return;
    }

    for (uint r = 0; r < 4u && row0 + r < p.rows; ++r) {
        device const ushort* wr = w + ulong(row0 + r) * p.cols;
        device const metal::packed_ushort4* wr4 =
            reinterpret_cast<device const metal::packed_ushort4*>(wr);
        float sum = 0.0f;
        for (uint i = lane; i < vecs; i += 32u) {
            sum += metal::dot(m5_bf16x4(ushort4(wr4[i])), x4[i]);
        }
        for (uint i = vecs * 4u + lane; i < p.cols; i += 32u) {
            sum += m5_bf16(wr[i]) * x[i];
        }
        sum = metal::simd_sum(sum);
        if (lane == 0) {
            y[row0 + r] = sum;
        }
    }
}

// Wide BF16 matrix-vector multiply: one 256-thread threadgroup per output row for narrow rows.
kernel void mistral5_matvec_bf16_wide(device const ushort* w [[buffer(0)]],
                                      device const float* x [[buffer(1)]],
                                      device float* y [[buffer(2)]],
                                      constant Mistral5MatvecParams& p [[buffer(3)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint threads [[threads_per_threadgroup]],
                                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) {
        return;
    }
    threadgroup float partial[32];
    device const ushort* wr = w + ulong(row) * p.cols;
    float sum = 0.0f;
    const uint vecs = p.cols / 4;
    device const metal::packed_ushort4* wr4 =
        reinterpret_cast<device const metal::packed_ushort4*>(wr);
    device const float4* x4 = reinterpret_cast<device const float4*>(x);
    for (uint i = tid; i < vecs; i += threads) {
        sum += metal::dot(m5_bf16x4(ushort4(wr4[i])), x4[i]);
    }
    for (uint i = vecs * 4 + tid; i < p.cols; i += threads) {
        sum += m5_bf16(wr[i]) * x[i];
    }
    const float total = m5_group_sum(sum, partial, threads, simdgroup, lane);
    if (tid == 0) {
        y[row] = total;
    }
}

kernel void mistral5_rms_norm(device const float* x [[buffer(0)]],
                              device const float* weight [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant Mistral5NormParams& p [[buffer(3)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint threads [[threads_per_threadgroup]],
                              uint simdgroup [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    float sq = 0.0f;
    for (uint i = tid; i < p.size; i += threads) {
        const float v = x[i];
        sq += v * v;
    }
    const float total = m5_group_sum(sq, partial, threads, simdgroup, lane);
    const float inv = 1.0f / metal::precise::sqrt(total / float(p.size) + p.eps);
    for (uint i = tid; i < p.size; i += threads) {
        out[i] = x[i] * inv * weight[i];
    }
}

kernel void mistral5_layer_norm(device const float* x [[buffer(0)]],
                                device const float* weight [[buffer(1)]],
                                device const float* bias [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                constant Mistral5NormParams& p [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint threads [[threads_per_threadgroup]],
                                uint simdgroup [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    float sum = 0.0f;
    for (uint i = tid; i < p.size; i += threads) {
        sum += x[i];
    }
    const float mean = m5_group_sum(sum, partial, threads, simdgroup, lane) / float(p.size);
    float var = 0.0f;
    for (uint i = tid; i < p.size; i += threads) {
        const float d = x[i] - mean;
        var += d * d;
    }
    const float inv =
        1.0f / metal::precise::sqrt(m5_group_sum(var, partial, threads, simdgroup, lane) /
                                        float(p.size) +
                                    p.eps);
    for (uint i = tid; i < p.size; i += threads) {
        out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
    }
}

// Fused wide residual read + RMSNorm for one token. Holds up to 32 mixed values per thread in
// registers (hidden <= 8192) to avoid writing and re-reading device memory before the norm.
kernel void mistral5_wide_read_norm(device const float* streams [[buffer(0)]],
                                    device const float* read_logit [[buffer(1)]],
                                    device const float* norm_weight [[buffer(2)]],
                                    device float* out [[buffer(3)]],
                                    constant Mistral5WideReadNormParams& p [[buffer(4)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint threads [[threads_per_threadgroup]],
                                    uint simdgroup [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kMaxRegs = 32;
    threadgroup float partial[32];
    float factors[MACINFER_MISTRAL5_MAX_STREAMS];
    for (uint s = 0; s < p.num_streams; ++s) {
        factors[s] = m5_sigmoid(read_logit[s]);
    }
    if (p.hidden <= kMaxRegs * kM5Threads && threads == kM5Threads && (p.hidden & 3u) == 0u) {
        constexpr uint kMaxVecRegs = kMaxRegs / 4u;
        const uint quads = p.hidden / 4u;
        device const float4* streams4 = reinterpret_cast<device const float4*>(streams);
        device const float4* norm_w4 = reinterpret_cast<device const float4*>(norm_weight);
        device float4* out4 = reinterpret_cast<device float4*>(out);
        float4 regs[kMaxVecRegs];
        float sq = 0.0f;
        uint count = 0;
        for (uint q = tid; q < quads; q += kM5Threads) {
            float4 mix(0.0f);
            for (uint s = 0; s < p.num_streams; ++s) {
                mix += factors[s] * streams4[s * quads + q];
            }
            regs[count++] = mix;
            sq += metal::dot(mix, mix);
        }
        const float total = m5_group_sum(sq, partial, threads, simdgroup, lane);
        const float inv = 1.0f / metal::precise::sqrt(total / float(p.hidden) + p.eps);
        uint idx = 0;
        for (uint q = tid; q < quads; q += kM5Threads) {
            out4[q] = regs[idx++] * inv * norm_w4[q];
        }
        return;
    }
    if (p.hidden <= kMaxRegs * kM5Threads && threads == kM5Threads) {
        float regs[kMaxRegs];
        float sq = 0.0f;
        uint count = 0;
        for (uint i = tid; i < p.hidden; i += kM5Threads) {
            float mix = 0.0f;
            for (uint s = 0; s < p.num_streams; ++s) {
                mix += factors[s] * streams[s * p.hidden + i];
            }
            regs[count++] = mix;
            sq += mix * mix;
        }
        const float total = m5_group_sum(sq, partial, threads, simdgroup, lane);
        const float inv = 1.0f / metal::precise::sqrt(total / float(p.hidden) + p.eps);
        uint idx = 0;
        for (uint i = tid; i < p.hidden; i += kM5Threads) {
            out[i] = regs[idx++] * inv * norm_weight[i];
        }
        return;
    }
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += threads) {
        float mix = 0.0f;
        for (uint s = 0; s < p.num_streams; ++s) {
            mix += factors[s] * streams[s * p.hidden + i];
        }
        out[i] = mix;
        sq += mix * mix;
    }
    const float total = m5_group_sum(sq, partial, threads, simdgroup, lane);
    const float inv = 1.0f / metal::precise::sqrt(total / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += threads) {
        out[i] = out[i] * inv * norm_weight[i];
    }
}

// Wide residual write: one thread per hidden channel updates all streams without integer division.
kernel void mistral5_wide_write(device const float* cur_streams [[buffer(0)]],
                                device const float* update [[buffer(1)]],
                                device const float* extra_update [[buffer(2)]],
                                device const float* write_logit [[buffer(3)]],
                                device const float* retention_logit [[buffer(4)]],
                                device float* next_streams [[buffer(5)]],
                                constant Mistral5WideWriteParams& p [[buffer(6)]],
                                uint d [[thread_position_in_grid]]) {
    if (d >= p.hidden) {
        return;
    }
    float u = update[d];
    if (p.has_extra != 0) {
        u += extra_update[d];
    }
    for (uint s = 0; s < p.num_streams; ++s) {
        const float w = 2.0f * m5_sigmoid(write_logit[s]);
        const float r = 1.0f - p.max_forget * m5_sigmoid(-retention_logit[s]);
        const uint idx = s * p.hidden + d;
        next_streams[idx] = cur_streams[idx] * r + u * w;
    }
}

kernel void mistral5_clamped_relu2(device float* x [[buffer(0)]],
                                   constant Mistral5ClampedRelu2Params& p [[buffer(1)]],
                                   uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        x[i] = m5_clamped_relu2(x[i], p.clamp_scale);
    }
}

kernel void mistral5_add(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant Mistral5AddParams& p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = a[i] + b[i];
    }
}

// Sigmoid router with optional load-balancing bias (score space on Nano, logit space on Flash)
// and optional resident-expert cache bonus. One 32-thread SIMD group per token selects top-k
// deterministically across all 32 lanes (ties broken by lower expert index).
kernel void mistral5_router(device const float* logits [[buffer(0)]],
                            device const float* bias [[buffer(1)]],
                            device int* picked [[buffer(2)]],
                            device float* weights [[buffer(3)]],
                            device const uint* cached_bits [[buffer(4)]],
                            constant Mistral5RouterParams& p [[buffer(5)]],
                            uint tok [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (tok >= p.tokens) {
        return;
    }
    threadgroup float scores[MACINFER_MISTRAL5_MAX_EXPERTS];
    threadgroup float keys[MACINFER_MISTRAL5_MAX_EXPERTS];
    threadgroup uchar used[MACINFER_MISTRAL5_MAX_EXPERTS];

    device const float* logits_t = logits + ulong(tok) * p.num_experts;
    device int* picked_t = picked + ulong(tok) * p.topk;
    device float* weights_t = weights + ulong(tok) * p.topk;

    for (uint e = lane; e < p.num_experts; e += 32) {
        const float l = logits_t[e];
        const float sc = m5_sigmoid(l);
        const float b = p.has_bias != 0 ? bias[e] : 0.0f;
        const bool is_cached =
            p.has_cached_bits != 0 && ((cached_bits[e >> 5] >> (e & 31u)) & 1u) != 0;
        const float bonus = is_cached ? p.cache_bonus : 0.0f;
        scores[e] = sc;
        keys[e] = (p.bias_on_logits != 0 ? l : sc) + b + bonus;
        used[e] = 0;
    }
    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    float sum = 0.0f;
    for (uint r = 0; r < p.topk; ++r) {
        float local_key = -FLT_MAX;
        uint local_e = ~0u;
        for (uint e = lane; e < p.num_experts; e += 32) {
            if (used[e] == 0 && (local_e == ~0u || keys[e] > local_key)) {
                local_key = keys[e];
                local_e = e;
            }
        }
        const float best_key = metal::simd_max(local_key);
        const uint cand_e = (local_e != ~0u && local_key == best_key) ? local_e : ~0u;
        const uint best_e = metal::simd_min(cand_e);
        const float chosen_score = scores[best_e];
        sum += chosen_score;
        if (lane == 0) {
            used[best_e] = 1;
            picked_t[r] = int(best_e);
            weights_t[r] = chosen_score;
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    const float inv = sum > 0.0f ? (p.routed_scale / sum) : 0.0f;
    for (uint r = lane; r < p.topk; r += 32) {
        weights_t[r] *= inv;
    }
}

// MXFP4 expert W1 + clamped squared-ReLU for k picked experts in parallel.
// Each SIMD group computes 2 consecutive rows of the same expert, reusing latent_in in registers.
// Grid: k * ceil(rows / (kM5RowsPerGroup * 2)) threadgroups of 256 threads.
kernel void mistral5_experts_w1_relu2(device const float* latent_in [[buffer(0)]],
                                      device const Mistral5ExpertProduct* products [[buffer(1)]],
                                      device float* mid [[buffer(2)]],
                                      constant Mistral5ExpertW1Params& p [[buffer(3)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint row_groups = (p.rows + kM5RowsPerGroup * 2u - 1u) / (kM5RowsPerGroup * 2u);
    const uint expert_idx = tg / row_groups;
    const uint row0 = ((tg % row_groups) * kM5RowsPerGroup + simdgroup) * 2u;
    if (expert_idx >= p.k || row0 >= p.rows) {
        return;
    }
    const uint blocks = p.cols / 32u;
    const uint packed_cols = p.cols / 2u;
    device const uchar* base_codes =
        reinterpret_cast<device const uchar*>(products[expert_idx].w1_codes);
    device const uchar* base_scales =
        reinterpret_cast<device const uchar*>(products[expert_idx].w1_scales);
    device const float4* x4 = reinterpret_cast<device const float4*>(latent_in);

    device const uint4* c0 =
        reinterpret_cast<device const uint4*>(base_codes + ulong(row0) * packed_cols);
    device const uchar* s0 = base_scales + ulong(row0) * blocks;

    if (row0 + 1u < p.rows) {
        device const uint4* c1 =
            reinterpret_cast<device const uint4*>(base_codes + ulong(row0 + 1u) * packed_cols);
        device const uchar* s1 = base_scales + ulong(row0 + 1u) * blocks;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (uint b = lane; b < blocks; b += 32u) {
            m5_mxfp4_block32_dot2(c0[b], c1[b], x4 + b * 8u, s0[b], s1[b], sum0, sum1);
        }
        sum0 = metal::simd_sum(sum0);
        sum1 = metal::simd_sum(sum1);
        if (lane == 0) {
            mid[ulong(expert_idx) * p.rows + row0] = m5_clamped_relu2(sum0, p.clamp_scale);
            mid[ulong(expert_idx) * p.rows + row0 + 1u] = m5_clamped_relu2(sum1, p.clamp_scale);
        }
        return;
    }

    float sum = 0.0f;
    for (uint b = lane; b < blocks; b += 32u) {
        sum += m5_mxfp4_block32_dot(c0[b], x4 + b * 8u, s0[b]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        mid[ulong(expert_idx) * p.rows + row0] = m5_clamped_relu2(sum, p.clamp_scale);
    }
}

// MXFP4 expert W2 across all k picked experts in parallel, writing weighted per-expert rows to
// ranked_out[k][rows]. Each SIMD group computes 2 consecutive rows of the same expert.
// Grid: k * ceil(rows / (kM5RowsPerGroup * 2)) threadgroups of 256 threads.
kernel void mistral5_experts_w2_ranked(device const float* mid [[buffer(0)]],
                                       device const Mistral5ExpertProduct* products [[buffer(1)]],
                                       device const float* weights [[buffer(2)]],
                                       device float* ranked_out [[buffer(3)]],
                                       constant Mistral5ExpertW2Params& p [[buffer(4)]],
                                       uint tg [[threadgroup_position_in_grid]],
                                       uint simdgroup [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint row_groups = (p.rows + kM5RowsPerGroup * 2u - 1u) / (kM5RowsPerGroup * 2u);
    const uint expert_idx = tg / row_groups;
    const uint row0 = ((tg % row_groups) * kM5RowsPerGroup + simdgroup) * 2u;
    if (expert_idx >= p.k || row0 >= p.rows) {
        return;
    }
    const uint blocks = p.cols / 32u;
    const uint packed_cols = p.cols / 2u;
    device const uchar* base_codes =
        reinterpret_cast<device const uchar*>(products[expert_idx].w2_codes);
    device const uchar* base_scales =
        reinterpret_cast<device const uchar*>(products[expert_idx].w2_scales);
    device const float4* x4 =
        reinterpret_cast<device const float4*>(mid + ulong(expert_idx) * p.cols);

    device const uint4* c0 =
        reinterpret_cast<device const uint4*>(base_codes + ulong(row0) * packed_cols);
    device const uchar* s0 = base_scales + ulong(row0) * blocks;

    if (row0 + 1u < p.rows) {
        device const uint4* c1 =
            reinterpret_cast<device const uint4*>(base_codes + ulong(row0 + 1u) * packed_cols);
        device const uchar* s1 = base_scales + ulong(row0 + 1u) * blocks;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (uint b = lane; b < blocks; b += 32u) {
            m5_mxfp4_block32_dot2(c0[b], c1[b], x4 + b * 8u, s0[b], s1[b], sum0, sum1);
        }
        sum0 = metal::simd_sum(sum0);
        sum1 = metal::simd_sum(sum1);
        if (lane == 0) {
            const float w = weights[expert_idx];
            ranked_out[ulong(expert_idx) * p.rows + row0] = w * sum0;
            ranked_out[ulong(expert_idx) * p.rows + row0 + 1u] = w * sum1;
        }
        return;
    }

    float sum = 0.0f;
    for (uint b = lane; b < blocks; b += 32u) {
        sum += m5_mxfp4_block32_dot(c0[b], x4 + b * 8u, s0[b]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        ranked_out[ulong(expert_idx) * p.rows + row0] = weights[expert_idx] * sum;
    }
}

// Deterministic rank-order reduction of ranked_out[k][rows] fused with latent RMSNorm.
kernel void mistral5_experts_reduce_norm(device const float* ranked_out [[buffer(0)]],
                                         device const float* norm_weight [[buffer(1)]],
                                         device float* out [[buffer(2)]],
                                         constant Mistral5ExpertReduceNormParams& p [[buffer(3)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint threads [[threads_per_threadgroup]],
                                         uint simdgroup [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kMaxRegs = 16;
    threadgroup float partial[32];
    if (p.rows <= kMaxRegs * kM5Threads && threads == kM5Threads) {
        float regs[kMaxRegs];
        float sq = 0.0f;
        uint count = 0;
        for (uint i = tid; i < p.rows; i += kM5Threads) {
            float total = 0.0f;
            for (uint e = 0; e < p.k; ++e) {
                total += ranked_out[ulong(e) * p.rows + i];
            }
            regs[count++] = total;
            sq += total * total;
        }
        const float sum_sq = m5_group_sum(sq, partial, threads, simdgroup, lane);
        const float inv = 1.0f / metal::precise::sqrt(sum_sq / float(p.rows) + p.eps);
        uint idx = 0;
        for (uint i = tid; i < p.rows; i += kM5Threads) {
            out[i] = regs[idx++] * inv * norm_weight[i];
        }
        return;
    }
    float sq = 0.0f;
    for (uint i = tid; i < p.rows; i += threads) {
        float total = 0.0f;
        for (uint e = 0; e < p.k; ++e) {
            total += ranked_out[ulong(e) * p.rows + i];
        }
        out[i] = total;
        sq += total * total;
    }
    const float sum_sq = m5_group_sum(sq, partial, threads, simdgroup, lane);
    const float inv = 1.0f / metal::precise::sqrt(sum_sq / float(p.rows) + p.eps);
    for (uint i = tid; i < p.rows; i += threads) {
        out[i] = out[i] * inv * norm_weight[i];
    }
}
