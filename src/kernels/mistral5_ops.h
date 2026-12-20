// Matrix-vector, normalization, wide residual, router, and MXFP4 MoE kernels for Mistral 5
// (design doc: Kernels). engine.metal includes this file.
#pragma once

#include "mistral5_common.h"

// BF16 matrix-vector multiply: y[rows] = W[rows][cols] * x[cols].
// One SIMD group per output row (8 rows per 256-thread threadgroup).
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
    device const ushort4* wr4 = reinterpret_cast<device const ushort4*>(wr);
    device const float4* x4 = reinterpret_cast<device const float4*>(x);
    for (uint i = lane; i < vecs; i += 32) {
        sum += metal::dot(m5_bf16x4(wr4[i]), x4[i]);
    }
    for (uint i = vecs * 4 + lane; i < p.cols; i += 32) {
        sum += m5_bf16(wr[i]) * x[i];
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

// Wide BF16 matrix-vector multiply: one 256-thread threadgroup per output row.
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
    device const ushort4* wr4 = reinterpret_cast<device const ushort4*>(wr);
    device const float4* x4 = reinterpret_cast<device const float4*>(x);
    for (uint i = tid; i < vecs; i += threads) {
        sum += metal::dot(m5_bf16x4(wr4[i]), x4[i]);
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

// Fused wide residual read + RMSNorm for one token.
kernel void mistral5_wide_read_norm(device const float* streams [[buffer(0)]],
                                    device const float* read_logit [[buffer(1)]],
                                    device const float* norm_weight [[buffer(2)]],
                                    device float* out [[buffer(3)]],
                                    constant Mistral5WideReadNormParams& p [[buffer(4)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint threads [[threads_per_threadgroup]],
                                    uint simdgroup [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    float factors[MACINFER_MISTRAL5_MAX_STREAMS];
    for (uint s = 0; s < p.num_streams; ++s) {
        factors[s] = m5_sigmoid(read_logit[s]);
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

// Wide residual write: streams[s][d] = streams[s][d] * retention[s] + upd[d] * write_scale[s].
kernel void mistral5_wide_write(device const float* cur_streams [[buffer(0)]],
                                device const float* update [[buffer(1)]],
                                device const float* extra_update [[buffer(2)]],
                                device const float* write_logit [[buffer(3)]],
                                device const float* retention_logit [[buffer(4)]],
                                device float* next_streams [[buffer(5)]],
                                constant Mistral5WideWriteParams& p [[buffer(6)]],
                                uint idx [[thread_position_in_grid]]) {
    const uint total = p.num_streams * p.hidden;
    if (idx >= total) {
        return;
    }
    const uint s = idx / p.hidden;
    const uint d = idx % p.hidden;
    const float w = 2.0f * m5_sigmoid(write_logit[s]);
    const float r = 1.0f - p.max_forget * m5_sigmoid(-retention_logit[s]);
    float u = update[d];
    if (p.has_extra != 0) {
        u += extra_update[d];
    }
    next_streams[idx] = cur_streams[idx] * r + u * w;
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

// Sigmoid router with optional load-balancing bias (score space on Nano, logit space on Flash).
// One threadgroup picks top-k deterministically (ties broken by lower expert index).
kernel void mistral5_router(device const float* logits [[buffer(0)]],
                            device const float* bias [[buffer(1)]],
                            device int* picked [[buffer(2)]],
                            device float* weights [[buffer(3)]],
                            constant Mistral5RouterParams& p [[buffer(4)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scores[MACINFER_MISTRAL5_MAX_EXPERTS];
    threadgroup float keys[MACINFER_MISTRAL5_MAX_EXPERTS];
    threadgroup uchar used[MACINFER_MISTRAL5_MAX_EXPERTS];
    if (tid != 0) {
        return;
    }
    for (uint e = 0; e < p.num_experts; ++e) {
        const float l = logits[e];
        const float sc = m5_sigmoid(l);
        const float b = p.has_bias != 0 ? bias[e] : 0.0f;
        scores[e] = sc;
        keys[e] = (p.bias_on_logits != 0 ? l : sc) + b;
        used[e] = 0;
    }
    float sum = 0.0f;
    for (uint k = 0; k < p.topk; ++k) {
        int best_e = -1;
        float best_key = -FLT_MAX;
        for (uint e = 0; e < p.num_experts; ++e) {
            if (used[e] == 0 && (best_e < 0 || keys[e] > best_key)) {
                best_e = int(e);
                best_key = keys[e];
            }
        }
        used[best_e] = 1;
        picked[k] = best_e;
        weights[k] = scores[best_e];
        sum += scores[best_e];
    }
    const float inv = sum > 0.0f ? (p.routed_scale / sum) : 0.0f;
    for (uint k = 0; k < p.topk; ++k) {
        weights[k] *= inv;
    }
}

// MXFP4 expert W1 + clamped squared-ReLU for k picked experts in parallel.
// Grid: k * ceil(rows / kM5RowsPerGroup) threadgroups of 256 threads.
kernel void mistral5_experts_w1_relu2(device const float* latent_in [[buffer(0)]],
                                      device const Mistral5ExpertProduct* products [[buffer(1)]],
                                      device float* mid [[buffer(2)]],
                                      constant Mistral5ExpertW1Params& p [[buffer(3)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint row_groups = (p.rows + kM5RowsPerGroup - 1) / kM5RowsPerGroup;
    const uint expert_idx = tg / row_groups;
    const uint row = (tg % row_groups) * kM5RowsPerGroup + simdgroup;
    if (expert_idx >= p.k || row >= p.rows) {
        return;
    }
    const uint blocks = p.cols / 32;
    const uint packed_cols = p.cols / 2;
    device const uchar* codes =
        reinterpret_cast<device const uchar*>(products[expert_idx].w1_codes) +
        ulong(row) * packed_cols;
    device const uchar* scales =
        reinterpret_cast<device const uchar*>(products[expert_idx].w1_scales) +
        ulong(row) * blocks;

    float sum = 0.0f;
    for (uint b = lane; b < blocks; b += 32) {
        device const uchar4* c4 = reinterpret_cast<device const uchar4*>(codes + b * 16);
        device const float4* x4 = reinterpret_cast<device const float4*>(latent_in + b * 32);
        float block_sum = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            const ushort4 bytes = ushort4(c4[j]);
            const float4 a = x4[2 * j];
            const float4 c = x4[2 * j + 1];
            block_sum += metal::dot(m5_e2m1x4_scaled(bytes & ushort4(15)),
                                    float4(a.x, a.z, c.x, c.z));
            block_sum +=
                metal::dot(m5_e2m1x4_scaled(bytes >> 4), float4(a.y, a.w, c.y, c.w));
        }
        sum += block_sum * kM5E2M1Unscale * m5_e8m0(scales[b]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        mid[ulong(expert_idx) * p.rows + row] = m5_clamped_relu2(sum, p.clamp_scale);
    }
}

// MXFP4 expert W2 + weighted sum across k picked experts into routed_latent[rows].
// Grid: ceil(rows / kM5RowsPerGroup) threadgroups of 256 threads.
kernel void mistral5_experts_w2_sum(device const float* mid [[buffer(0)]],
                                    device const Mistral5ExpertProduct* products [[buffer(1)]],
                                    device const float* weights [[buffer(2)]],
                                    device float* out [[buffer(3)]],
                                    constant Mistral5ExpertW2Params& p [[buffer(4)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    uint simdgroup [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * kM5RowsPerGroup + simdgroup;
    if (row >= p.rows) {
        return;
    }
    const uint blocks = p.cols / 32;
    const uint packed_cols = p.cols / 2;
    float total = 0.0f;

    for (uint e = 0; e < p.k; ++e) {
        device const uchar* codes =
            reinterpret_cast<device const uchar*>(products[e].w2_codes) + ulong(row) * packed_cols;
        device const uchar* scales =
            reinterpret_cast<device const uchar*>(products[e].w2_scales) + ulong(row) * blocks;
        device const float* x = mid + ulong(e) * p.cols;

        float sum = 0.0f;
        for (uint b = lane; b < blocks; b += 32) {
            device const uchar4* c4 = reinterpret_cast<device const uchar4*>(codes + b * 16);
            device const float4* x4 = reinterpret_cast<device const float4*>(x + b * 32);
            float block_sum = 0.0f;
            for (uint j = 0; j < 4; ++j) {
                const ushort4 bytes = ushort4(c4[j]);
                const float4 a = x4[2 * j];
                const float4 c = x4[2 * j + 1];
                block_sum += metal::dot(m5_e2m1x4_scaled(bytes & ushort4(15)),
                                        float4(a.x, a.z, c.x, c.z));
                block_sum +=
                    metal::dot(m5_e2m1x4_scaled(bytes >> 4), float4(a.y, a.w, c.y, c.w));
            }
            sum += block_sum * kM5E2M1Unscale * m5_e8m0(scales[b]);
        }
        total += weights[e] * metal::simd_sum(sum);
    }
    if (lane == 0) {
        out[row] = total;
    }
}
