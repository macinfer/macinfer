// Multi-token prompt prefill kernels for Mistral 5 (design doc: Kernels).
// engine.metal includes this file.
#pragma once

#include "mistral5_common.h"
#include "mistral5_dsa.h"

// Expands BF16 token embedding rows [tokens][hidden] across all wide residual streams.
// Grid: (groups_of(width, 64), tokens) threadgroups of 64 threads (width = hidden/4 when aligned).
kernel void mistral5_embed_pass(device const ushort* embed_rows [[buffer(0)]],
                                device float* streams [[buffer(1)]],
                                constant Mistral5EmbedPassParams& p [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
    const uint tok = gid.y;
    if (tok >= p.tokens) {
        return;
    }
    if ((p.hidden & 3u) == 0u) {
        const uint quads = p.hidden / 4u;
        const uint q = gid.x;
        if (q >= quads) {
            return;
        }
        device const metal::packed_ushort4* row4 =
            reinterpret_cast<device const metal::packed_ushort4*>(embed_rows +
                                                                  ulong(tok) * p.hidden);
        const float4 val = m5_bf16x4(ushort4(row4[q]));
        device float4* dst =
            reinterpret_cast<device float4*>(streams + ulong(tok) * p.num_streams * p.hidden);
        for (uint s = 0; s < p.num_streams; ++s) {
            dst[s * quads + q] = val;
        }
        return;
    }
    const uint d = gid.x;
    if (d >= p.hidden) {
        return;
    }
    const float val = m5_bf16(embed_rows[ulong(tok) * p.hidden + d]);
    device float* dst = streams + ulong(tok) * p.num_streams * p.hidden + d;
    for (uint s = 0; s < p.num_streams; ++s) {
        dst[s * p.hidden] = val;
    }
}

kernel void mistral5_f32_to_f16(device const float* in [[buffer(0)]],
                                device half* out [[buffer(1)]],
                                constant Mistral5ConvertParams& p [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = half(in[i]);
    }
}

// Fused wide residual read + RMSNorm for p.tokens tokens (one 256-thread threadgroup per token).
// Writes half outputs for matmul2d BF16/MXFP4 projections and optional float32 outputs for small
// router, decay, and indexer projections.
kernel void mistral5_wide_read_norm_pass(device const float* streams [[buffer(0)]],
                                         device const float* read_logit [[buffer(1)]],
                                         device const float* norm_weight [[buffer(2)]],
                                         device float* out_f32 [[buffer(3)]],
                                         device half* out_f16 [[buffer(4)]],
                                         constant Mistral5WideReadNormPassParams& p [[buffer(5)]],
                                         uint tok [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint threads [[threads_per_threadgroup]],
                                         uint simdgroup [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    if (tok >= p.tokens) {
        return;
    }
    constexpr uint kMaxRegs = 32;
    threadgroup float partial[32];
    float factors[MACINFER_MISTRAL5_MAX_STREAMS];
    for (uint s = 0; s < p.num_streams; ++s) {
        factors[s] = m5_sigmoid(read_logit[s]);
    }
    device const float* tok_streams = streams + ulong(tok) * p.num_streams * p.hidden;
    device float* dst_f32 = out_f32 + ulong(tok) * p.hidden;
    device half* dst_f16 = out_f16 + ulong(tok) * p.hidden;

    if (p.hidden <= kMaxRegs * kM5Threads && threads == kM5Threads && (p.hidden & 3u) == 0u) {
        constexpr uint kMaxVecRegs = kMaxRegs / 4u;
        const uint quads = p.hidden / 4u;
        device const float4* tok_streams4 = reinterpret_cast<device const float4*>(tok_streams);
        device const float4* norm_w4 = reinterpret_cast<device const float4*>(norm_weight);
        device float4* dst_f32_4 = reinterpret_cast<device float4*>(dst_f32);
        device half4* dst_f16_4 = reinterpret_cast<device half4*>(dst_f16);
        float4 regs[kMaxVecRegs];
        float sq = 0.0f;
        uint count = 0;
        for (uint q = tid; q < quads; q += kM5Threads) {
            float4 mix(0.0f);
            for (uint s = 0; s < p.num_streams; ++s) {
                mix += factors[s] * tok_streams4[s * quads + q];
            }
            regs[count++] = mix;
            sq += metal::dot(mix, mix);
        }
        const float total = m5_group_sum(sq, partial, threads, simdgroup, lane);
        const float inv = 1.0f / metal::precise::sqrt(total / float(p.hidden) + p.eps);
        uint idx = 0;
        for (uint q = tid; q < quads; q += kM5Threads) {
            const float4 val = regs[idx++] * inv * norm_w4[q];
            if (p.write_f32 != 0) {
                dst_f32_4[q] = val;
            }
            if (p.write_f16 != 0) {
                dst_f16_4[q] = half4(val);
            }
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
                mix += factors[s] * tok_streams[s * p.hidden + i];
            }
            regs[count++] = mix;
            sq += mix * mix;
        }
        const float total = m5_group_sum(sq, partial, threads, simdgroup, lane);
        const float inv = 1.0f / metal::precise::sqrt(total / float(p.hidden) + p.eps);
        uint idx = 0;
        for (uint i = tid; i < p.hidden; i += kM5Threads) {
            const float val = regs[idx++] * inv * norm_weight[i];
            if (p.write_f32 != 0) {
                dst_f32[i] = val;
            }
            if (p.write_f16 != 0) {
                dst_f16[i] = half(val);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += threads) {
        float mix = 0.0f;
        for (uint s = 0; s < p.num_streams; ++s) {
            mix += factors[s] * tok_streams[s * p.hidden + i];
        }
        dst_f32[i] = mix;
        sq += mix * mix;
    }
    const float total = m5_group_sum(sq, partial, threads, simdgroup, lane);
    const float inv = 1.0f / metal::precise::sqrt(total / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += threads) {
        const float val = dst_f32[i] * inv * norm_weight[i];
        if (p.write_f32 != 0) {
            dst_f32[i] = val;
        }
        if (p.write_f16 != 0) {
            dst_f16[i] = half(val);
        }
    }
}

// Wide residual write across p.tokens tokens: 2D grid (groups_of(width, 64), tokens) of 64
// threads with float4 loads/stores when hidden is divisible by 4.
kernel void mistral5_wide_write_pass(device const float* cur_streams [[buffer(0)]],
                                     device const float* update [[buffer(1)]],
                                     device const float* extra_update [[buffer(2)]],
                                     device const float* write_logit [[buffer(3)]],
                                     device const float* retention_logit [[buffer(4)]],
                                     device float* next_streams [[buffer(5)]],
                                     constant Mistral5WideWritePassParams& p [[buffer(6)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    const uint tok = gid.y;
    if (tok >= p.tokens) {
        return;
    }
    if ((p.hidden & 3u) == 0u) {
        const uint quads = p.hidden / 4u;
        const uint q = gid.x;
        if (q >= quads) {
            return;
        }
        const ulong u_idx = ulong(tok) * quads + q;
        float4 u = reinterpret_cast<device const float4*>(update)[u_idx];
        if (p.has_extra != 0) {
            u += reinterpret_cast<device const float4*>(extra_update)[u_idx];
        }
        const ulong base = ulong(tok) * p.num_streams * quads + q;
        device const float4* cur4 = reinterpret_cast<device const float4*>(cur_streams);
        device float4* next4 = reinterpret_cast<device float4*>(next_streams);
        for (uint s = 0; s < p.num_streams; ++s) {
            const float w = 2.0f * m5_sigmoid(write_logit[s]);
            const float r = 1.0f - p.max_forget * m5_sigmoid(-retention_logit[s]);
            const ulong idx = base + ulong(s) * quads;
            next4[idx] = cur4[idx] * r + u * w;
        }
        return;
    }
    const uint d = gid.x;
    if (d >= p.hidden) {
        return;
    }
    const ulong u_idx = ulong(tok) * p.hidden + d;
    float u = update[u_idx];
    if (p.has_extra != 0) {
        u += extra_update[u_idx];
    }
    const ulong base = ulong(tok) * p.num_streams * p.hidden + d;
    for (uint s = 0; s < p.num_streams; ++s) {
        const float w = 2.0f * m5_sigmoid(write_logit[s]);
        const float r = 1.0f - p.max_forget * m5_sigmoid(-retention_logit[s]);
        const ulong idx = base + ulong(s) * p.hidden;
        next_streams[idx] = cur_streams[idx] * r + u * w;
    }
}

kernel void mistral5_clamped_relu2_f16_pass(device const float* in [[buffer(0)]],
                                            device half* out [[buffer(1)]],
                                            constant Mistral5ClampedRelu2Params& p [[buffer(2)]],
                                            uint i [[thread_position_in_grid]]) {
    const uint base = i * 4u;
    if (base + 4u <= p.count) {
        const float4 v = reinterpret_cast<device const float4*>(in)[i];
        reinterpret_cast<device half4*>(out)[i] =
            half4(m5_clamped_relu2(v.x, p.clamp_scale), m5_clamped_relu2(v.y, p.clamp_scale),
                  m5_clamped_relu2(v.z, p.clamp_scale), m5_clamped_relu2(v.w, p.clamp_scale));
        return;
    }
    for (uint k = 0; k < 4u && base + k < p.count; ++k) {
        out[base + k] = half(m5_clamped_relu2(in[base + k], p.clamp_scale));
    }
}

kernel void mistral5_layer_norm_pass(device const float* x [[buffer(0)]],
                                     device const float* weight [[buffer(1)]],
                                     device const float* bias [[buffer(2)]],
                                     device float* out_f32 [[buffer(3)]],
                                     device half* out_f16 [[buffer(4)]],
                                     constant Mistral5NormPassParams& p [[buffer(5)]],
                                     uint tok [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint threads [[threads_per_threadgroup]],
                                     uint simdgroup [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    if (tok >= p.tokens) {
        return;
    }
    threadgroup float partial[32];
    device const float* xt = x + ulong(tok) * p.size;
    device float* yf = out_f32 + ulong(tok) * p.size;
    device half* yh = out_f16 + ulong(tok) * p.size;

    float sum = 0.0f;
    for (uint i = tid; i < p.size; i += threads) {
        sum += xt[i];
    }
    const float mean = m5_group_sum(sum, partial, threads, simdgroup, lane) / float(p.size);
    float var = 0.0f;
    for (uint i = tid; i < p.size; i += threads) {
        const float d = xt[i] - mean;
        var += d * d;
    }
    const float inv =
        1.0f / metal::precise::sqrt(m5_group_sum(var, partial, threads, simdgroup, lane) /
                                        float(p.size) +
                                    p.eps);
    for (uint i = tid; i < p.size; i += threads) {
        const float val = (xt[i] - mean) * inv * weight[i] + bias[i];
        if (p.write_f32 != 0) {
            yf[i] = val;
        }
        if (p.write_f16 != 0) {
            yh[i] = half(val);
        }
    }
}

// Causal depthwise conv1d + SiLU across p.tokens tokens: one thread per conv channel keeps the
// circular state history in registers and reads/writes conv_state once per pass.
kernel void mistral5_conv_pass(device const float* q_raw [[buffer(0)]],
                               device const float* k_raw [[buffer(1)]],
                               device const float* v_raw [[buffer(2)]],
                               device float* conv_state [[buffer(3)]],
                               device const float* conv_weight [[buffer(4)]],
                               device float* out [[buffer(5)]],
                               constant Mistral5ConvPassParams& p [[buffer(6)]],
                               uint c [[thread_position_in_grid]]) {
    const uint channels = p.q_width + p.k_width + p.v_width;
    if (c >= channels) {
        return;
    }
    constexpr uint kMaxHist = 7;
    float hist[kMaxHist];
    const uint head0 = p.start_pos % p.state_rows;
    for (uint r = 0; r < p.state_rows && r < kMaxHist; ++r) {
        const uint row = (head0 + r) % p.state_rows;
        hist[r] = conv_state[ulong(row) * channels + c];
    }
    device const float* w = conv_weight + ulong(c) * p.taps;

    for (uint t = 0; t < p.tokens; ++t) {
        float current = 0.0f;
        if (c < p.q_width) {
            current = q_raw[ulong(t) * p.q_width + c];
        } else if (c < p.q_width + p.k_width) {
            current = k_raw[ulong(t) * p.k_width + (c - p.q_width)];
        } else {
            current = v_raw[ulong(t) * p.v_width + (c - p.q_width - p.k_width)];
        }
        float acc = 0.0f;
        for (uint r = 0; r < p.state_rows && r < kMaxHist; ++r) {
            acc += hist[r] * w[r];
        }
        acc += current * w[p.taps - 1];
        out[ulong(t) * channels + c] = m5_silu(acc);

        for (uint r = 0; r + 1 < p.state_rows && r + 1 < kMaxHist; ++r) {
            hist[r] = hist[r + 1];
        }
        if (p.state_rows > 0 && p.state_rows <= kMaxHist) {
            hist[p.state_rows - 1] = current;
        }
    }

    const uint end_head = (p.start_pos + p.tokens) % p.state_rows;
    for (uint r = 0; r < p.state_rows && r < kMaxHist; ++r) {
        const uint row = (end_head + r) % p.state_rows;
        conv_state[ulong(row) * channels + c] = hist[r];
    }
}

// Multi-token Gated DeltaProduct recurrent pass: one 128-thread threadgroup (4 SIMD groups) per
// head. When v_dim <= 64 and k_dim <= 128 (Nano and small test models), each thread keeps its entire
// slice of S[h][v_dim][k_dim] in registers across all p.tokens tokens, reading and writing device
// state once per pass and writing half outputs directly for gdp_wo.
kernel void mistral5_gdp_pass(device const float* conv_qkv [[buffer(0)]],
                              device const float* gate [[buffer(1)]],
                              device const float* decay_raw [[buffer(2)]],
                              device const float* beta_raw [[buffer(3)]],
                              device const float* a_log [[buffer(4)]],
                              device const float* dt_bias [[buffer(5)]],
                              device const float* o_norm [[buffer(6)]],
                              device float* state [[buffer(7)]],
                              device half* out_f16 [[buffer(8)]],
                              constant Mistral5GdpPassParams& p [[buffer(9)]],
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
    const uint v_width = p.heads * p.num_householder * p.v_dim;
    const uint conv_channels = q_width + k_width + v_width;
    const uint out_cols = p.heads * p.v_dim;
    const uint beta_cols = p.heads * p.num_householder;
    const uint num_sg = threads / 32;
    const uint chunks = (p.k_dim + 31) / 32;
    device float* s_head = state + ulong(h) * p.v_dim * p.k_dim;
    const float exp_a = metal::precise::exp(a_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = 1.0f / metal::precise::sqrt(float(p.k_dim));

    if (p.v_dim <= 64 && p.k_dim <= 128 && num_sg == 4) {
        constexpr uint kRowsPerSg = 16;
        constexpr uint kFastChunks = 4;
        float s_reg[kRowsPerSg][kFastChunks];
        const uint my_rows = (p.v_dim > simdgroup) ? ((p.v_dim - simdgroup + 3) / 4) : 0;

        for (uint r = 0; r < kRowsPerSg; ++r) {
            const uint dv = r * 4 + simdgroup;
            for (uint c = 0; c < kFastChunks; ++c) {
                const uint dk = c * 32 + lane;
                s_reg[r][c] = (r < my_rows && dk < p.k_dim) ? s_head[ulong(dv) * p.k_dim + dk] : 0.0f;
            }
        }

        for (uint t = 0; t < p.tokens; ++t) {
            device const float* conv_t = conv_qkv + ulong(t) * conv_channels;
            device const float* q_in = conv_t + h * p.k_dim;
            device const float* k_in = conv_t + q_width + h * p.num_householder * p.k_dim;
            device const float* v_in = conv_t + q_width + k_width + h * p.num_householder * p.v_dim;

            if (simdgroup == 0) {
                float q_sq = 0.0f;
                for (uint i = lane; i < p.k_dim; i += 32) {
                    const float val = q_in[i];
                    q_sh[i] = val;
                    q_sq += val * val;
                }
                const float q_inv =
                    (1.0f / metal::precise::sqrt(metal::simd_sum(q_sq) + 1e-6f)) * q_scale;
                for (uint i = lane; i < p.k_dim; i += 32) {
                    q_sh[i] *= q_inv;
                }
            }
            for (uint p_idx = 0; p_idx < p.num_householder; ++p_idx) {
                if (simdgroup == ((p_idx + 1u) & 3u)) {
                    float k_sq = 0.0f;
                    for (uint i = lane; i < p.k_dim; i += 32) {
                        const float val = k_in[p_idx * p.k_dim + i];
                        k_sh[p_idx * kMaxK + i] = val;
                        k_sq += val * val;
                    }
                    const float k_inv = 1.0f / metal::precise::sqrt(metal::simd_sum(k_sq) + 1e-6f);
                    for (uint i = lane; i < p.k_dim; i += 32) {
                        k_sh[p_idx * kMaxK + i] *= k_inv;
                    }
                    for (uint i = lane; i < p.v_dim; i += 32) {
                        v_sh[p_idx * kMaxV + i] = v_in[p_idx * p.v_dim + i];
                    }
                }
            }
            if (tid < p.num_householder) {
                beta_sh[tid] =
                    m5_sigmoid(beta_raw[ulong(t) * beta_cols + h * p.num_householder + tid]);
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            float log_decay = -exp_a * m5_softplus(decay_raw[ulong(t) * p.heads + h] + bias_h);
            if (p.has_lower_bound != 0) {
                log_decay = metal::max(log_decay, p.lower_bound);
            }
            const float decay = metal::precise::exp(log_decay);

            for (uint r = 0; r < my_rows; ++r) {
                const uint dv = r * 4 + simdgroup;
                for (uint c = 0; c < chunks; ++c) {
                    s_reg[r][c] *= decay;
                }
                for (uint p_idx = 0; p_idx < p.num_householder; ++p_idx) {
                    const uint k_off = p_idx * kMaxK;
                    float dot = 0.0f;
                    for (uint c = 0; c < chunks; ++c) {
                        const uint dk = c * 32 + lane;
                        if (dk < p.k_dim) {
                            dot += s_reg[r][c] * k_sh[k_off + dk];
                        }
                    }
                    const float v_hat = metal::simd_sum(dot);
                    const float delta = (v_sh[p_idx * kMaxV + dv] - v_hat) * beta_sh[p_idx];
                    for (uint c = 0; c < chunks; ++c) {
                        const uint dk = c * 32 + lane;
                        if (dk < p.k_dim) {
                            s_reg[r][c] += delta * k_sh[k_off + dk];
                        }
                    }
                }
                float q_dot = 0.0f;
                for (uint c = 0; c < chunks; ++c) {
                    const uint dk = c * 32 + lane;
                    if (dk < p.k_dim) {
                        q_dot += s_reg[r][c] * q_sh[dk];
                    }
                }
                const float o_val = metal::simd_sum(q_dot);
                if (lane == 0) {
                    const ulong gate_at = ulong(t) * out_cols + h * p.v_dim + dv;
                    out_sh[dv] = o_val * m5_silu(gate[gate_at]);
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            float sq = 0.0f;
            for (uint dv = tid; dv < p.v_dim; dv += threads) {
                sq += out_sh[dv] * out_sh[dv];
            }
            const float inv =
                1.0f / metal::precise::sqrt(
                           m5_group_sum(sq, partial, threads, simdgroup, lane) / float(p.v_dim) +
                           p.eps);
            for (uint dv = tid; dv < p.v_dim; dv += threads) {
                const uint head_at = h * p.v_dim + dv;
                out_f16[ulong(t) * out_cols + head_at] = half(out_sh[dv] * inv * o_norm[head_at]);
            }
        }

        for (uint r = 0; r < my_rows; ++r) {
            const uint dv = r * 4 + simdgroup;
            for (uint c = 0; c < chunks; ++c) {
                const uint dk = c * 32 + lane;
                if (dk < p.k_dim) {
                    s_head[ulong(dv) * p.k_dim + dk] = s_reg[r][c];
                }
            }
        }
        return;
    }

    // General fallback for wider GDP state dimensions (v_dim <= 128, k_dim <= 256).
    for (uint t = 0; t < p.tokens; ++t) {
        device const float* conv_t = conv_qkv + ulong(t) * conv_channels;
        device const float* q_in = conv_t + h * p.k_dim;
        device const float* k_in = conv_t + q_width + h * p.num_householder * p.k_dim;
        device const float* v_in = conv_t + q_width + k_width + h * p.num_householder * p.v_dim;

        if (simdgroup == 0) {
            float q_sq = 0.0f;
            for (uint i = lane; i < p.k_dim; i += 32) {
                const float val = q_in[i];
                q_sh[i] = val;
                q_sq += val * val;
            }
            const float q_inv =
                (1.0f / metal::precise::sqrt(metal::simd_sum(q_sq) + 1e-6f)) * q_scale;
            for (uint i = lane; i < p.k_dim; i += 32) {
                q_sh[i] *= q_inv;
            }
        }
        for (uint p_idx = 0; p_idx < p.num_householder; ++p_idx) {
            if (simdgroup == ((p_idx + 1u) % num_sg)) {
                float k_sq = 0.0f;
                for (uint i = lane; i < p.k_dim; i += 32) {
                    const float val = k_in[p_idx * p.k_dim + i];
                    k_sh[p_idx * kMaxK + i] = val;
                    k_sq += val * val;
                }
                const float k_inv = 1.0f / metal::precise::sqrt(metal::simd_sum(k_sq) + 1e-6f);
                for (uint i = lane; i < p.k_dim; i += 32) {
                    k_sh[p_idx * kMaxK + i] *= k_inv;
                }
                for (uint i = lane; i < p.v_dim; i += 32) {
                    v_sh[p_idx * kMaxV + i] = v_in[p_idx * p.v_dim + i];
                }
            }
        }
        if (tid < p.num_householder) {
            beta_sh[tid] = m5_sigmoid(beta_raw[ulong(t) * beta_cols + h * p.num_householder + tid]);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        float log_decay = -exp_a * m5_softplus(decay_raw[ulong(t) * p.heads + h] + bias_h);
        if (p.has_lower_bound != 0) {
            log_decay = metal::max(log_decay, p.lower_bound);
        }
        const float decay = metal::precise::exp(log_decay);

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
                const ulong gate_at = ulong(t) * out_cols + h * p.v_dim + dv;
                out_sh[dv] = o_val * m5_silu(gate[gate_at]);
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        float sq = 0.0f;
        for (uint dv = tid; dv < p.v_dim; dv += threads) {
            sq += out_sh[dv] * out_sh[dv];
        }
        const float inv = 1.0f / metal::precise::sqrt(m5_group_sum(sq, partial, threads, simdgroup,
                                                                   lane) /
                                                          float(p.v_dim) +
                                                      p.eps);
        for (uint dv = tid; dv < p.v_dim; dv += threads) {
            const uint head_at = h * p.v_dim + dv;
            out_f16[ulong(t) * out_cols + head_at] = half(out_sh[dv] * inv * o_norm[head_at]);
        }
    }
}

// Causal MQA attention pass over bfloat16 k_cache/v_cache for tokens where all causal positions
// are active (no indexer top-k needed). Grid: (heads, tokens) threadgroups of 256 threads.
kernel void mistral5_sparse_mqa_pass_dense(device const float* q [[buffer(0)]],
                                           device const ushort* k_cache [[buffer(1)]],
                                           device const ushort* v_cache [[buffer(2)]],
                                           device half* out_f16 [[buffer(3)]],
                                           constant Mistral5MqaPassParams& p [[buffer(4)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const uint head = group.x;
    const uint tok = group.y;
    if (head >= p.heads || tok >= p.tokens) {
        return;
    }
    constexpr uint kMaxDim = MACINFER_MISTRAL5_MAX_HEAD_DIM;
    threadgroup float sg_max[kM5SimdGroups];
    threadgroup float sg_denom[kM5SimdGroups];
    threadgroup float sg_acc[kM5SimdGroups * kMaxDim];

    const ulong head_offset = (ulong(tok) * p.heads + head) * p.head_dim;
    device const float* qh = q + head_offset;
    const uint base0 = lane * 4;
    const uint base1 = (32 + lane) * 4;
    const float4 q0 = m5_load_f32_vec4(qh, base0, p.head_dim);
    const float4 q1 = m5_load_f32_vec4(qh, base1, p.head_dim);

    const uint count = p.start_pos + tok + 1;
    float max_s = -FLT_MAX;
    float denom = 0.0f;
    float4 acc0(0.0f);
    float4 acc1(0.0f);

    for (uint pos = simdgroup; pos < count; pos += kM5SimdGroups) {
        device const ushort* kh = k_cache + ulong(pos) * p.head_dim;
        device const ushort* vh = v_cache + ulong(pos) * p.head_dim;

        const float4 k0 = m5_load_bf16_vec4(kh, base0, p.head_dim);
        const float4 k1 = m5_load_bf16_vec4(kh, base1, p.head_dim);
        const float score = metal::simd_sum(metal::dot(q0, k0) + metal::dot(q1, k1)) * p.scale;

        const float new_max = metal::max(max_s, score);
        const float old_scale = max_s == -FLT_MAX ? 0.0f : metal::precise::exp(max_s - new_max);
        const float w = metal::precise::exp(score - new_max);
        denom = denom * old_scale + w;

        const float4 v0 = m5_load_bf16_vec4(vh, base0, p.head_dim);
        const float4 v1 = m5_load_bf16_vec4(vh, base1, p.head_dim);
        acc0 = acc0 * old_scale + w * v0;
        acc1 = acc1 * old_scale + w * v1;
        max_s = new_max;
    }

    if (lane == 0) {
        sg_max[simdgroup] = max_s;
        sg_denom[simdgroup] = denom;
    }
    threadgroup float* my_acc = sg_acc + simdgroup * kMaxDim;
    const float a0[4] = {acc0.x, acc0.y, acc0.z, acc0.w};
    const float a1[4] = {acc1.x, acc1.y, acc1.z, acc1.w};
    for (uint m = 0; m < 4; ++m) {
        if (base0 + m < p.head_dim) {
            my_acc[base0 + m] = a0[m];
        }
        if (base1 + m < p.head_dim) {
            my_acc[base1 + m] = a1[m];
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (tid < p.head_dim) {
        float global_max = -FLT_MAX;
        for (uint g = 0; g < kM5SimdGroups; ++g) {
            if (sg_denom[g] > 0.0f) {
                global_max = metal::max(global_max, sg_max[g]);
            }
        }
        float total_denom = 0.0f;
        float total_acc = 0.0f;
        if (global_max > -FLT_MAX) {
            for (uint g = 0; g < kM5SimdGroups; ++g) {
                if (sg_denom[g] > 0.0f) {
                    const float s = metal::precise::exp(sg_max[g] - global_max);
                    total_denom += sg_denom[g] * s;
                    total_acc += sg_acc[g * kMaxDim + tid] * s;
                }
            }
        }
        out_f16[head_offset + tid] = half(total_denom > 0.0f ? (total_acc / total_denom) : 0.0f);
    }
}

// Batched DSA lightning indexer scores across p.tokens sparse prompt tokens.
// Grid: (groups_of(max_positions, 8), tokens) threadgroups of 256 threads.
kernel void mistral5_indexer_scores_pass(device const float* idx_q [[buffer(0)]],
                                         device const float* idx_w [[buffer(1)]],
                                         device const ushort* idx_k_cache [[buffer(2)]],
                                         device float* scores [[buffer(3)]],
                                         constant Mistral5IndexScorePassParams& p [[buffer(4)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint simdgroup [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const uint s = tg.y;
    if (s >= p.tokens) {
        return;
    }
    constexpr uint kMaxHeads = 64;
    constexpr uint kMaxQ = 1024;
    threadgroup float w_sh[kMaxHeads];
    threadgroup float q_sh[kMaxQ];

    const float w_scale = (1.0f / metal::precise::sqrt(float(p.index_dim))) *
                          (1.0f / metal::precise::sqrt(float(p.index_heads)));
    const uint q_total = p.index_heads * p.index_dim;
    const bool shared_w = p.index_heads <= kMaxHeads;
    const bool shared_q = q_total <= kMaxQ;

    device const float* q_tok = idx_q + ulong(s) * q_total;
    device const float* w_tok = idx_w + ulong(s) * p.index_heads;

    if (shared_w) {
        for (uint h = tid; h < p.index_heads; h += kM5Threads) {
            w_sh[h] = w_tok[h] * w_scale;
        }
    }
    if (shared_q) {
        for (uint i = tid; i < q_total; i += kM5Threads) {
            q_sh[i] = q_tok[i];
        }
    }
    if (shared_w || shared_q) {
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    const uint pos = tg.x * kM5SimdGroups + simdgroup;
    const uint positions_s = p.start_pos + s + 1;
    if (pos >= positions_s || pos >= p.max_positions) {
        return;
    }

    device const ushort* key = idx_k_cache + ulong(pos) * p.index_dim;
    device const metal::packed_ushort4* key4 =
        reinterpret_cast<device const metal::packed_ushort4*>(key);
    const uint vecs = p.index_dim / 4;
    float total = 0.0f;

    for (uint h = 0; h < p.index_heads; ++h) {
        float dot = 0.0f;
        if (shared_q && (p.index_dim & 3u) == 0) {
            threadgroup const float4* q4 =
                reinterpret_cast<threadgroup const float4*>(q_sh + h * p.index_dim);
            for (uint i = lane; i < vecs; i += 32) {
                dot += metal::dot(q4[i], m5_bf16x4(ushort4(key4[i])));
            }
        } else {
            device const float* q = q_tok + h * p.index_dim;
            for (uint i = lane; i < vecs; i += 32) {
                const float4 qv(q[i * 4], q[i * 4 + 1], q[i * 4 + 2], q[i * 4 + 3]);
                dot += metal::dot(qv, m5_bf16x4(ushort4(key4[i])));
            }
            for (uint d = vecs * 4 + lane; d < p.index_dim; d += 32) {
                dot += q[d] * m5_bf16(key[d]);
            }
        }
        const float relu = metal::max(metal::simd_sum(dot), 0.0f);
        const float hw = shared_w ? w_sh[h] : (w_tok[h] * w_scale);
        total += hw * relu;
    }
    if (lane == 0) {
        scores[ulong(s) * p.scores_stride + pos] = total;
    }
}

// Batched top-k radix selection across p.tokens sparse prompt tokens.
// Grid: p.tokens threadgroups of 1024 threads.
kernel void mistral5_topk_pass(device const float* scores [[buffer(0)]],
                               device int* picked [[buffer(1)]],
                               constant Mistral5TopkPassParams& p [[buffer(2)]],
                               uint s [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (s >= p.tokens) {
        return;
    }
    threadgroup metal::atomic_uint hist[256];
    threadgroup uint sums[65];
    threadgroup uint chosen_bucket;
    threadgroup uint chosen_above;
    device const float* row_scores = scores + ulong(s) * p.scores_stride;
    device int* row_picked = picked + ulong(s) * p.topk;
    m5_topk_select_row(row_scores, row_picked, p.start_pos + s + 1, p.topk, hist, sums,
                       chosen_bucket, chosen_above, tid, simdgroup, lane);
}

// Batched sparse NoPE MQA attention over picked_pass[tok][0..topk-1], writing half directly for
// attn_wo. Grid: (heads, tokens) threadgroups of 256 threads.
kernel void mistral5_sparse_mqa_pass_sparse(device const float* q [[buffer(0)]],
                                            device const ushort* k_cache [[buffer(1)]],
                                            device const ushort* v_cache [[buffer(2)]],
                                            device const int* picked [[buffer(3)]],
                                            device half* out_f16 [[buffer(4)]],
                                            constant Mistral5AttnSparsePassParams& p [[buffer(5)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint simdgroup [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    const uint head = group.x;
    const uint tok = group.y;
    if (head >= p.heads || tok >= p.tokens) {
        return;
    }
    constexpr uint kMaxDim = MACINFER_MISTRAL5_MAX_HEAD_DIM;
    threadgroup float sg_max[kM5SimdGroups];
    threadgroup float sg_denom[kM5SimdGroups];
    threadgroup float sg_acc[kM5SimdGroups * kMaxDim];

    const ulong head_offset = (ulong(tok) * p.heads + head) * p.head_dim;
    device const float* qh = q + head_offset;
    device const int* row_picked = picked + ulong(tok) * p.topk;
    const uint base0 = lane * 4;
    const uint base1 = (32 + lane) * 4;
    const float4 q0 = m5_load_f32_vec4(qh, base0, p.head_dim);
    const float4 q1 = m5_load_f32_vec4(qh, base1, p.head_dim);

    float max_s = -FLT_MAX;
    float denom = 0.0f;
    float4 acc0(0.0f);
    float4 acc1(0.0f);

    for (uint idx = simdgroup; idx < p.topk; idx += kM5SimdGroups) {
        const uint pos = uint(row_picked[idx]);
        device const ushort* kh = k_cache + ulong(pos) * p.head_dim;
        device const ushort* vh = v_cache + ulong(pos) * p.head_dim;

        const float4 k0 = m5_load_bf16_vec4(kh, base0, p.head_dim);
        const float4 k1 = m5_load_bf16_vec4(kh, base1, p.head_dim);
        const float score = metal::simd_sum(metal::dot(q0, k0) + metal::dot(q1, k1)) * p.scale;

        const float new_max = metal::max(max_s, score);
        const float old_scale = max_s == -FLT_MAX ? 0.0f : metal::precise::exp(max_s - new_max);
        const float w = metal::precise::exp(score - new_max);
        denom = denom * old_scale + w;

        const float4 v0 = m5_load_bf16_vec4(vh, base0, p.head_dim);
        const float4 v1 = m5_load_bf16_vec4(vh, base1, p.head_dim);
        acc0 = acc0 * old_scale + w * v0;
        acc1 = acc1 * old_scale + w * v1;
        max_s = new_max;
    }

    if (lane == 0) {
        sg_max[simdgroup] = max_s;
        sg_denom[simdgroup] = denom;
    }
    threadgroup float* my_acc = sg_acc + simdgroup * kMaxDim;
    const float a0[4] = {acc0.x, acc0.y, acc0.z, acc0.w};
    const float a1[4] = {acc1.x, acc1.y, acc1.z, acc1.w};
    for (uint m = 0; m < 4; ++m) {
        if (base0 + m < p.head_dim) {
            my_acc[base0 + m] = a0[m];
        }
        if (base1 + m < p.head_dim) {
            my_acc[base1 + m] = a1[m];
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (tid < p.head_dim) {
        float global_max = -FLT_MAX;
        for (uint g = 0; g < kM5SimdGroups; ++g) {
            if (sg_denom[g] > 0.0f) {
                global_max = metal::max(global_max, sg_max[g]);
            }
        }
        float total_denom = 0.0f;
        float total_acc = 0.0f;
        if (global_max > -FLT_MAX) {
            for (uint g = 0; g < kM5SimdGroups; ++g) {
                if (sg_denom[g] > 0.0f) {
                    const float s = metal::precise::exp(sg_max[g] - global_max);
                    total_denom += sg_denom[g] * s;
                    total_acc += sg_acc[g * kMaxDim + tid] * s;
                }
            }
        }
        out_f16[head_offset + tid] = half(total_denom > 0.0f ? (total_acc / total_denom) : 0.0f);
    }
}

// Gathers routed_latent[gather_tok[row], :] into half precision for grouped MXFP4 expert matmul2d.
// Grid: (groups_of(width, 64), count) threadgroups of 64 threads (width = cols/4 when aligned).
kernel void mistral5_gather_to_f16(device const float* src [[buffer(0)]],
                                   device const int* gather_tok [[buffer(1)]],
                                   device half* dst [[buffer(2)]],
                                   constant Mistral5GatherParams& p [[buffer(3)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.y;
    if (row >= p.count) {
        return;
    }
    const uint tok = uint(gather_tok[row]);
    if ((p.cols & 3u) == 0u) {
        const uint quads = p.cols / 4u;
        const uint q = gid.x;
        if (q >= quads) {
            return;
        }
        device const float4* src4 =
            reinterpret_cast<device const float4*>(src + ulong(tok) * p.cols);
        device half4* dst4 = reinterpret_cast<device half4*>(dst + ulong(row) * p.cols);
        dst4[q] = half4(src4[q]);
        return;
    }
    const uint c = gid.x;
    if (c >= p.cols) {
        return;
    }
    dst[ulong(row) * p.cols + c] = half(src[ulong(tok) * p.cols + c]);
}

// Deterministic rank-order reduction across topk grouped expert outputs fused with latent RMSNorm
// and half conversion for up_proj. Grid: p.tokens threadgroups of 256 threads.
kernel void mistral5_accum_experts_norm_f16(device const float* gather_y [[buffer(0)]],
                                            device const int* tok_slot [[buffer(1)]],
                                            device const float* weights [[buffer(2)]],
                                            device const float* norm_weight [[buffer(3)]],
                                            device half* out_f16 [[buffer(4)]],
                                            device float* scratch_f32 [[buffer(5)]],
                                            constant Mistral5AccumExpertsParams& p [[buffer(6)]],
                                            uint tok [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint threads [[threads_per_threadgroup]],
                                            uint simdgroup [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    if (tok >= p.tokens) {
        return;
    }
    constexpr uint kMaxRegs = 16;
    threadgroup float partial[32];
    threadgroup int slots_sh[MACINFER_MISTRAL5_MAX_TOPK_EXPERTS];
    threadgroup float weights_sh[MACINFER_MISTRAL5_MAX_TOPK_EXPERTS];

    if (tid < p.topk) {
        slots_sh[tid] = tok_slot[ulong(tok) * p.topk + tid];
        weights_sh[tid] = weights[ulong(tok) * p.topk + tid];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    device half* dst_f16 = out_f16 + ulong(tok) * p.cols;
    if (p.cols <= kMaxRegs * kM5Threads && threads == kM5Threads) {
        float regs[kMaxRegs];
        float sq = 0.0f;
        uint count = 0;
        for (uint i = tid; i < p.cols; i += kM5Threads) {
            float total = 0.0f;
            for (uint r = 0; r < p.topk; ++r) {
                const uint slot = uint(slots_sh[r]);
                total += weights_sh[r] * gather_y[ulong(slot) * p.cols + i];
            }
            regs[count++] = total;
            sq += total * total;
        }
        const float sum_sq = m5_group_sum(sq, partial, threads, simdgroup, lane);
        const float inv = 1.0f / metal::precise::sqrt(sum_sq / float(p.cols) + p.eps);
        uint idx = 0;
        for (uint i = tid; i < p.cols; i += kM5Threads) {
            dst_f16[i] = half(regs[idx++] * inv * norm_weight[i]);
        }
        return;
    }

    device float* tmp = scratch_f32 + ulong(tok) * p.cols;
    float sq = 0.0f;
    for (uint i = tid; i < p.cols; i += threads) {
        float total = 0.0f;
        for (uint r = 0; r < p.topk; ++r) {
            const uint slot = uint(slots_sh[r]);
            total += weights_sh[r] * gather_y[ulong(slot) * p.cols + i];
        }
        tmp[i] = total;
        sq += total * total;
    }
    const float sum_sq = m5_group_sum(sq, partial, threads, simdgroup, lane);
    const float inv = 1.0f / metal::precise::sqrt(sum_sq / float(p.cols) + p.eps);
    for (uint i = tid; i < p.cols; i += threads) {
        dst_f16[i] = half(tmp[i] * inv * norm_weight[i]);
    }
}
