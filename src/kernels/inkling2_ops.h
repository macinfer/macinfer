// The small kernels of Inkling-2-Mini decode (design doc: Kernels, milestone 10). Each one
// computes a step of the CPU reference in src/model/inkling2, and the comments name it.
// engine.metal includes this file.
//
// Most of them run on one token's few thousand values, so they are cheap next to the weight
// reads of the matrix products. They keep the CPU's order of operations where that is cheap,
// so that the GPU stays close to the reference: for example (x * scale) * weight.
#pragma once

#include "inkling2_common.h"

constant constexpr uint kInkling2RowsPerGroup = MACINFER_INKLING2_ROWS_PER_GROUP;

// out = x, one thread per value.
kernel void inkling2_copy(device const float* x [[buffer(0)]],
                          device float* out [[buffer(1)]],
                          constant Inkling2CountParams& p [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = x[i];
    }
}

// out = a + b, one thread per value. out can be a or b.
kernel void inkling2_add(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant Inkling2CountParams& p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = a[i] + b[i];
    }
}

// y = W x, with W BF16 [rows][cols], one SIMD group per row (ops.hpp: linear). Lane l reads
// the groups of 4 values l, l + 32, and so on. So each step of the SIMD group reads 256
// neighboring bytes. simd_sum adds the 32 partial sums.
kernel void inkling2_matvec_bf16(device const ushort4* w [[buffer(0)]],
                                 device const float4* x [[buffer(1)]],
                                 device float* y [[buffer(2)]],
                                 constant Inkling2MatvecParams& p [[buffer(3)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint simdgroup [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * kInkling2RowsPerGroup + simdgroup;
    if (row >= p.rows) {
        return; // the whole SIMD group leaves together, so simd_sum sees every lane
    }
    const uint quads = p.cols / 4;
    device const ushort4* w_row = w + ulong(row) * quads;
    float sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        sum += metal::dot(inkling2_bf16x4(w_row[q]), x[q]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

// The RMS norm, one threadgroup of 256 threads per row (ops.hpp: rms_norm and
// unit_rms_norm). Every thread reads the 8 partial sums in the same order, so all threads
// use the same scale. The order of the CPU: (x * scale) * weight.
kernel void inkling2_rms_norm(device const float* x [[buffer(0)]],
                              device const ushort* weight [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant Inkling2RmsNormParams& p [[buffer(3)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint simdgroup [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) {
        return;
    }
    const uint cols = INKLING2_CONST_OR(kInkling2FcHidden, p.cols);
    const bool no_weight = INKLING2_CONST_OR(kInkling2FcNormNoWeight, p.no_weight != 0);
    device const float* xr = x + ulong(row) * cols;
    float squares = 0.0f;
    for (uint c = tid; c < cols; c += kInkling2Threads) {
        squares += xr[c] * xr[c];
    }
    threadgroup float partial[kInkling2SimdGroups];
    squares = metal::simd_sum(squares);
    if (lane == 0) {
        partial[simdgroup] = squares;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < kInkling2SimdGroups; ++g) {
        total += partial[g];
    }
    const float scale = 1.0f / metal::precise::sqrt(total / float(cols) + p.eps);
    device float* outr = out + ulong(row) * cols;
    for (uint c = tid; c < cols; c += kInkling2Threads) {
        outr[c] = xr[c] * scale * (no_weight ? 1.0f : inkling2_bf16(weight[c]));
    }
}

// The block mix (ops.hpp: block_mix), one threadgroup of 256 threads per query. For each
// source, the threads sum its squares and its dot product with the query. Thread 0 then
// turns them into the softmax weights, each times the source's inverse RMS, so that the
// last step mixes the raw sources: sum of w_s / rms_s * source_s.
kernel void inkling2_block_mix(device const float* blocks [[buffer(0)]],
                               device const float* extra [[buffer(1)]],
                               device const float* queries [[buffer(2)]],
                               device float* out [[buffer(3)]],
                               constant Inkling2BlockMixParams& p [[buffer(4)]],
                               uint q [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (q >= p.queries) {
        return;
    }
    const uint count = p.blocks + p.has_extra;
    threadgroup float squares[kInkling2MaxSources][kInkling2SimdGroups];
    threadgroup float dots[kInkling2MaxSources][kInkling2SimdGroups];
    threadgroup float weights[kInkling2MaxSources];
    device const float* query = queries + ulong(q) * p.dim;
    for (uint s = 0; s < count; ++s) {
        device const float* source = s < p.blocks ? blocks + ulong(s) * p.dim : extra;
        float sq = 0.0f;
        float dot = 0.0f;
        for (uint i = tid; i < p.dim; i += kInkling2Threads) {
            const float v = source[i];
            sq += v * v;
            dot += query[i] * v;
        }
        sq = metal::simd_sum(sq);
        dot = metal::simd_sum(dot);
        if (lane == 0) {
            squares[s][simdgroup] = sq;
            dots[s][simdgroup] = dot;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid == 0) {
        const float scaling = 1.0f / metal::precise::sqrt(float(p.dim));
        float inverse[kInkling2MaxSources];
        float scores[kInkling2MaxSources];
        float top = -FLT_MAX;
        for (uint s = 0; s < count; ++s) {
            float sq = 0.0f;
            float dot = 0.0f;
            for (uint g = 0; g < kInkling2SimdGroups; ++g) {
                sq += squares[s][g];
                dot += dots[s][g];
            }
            inverse[s] = 1.0f / metal::precise::sqrt(sq / float(p.dim) + p.eps);
            scores[s] = dot * inverse[s] * scaling;
            top = metal::max(top, scores[s]);
        }
        float total = 0.0f;
        for (uint s = 0; s < count; ++s) {
            scores[s] = metal::precise::exp(scores[s] - top);
            total += scores[s];
        }
        for (uint s = 0; s < count; ++s) {
            weights[s] = scores[s] / total * inverse[s];
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    device float* dst = out + ulong(q) * p.dim;
    for (uint i = tid; i < p.dim; i += kInkling2Threads) {
        float sum = 0.0f;
        for (uint s = 0; s < count; ++s) {
            const float v = s < p.blocks ? blocks[ulong(s) * p.dim + i] : extra[i];
            sum += weights[s] * v;
        }
        dst[i] = sum;
    }
}

// The last step of a message gate (ops.hpp: message_gate), one thread per value:
// x = (1 - tanh(forget)) x + tanh(gain) message. forget and gain come from the gate's
// low-rank products on the unit-normed x and message.
kernel void inkling2_message_gate(device float* x [[buffer(0)]],
                                  device const float* message [[buffer(1)]],
                                  device const float* forget [[buffer(2)]],
                                  device const float* gain [[buffer(3)]],
                                  constant Inkling2MessageGateParams& p [[buffer(4)]],
                                  uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        x[i] = (1.0f - metal::precise::tanh(forget[i])) * x[i] +
               metal::precise::tanh(gain[i]) * message[i];
    }
}

// The short causal convolution with one weight per channel and tap (ops.hpp: short_conv),
// one thread per channel. Tap j < taps - 1 reads state row j, which is the input
// taps - 1 - j tokens back. The last tap reads the input. Then the state moves on by one row.
kernel void inkling2_short_conv(device float* x [[buffer(0)]],
                                device float* state [[buffer(1)]],
                                device const float* weight [[buffer(2)]],
                                constant Inkling2ConvParams& p [[buffer(3)]],
                                uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) {
        return;
    }
    const float input = x[c];
    device const float* w = weight + ulong(c) * p.taps;
    float sum = 0.0f;
    for (uint j = 0; j + 1 < p.taps; ++j) {
        sum += w[j] * state[ulong(j) * p.channels + c];
    }
    sum += w[p.taps - 1] * input;
    x[c] = (sum + input) / p.norm;
    for (uint j = 0; j + 2 < p.taps; ++j) {
        state[ulong(j) * p.channels + c] = state[ulong(j + 1) * p.channels + c];
    }
    if (p.taps > 1) {
        state[ulong(p.taps - 2) * p.channels + c] = input;
    }
}

// The convolution of the global layers' keys and values (ops.hpp: dynamic_conv), one thread
// per channel. The tap of lag l is the fixed weight [l][channel] plus the token's weight
// [head][l]. Lag 0 is the current input, lag l the state row taps - 1 - l.
kernel void inkling2_dynamic_conv(device float* x [[buffer(0)]],
                                  device float* state [[buffer(1)]],
                                  device const float* fixed_taps [[buffer(2)]],
                                  device const float* token_taps [[buffer(3)]],
                                  constant Inkling2ConvParams& p [[buffer(4)]],
                                  uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) {
        return;
    }
    const uint head = c / (p.channels / p.heads);
    const float input = x[c];
    float sum = 0.0f;
    for (uint lag = 0; lag < p.taps; ++lag) {
        const float tap = fixed_taps[ulong(lag) * p.channels + c] + token_taps[head * p.taps + lag];
        const float value = lag == 0 ? input : state[ulong(p.taps - 1 - lag) * p.channels + c];
        sum += value * tap;
    }
    x[c] = (sum + input) / p.norm;
    for (uint j = 0; j + 2 < p.taps; ++j) {
        state[ulong(j) * p.channels + c] = state[ulong(j + 1) * p.channels + c];
    }
    if (p.taps > 1) {
        state[ulong(p.taps - 2) * p.channels + c] = input;
    }
}

// The length limits of the attention heads (attention.cpp), one SIMD group per row of at
// most 128 values. Mode 0: the learned scale, the L2 clip and the log scaling of the
// queries and the relative states, or the L2 clip of the keys. Mode 1: the RMS norm of the
// values. Each lane keeps its values in registers, so out can be in. The float32 kernel
// writes the queries and relative states. inkling2_head_limit_bf16 writes the keys and
// values straight into a KV cache row, which holds bfloat16 as the reference's cache does
// (ADR-080). The conversion rounds to the nearest bfloat16 value.
template <class Out>
inline void inkling2_head_limit_rows(device const float* in, device const float* scale,
                                     device Out* out, constant Inkling2HeadLimitParams& p,
                                     uint row, uint lane) {
    if (row >= p.rows) {
        return;
    }
    const ulong base = ulong(row) * p.dim;
    float v[kInkling2LaneValues];
    float sq = 0.0f;
    for (uint k = 0; k < kInkling2LaneValues; ++k) {
        const uint i = lane + 32 * k;
        v[k] = 0.0f;
        if (i < p.dim) {
            v[k] = p.has_scale != 0 ? in[base + i] * scale[base + i] : in[base + i];
            sq += v[k] * v[k];
        }
    }
    sq = metal::simd_sum(sq);
    float factor = 1.0f;
    if (p.mode == 0) {
        factor = metal::min(p.limit / (metal::precise::sqrt(sq) + 1e-6f), 1.0f);
    } else {
        factor = 1.0f / metal::precise::sqrt(sq / float(p.dim) + p.eps);
    }
    for (uint k = 0; k < kInkling2LaneValues; ++k) {
        const uint i = lane + 32 * k;
        if (i < p.dim) {
            out[base + i] = Out(p.mode == 0 ? v[k] * factor * p.factor : v[k] * factor);
        }
    }
}

kernel void inkling2_head_limit(device const float* in [[buffer(0)]],
                                device const float* scale [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                constant Inkling2HeadLimitParams& p [[buffer(3)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    inkling2_head_limit_rows(in, scale, out, p, row, lane);
}

kernel void inkling2_head_limit_bf16(device const float* in [[buffer(0)]],
                                     device const float* scale [[buffer(1)]],
                                     device bfloat* out [[buffer(2)]],
                                     constant Inkling2HeadLimitParams& p [[buffer(3)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    inkling2_head_limit_rows(in, scale, out, p, row, lane);
}

// The softcapped SwiGLU of the experts (moe.cpp), one thread per value. Row r holds the
// gate and up values of rank r interleaved: gate j at 2j, up j at 2j + 1.
kernel void inkling2_swiglu(device const float* gate_up [[buffer(0)]],
                            device float* h [[buffer(1)]],
                            constant Inkling2SwigluParams& p [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    const uint row = i / p.inter;
    if (row >= p.rows) {
        return;
    }
    const uint j = i % p.inter;
    const float gate = gate_up[ulong(row) * 2 * p.inter + 2 * j];
    const float up = gate_up[ulong(row) * 2 * p.inter + 2 * j + 1];
    h[i] = inkling2_softcap(gate, p.gate_cap) * inkling2_sigmoid(gate) *
           inkling2_softcap(up, p.up_cap);
}

// The weighted sum of the expert outputs in the order of their expert ids (moe.cpp), one
// thread per value. The CPU adds each expert's output times its weight into a zero sum, in
// the order of the expert numbers. The k ids are distinct, so a small sort gives the order.
kernel void inkling2_expert_sum(device const int* ids [[buffer(0)]],
                                device const float* weights [[buffer(1)]],
                                device const float* routed [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                constant Inkling2ExpertSumParams& p [[buffer(4)]],
                                uint d [[thread_position_in_grid]]) {
    const uint hidden = INKLING2_CONST_OR(kInkling2FcHidden, p.hidden);
    const uint k = INKLING2_CONST_OR(kInkling2FcExpertsK, p.k);
    if (d >= hidden) {
        return;
    }
    uint order[MACINFER_INKLING2_MAX_TOP_K];
    for (uint r = 0; r < k; ++r) {
        order[r] = r;
    }
    for (uint a = 1; a < k; ++a) {
        for (uint b = a; b > 0 && ids[order[b - 1]] > ids[order[b]]; --b) {
            const uint t = order[b];
            order[b] = order[b - 1];
            order[b - 1] = t;
        }
    }
    float sum = 0.0f;
    for (uint r = 0; r < k; ++r) {
        sum += routed[ulong(order[r]) * hidden + d] * weights[order[r]];
    }
    out[d] = sum;
}

// The final softcap of the logits (model.cpp), one thread per value.
kernel void inkling2_softcap(device float* x [[buffer(0)]],
                             constant Inkling2SoftcapParams& p [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        x[i] = inkling2_softcap(x[i], p.cap);
    }
}

// The router (moe.cpp), one threadgroup of 256 threads, thread e for expert e. The choice
// ranks sigmoid(logit) + bias, plus the cache bonus. Each of the k picks is a parallel search
// for the largest value not taken yet: in a SIMD group, then across the SIMD groups.
// On a tie the lower expert id wins, as in the CPU's partial sort. The weights are the
// chosen experts' own scores, normalized to a sum of 1 in the order of the picks.
kernel void inkling2_route(device const float* logits [[buffer(0)]],
                           device const float* bias [[buffer(1)]],
                           device const float* bonus [[buffer(2)]],
                           device int* ids [[buffer(3)]],
                           device float* weights [[buffer(4)]],
                           constant Inkling2RouteParams& p [[buffer(5)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kGroups = MACINFER_INKLING2_ROUTER_THREADS / 32;
    threadgroup float scores[MACINFER_INKLING2_ROUTER_THREADS];
    threadgroup int chosen[MACINFER_INKLING2_MAX_TOP_K];
    threadgroup float best_values[kGroups];
    threadgroup int best_ids[kGroups];
    const bool mine = tid < p.experts;
    float ranked = -FLT_MAX;
    if (mine) {
        scores[tid] = inkling2_sigmoid(logits[tid]);
        ranked = scores[tid] + bias[tid] + (p.has_bonus != 0 ? bonus[tid] : 0.0f);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint r = 0; r < p.k; ++r) {
        bool taken = !mine;
        for (uint s = 0; s < r; ++s) {
            taken = taken || chosen[s] == int(tid);
        }
        // -FLT_MAX, not -INFINITY: with fast math, the compiler can assume that no value is
        // infinite. The id INT_MAX loses every tie.
        const float value = taken ? -FLT_MAX : ranked;
        const int id = taken ? INT_MAX : int(tid);
        const float group_best = metal::simd_max(value);
        const int group_id = metal::simd_min(value == group_best ? id : INT_MAX);
        if (lane == 0) {
            best_values[simdgroup] = group_best;
            best_ids[simdgroup] = group_id;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (tid == 0) {
            float v = best_values[0];
            int e = best_ids[0];
            for (uint g = 1; g < kGroups; ++g) {
                if (best_values[g] > v || (best_values[g] == v && best_ids[g] < e)) {
                    v = best_values[g];
                    e = best_ids[g];
                }
            }
            chosen[r] = e;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float total = 0.0f;
        for (uint r = 0; r < p.k; ++r) {
            total += scores[chosen[r]];
        }
        for (uint r = 0; r < p.k; ++r) {
            ids[r] = chosen[r];
            weights[r] = scores[chosen[r]] / (total + 1e-20f) * p.route_scale;
        }
    }
}
