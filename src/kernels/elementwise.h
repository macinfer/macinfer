// Element-wise steps of the passes: the embedding, the residual add, the conversion of
// activations to half for the prefill matmuls, the gather of each expert's rows in a
// prefill pass, the clamped SwiGLU, and the weighted sum of the experts.
// Design doc: Kernels, "Small ops". Milestones 3 and 7. engine.metal includes this file.
//
// Each output value gets its own thread, so the host dispatches ceil(values / 256)
// threadgroups of 256 threads, and the last threadgroup stops its extra threads.
#pragma once

#include "common.h"

// The token's row of the BF16 embedding table becomes the residual, in float32. The host
// checks that every token id is inside the table before the dispatch.
kernel void embed(device const ushort* table [[buffer(0)]],
                  device const int* tokens [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  constant EmbedParams& p [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    const uint t = i / p.cols;
    if (t >= p.tokens) {
        return;
    }
    out[i] = bf16(table[ulong(tokens[t]) * p.cols + i % p.cols]);
}

// residual += other: the attention output or the experts' sum goes back into the residual.
kernel void add(device float* out [[buffer(0)]],
                device const float* other [[buffer(1)]],
                constant CountParams& p [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] += other[i];
    }
}

// float32 activations to half, the input type of the prefill matmuls (ADR-028, ADR-029).
// Each value rounds to the nearest half. A value beyond the half range (65504) becomes
// infinity.
kernel void to_half(device const float* x [[buffer(0)]],
                    device half* out [[buffer(1)]],
                    constant CountParams& p [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        out[i] = half(x[i]);
    }
}

// The clamped SwiGLU of gpt-oss. Each row holds `inter` pairs, gate first, then up, as
// the gate_up projection writes them:
//     gate = min(gate, limit), up = clamp(up, -limit, limit)
//     out  = (up + 1) * gate * sigmoid(alpha * gate)
kernel void swiglu(device const float* gate_up [[buffer(0)]],
                   device float* out [[buffer(1)]],
                   constant SwiGluParams& p [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= p.inter * p.rows) {
        return;
    }
    const uint row = i / p.inter;
    const uint j = i % p.inter;
    device const float* pair = gate_up + ulong(row) * 2 * p.inter + 2 * j;
    const float gate = metal::min(pair[0], p.limit);
    const float up = metal::clamp(pair[1], -p.limit, p.limit);
    const float glu = gate / (1.0f + metal::precise::exp(-p.alpha * gate));
    out[i] = (up + 1.0f) * glu;
}

// The inputs of each expert's matmul in a prefill pass (ADR-030): row j of out is the row
// tokens[j] of x, rounded to half. The rows of one expert follow each other, so that its
// matmul reads them as one matrix.
kernel void gather_half(device const float* x [[buffer(0)]],
                        device const uint* tokens [[buffer(1)]],
                        device half* out [[buffer(2)]],
                        constant GatherParams& p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    const uint row = i / p.cols;
    if (row >= p.rows) {
        return;
    }
    out[i] = half(x[ulong(tokens[row]) * p.cols + i % p.cols]);
}

// Each token's k expert outputs, weighted by the router: out[t] = sum over r of
// weights[t][r] * down[t][r], added in the order r = 0, 1, ... as on the CPU.
kernel void expert_sum(device const float* down [[buffer(0)]],
                       device const float* weights [[buffer(1)]],
                       device float* out [[buffer(2)]],
                       constant ExpertSumParams& p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    const uint t = i / p.hidden;
    if (t >= p.tokens) {
        return;
    }
    const uint c = i % p.hidden;
    float sum = 0.0f;
    for (uint r = 0; r < p.k; ++r) {
        sum += weights[t * p.k + r] * down[(ulong(t) * p.k + r) * p.hidden + c];
    }
    out[i] = sum;
}

// expert_sum for a prefill pass, where the expert outputs are grouped by expert (ADR-030):
// the output of choice r of token t is row rows[t * k + r] of down. The sum still runs in
// the router's order, so the order of the groups changes no bit.
kernel void expert_combine(device const float* down [[buffer(0)]],
                           device const uint* rows [[buffer(1)]],
                           device const float* weights [[buffer(2)]],
                           device float* out [[buffer(3)]],
                           constant ExpertSumParams& p [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
    const uint t = i / p.hidden;
    if (t >= p.tokens) {
        return;
    }
    const uint c = i % p.hidden;
    float sum = 0.0f;
    for (uint r = 0; r < p.k; ++r) {
        sum += weights[t * p.k + r] * down[ulong(rows[t * p.k + r]) * p.hidden + c];
    }
    out[i] = sum;
}
