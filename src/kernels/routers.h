// The expert router: the top k of the router's logits, and the softmax over those k.
// Design doc: Kernels, "Small ops". Milestone 3. engine.metal includes this file.
//
// The router's logits come from matvec_bf16 (x W^T + b). This kernel picks the experts. The
// CPU reads the ids at the hand-off, maps each expert to its slot, and waits for any expert
// that still streams from the SSD.
#pragma once

#include "common.h"

constant constexpr uint kRouterMaxK = 8;

// One thread per token. k passes over the logits each take the largest one not taken yet;
// on a tie the lower expert id wins, the order of the CPU's partial sort. The weights are
// the softmax over the k chosen logits, in the order of the ids.
kernel void router_top_k(device const float* logits [[buffer(0)]],
                         device int* ids [[buffer(1)]],
                         device float* weights [[buffer(2)]],
                         constant RouterParams& p [[buffer(3)]],
                         uint t [[thread_position_in_grid]]) {
    if (t >= p.tokens) {
        return;
    }
    const uint num_experts = MACINFER_CONST_OR(kGptOssFcNumExperts, p.experts);
    const uint k = MACINFER_CONST_OR(kGptOssFcExpertsK, p.k);
    device const float* l = logits + ulong(t) * num_experts;
    int chosen[kRouterMaxK];
    for (uint r = 0; r < k; ++r) {
        int best = -1;
        for (uint e = 0; e < num_experts; ++e) {
            bool taken = false;
            for (uint s = 0; s < r; ++s) {
                taken = taken || chosen[s] == int(e);
            }
            if (!taken && (best < 0 || l[e] > l[best])) {
                best = int(e);
            }
        }
        chosen[r] = best;
        ids[t * k + r] = best;
    }
    const float top = l[chosen[0]];
    float exps[kRouterMaxK];
    float total = 0.0f;
    for (uint r = 0; r < k; ++r) {
        exps[r] = metal::precise::exp(l[chosen[r]] - top);
        total += exps[r];
    }
    for (uint r = 0; r < k; ++r) {
        weights[t * k + r] = exps[r] / total;
    }
}

// The resident fast path (ADR-023): when every expert is in RAM, the GPU builds the product
// tables of the expert kernels itself, from the router's ids and a table of slot addresses,
// so the CPU needs no hand-off between the router and the experts. One thread per chosen
// expert writes its gate_up and down products, as GpuRunner::hand_off() does on the CPU.
// A product is 32 bytes: the addresses of blocks, scales and bias, then x and y. The kernel
// writes them as integers, because Metal makes a GPU address into a pointer only when it
// reads it from memory.
kernel void expert_tables(device const int* ids [[buffer(0)]],
                          device const ulong* records [[buffer(1)]],
                          device ulong* gate_up [[buffer(2)]],
                          device ulong* down [[buffer(3)]],
                          constant ExpertTablesParams& p [[buffer(4)]],
                          uint rank [[thread_position_in_grid]]) {
    if (rank >= p.k) {
        return;
    }
    const ulong record = records[ulong(p.layer) * p.experts + uint(ids[rank])];
    device ulong* g = gate_up + rank * 4; // 4 ulongs: 3 addresses, then x and y as 2 uints
    g[0] = record + p.gate_up_blocks;
    g[1] = record + p.gate_up_scales;
    g[2] = record + p.gate_up_bias;
    device uint* g_xy = reinterpret_cast<device uint*>(g + 3);
    g_xy[0] = 0;                  // x: the normed hidden state
    g_xy[1] = rank * 2 * p.inter; // y: this rank's gate and up values
    device ulong* d = down + rank * 4;
    d[0] = record + p.down_blocks;
    d[1] = record + p.down_scales;
    d[2] = record + p.down_bias;
    device uint* d_xy = reinterpret_cast<device uint*>(d + 3);
    d_xy[0] = rank * p.inter;  // x: this rank's activations
    d_xy[1] = rank * p.hidden; // y: this rank's row of expert_down
}
