// Rotary position embedding with YaRN.
// Design doc: Kernels, "Small ops". Milestone 3. engine.metal includes this file.
//
// The host computes the YaRN inverse frequencies once (model/gpt_oss/rope.hpp, which also
// explains the method). This kernel turns each pair of a q or k head by the angle
// position * inv_freq[i], with cos and sin computed here in float32, as on the CPU.
#pragma once

#include "common.h"

// One thread per pair: value i of the first half of a head turns with value i of the
// second half. The grid covers tokens x (heads + kv_heads) x head_dim / 2 pairs: the q
// heads first, then the k heads. q and k change in place.
kernel void rope(device float* q [[buffer(0)]],
                 device float* k [[buffer(1)]],
                 device const float* inv_freq [[buffer(2)]],
                 constant RopeParams& p [[buffer(3)]],
                 uint i [[thread_position_in_grid]]) {
    const uint half_dim = p.head_dim / 2;
    const uint heads = p.heads + p.kv_heads;
    const uint t = i / (half_dim * heads);
    if (t >= p.tokens) {
        return;
    }
    const uint head = i / half_dim % heads;
    const uint pair = i % half_dim;
    device float* x = head < p.heads
                          ? q + (ulong(t) * p.heads + head) * p.head_dim
                          : k + (ulong(t) * p.kv_heads + head - p.heads) * p.head_dim;
    // The angle grows to about 10^5 radians at long positions. Fast-math sin and cos lose
    // their accuracy there, so the precise versions run.
    const float angle = float(p.start_position + t) * inv_freq[pair];
    const float c = metal::precise::cos(angle) * p.attention_scaling;
    const float s = metal::precise::sin(angle) * p.attention_scaling;
    const float first = x[pair];
    const float second = x[half_dim + pair];
    x[pair] = first * c - second * s;
    x[half_dim + pair] = second * c + first * s;
}
