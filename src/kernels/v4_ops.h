// The small ops of DeepSeek-V4: RoPE on neighbor pairs, the hyper-connection mixes with
// their Sinkhorn normalization, the router, the clamped SwiGLU and the sum of the experts.
// Design doc: Kernels, "Small ops"; milestone 9. engine.metal includes this file. The CPU
// reference is src/model/deepseek_v4 (rope.hpp, hyper_connections.hpp, moe.hpp), and each
// kernel keeps the order of its operations, so most results differ by float32 noise only.
#pragma once

#include "common.h"

constant constexpr uint kHcThreads = 256; // one threadgroup per token
// The number of hyper-connection streams, fixed at the hc_mult of V4-Flash. With a fixed
// count, the compiler unrolls the Sinkhorn loops and keeps the 4 x 4 matrix in registers.
// With a count from the parameters, the indexed arrays went to the thread's stack memory:
// on the M5 Pro, one hc_pre took 0.10 ms instead of 0.008 ms. The runner rejects other
// counts.
constant constexpr uint kHcStreams = 4;
constant constexpr uint kHcMixes = (2 + kHcStreams) * kHcStreams;
constant constexpr uint kV4RouterMaxK = 8;
constant constexpr uint kV4RouterMaxExperts = 256;
constant constexpr uint kV4RouterThreads = 256; // one threadgroup per token, one thread per expert

// One thread per pair. V4 turns pairs of neighbor values, (x0, x1), (x2, x3) and so on,
// not one value from each half of the head as gpt-oss does. The inverse turns back with the
// conjugate, as the reference does to the attention output.
kernel void rope_pairs(device float* x [[buffer(0)]],
                       device const float* inv_freq [[buffer(1)]],
                       constant RopePairsParams& p [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    const uint row = i / p.pairs;
    if (row >= p.rows) {
        return;
    }
    const uint pair = i % p.pairs;
    device float* v = x + ulong(row) * p.row_stride + p.offset + 2 * pair;
    const uint position =
        p.position + (p.rows_per_position != 0 ? row / p.rows_per_position * p.position_step : 0);
    // torch multiplies the position and the frequency in float32. The angle grows to about
    // 10^6 radians, where fast-math sin and cos lose their accuracy.
    const float angle = float(position) * inv_freq[pair];
    const float c = metal::precise::cos(angle);
    const float s = p.inverse != 0 ? -metal::precise::sin(angle) : metal::precise::sin(angle);
    const float a = v[0];
    const float b = v[1];
    v[0] = a * c - b * s;
    v[1] = a * s + b * c;
}

inline float v4_sigmoid(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

// The Sinkhorn split of hc_split_sinkhorn for one token, on one thread: pre and post from
// sigmoids, comb from a softmax over each row plus eps, then a column normalization and
// sinkhorn_iters - 1 pairs of row and column normalizations, each dividing by sum + eps.
inline void hc_sinkhorn(thread const float* mixes, device const float* scale,
                        device const float* base, uint iterations, float eps, thread float* pre,
                        thread float* post, thread float* comb) {
    constexpr uint hc = kHcStreams;
    for (uint j = 0; j < hc; ++j) {
        pre[j] = v4_sigmoid(mixes[j] * scale[0] + base[j]) + eps;
        post[j] = 2.0f * v4_sigmoid(mixes[hc + j] * scale[1] + base[hc + j]);
    }
    for (uint i = 0; i < hc * hc; ++i) {
        comb[i] = mixes[2 * hc + i] * scale[2] + base[2 * hc + i];
    }
    for (uint j = 0; j < hc; ++j) {
        float best = comb[j * hc];
        for (uint k = 1; k < hc; ++k) {
            best = metal::max(best, comb[j * hc + k]);
        }
        float sum = 0.0f;
        for (uint k = 0; k < hc; ++k) {
            comb[j * hc + k] = metal::precise::exp(comb[j * hc + k] - best);
            sum += comb[j * hc + k];
        }
        for (uint k = 0; k < hc; ++k) {
            comb[j * hc + k] = comb[j * hc + k] / sum + eps;
        }
    }
    for (uint iteration = 0; iteration < iterations; ++iteration) {
        if (iteration > 0) {
            for (uint j = 0; j < hc; ++j) {
                float sum = 0.0f;
                for (uint k = 0; k < hc; ++k) {
                    sum += comb[j * hc + k];
                }
                for (uint k = 0; k < hc; ++k) {
                    comb[j * hc + k] /= sum + eps;
                }
            }
        }
        for (uint k = 0; k < hc; ++k) {
            float sum = 0.0f;
            for (uint j = 0; j < hc; ++j) {
                sum += comb[j * hc + k];
            }
            for (uint j = 0; j < hc; ++j) {
                comb[j * hc + k] /= sum + eps;
            }
        }
    }
}

// The linear map of a mix, one threadgroup per token and mix row m:
//   mixes[m] = (fn[m] . x) / rms(x), over the token's hc * dim stream values.
// A token's mix rows run on separate threadgroups, so the GPU reads the rows of fn in
// parallel. Every threadgroup adds the squares of x in the same order, so all rows of a
// token use the same RMS.
kernel void hc_mixes(device const float* streams [[buffer(0)]],
                     device const float* fn [[buffer(1)]],
                     device float* mixes [[buffer(2)]],
                     constant HcPreParams& p [[buffer(3)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint thread_index [[thread_index_in_threadgroup]],
                     uint simdgroup [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint token = group / p.mixes;
    const uint m = group % p.mixes;
    if (token >= p.tokens) {
        return;
    }
    const uint width = p.hc * p.dim;
    device const float4* x = reinterpret_cast<device const float4*>(streams + ulong(token) * width);
    device const float4* row = reinterpret_cast<device const float4*>(fn + ulong(m) * width);
    float squares = 0.0f;
    float dot = 0.0f;
    for (uint i = thread_index; i < width / 4; i += kHcThreads) {
        const float4 v = x[i];
        squares += metal::dot(v, v);
        dot += metal::dot(row[i], v);
    }
    threadgroup float partial_squares[kHcThreads / 32];
    threadgroup float partial_dots[kHcThreads / 32];
    squares = metal::simd_sum(squares);
    dot = metal::simd_sum(dot);
    if (lane == 0) {
        partial_squares[simdgroup] = squares;
        partial_dots[simdgroup] = dot;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (thread_index == 0) {
        float total = 0.0f;
        float sum = 0.0f;
        for (uint g = 0; g < kHcThreads / 32; ++g) {
            total += partial_squares[g];
            sum += partial_dots[g];
        }
        const float rsqrt = 1.0f / metal::precise::sqrt(total / float(width) + p.norm_eps);
        mixes[ulong(token) * p.mixes + m] = sum * rsqrt;
    }
}

// The rest of hc_pre for one token per threadgroup, from the mixes of hc_mixes, or of
// hc_head with p.head = 1: thread 0 turns the mixes into pre, post and comb and writes post
// and comb; then y = sum over j of pre[j] * stream j, in the order j = 0, 1, ...
// p.hc must be kHcStreams.
kernel void hc_pre(device const float* streams [[buffer(0)]],
                   device const float* mixes [[buffer(1)]],
                   device const float* scale [[buffer(2)]],
                   device const float* base [[buffer(3)]],
                   device float* y [[buffer(4)]],
                   device float* post [[buffer(5)]],
                   device float* comb [[buffer(6)]],
                   constant HcPreParams& p [[buffer(7)]],
                   uint token [[threadgroup_position_in_grid]],
                   uint thread_index [[thread_index_in_threadgroup]]) {
    if (token >= p.tokens) {
        return;
    }
    constexpr uint hc = kHcStreams;
    device const float* x = streams + ulong(token) * hc * p.dim;
    device const float* mt = mixes + ulong(token) * p.mixes;
    threadgroup float pre[hc];
    if (thread_index == 0) {
        if (p.head != 0) {
            for (uint j = 0; j < hc; ++j) {
                pre[j] = v4_sigmoid(mt[j] * scale[0] + base[j]) + p.hc_eps;
            }
        } else {
            float m[kHcMixes];
            for (uint i = 0; i < kHcMixes; ++i) {
                m[i] = mt[i];
            }
            float pre_t[hc];
            float post_t[hc];
            float comb_t[hc * hc];
            hc_sinkhorn(m, scale, base, p.sinkhorn_iters, p.hc_eps, pre_t, post_t, comb_t);
            for (uint j = 0; j < hc; ++j) {
                pre[j] = pre_t[j];
                post[token * hc + j] = post_t[j];
            }
            for (uint i = 0; i < hc * hc; ++i) {
                comb[token * hc * hc + i] = comb_t[i];
            }
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    device float* yt = y + ulong(token) * p.dim;
    for (uint d = thread_index; d < p.dim; d += kHcThreads) {
        float sum = 0.0f;
        for (uint j = 0; j < hc; ++j) {
            sum += pre[j] * x[j * p.dim + d];
        }
        yt[d] = sum;
    }
}

// hc_post, one thread per value of the output streams. The reference sums the hc products
// of the comb term first, then adds them to the post term.
kernel void hc_post(device const float* layer_out [[buffer(0)]],
                    device const float* streams [[buffer(1)]],
                    device const float* post [[buffer(2)]],
                    device const float* comb [[buffer(3)]],
                    device float* out [[buffer(4)]],
                    constant HcPostParams& p [[buffer(5)]],
                    uint i [[thread_position_in_grid]]) {
    const uint width = p.hc * p.dim;
    const uint token = i / width;
    if (token >= p.tokens) {
        return;
    }
    const uint j = i % width / p.dim;
    const uint d = i % p.dim;
    device const float* old = streams + ulong(token) * width;
    float mixed = 0.0f;
    for (uint k = 0; k < p.hc; ++k) {
        mixed += comb[(token * p.hc + k) * p.hc + j] * old[k * p.dim + d];
    }
    out[i] = post[token * p.hc + j] * layer_out[ulong(token) * p.dim + d] + mixed;
}

// log(1 + u) to about one unit in the last place, also for a small u: the correction of
// log(w) * u / (w - 1) cancels the rounding of w = 1 + u.
inline float v4_log1p(float u) {
    const float w = 1.0f + u;
    return w == 1.0f ? u : metal::precise::log(w) * u / (w - 1.0f);
}

// The router, one threadgroup per token. Thread e scores expert e; the choice uses the
// scores plus the bias, and plus the bonus with p.has_bonus, the weights the scores alone.
// Each of the k picks is a parallel search for the largest biased score not taken yet:
// inside a SIMD group, then across the SIMD groups. On a tie the lower expert id wins, the
// order of the CPU's partial sort.
kernel void v4_route(device const float* logits [[buffer(0)]],
                     device const float* bias [[buffer(1)]],
                     device const long* tid2eid [[buffer(2)]],
                     device const int* token_ids [[buffer(3)]],
                     device int* ids [[buffer(4)]],
                     device float* weights [[buffer(5)]],
                     constant V4RouteParams& p [[buffer(6)]],
                     device const float* bonus [[buffer(7)]],
                     uint t [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint simdgroup [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    if (t >= p.tokens) {
        return;
    }
    threadgroup float scores[kV4RouterMaxExperts];
    threadgroup float biased[kV4RouterMaxExperts];
    threadgroup int chosen[kV4RouterMaxK];
    threadgroup float best_values[kV4RouterThreads / 32];
    threadgroup int best_ids[kV4RouterThreads / 32];
    const uint num_experts = MACINFER_CONST_OR(kV4FcNumExperts, p.experts);
    const uint k = MACINFER_CONST_OR(kV4FcExpertsK, p.k);
    const uint score_fn = MACINFER_CONST_OR(kV4FcScoreFn, p.score_function);
    const bool is_hash = MACINFER_CONST_OR(kV4FcRouteHash, p.hash != 0);
    const bool has_bias = MACINFER_CONST_OR(kV4FcRouteHasBias, p.has_bias != 0);
    const bool has_bonus = MACINFER_CONST_OR(kV4FcRouteHasBonus, p.has_bonus != 0);
    device const float* l = logits + ulong(t) * num_experts;
    const bool mine = tid < num_experts;

    if (score_fn == 0) {
        // The softmax over the experts. Thread 0 adds in the CPU's order.
        if (tid == 0) {
            float best = l[0];
            for (uint e = 1; e < num_experts; ++e) {
                best = metal::max(best, l[e]);
            }
            float sum = 0.0f;
            for (uint e = 0; e < num_experts; ++e) {
                scores[e] = metal::precise::exp(l[e] - best);
                sum += scores[e];
            }
            for (uint e = 0; e < num_experts; ++e) {
                scores[e] /= sum;
            }
        }
    } else if (mine) {
        const float x = l[tid];
        // softplus with torch's threshold: above 20 it returns x.
        scores[tid] = score_fn == 1
                          ? v4_sigmoid(x)
                          : metal::precise::sqrt(x > 20.0f ? x : v4_log1p(metal::precise::exp(x)));
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (mine) {
        biased[tid] = scores[tid] + (has_bias ? bias[tid] : 0.0f) +
                      (has_bonus ? bonus[tid] : 0.0f);
    }
    if (is_hash && tid < k) {
        chosen[tid] = int(tid2eid[ulong(token_ids[t]) * k + tid]);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint r = 0; !is_hash && r < k; ++r) {
        bool taken = !mine;
        for (uint s = 0; s < r; ++s) {
            taken = taken || chosen[s] == int(tid);
        }
        // -FLT_MAX, not -INFINITY: Metal compiles with fast math, and fast math lets the
        // compiler assume that no value is infinite. The id INT_MAX still loses every tie.
        const float value = taken ? -FLT_MAX : biased[tid];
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
            for (uint g = 1; g < kV4RouterThreads / 32; ++g) {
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
        float w[kV4RouterMaxK];
        float sum = 0.0f;
        for (uint r = 0; r < k; ++r) {
            w[r] = scores[chosen[r]];
            sum += w[r];
        }
        for (uint r = 0; r < k; ++r) {
            float value = w[r];
            if (score_fn != 0) {
                value /= sum;
            }
            ids[t * k + r] = chosen[r];
            weights[t * k + r] = value * p.route_scale;
        }
    }
}

// The SwiGLU of DeepSeek-V4, one thread per value: h = silu(gate) * up with the clamps,
// then times the routing weight. F.silu computes x / (1 + exp(-x)).
kernel void v4_swiglu(device const float* gate_up [[buffer(0)]],
                      device const float* weights [[buffer(1)]],
                      device float* h [[buffer(2)]],
                      constant V4SwigluParams& p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    const uint inter = MACINFER_CONST_OR(kV4FcInter, p.inter);
    const bool has_weights = MACINFER_CONST_OR(kV4FcSwigluHasWeights, p.has_weights != 0);
    const uint row = i / inter;
    if (row >= p.rows) {
        return;
    }
    const uint c = i % inter;
    float g = gate_up[ulong(row) * 2 * inter + c];
    float u = gate_up[ulong(row) * 2 * inter + inter + c];
    if (p.limit > 0.0f) {
        u = metal::clamp(u, -p.limit, p.limit);
        g = metal::min(g, p.limit);
    }
    float value = g / (1.0f + metal::precise::exp(-g)) * u;
    if (has_weights) {
        value = weights[row] * value;
    }
    h[i] = value;
}

// out = the routed outputs in the order of their expert ids, then the shared output, one
// thread per value. The k ids of a token are distinct, so a small sort gives the order.
kernel void v4_expert_sum(device const int* ids [[buffer(0)]],
                          device const float* routed [[buffer(1)]],
                          device const float* shared [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant V4ExpertSumParams& p [[buffer(4)]],
                          uint d [[thread_position_in_grid]]) {
    const uint hidden = MACINFER_CONST_OR(kV4FcHidden, p.hidden);
    const uint k = MACINFER_CONST_OR(kV4FcExpertsK, p.k);
    if (d >= hidden) {
        return;
    }
    uint order[kV4RouterMaxK];
    for (uint r = 0; r < k; ++r) {
        order[r] = r;
    }
    for (uint a = 1; a < k; ++a) {
        for (uint b = a; b > 0 && ids[order[b - 1]] > ids[order[b]]; --b) {
            const uint swap = order[b];
            order[b] = order[b - 1];
            order[b - 1] = swap;
        }
    }
    float sum = 0.0f;
    for (uint r = 0; r < k; ++r) {
        sum += routed[ulong(order[r]) * hidden + d];
    }
    out[d] = sum + shared[d];
}
