// DeepSeek Sparse Attention (DSA) and pooled-key indexer kernels for GLM-5.3-Flash decode
// (design doc: Kernels; issue #26 Stage 4). engine.metal includes this file.
//
// GLM-5.3-Flash uses pure NoPE MLA (qk_rope_head_dim = 0). The GPU stores only the compressed
// latent cache c_cache [max_context][kv_lora_rank] in float32, absorbs W_k into the queries
// (q_abs[h] = W_k[h]^T q[h]), attends directly over c_cache, and expands the result via W_v
// (out[h] = W_v[h] o_latent[h]).
#pragma once

#include "glm5_next_common.h"

// Stores one token's normed indexer key and compression gate into the open group's slot.
kernel void glm5_next_indexer_store_open(device const float* k_normed [[buffer(0)]],
                                         device const float* gate [[buffer(1)]],
                                         device float* open_k [[buffer(2)]],
                                         device float* open_gate [[buffer(3)]],
                                         constant Glm5NextStoreOpenParams& p [[buffer(4)]],
                                         uint c [[thread_position_in_grid]]) {
    const uint dim = GLM5_CONST_OR(kGlm5FcIndexDim, p.dim);
    if (c < dim) {
        const ulong dst = ulong(p.slot) * dim + c;
        open_k[dst] = k_normed[c];
        open_gate[dst] = gate[c];
    }
}

// Compresses one finished kpool group into group_keys[group] via softmax over gate + ape.
kernel void glm5_next_indexer_compress(device const float* open_k [[buffer(0)]],
                                       device const float* open_gate [[buffer(1)]],
                                       device const float* ape [[buffer(2)]],
                                       device float* group_keys [[buffer(3)]],
                                       constant Glm5NextCompressGroupParams& p [[buffer(4)]],
                                       uint c [[thread_position_in_grid]]) {
    const uint dim = GLM5_CONST_OR(kGlm5FcIndexDim, p.dim);
    const uint kpool = GLM5_CONST_OR(kGlm5FcIndexKpool, p.kpool);
    if (c >= dim) {
        return;
    }
    float logits[MACINFER_GLM5_NEXT_MAX_KPOOL];
    float best = -FLT_MAX;
    for (uint j = 0; j < kpool; ++j) {
        const float v = open_gate[j * dim + c] + ape[j * dim + c];
        logits[j] = v;
        best = metal::max(best, v);
    }
    float sum = 0.0f;
    for (uint j = 0; j < kpool; ++j) {
        logits[j] = metal::precise::exp(logits[j] - best);
        sum += logits[j];
    }
    float out = 0.0f;
    for (uint j = 0; j < kpool; ++j) {
        out += (logits[j] / sum) * open_k[j * dim + c];
    }
    group_keys[ulong(p.group) * dim + c] = out;
}

// Scores each finished group g: sum_h (weights_proj[h] * inv_sqrt_heads) * relu(q[h] . k[g] *
// inv_sqrt_dim). One SIMD group per group, 8 per threadgroup.
kernel void glm5_next_indexer_scores(device const float* q_idx [[buffer(0)]],
                                     device const float* w_proj [[buffer(1)]],
                                     device const float* group_keys [[buffer(2)]],
                                     device float* scores [[buffer(3)]],
                                     constant Glm5NextIndexScoreParams& p [[buffer(4)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     uint simdgroup [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tg * kGlm5SimdGroups + simdgroup;
    if (g >= p.groups) {
        return;
    }
    const uint heads = GLM5_CONST_OR(kGlm5FcIndexHeads, p.heads);
    const uint dim = GLM5_CONST_OR(kGlm5FcIndexDim, p.dim);
    const float inv_sqrt_dim = 1.0f / metal::precise::sqrt(float(dim));
    const float inv_sqrt_heads = 1.0f / metal::precise::sqrt(float(heads));
    device const float* key = group_keys + ulong(g) * dim;
    float total = 0.0f;
    for (uint h = 0; h < heads; ++h) {
        device const float* q = q_idx + h * dim;
        float dot = 0.0f;
        for (uint i = lane; i < dim; i += 32) {
            dot += q[i] * key[i];
        }
        const float relu = metal::max(metal::simd_sum(dot) * inv_sqrt_dim, 0.0f);
        total += relu * (w_proj[h] * inv_sqrt_heads);
    }
    if (lane == 0) {
        scores[g] = total;
    }
}

inline uint glm5_scan_1024(uint value, threadgroup uint* sums, uint simdgroup, uint lane,
                           thread uint& total) {
    const uint before = metal::simd_prefix_exclusive_sum(value);
    if (lane == 31) {
        sums[simdgroup] = before + value;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
        const uint group_total = sums[lane];
        sums[32 + lane] = metal::simd_prefix_exclusive_sum(group_total);
        if (lane == 31) {
            sums[64] = sums[32 + lane] + group_total;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint result = sums[32 + simdgroup] + before;
    total = sums[64];
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return result;
}

// Selects top `pick` groups using an order-preserving signed float key (handling negative scores
// from weights_proj) with lower-group tie-breaking, then appends the unfinished tail positions.
kernel void glm5_next_topk(device const float* scores [[buffer(0)]],
                           device int* positions [[buffer(1)]],
                           constant Glm5NextTopkParams& p [[buffer(2)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kThreads = MACINFER_GLM5_NEXT_TOPK_THREADS;
    const uint pick = GLM5_CONST_OR(kGlm5FcIndexPick, p.pick);
    const uint kpool = GLM5_CONST_OR(kGlm5FcIndexKpool, p.kpool);
    const bool always_tail = GLM5_CONST_OR(kGlm5FcIndexTail, p.always_select_tail != 0);
    threadgroup uint sums[65];
    const uint chosen = metal::min(pick, p.groups);
    uint threshold = 0;
    if (p.groups > pick) {
        uint prefix = 0;
        for (int bit = 31; bit >= 0; --bit) {
            const uint candidate = prefix | (1u << uint(bit));
            uint count = 0;
            for (uint g = tid; g < p.groups; g += kThreads) {
                count += glm5_float_order_key(scores[g]) >= candidate ? 1u : 0u;
            }
            uint total = 0;
            glm5_scan_1024(count, sums, simdgroup, lane, total);
            if (total >= pick) {
                prefix = candidate;
            }
        }
        threshold = prefix;
    }

    const uint run = (p.groups + kThreads - 1) / kThreads;
    const uint begin = metal::min(tid * run, p.groups);
    const uint end = metal::min(begin + run, p.groups);
    uint above = 0;
    uint equal = 0;
    for (uint g = begin; g < end; ++g) {
        const uint key = glm5_float_order_key(scores[g]);
        above += p.groups > pick && key > threshold ? 1u : 0u;
        equal += p.groups <= pick || key == threshold ? 1u : 0u;
    }
    uint above_total = 0;
    uint equal_total = 0;
    uint above_at = glm5_scan_1024(above, sums, simdgroup, lane, above_total);
    uint equal_at = glm5_scan_1024(equal, sums, simdgroup, lane, equal_total);
    const uint equal_room = chosen - above_total;
    for (uint g = begin; g < end; ++g) {
        const uint key = glm5_float_order_key(scores[g]);
        uint slot = ~0u;
        if (p.groups > pick && key > threshold) {
            slot = above_at++;
        } else if (p.groups <= pick || key == threshold) {
            if (equal_at < equal_room) {
                slot = above_total + equal_at;
            }
            ++equal_at;
        }
        if (slot != ~0u) {
            for (uint o = 0; o < kpool; ++o) {
                positions[slot * kpool + o] = int(g * kpool + o);
            }
        }
    }
    const uint tail = (p.position + 1) % kpool;
    if (always_tail && tid < tail) {
        const uint finished = (p.position + 1) / kpool;
        positions[chosen * kpool + tid] = int(finished * kpool + tid);
    }
}

// Writes one token's normalized KV latent into c_cache[position].
kernel void glm5_next_store_latent(device const float* kv_latent [[buffer(0)]],
                                   device float* c_cache [[buffer(1)]],
                                   constant Glm5NextStoreLatentParams& p [[buffer(2)]],
                                   uint r [[thread_position_in_grid]]) {
    const uint kv_lora_rank = GLM5_CONST_OR(kGlm5FcKvLoraRank, p.kv_lora_rank);
    if (r < kv_lora_rank) {
        c_cache[ulong(p.position) * kv_lora_rank + r] = kv_latent[r];
    }
}

// Absorbs W_k into q: q_abs[h][r] = sum_{d=0..qk_dim-1} kv_b[(h*(qk_dim+v_dim) + d)][r] * q[h][d].
// One threadgroup per head; adjacent threads read adjacent BF16 columns of kv_b (coalesced).
kernel void glm5_next_mla_absorb_q(device const float* q [[buffer(0)]],
                                   device const ushort* kv_b [[buffer(1)]],
                                   device float* q_abs [[buffer(2)]],
                                   constant Glm5NextMlaParams& p [[buffer(3)]],
                                   uint head [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint threads [[threads_per_threadgroup]]) {
    const uint heads = GLM5_CONST_OR(kGlm5FcAttnHeads, p.heads);
    const uint qk_dim = GLM5_CONST_OR(kGlm5FcQkDim, p.qk_dim);
    const uint v_dim = GLM5_CONST_OR(kGlm5FcVDim, p.v_dim);
    const uint kv_lora_rank = GLM5_CONST_OR(kGlm5FcKvLoraRank, p.kv_lora_rank);
    if (head >= heads) {
        return;
    }
    threadgroup float qh[MACINFER_GLM5_NEXT_MAX_QK_DIM];
    for (uint d = tid; d < qk_dim; d += threads) {
        qh[d] = q[head * qk_dim + d];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const ulong head_base = ulong(head) * (qk_dim + v_dim) * kv_lora_rank;
    for (uint r = tid; r < kv_lora_rank; r += threads) {
        float sum = 0.0f;
        for (uint d = 0; d < qk_dim; ++d) {
            sum += glm5_bf16(kv_b[head_base + ulong(d) * kv_lora_rank + r]) * qh[d];
        }
        q_abs[head * kv_lora_rank + r] = sum;
    }
}

// Absorbed NoPE sparse attention over c_cache[positions[i]] (float32, shared across all heads).
// One threadgroup of 8 SIMD groups (256 threads) per head; works for any kv_lora_rank <= 512.
kernel void glm5_next_dsa_attention(device const float* q_abs [[buffer(0)]],
                                    device const float* c_cache [[buffer(1)]],
                                    device const int* positions [[buffer(2)]],
                                    device float* o_latent [[buffer(3)]],
                                    constant Glm5NextDsaAttentionParams& p [[buffer(4)]],
                                    uint head [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint simdgroup [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kGroups = MACINFER_GLM5_NEXT_ATTN_SIMDGROUPS;
    constexpr uint kMaxPerLane = MACINFER_GLM5_NEXT_MAX_KV_LORA / 32;
    const uint kv_lora_rank = GLM5_CONST_OR(kGlm5FcKvLoraRank, p.kv_lora_rank);
    const uint per_lane = (kv_lora_rank + 31) / 32;

    float q[kMaxPerLane];
    float acc[kMaxPerLane];
    for (uint v = 0; v < per_lane; ++v) {
        const uint r = lane + 32 * v;
        q[v] = r < kv_lora_rank ? q_abs[head * kv_lora_rank + r] : 0.0f;
        acc[v] = 0.0f;
    }

    float top = -FLT_MAX;
    float sum = 0.0f;
    bool has_any = false;
    for (uint i = simdgroup; i < p.count; i += kGroups) {
        const int pos = positions[i];
        if (pos < 0) {
            continue;
        }
        device const float* c = c_cache + ulong(pos) * kv_lora_rank;
        float dot = 0.0f;
        for (uint v = 0; v < per_lane; ++v) {
            const uint r = lane + 32 * v;
            if (r < kv_lora_rank) {
                dot += q[v] * c[r];
            }
        }
        const float score = metal::simd_sum(dot) * p.scale;
        const float new_top = has_any ? metal::max(top, score) : score;
        const float rescale = has_any ? metal::precise::exp(top - new_top) : 0.0f;
        const float weight = metal::precise::exp(score - new_top);
        for (uint v = 0; v < per_lane; ++v) {
            const uint r = lane + 32 * v;
            if (r < kv_lora_rank) {
                acc[v] = acc[v] * rescale + weight * c[r];
            }
        }
        sum = sum * rescale + weight;
        top = new_top;
        has_any = true;
    }

    threadgroup float tops[kGroups];
    threadgroup float sums[kGroups];
    threadgroup uint valids[kGroups];
    threadgroup float partial[kGroups * MACINFER_GLM5_NEXT_MAX_KV_LORA];
    if (lane == 0) {
        tops[simdgroup] = top;
        sums[simdgroup] = sum;
        valids[simdgroup] = has_any ? 1u : 0u;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    float best = -FLT_MAX;
    for (uint g = 0; g < kGroups; ++g) {
        if (valids[g] != 0) {
            best = metal::max(best, tops[g]);
        }
    }
    const float mine = has_any ? metal::precise::exp(top - best) : 0.0f;
    for (uint v = 0; v < per_lane; ++v) {
        const uint r = lane + 32 * v;
        if (r < kv_lora_rank) {
            partial[simdgroup * kv_lora_rank + r] = acc[v] * mine;
        }
    }
    float total = 0.0f;
    for (uint g = 0; g < kGroups; ++g) {
        if (valids[g] != 0) {
            total += sums[g] * metal::precise::exp(tops[g] - best);
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint r = tid; r < kv_lora_rank; r += kGroups * 32) {
        float val = 0.0f;
        for (uint g = 0; g < kGroups; ++g) {
            val += partial[g * kv_lora_rank + r];
        }
        o_latent[head * kv_lora_rank + r] = total > 0.0f ? (val / total) : 0.0f;
    }
}

// Expands o_latent through W_v: out[h][d] = sum_r bf16(kv_b[(h*(qk_dim+v_dim) + qk_dim + d)][r]) *
// o_latent[h][r]. One SIMD group per (head, d).
kernel void glm5_next_mla_expand_v(device const ushort4* kv_b [[buffer(0)]],
                                   device const float4* o_latent [[buffer(1)]],
                                   device float* out [[buffer(2)]],
                                   constant Glm5NextMlaParams& p [[buffer(3)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint simdgroup [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint heads = GLM5_CONST_OR(kGlm5FcAttnHeads, p.heads);
    const uint qk_dim = GLM5_CONST_OR(kGlm5FcQkDim, p.qk_dim);
    const uint v_dim = GLM5_CONST_OR(kGlm5FcVDim, p.v_dim);
    const uint kv_lora_rank = GLM5_CONST_OR(kGlm5FcKvLoraRank, p.kv_lora_rank);
    const uint row = group * kGlm5RowsPerGroup + simdgroup;
    if (row >= heads * v_dim) {
        return;
    }
    const uint head = row / v_dim;
    const uint d = row % v_dim;
    const uint quads = kv_lora_rank / 4;
    const ulong w_row_idx = ulong(head) * (qk_dim + v_dim) + qk_dim + d;
    device const ushort4* w_row = kv_b + w_row_idx * quads;
    device const float4* ol = o_latent + ulong(head) * quads;
    float sum = 0.0f;
    for (uint q = lane; q < quads; q += 32) {
        sum += metal::dot(glm5_bf16x4(w_row[q]), ol[q]);
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) {
        out[row] = sum;
    }
}
