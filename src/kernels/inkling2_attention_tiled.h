// The attention of an Inkling-2-Mini prompt pass on the matrix units (design doc: Kernels,
// milestone 10, ADR-075). engine.metal includes this file after inkling2_prompt.h.
//
// inkling2_attention_pass gives each token and head a running softmax on the normal ALUs, and
// it adds every product with a reduction across a SIMD group. In a pass of 1,024 tokens it
// took 1.02 s of the GPU's 2.26 s. This kernel computes the same function with a few matrix
// products per tile, as attention_prefill does for gpt-oss (ADR-036, ADR-039). Each SIMD
// group works alone on 32 consecutive tokens of one query head:
//   - It walks the visible positions in tiles of 64. For each tile, matmul2d computes the
//     scores S = Q K^T (32 x 64) into registers, from float32 queries and bfloat16 keys.
//   - Each score inside the extent gets its relative bias: the token's relative state times
//     the learned profile at that distance. Then the running softmax of each row takes the
//     tile, as the decode kernel's does.
//   - The weights go to threadgroup memory as half. The output of each row shrinks by the
//     factor of its new largest score, and matmul2d adds P V (32 x 128) to it.
//   - At the end, the token's sink joins the softmax denominator, and the output gate
//     multiplies the output.
// The sums are float32. The half weights round each weight to 11 bits. On random data the
// kernel matched inkling2_attention_pass within 1e-4 of an output (Inkling2PassKernels test).
//
// The keys and values are one buffer of bfloat16 rows (ADR-080) that hold consecutive
// positions from `base`: a global layer's cache, or the staging buffer of a window layer
// (inkling2_stage_pass). matmul2d takes float32 times bfloat16 for S, and the half weights
// times bfloat16 for P V, with float32 sums. The
// tiles start at multiples of 64 positions, as base does, so a tile never wraps. Rows of a
// tile that a row must not see still enter the products, with a weight of 0. So they must be
// finite: the staging buffer has zeros there, and the runner clears the global caches.
//
// Limits: heads of 128 values and at most 16 relative states. The runner uses
// inkling2_attention_pass otherwise.
#pragma once

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_tensor>

#include "inkling2_common.h"

constant constexpr uint kTiledRows = MACINFER_INKLING2_TILED_ROWS; // per threadgroup
constant constexpr uint kTiledKeys = MACINFER_INKLING2_TILED_KEYS;
constant constexpr uint kTiledDim = MACINFER_INKLING2_TILED_DIM;
constant constexpr uint kTiledSimdGroups = MACINFER_INKLING2_TILED_SIMDGROUPS;
constant constexpr uint kTiledSimdRows = kTiledRows / kTiledSimdGroups; // per SIMD group
constant constexpr uint kTiledMaxRel = MACINFER_INKLING2_TILED_MAX_REL;
// The score of a position that a row must not see. With fast math the compiler can drop a
// comparison with infinity, so the kernel uses a large finite value: exp2(kTiledNoScore - x)
// is 0 for any real score x.
constant constexpr float kTiledNoScore = -1.0e30f;
// A row of the weight tile in threadgroup memory is 2 values longer than a tile. So the
// lanes of a SIMD group spread their writes over the memory banks.
constant constexpr uint kTiledWeightRow = kTiledKeys + 2;

namespace inkling2_tiled_detail {

using namespace metal;
using namespace mpp::tensor_ops;

using Extents = dextents<int32_t, 2>;
using Strides = metal::array<int32_t, 2>;
template <class T> using Device = tensor<device T, Extents, tensor_inline>;
template <class T> using Shared = tensor<threadgroup T, Extents, tensor_inline>;
using Rows = tensor<threadgroup float, dextents<int32_t, 1>, tensor_inline>;

// The first position that the token at `position` sees.
inline uint first_visible(uint position, uint window) {
    return window == 0 || position + 1 <= window ? 0 : position + 1 - window;
}

} // namespace inkling2_tiled_detail

// The keys and values of a window layer's pass as one buffer, one thread per value, for
// inkling2_attention_tiled. The same thread copies the key and the value. The pass's rows
// hold bfloat16 values already (inkling2_head_limit_pass_rounded), so every copy is exact.
kernel void inkling2_stage_pass(device const bfloat* cache_keys [[buffer(0)]],
                                device const bfloat* cache_values [[buffer(1)]],
                                device const float* pass_keys [[buffer(2)]],
                                device const float* pass_values [[buffer(3)]],
                                device bfloat* keys [[buffer(4)]],
                                device bfloat* values [[buffer(5)]],
                                constant Inkling2StageParams& p [[buffer(6)]],
                                uint i [[thread_position_in_grid]]) {
    const uint row = i / p.dim;
    if (row >= p.rows) {
        return;
    }
    const uint d = i % p.dim;
    const uint position = p.base + row;
    bfloat k = bfloat(0.0f);
    bfloat v = bfloat(0.0f);
    if (position < p.start) {
        if (position + p.ring >= p.start) {
            const ulong at = ulong(position % p.ring) * p.dim + d;
            k = cache_keys[at];
            v = cache_values[at];
        }
    } else if (position < p.start + p.tokens) {
        const ulong at = ulong(position - p.start) * p.dim + d;
        k = bfloat(pass_keys[at]);
        v = bfloat(pass_values[at]);
    }
    keys[ulong(row) * p.dim + d] = k;
    values[ulong(row) * p.dim + d] = v;
}

// The grid: x is the query head, y the group of 128 tokens. 128 threads per threadgroup.
// rel_profiles is the layer's relative profile transposed, [extent][rel_dim], so that the 16
// values of one distance lie next to each other.
kernel void inkling2_attention_tiled(device float* q [[buffer(0)]],
                                     device bfloat* keys [[buffer(1)]],
                                     device bfloat* values [[buffer(2)]],
                                     device const float* rel [[buffer(3)]],
                                     device const float* rel_profiles [[buffer(4)]],
                                     device const float* sinks [[buffer(5)]],
                                     device const float* gate [[buffer(6)]],
                                     device float* out [[buffer(7)]],
                                     constant Inkling2TiledAttentionParams& p [[buffer(8)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint simd_index [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    using namespace inkling2_tiled_detail;

    const uint head = group.x;
    const uint kv_head = head / (p.heads / p.kv_heads);
    const uint t0 = group.y * kTiledRows + simd_index * kTiledSimdRows;
    if (t0 >= p.tokens) {
        return; // the SIMD group has no token; it shares nothing with the others
    }
    const uint t_end = min(t0 + kTiledSimdRows, p.tokens);

    // Each SIMD group has its own part of threadgroup memory.
    threadgroup half weight_tiles[kTiledSimdGroups][kTiledSimdRows * kTiledWeightRow];
    threadgroup float rel_tiles[kTiledSimdGroups][kTiledSimdRows * kTiledMaxRel];
    threadgroup float tile_rows[kTiledSimdGroups][kTiledSimdRows]; // a row result of reduce_rows
    threadgroup float best_rows[kTiledSimdGroups][kTiledSimdRows]; // the running largest score
    threadgroup float sum_rows[kTiledSimdGroups][kTiledSimdRows];  // the running sum
    threadgroup float shrink_rows[kTiledSimdGroups][kTiledSimdRows]; // this tile's factor
    threadgroup half* weights = weight_tiles[simd_index];
    threadgroup float* rel_rows = rel_tiles[simd_index];
    threadgroup float* tile_row = tile_rows[simd_index];
    threadgroup float* best = best_rows[simd_index];
    threadgroup float* sum = sum_rows[simd_index];
    threadgroup float* shrink = shrink_rows[simd_index];
    best[lane] = kTiledNoScore; // 32 lanes, 32 rows
    sum[lane] = 0.0f;
    // Lane r keeps the relative state of row r: the bias of every score of the row reads it.
    for (uint i = 0; i < kTiledMaxRel; ++i) {
        rel_rows[lane * kTiledMaxRel + i] =
            t0 + lane < t_end && i < p.rel_dim
                ? rel[(ulong(t0 + lane) * p.heads + head) * p.rel_dim + i]
                : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // In MSL, extent 0 of a tensor is its innermost dimension. A head's row of q and of out
    // is 128 values. The next token's row of the same head lies heads * 128 values later. A
    // key-value head's row of keys is 128 values, and the next position's row lies kv_heads *
    // 128 values later.
    const Strides token_rows{1, int(p.heads * kTiledDim)};
    const Strides key_rows_stride{1, int(p.kv_heads * kTiledDim)};
    Device<float> qt(q + head * kTiledDim, Extents(kTiledDim, p.tokens), token_rows);
    Device<float> ot(out + head * kTiledDim, Extents(kTiledDim, p.tokens), token_rows);
    Device<bfloat> kt(keys + kv_head * kTiledDim, Extents(kTiledDim, p.capacity), key_rows_stride);
    Device<bfloat> vt(values + kv_head * kTiledDim, Extents(kTiledDim, p.capacity),
                      key_rows_stride);
    auto q_rows = qt.slice(0, t0);
    Shared<half> pt(weights, Extents(kTiledKeys, kTiledSimdRows), Strides{1, int(kTiledWeightRow)});
    Rows tile_row_tensor(tile_row, dextents<int32_t, 1>(kTiledSimdRows));
    // S = Q K^T reads K as the transposed right operand, as a weight matrix is read.
    constexpr auto qk_descriptor = matmul2d_descriptor(kTiledSimdRows, kTiledKeys, kTiledDim,
                                                       /*transpose_left=*/false,
                                                       /*transpose_right=*/true);
    constexpr auto pv_descriptor = matmul2d_descriptor(
        kTiledSimdRows, kTiledDim, kTiledKeys, /*transpose_left=*/false,
        /*transpose_right=*/false, /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_descriptor, execution_simdgroup> qk;
    matmul2d<pv_descriptor, execution_simdgroup> pv;

    auto o = pv.get_destination_cooperative_tensor<decltype(pt), decltype(vt), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (o.is_valid_element(i)) {
            o[i] = 0.0f;
        }
    }

    // The tiles that some row of this SIMD group sees: from the one of the first visible
    // position of its first token to the one of its last token.
    const uint first = first_visible(p.start + t0, p.window) / kTiledKeys * kTiledKeys;
    const uint last = p.start + t_end - 1;
    // The running largest score and the sink are in base 2: score * log2(e).
    for (uint k0 = first; k0 <= last; k0 += kTiledKeys) {
        auto key_rows = kt.slice(0, int(k0 - p.base));
        auto value_rows = vt.slice(0, int(k0 - p.base));

        auto s = qk.get_destination_cooperative_tensor<decltype(q_rows), decltype(key_rows),
                                                       float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s.get_capacity(); ++i) {
            if (s.is_valid_element(i)) {
                s[i] = 0.0f;
            }
        }
        qk.run(q_rows, key_rows, s);

        // Index 0 of an element's place in the tile is its key, index 1 its row.
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s.get_capacity(); ++i) {
            if (s.is_valid_element(i)) {
                const auto at = s.get_multidimensional_index(i);
                const uint row = uint(at[1]);
                const uint position = p.start + t0 + row;
                const uint key_position = k0 + uint(at[0]);
                const bool visible = t0 + row < t_end &&
                                     key_position >= first_visible(position, p.window) &&
                                     key_position <= position;
                float score = kTiledNoScore;
                if (visible) {
                    const uint distance = position - key_position;
                    float bias = 0.0f;
                    if (distance < p.extent) {
                        threadgroup const float* state = rel_rows + row * kTiledMaxRel;
                        device const float* profile = rel_profiles + ulong(distance) * p.rel_dim;
                        for (uint r = 0; r < p.rel_dim; ++r) {
                            bias += state[r] * profile[r];
                        }
                    }
                    score = (s[i] * p.scaling + bias) * M_LOG2E_F;
                }
                s[i] = score;
            }
        }

        // The largest score of each row in this tile, then the running largest score.
        auto tile_best = qk.get_row_reduction_destination_cooperative_tensor<
            decltype(q_rows), decltype(key_rows), float>();
        reduce_rows(s, tile_best, reduction_operation::max, kTiledNoScore);
        tile_best.store(tile_row_tensor);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
            const float next = max(best[lane], tile_row[lane]);
            // While a row has seen no position, next stays kTiledNoScore and the factor is 1.
            // At its first position, the old kTiledNoScore gives a factor of 0.
            shrink[lane] = exp2(best[lane] - next);
            best[lane] = next;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // The weights, in registers and as half in threadgroup memory. A position that the
        // row must not see has the score kTiledNoScore, and its weight is 0.
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s.get_capacity(); ++i) {
            if (s.is_valid_element(i)) {
                const auto at = s.get_multidimensional_index(i);
                const float row_best = best[at[1]];
                const float weight = s[i] == kTiledNoScore ? 0.0f : exp2(s[i] - row_best);
                s[i] = weight;
                weights[uint(at[1]) * kTiledWeightRow + uint(at[0])] = half(weight);
            }
        }
        auto tile_sum = qk.get_row_reduction_destination_cooperative_tensor<
            decltype(q_rows), decltype(key_rows), float>();
        reduce_rows(s, tile_sum, reduction_operation::sum, 0.0f);
        tile_sum.store(tile_row_tensor);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        sum[lane] = sum[lane] * shrink[lane] + tile_row[lane];
        simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o.get_capacity(); ++i) {
            if (o.is_valid_element(i)) {
                o[i] *= shrink[o.get_multidimensional_index(i)[1]];
            }
        }
        pv.run(pt, value_rows, o);
        // The next tile writes the weights again, after the product read them.
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The token's sink joins the denominator with no value, as in the decode kernel. Each
    // lane turns its row's sums into the factor of the row's output.
    {
        const float sink =
            t0 + lane < t_end ? sinks[ulong(t0 + lane) * p.heads + head] * M_LOG2E_F : 0.0f;
        const float top = max(best[lane], sink);
        const float kept = exp2(best[lane] - top);
        shrink[lane] = kept / (sum[lane] * kept + exp2(sink - top));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // The output gate: sigmoid(gate) multiplies each value of the row's output.
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (o.is_valid_element(i)) {
            const auto at = o.get_multidimensional_index(i);
            const uint row = uint(at[1]);
            const float g =
                t0 + row < t_end
                    ? inkling2_sigmoid(
                          gate[(ulong(t0 + row) * p.heads + head) * kTiledDim + uint(at[0])])
                    : 0.0f;
            o[i] *= shrink[row] * g;
        }
    }
    // The store ends at the pass's last token, so a cut tile writes only its own rows.
    auto out_rows = ot.slice(0, t0);
    o.store(out_rows);
}
