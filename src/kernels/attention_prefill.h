// Attention for a prompt pass, in tiles on TensorOps (design doc: Kernels, "Attention";
// speed roadmap after milestone 7; ADR-036, ADR-039). engine.metal includes this file.
//
// The decode kernel in attention.h gives each (token, head) its own threadgroup, and that
// threadgroup reads every key and value before the token one at a time. In a prompt pass of
// T tokens, the work grows with T squared, and every token reads the same keys again. On
// gpt-oss-20b this kernel took 87% of the GPU time of an 8,192-token prompt (ADR-036).
//
// This kernel computes the same function as a few matrix products per tile. Each SIMD group
// works alone on 32 consecutive tokens of one query head:
//   - It walks the visible positions in tiles of 64. For each tile, matmul2d computes the
//     scores S = Q K^T (32 x 64) into registers.
//   - reduce_rows gives the largest score of each row in the tile, and later the sum of
//     its weights. The running softmax of each row keeps the largest score so far and the
//     sum of the exponents below it, as the decode kernel does.
//   - The weights go to threadgroup memory as half, and matmul2d adds P V (32 x 64) to the
//     output, after the output of each row shrinks by the factor that its new largest score
//     asks for.
//   - At the end, the sink of the head joins the softmax denominator, and the output is
//     divided by it.
// The SIMD groups of a threadgroup take consecutive tokens of the same head, so they read
// the same keys and values close in time. They never wait for each other.
//
// matmul2d reads the queries, the keys and the values where they are: in the activation
// buffer and in the float32 KV cache. The scores come from float32 queries and keys, because
// real gpt-oss scores are large and half inputs moved them enough to fail the prompt-pass
// gate (ADR-036). The weights are half and the values float32, and every sum is float32. The
// one-token path keeps the decode kernel, so decode stays the bit-exact reference.
//
// A tile of keys is 64 rows of the cache in a row. The tiles start at multiples of 64
// positions, and the runner makes every layer's rows a multiple of 64 (ADR-039). So a tile
// never crosses the end of a sliding window's ring, or of the buffer. Rows of a tile that a
// row of the tile must not see still enter the products, with a weight of 0. The cache
// starts at zero, so those rows are finite.
//
// Limits: a head of 64 values, and a cache whose rows are a multiple of 64. The runner uses
// the decode kernel otherwise.
#pragma once

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_tensor>

#include "common.h"

constant constexpr uint kPrefillRows = MACINFER_PREFILL_ATTENTION_ROWS; // per threadgroup
constant constexpr uint kPrefillKeys = MACINFER_PREFILL_ATTENTION_KEYS;
constant constexpr uint kPrefillDim = MACINFER_PREFILL_ATTENTION_DIM;
constant constexpr uint kPrefillSimdGroups = MACINFER_PREFILL_ATTENTION_SIMDGROUPS;
constant constexpr uint kSimdRows = kPrefillRows / kPrefillSimdGroups; // per SIMD group
// The score of a position that a row must not see. Metal compiles with fast math, which may
// drop a comparison with infinity, so the kernel uses a large finite value and never
// compares with it: exp2(kNoScore - x) is 0 for any real score x.
constant constexpr float kNoScore = -1.0e30f;
// A row of the weight tile in threadgroup memory is 2 values longer than a tile, so the
// lanes of a SIMD group spread their writes over the memory banks.
constant constexpr uint kWeightRow = kPrefillKeys + 2;

namespace attention_prefill_detail {

using namespace metal;
using namespace mpp::tensor_ops;

using Extents = dextents<int32_t, 2>;
using Strides = metal::array<int32_t, 2>;
template <class T> using Device = tensor<device T, Extents, tensor_inline>;
template <class T> using Shared = tensor<threadgroup T, Extents, tensor_inline>;
using Rows = tensor<threadgroup float, dextents<int32_t, 1>, tensor_inline>;

// The first position that the token at `position` sees.
inline ulong first_visible(ulong position, ulong window) {
    return window == 0 || position + 1 <= window ? 0 : position + 1 - window;
}

} // namespace attention_prefill_detail

// The grid: x is the query head, y the tile of 128 tokens. 128 threads per threadgroup.
kernel void attention_prefill(device float* q [[buffer(0)]],
                              device float* keys [[buffer(1)]],
                              device float* values [[buffer(2)]],
                              device const ushort* sinks [[buffer(3)]],
                              device float* out [[buffer(4)]],
                              constant AttentionParams& p [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint simd_index [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    using namespace attention_prefill_detail;

    const uint head = group.x;
    const uint kv_head = head / (p.heads / p.kv_heads);
    const uint t0 = group.y * kPrefillRows + simd_index * kSimdRows;
    if (t0 >= p.tokens) {
        return; // the SIMD group has no token; it shares nothing with the others
    }
    const uint t_end = min(t0 + kSimdRows, p.tokens);
    const int capacity = int(p.capacity);

    // Each SIMD group has its own part of threadgroup memory.
    threadgroup half weight_tiles[kPrefillSimdGroups][kSimdRows * kWeightRow];
    threadgroup float tile_rows[kPrefillSimdGroups][kSimdRows];  // a row result of reduce_rows
    threadgroup float best_rows[kPrefillSimdGroups][kSimdRows];  // the running largest score
    threadgroup float sum_rows[kPrefillSimdGroups][kSimdRows];   // the running sum
    threadgroup float shrink_rows[kPrefillSimdGroups][kSimdRows]; // this tile's factor
    threadgroup half* weights = weight_tiles[simd_index];
    threadgroup float* tile_row = tile_rows[simd_index];
    threadgroup float* best = best_rows[simd_index];
    threadgroup float* sum = sum_rows[simd_index];
    threadgroup float* shrink = shrink_rows[simd_index];
    best[lane] = kNoScore; // 32 lanes, 32 rows
    sum[lane] = 0.0f;

    // In MSL, extent 0 of a tensor is its innermost dimension. A head's row of q and of out
    // is 64 values, and the next token's row of the same head lies heads * 64 values later.
    // A KV head's row of the cache is 64 values, and the next position's row lies
    // kv_heads * 64 values later.
    const Strides token_rows{1, int(p.heads * kPrefillDim)};
    const Strides cache_rows{1, int(p.kv_heads * kPrefillDim)};
    Device<float> qt(q + head * kPrefillDim, Extents(kPrefillDim, p.tokens), token_rows);
    Device<float> ot(out + head * kPrefillDim, Extents(kPrefillDim, p.tokens), token_rows);
    Device<float> kt(keys + kv_head * kPrefillDim, Extents(kPrefillDim, capacity), cache_rows);
    Device<float> vt(values + kv_head * kPrefillDim, Extents(kPrefillDim, capacity), cache_rows);
    auto q_rows = qt.slice(0, t0);
    Shared<half> pt(weights, Extents(kPrefillKeys, kSimdRows), Strides{1, int(kWeightRow)});
    Rows tile_row_tensor(tile_row, dextents<int32_t, 1>(kSimdRows));
    // S = Q K^T reads K as the transposed right operand, as matmul.h reads a weight matrix.
    constexpr auto qk_descriptor = matmul2d_descriptor(kSimdRows, kPrefillKeys, kPrefillDim,
                                                       /*transpose_left=*/false,
                                                       /*transpose_right=*/true);
    constexpr auto pv_descriptor = matmul2d_descriptor(
        kSimdRows, kPrefillDim, kPrefillKeys, /*transpose_left=*/false,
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
    const ulong first = first_visible(p.start_position + t0, p.window) / kPrefillKeys * kPrefillKeys;
    const ulong last = p.start_position + t_end - 1;
    // The running largest score and the sink are in base 2: score * scale * log2(e).
    const float scale2 = p.scale * M_LOG2E_F;
    for (ulong k0 = first; k0 <= last; k0 += kPrefillKeys) {
        auto key_rows = kt.slice(0, int(k0 % ulong(capacity)));
        auto value_rows = vt.slice(0, int(k0 % ulong(capacity)));

        auto s = qk.get_destination_cooperative_tensor<decltype(q_rows), decltype(key_rows),
                                                       float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s.get_capacity(); ++i) {
            if (s.is_valid_element(i)) {
                s[i] = 0.0f;
            }
        }
        qk.run(q_rows, key_rows, s);

        // Index 0 of an element's place in the tile is its position, index 1 its row.
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s.get_capacity(); ++i) {
            if (s.is_valid_element(i)) {
                const auto at = s.get_multidimensional_index(i);
                const ulong position = p.start_position + t0 + uint(at[1]);
                const ulong key_position = k0 + uint(at[0]);
                const bool visible = t0 + uint(at[1]) < t_end &&
                                     key_position >= first_visible(position, p.window) &&
                                     key_position <= position;
                s[i] = visible ? s[i] * scale2 : kNoScore;
            }
        }

        // The largest score of each row in this tile, then the running largest score.
        auto tile_best = qk.get_row_reduction_destination_cooperative_tensor<
            decltype(q_rows), decltype(key_rows), float>();
        reduce_rows(s, tile_best, reduction_operation::max, kNoScore);
        tile_best.store(tile_row_tensor);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
            const float next = max(best[lane], tile_row[lane]);
            // While a row has seen no position, next stays kNoScore and the factor is 1. At
            // its first position, the old kNoScore gives a factor of 0.
            shrink[lane] = exp2(best[lane] - next);
            best[lane] = next;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // The weights, in registers and as half in threadgroup memory. A position that the
        // row must not see has the score kNoScore, and its weight is 0, unless the row has
        // seen no position at all yet: then best is kNoScore too, and the weight must be 0.
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s.get_capacity(); ++i) {
            if (s.is_valid_element(i)) {
                const auto at = s.get_multidimensional_index(i);
                const float row_best = best[at[1]];
                const float weight = s[i] == kNoScore ? 0.0f : exp2(s[i] - row_best);
                s[i] = weight;
                weights[uint(at[1]) * kWeightRow + uint(at[0])] = half(weight);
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

    // The sink joins the denominator with no value, as in the decode kernel. Each lane turns
    // its row's sums into the factor of the row's output.
    {
        const float sink = bf16(sinks[head]) * M_LOG2E_F;
        const float top = max(best[lane], sink);
        const float kept = exp2(best[lane] - top);
        shrink[lane] = kept / (sum[lane] * kept + exp2(sink - top));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (o.is_valid_element(i)) {
            o[i] *= shrink[o.get_multidimensional_index(i)[1]];
        }
    }
    // The store ends at the pass's last token, so a cut tile writes only its own rows.
    auto out_rows = ot.slice(0, t0);
    o.store(out_rows);
}
