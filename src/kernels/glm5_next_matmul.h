// Matrix-matrix kernels for GLM-5.3-Flash prompt passes via mpp::tensor_ops::matmul2d
// (design doc: Kernels; ADR-106). Self-contained copy so GLM-5.3-Flash keeps its own kernel code.
// engine.metal includes this file.
//
// Computes Y = X W^T where X [M][K] is float32, W [N][K] is BF16 or blockwise-128 FP8 E4M3 with
// float32 block scales, and Y [M][N] is float32. Each 128-thread threadgroup (4 SIMD groups)
// computes a 32-token by 128-output tile.
#pragma once

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_tensor>

#include "glm5_next_common.h"

namespace glm5_next_matmul_detail {

using namespace metal;
using namespace mpp::tensor_ops;

using Extents = dextents<int32_t, 2>;
using Strides = metal::array<int32_t, 2>;
template <class T> using Device = tensor<device T, Extents, tensor_inline>;
template <class T> using Shared = tensor<threadgroup T, Extents, tensor_inline>;

constant constexpr int kTileTokens = MACINFER_GLM5_NEXT_MATMUL_TILE_TOKENS;
constant constexpr int kTileOutputs = MACINFER_GLM5_NEXT_MATMUL_TILE_OUTPUTS;
constant constexpr int kSimdgroups = MACINFER_GLM5_NEXT_MATMUL_SIMDGROUPS;
constant constexpr int kScaleBlock = 128;

template <class Sum> void zero(thread Sum& sum) {
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < sum.get_capacity(); ++i) {
        if (sum.is_valid_element(i)) {
            sum[i] = 0.0f;
        }
    }
}

template <class Sum>
void store(thread Sum& sum, device float* y, uint rows, uint tokens, uint y_stride, int output,
           int token) {
    Device<float> out(y, Extents(int(rows), int(tokens)), Strides{1, int(y_stride)});
    sum.store(out.slice(output, token));
}

template <int Block>
void fp8_tile_f32(device float* x, device const uchar* codes, device const float* scales,
                  device float* y, constant Glm5NextFp8MatmulParams& p, uint2 group, uint tid,
                  threadgroup float* w_tile) {
    constexpr auto descriptor = matmul2d_descriptor(
        kTileTokens, kTileOutputs, Block,
        /*transpose_left=*/false, /*transpose_right=*/true, /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<kSimdgroups>> op;

    const int token = int(group.y) * kTileTokens;
    const int output = int(group.x) * kTileOutputs;
    Device<float> xt(x, Extents(int(p.cols), int(p.tokens)), Strides{1, int(p.x_stride)});
    Shared<float> wt(w_tile, Extents(Block, kTileOutputs), Strides{1, Block});
    auto first_x = xt.template slice<Block, dynamic_extent>(0, token);
    auto sum = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(first_x)>, decltype(wt), float>();
    auto part = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(first_x)>, decltype(wt), float>();
    zero(sum);
    zero(part);

    const uint row = uint(output) + tid;
    const bool real = row < p.rows;
    device const uchar4* row_codes =
        reinterpret_cast<device const uchar4*>(codes + ulong(real ? row : 0) * p.cols);
    device const float* scale_row = scales + ulong(uint(output) / kScaleBlock) * p.scale_cols;
    threadgroup float4* my_row = reinterpret_cast<threadgroup float4*>(w_tile + tid * Block);

    for (int k0 = 0; k0 < int(p.cols); k0 += Block) {
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (tid < uint(kTileOutputs)) {
            for (uint q = 0; q < uint(Block) / 4; ++q) {
                my_row[q] = real ? glm5_e4m3x4(row_codes[uint(k0) / 4 + q]) : float4(0.0f);
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        auto x_block = xt.template slice<Block, dynamic_extent>(k0, token);
        op.run(x_block, wt, part);
        if ((k0 + Block) % kScaleBlock == 0 || k0 + Block >= int(p.cols)) {
            const float scale = scale_row[uint(k0) / kScaleBlock];
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < sum.get_capacity(); ++i) {
                if (sum.is_valid_element(i)) {
                    sum[i] += part[i] * scale;
                    part[i] = 0.0f;
                }
            }
        }
    }
    store(sum, y, p.rows, p.tokens, p.y_stride, output, token);
}

} // namespace glm5_next_matmul_detail

kernel void glm5_next_matmul_bf16_f32(device float* x [[buffer(0)]],
                                      device bfloat* w [[buffer(1)]],
                                      device float* y [[buffer(2)]],
                                      constant Glm5NextMatmulParams& p [[buffer(3)]],
                                      uint2 group [[threadgroup_position_in_grid]]) {
    using namespace glm5_next_matmul_detail;
    constexpr auto descriptor = matmul2d_descriptor(
        kTileTokens, kTileOutputs, static_cast<int>(dynamic_extent),
        /*transpose_left=*/false, /*transpose_right=*/true, /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<kSimdgroups>> op;

    const int token = int(group.y) * kTileTokens;
    const int output = int(group.x) * kTileOutputs;
    Device<float> xt(x, Extents(int(p.cols), int(p.tokens)), Strides{1, int(p.x_stride)});
    Device<bfloat> wt(w, Extents(int(p.cols), int(p.rows)));
    auto x_tile = xt.slice(0, token);
    auto w_tile = wt.slice(0, output);
    auto sum = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(x_tile)>, remove_addrspace_t<decltype(w_tile)>, float>();
    zero(sum);
    op.run(x_tile, w_tile, sum);
    store(sum, y, p.rows, p.tokens, p.y_stride, output, token);
}

kernel void glm5_next_matmul_fp8_f32(device float* x [[buffer(0)]],
                                     device const uchar* codes [[buffer(1)]],
                                     device const float* scales [[buffer(2)]],
                                     device float* y [[buffer(3)]],
                                     constant Glm5NextFp8MatmulParams& p [[buffer(4)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    using namespace glm5_next_matmul_detail;
    constexpr int kBlock = 32;
    threadgroup float w_tile[kTileOutputs * kBlock];
    fp8_tile_f32<kBlock>(x, codes, scales, y, p, group, tid, w_tile);
}

// Clamped SwiGLU across count elements: out[i] = silu(min(gate[i], limit)) * clamp(up[i], -limit,
// limit). out can alias gate.
kernel void glm5_next_clamped_swiglu_pass(device const float* gate [[buffer(0)]],
                                          device const float* up [[buffer(1)]],
                                          device float* out [[buffer(2)]],
                                          constant Glm5NextSwigluParams& p [[buffer(3)]],
                                          uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        const float g = metal::min(gate[i], p.limit);
        const float u = metal::clamp(up[i], -p.limit, p.limit);
        out[i] = glm5_silu(g) * u;
    }
}

// Gathers rows from src[tokens][cols] into dst[rows][cols] using row_map[row].token.
// Grid: (groups_of(cols, 64), rows) threadgroups of 64 threads.
kernel void glm5_next_gather_rows_pass(device const float* src [[buffer(0)]],
                                       device const Glm5NextPassRow* row_map [[buffer(1)]],
                                       device float* dst [[buffer(2)]],
                                       constant Glm5NextGatherParams& p [[buffer(3)]],
                                       uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= p.cols || row >= p.rows) {
        return;
    }
    const uint tok = row_map[row].token;
    dst[ulong(row) * p.cols + col] = src[ulong(tok) * p.cols + col];
}
