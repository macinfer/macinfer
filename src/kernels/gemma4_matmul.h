// Matrix-matrix kernel for Gemma 4 prompt passes via mpp::tensor_ops::matmul2d
// (design doc: Kernels; ADR-106). engine.metal includes this file.
//
// Computes Y = X W^T where X [M][K] is float32, W [N][K] is bfloat16, and Y [M][N] is float32.
// Each 128-thread threadgroup (4 SIMD groups) computes a 32-token by 128-output tile.
#pragma once

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_tensor>

#include "gemma4_params.h"

namespace gemma4_matmul_detail {

using namespace metal;
using namespace mpp::tensor_ops;

using Extents = dextents<int32_t, 2>;
using Strides = metal::array<int32_t, 2>;
template <class T> using Device = tensor<device T, Extents, tensor_inline>;

constant constexpr int kTileTokens = MACINFER_GEMMA4_MATMUL_TILE_TOKENS;
constant constexpr int kTileOutputs = MACINFER_GEMMA4_MATMUL_TILE_OUTPUTS;
constant constexpr int kSimdgroups = MACINFER_GEMMA4_MATMUL_SIMDGROUPS;

template <class X, class W>
void tile(device X* x, thread W& w, device float* y, constant Gemma4MatmulParams& p, uint2 group) {
    constexpr auto descriptor = matmul2d_descriptor(
        kTileTokens, kTileOutputs, static_cast<int>(dynamic_extent),
        /*transpose_left=*/false, /*transpose_right=*/true, /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<kSimdgroups>> op;

    const int token = int(group.y) * kTileTokens;
    const int output = int(group.x) * kTileOutputs;
    Device<X> xt(x, Extents(int(p.cols), int(p.tokens)), Strides{1, int(p.x_stride)});
    auto x_tile = xt.slice(0, token);
    auto w_tile = w.slice(0, output);
    auto sum = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(x_tile)>, remove_addrspace_t<decltype(w_tile)>, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < sum.get_capacity(); ++i) {
        if (sum.is_valid_element(i)) {
            sum[i] = 0.0f;
        }
    }
    op.run(x_tile, w_tile, sum);
    Device<float> out(y, Extents(int(p.rows), int(p.tokens)), Strides{1, int(p.y_stride)});
    sum.store(out.slice(output, token));
}

} // namespace gemma4_matmul_detail

kernel void gemma4_matmul2d_bf16_f32(device float* x [[buffer(0)]],
                                     device bfloat* w [[buffer(1)]],
                                     device float* y [[buffer(2)]],
                                     constant Gemma4MatmulParams& p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]]) {
    using namespace gemma4_matmul_detail;
    Device<bfloat> wt(w, Extents(int(p.cols), int(p.rows)));
    tile(x, wt, y, p, group);
}
