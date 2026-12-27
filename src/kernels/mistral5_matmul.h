// Matrix-matrix kernels for Mistral 5 prompt passes via mpp::tensor_ops::matmul2d
// (design doc: Kernels). Self-contained copy so Mistral 5 keeps its own kernel code.
// engine.metal includes this file.
//
// For M tokens, each kernel computes Y = X W^T where X [M][K] is half or float32, W [N][K] is
// bfloat16 or packed MXFP4 (FP4 E2M1 codes + blockwise-32 E8M0 scales), and Y [M][N] is float32.
// Each 128-thread threadgroup (4 SIMD groups) computes a 32-token by 128-output tile.
#pragma once

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_tensor>

#include "mistral5_common.h"

namespace mistral5_matmul_detail {

using namespace metal;
using namespace mpp::tensor_ops;

using Extents = dextents<int32_t, 2>;
using Strides = metal::array<int32_t, 2>;
template <class T> using Device = tensor<device T, Extents, tensor_inline>;
using Scales = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
using Mxfp4Tensor = tensor<device metal_fp4_e2m1_format, Extents, tensor_inline, Scales>;

constant constexpr int kTileTokens = MACINFER_MISTRAL5_MATMUL_TILE_TOKENS;
constant constexpr int kTileOutputs = MACINFER_MISTRAL5_MATMUL_TILE_OUTPUTS;
constant constexpr int kSimdgroups = MACINFER_MISTRAL5_MATMUL_SIMDGROUPS;

template <class X, class W>
void tile(device X* x, thread W& w, device float* y, constant Mistral5MatmulParams& p,
          uint2 group) {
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

} // namespace mistral5_matmul_detail

kernel void mistral5_matmul_bf16(device half* x [[buffer(0)]],
                                 device bfloat* w [[buffer(1)]],
                                 device float* y [[buffer(2)]],
                                 constant Mistral5MatmulParams& p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]]) {
    using namespace mistral5_matmul_detail;
    Device<bfloat> wt(w, Extents(int(p.cols), int(p.rows)));
    tile(x, wt, y, p, group);
}

kernel void mistral5_matmul_bf16_f32(device float* x [[buffer(0)]],
                                     device bfloat* w [[buffer(1)]],
                                     device float* y [[buffer(2)]],
                                     constant Mistral5MatmulParams& p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]]) {
    using namespace mistral5_matmul_detail;
    Device<bfloat> wt(w, Extents(int(p.cols), int(p.rows)));
    tile(x, wt, y, p, group);
}

kernel void mistral5_matmul_mxfp4(device half* x [[buffer(0)]],
                                  device uchar* blocks [[buffer(1)]],
                                  device uchar* scales [[buffer(2)]],
                                  device float* y [[buffer(3)]],
                                  constant Mistral5MatmulParams& p [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]]) {
    using namespace mistral5_matmul_detail;
    Mxfp4Tensor wt(blocks, Extents(int(p.cols), int(p.rows)), Strides{1, int(p.cols)},
                   Scales(scales));
    tile(x, wt, y, p, group);
}
