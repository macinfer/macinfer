// Matrix times matrix for prefill, through mpp::tensor_ops::matmul2d (design doc: Kernels;
// milestones 1 and 7; ADR-028, ADR-029). engine.metal includes this file.
//
// For a pass of M tokens, each kernel computes Y = X W^T + bias. X [M][K] holds one row of
// half inputs per token. W [N][K] is a weight matrix as the checkpoint stores it, one row
// per output. The bias is BF16 [N], or none. Y [M][N] is float32.
//
// matmul2d computes C = A B + C on Metal tensors. In the Metal Shading Language, extent(0)
// of a tensor is its innermost dimension. So X is a tensor with extents (K, M), Y one with
// extents (N, M), and W one with extents (K, N). W is the right operand, transposed
// (transpose_right in the descriptor).
//
// matmul2d accepts only some pairs of input types (MPPTensorOpsMatMul2d.h). All three
// kernels take half inputs: matmul2d pairs FP4 only with half, and with float inputs the
// BF16 kernel ran three times slower (ADR-028). The kernels differ in their weights:
//   matmul_bf16   BF16 W: the attention projections and the routers.
//   matmul_mxfp4  MXFP4 W: the experts. W has two planes: the FP4 E2M1 codes, and one E8M0
//                 scale per block of 32 values along K.
//   matmul_f16    half W: the baseline of milestone 7, after dequantize_mxfp4 below.
//
// The MXFP4 planes are the checkpoint's bytes in place. A row of codes holds K / 2 bytes,
// and a row of scales K / 32 bytes. For gpt-oss-20b neither is a multiple of 128 bytes, the
// stride rule of MTLTensor objects. These kernels build their tensors from device pointers
// with explicit strides, and the MSL headers set no such rule for them (ADR-028).
//
// Each threadgroup computes one tile of Y: MACINFER_MATMUL_TILE_TOKENS tokens by
// MACINFER_MATMUL_TILE_OUTPUTS outputs, with MACINFER_MATMUL_SIMDGROUPS SIMD groups. Six
// tile shapes ran in real prompt passes, and 32 x 128 was the fastest (ADR-038). The tile sums into a cooperative tensor that starts at zero, so Y needs
// no clearing first. The bias goes into the same registers before the tile is stored. At
// the edges of Y, the slices end at the extents of the tensors, so a tile that sticks out
// is cut to fit.
#pragma once

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_tensor>

#include "common.h"

namespace matmul_detail {

using namespace metal;
using namespace mpp::tensor_ops;

using Extents = dextents<int32_t, 2>;
template <class T> using Tensor = tensor<device T, Extents, tensor_inline>;
using Scales = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
using Mxfp4Tensor = tensor<device metal_fp4_e2m1_format, Extents, tensor_inline, Scales>;

// One tile of Y = X W^T + bias. x and w are the whole tensors. The threadgroup's position in
// the grid picks the tile: x for the outputs, y for the tokens.
template <class W>
void tile(device half* x, thread W& w, device const ushort* bias, device float* y,
          constant MatmulParams& p, uint2 group) {
    constexpr auto descriptor = matmul2d_descriptor(
        MACINFER_MATMUL_TILE_TOKENS, MACINFER_MATMUL_TILE_OUTPUTS,
        static_cast<int>(dynamic_extent), // K comes from the tensors
        /*transpose_left=*/false, /*transpose_right=*/true, /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<MACINFER_MATMUL_SIMDGROUPS>> op;

    const int token = int(group.y) * MACINFER_MATMUL_TILE_TOKENS;
    const int output = int(group.x) * MACINFER_MATMUL_TILE_OUTPUTS;
    Tensor<half> xt(x, Extents(int(p.cols), int(p.tokens)));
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
    const bool has_bias = MACINFER_CONST_OR(kGptOssFcHasBias, p.has_bias != 0);
    if (has_bias) {
        // Index 0 of an element's place in the tile is its output, index 1 its token.
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sum.get_capacity(); ++i) {
            const int row = output + sum.get_multidimensional_index(i)[0];
            if (sum.is_valid_element(i) && row < int(p.rows)) {
                sum[i] += bf16(bias[row]);
            }
        }
    }
    Tensor<float> out(y, Extents(int(p.rows), int(p.tokens)));
    sum.store(out.slice(output, token));
}

} // namespace matmul_detail

// The host binds the weight's own address as the bias when has_bias is 0: the kernel does
// not read it then.
kernel void matmul_bf16(device half* x [[buffer(0)]],
                        device bfloat* w [[buffer(1)]],
                        device const ushort* bias [[buffer(2)]],
                        device float* y [[buffer(3)]],
                        constant MatmulParams& p [[buffer(4)]],
                        uint2 group [[threadgroup_position_in_grid]]) {
    using namespace matmul_detail;
    Tensor<bfloat> wt(w, Extents(int(p.cols), int(p.rows)));
    tile(x, wt, bias, y, p, group);
}

// blocks and scales are the two parts of an MXFP4 matrix in the repack's expert record:
// [rows][cols / 32][16] code bytes, low nibble first, and [rows][cols / 32] E8M0 bytes.
kernel void matmul_mxfp4(device half* x [[buffer(0)]],
                         device uchar* blocks [[buffer(1)]],
                         device uchar* scales [[buffer(2)]],
                         device const ushort* bias [[buffer(3)]],
                         device float* y [[buffer(4)]],
                         constant MatmulParams& p [[buffer(5)]],
                         uint2 group [[threadgroup_position_in_grid]]) {
    using namespace matmul_detail;
    // The strides count elements: a row of W is cols codes, the checkpoint's packed rows.
    Mxfp4Tensor wt(blocks, Extents(int(p.cols), int(p.rows)),
                   metal::array<int32_t, 2>{1, int(p.cols)}, Scales(scales));
    tile(x, wt, bias, y, p, group);
}

kernel void matmul_f16(device half* x [[buffer(0)]],
                       device half* w [[buffer(1)]],
                       device const ushort* bias [[buffer(2)]],
                       device float* y [[buffer(3)]],
                       constant MatmulParams& p [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]]) {
    using namespace matmul_detail;
    Tensor<half> wt(w, Extents(int(p.cols), int(p.rows)));
    tile(x, wt, bias, y, p, group);
}

// The dequantize step of the baseline (ADR-029): an MXFP4 matrix [rows][cols] to half, in
// the layout that matmul_f16 reads. Thread i decodes values 4i to 4i + 3, from two code
// bytes. A value that half cannot hold becomes infinity, or zero below its range. That is
// one more reason why the engine multiplies MXFP4 directly.
kernel void dequantize_mxfp4(device const uchar* blocks [[buffer(0)]],
                             device const uchar* scales [[buffer(1)]],
                             device half4* out [[buffer(2)]],
                             constant MatmulParams& p [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    const uint first = 4 * i;
    if (first >= p.rows * p.cols) {
        return;
    }
    const ushort low = blocks[2 * i];
    const ushort high = blocks[2 * i + 1];
    const ushort4 codes(low & 15, low >> 4, high & 15, high >> 4);
    // A block of 32 values never crosses a row, because cols is a multiple of 32.
    const float scale = e8m0(scales[first / 32]) * kE2M1Unscale;
    out[i] = half4(e2m1x4_scaled(codes) * scale);
}
