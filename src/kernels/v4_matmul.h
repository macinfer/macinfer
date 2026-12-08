// Matrix times matrix for the prompt passes of DeepSeek-V4 (design doc: Kernels; ADR-053).
// engine.metal includes this file after matmul.h, whose tile layout it shares (ADR-028,
// ADR-038). The CPU reference is linear() in src/model/deepseek_v4/linear.hpp.
//
// For a pass of M tokens, each kernel computes Y = X W^T. X [M][K] holds one row per token,
// W [N][K] is a weight matrix as the checkpoint stores it, and Y [M][N] is float32. The rows
// of X and Y can lie further apart than K and N (V4MatmulParams), so that one dispatch reads
// one group's columns of an input or writes every second block of an output.
//
//   matmul_fp8       FP8 E4M3 W with one E8M0 scale per tile of 128 x 128 values: the
//                    attention projections and the shared expert. X is half.
//   matmul_bf16_f32  BF16 W with float X: the router and the compressors, which the
//                    reference computes on float32 inputs.
//   v4_matmul_mxfp4  FP4 E2M1 W with one E8M0 scale per 32 values: the routed experts.
//
// The reference rounds the input of most FP8 and FP4 products to FP8 first (round_trip in
// v4_linear.h). An FP8 value times its power-of-two scale is exact in half, as long as the
// block's largest value stays in half's range. The grouped wo_a takes its input without
// rounding. For it, split_half writes a float x as two halves, hi = half(x) and
// lo = half(x - hi), and matmul_fp8 runs the tile on both: hi + lo holds about 22 bits of x,
// close to a float's 24.
//
// matmul2d pairs FP8 E4M3 only with half or FP8 inputs (MPPTensorOpsMatMul2d.h), so the
// FP8 kernel cannot take float X directly. Its block scales must also be the MX kind, one
// scale per 32 values of a row (a static_assert in metal_tensor). So matmul_fp8 multiplies
// the bare E4M3 codes in blocks of 128 values along K. Each block's sum then takes the scale
// of its 128 x 128 tile, as DeepSeek's FP8 GEMM does: the output tile is 128 rows wide and
// starts at a multiple of 128, so the whole block shares one scale.
#pragma once

#include "matmul.h"

namespace v4_matmul_detail {

using namespace metal;
using namespace mpp::tensor_ops;
using matmul_detail::Extents;

template <class T> using Tensor = tensor<device T, Extents, tensor_inline>;
using Fp8Tensor = Tensor<metal_fp8_e4m3_format>;
using Fp4Scales = matmul_detail::Scales;
using Fp4Tensor = matmul_detail::Mxfp4Tensor;

// matmul2d's default mode is multiply: run() writes A B into the destination. A second
// product adds to it only in multiply_accumulate mode.
constant constexpr auto kMultiply = matmul2d_descriptor::mode::multiply;
constant constexpr auto kAccumulate = matmul2d_descriptor::mode::multiply_accumulate;

// One tile of Y = X W^T. The threadgroup's position in the grid picks the tile: x for the
// outputs, y for the tokens.
template <class X, class W>
void tile(device X* x, thread W& w, device float* y, constant V4MatmulParams& p, uint2 group) {
    constexpr auto descriptor = matmul2d_descriptor(
        MACINFER_MATMUL_TILE_TOKENS, MACINFER_MATMUL_TILE_OUTPUTS,
        static_cast<int>(dynamic_extent), // K comes from the tensors
        /*transpose_left=*/false, /*transpose_right=*/true, /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<MACINFER_MATMUL_SIMDGROUPS>> op;

    const int token = int(group.y) * MACINFER_MATMUL_TILE_TOKENS;
    const int output = int(group.x) * MACINFER_MATMUL_TILE_OUTPUTS;
    const metal::array<int32_t, 2> x_strides{1, int(p.x_stride)};
    Tensor<X> xt(x, Extents(int(p.cols), int(p.tokens)), x_strides);
    auto x_tile = xt.slice(0, token);
    auto w_tile = w.slice(0, output);
    auto sum = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(x_tile)>, remove_addrspace_t<decltype(w_tile)>, float>();
    op.run(x_tile, w_tile, sum);
    Tensor<float> out(y, Extents(int(p.rows), int(p.tokens)),
                      metal::array<int32_t, 2>{1, int(p.y_stride)});
    sum.store(out.slice(output, token));
}

// One tile of Y = X W^T for an FP8 W with one scale per 128 x 128 values: per block of 128
// inputs, the product of the bare codes, times the block's scale, into the sum.
inline void tile_fp8(device half* x, device half* x_low, bool has_low, thread Fp8Tensor& w,
                     device const uchar* scales, device float* y, constant V4MatmulParams& p,
                     uint2 group) {
    constexpr int kBlock = 128;
    constexpr auto multiply = matmul2d_descriptor(
        MACINFER_MATMUL_TILE_TOKENS, MACINFER_MATMUL_TILE_OUTPUTS, kBlock,
        /*transpose_left=*/false, /*transpose_right=*/true, /*relaxed_precision=*/false, kMultiply);
    constexpr auto accumulate = matmul2d_descriptor(
        MACINFER_MATMUL_TILE_TOKENS, MACINFER_MATMUL_TILE_OUTPUTS, kBlock,
        /*transpose_left=*/false, /*transpose_right=*/true, /*relaxed_precision=*/false,
        kAccumulate);
    matmul2d<multiply, execution_simdgroups<MACINFER_MATMUL_SIMDGROUPS>> op;

    const int token = int(group.y) * MACINFER_MATMUL_TILE_TOKENS;
    const int output = int(group.x) * MACINFER_MATMUL_TILE_OUTPUTS;
    const metal::array<int32_t, 2> x_strides{1, int(p.x_stride)};
    Tensor<half> xt(x, Extents(int(p.cols), int(p.tokens)), x_strides);
    auto first_x = xt.template slice<kBlock, dynamic_extent>(0, token);
    auto first_w = w.template slice<kBlock, dynamic_extent>(0, output);
    // The running sum and each block's product, in the same layout.
    auto sum = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(first_x)>, remove_addrspace_t<decltype(first_w)>, float>();
    auto block = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(first_x)>, remove_addrspace_t<decltype(first_w)>, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < sum.get_capacity(); ++i) {
        if (sum.is_valid_element(i)) {
            sum[i] = 0.0f;
        }
    }
    const int blocks = int(p.cols) / kBlock;
    device const uchar* tile_scales = scales + (output / kBlock) * blocks;
    for (int b = 0; b < blocks; ++b) {
        auto w_block = w.template slice<kBlock, dynamic_extent>(b * kBlock, output);
        auto x_block = xt.template slice<kBlock, dynamic_extent>(b * kBlock, token);
        op.run(x_block, w_block, block);
        if (has_low) {
            matmul2d<accumulate, execution_simdgroups<MACINFER_MATMUL_SIMDGROUPS>> add_op;
            Tensor<half> lt(x_low, Extents(int(p.cols), int(p.tokens)), x_strides);
            auto low_block = lt.template slice<kBlock, dynamic_extent>(b * kBlock, token);
            add_op.run(low_block, w_block, block);
        }
        const float scale = e8m0(tile_scales[b]);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sum.get_capacity(); ++i) {
            if (sum.is_valid_element(i)) {
                sum[i] += block[i] * scale;
            }
        }
    }
    Tensor<float> out(y, Extents(int(p.rows), int(p.tokens)),
                      metal::array<int32_t, 2>{1, int(p.y_stride)});
    sum.store(out.slice(output, token));
}

} // namespace v4_matmul_detail

// codes [rows][cols] E4M3 bytes and scales [rows / 128][cols / 128] E8M0 bytes. With
// has_low = 0 the host binds x as x_low too, and the kernel does not read it.
kernel void matmul_fp8(device half* x [[buffer(0)]],
                       device half* x_low [[buffer(1)]],
                       device uchar* codes [[buffer(2)]],
                       device uchar* scales [[buffer(3)]],
                       device float* y [[buffer(4)]],
                       constant V4MatmulParams& p [[buffer(5)]],
                       uint2 group [[threadgroup_position_in_grid]]) {
    using namespace v4_matmul_detail;
    const bool has_low = MACINFER_CONST_OR(kV4FcMatmulHasLow, p.has_low != 0);
    Fp8Tensor wt(codes, Extents(int(p.cols), int(p.rows)),
                 metal::array<int32_t, 2>{1, int(p.cols)});
    tile_fp8(x, has_low ? x_low : x, has_low, wt, scales, y, p, group);
}

kernel void matmul_bf16_f32(device float* x [[buffer(0)]],
                            device bfloat* w [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant V4MatmulParams& p [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]]) {
    using namespace v4_matmul_detail;
    Tensor<bfloat> wt(w, Extents(int(p.cols), int(p.rows)));
    tile(x, wt, y, p, group);
}

// blocks [rows][cols / 32][16] code bytes, low nibble first, and scales [rows][cols / 32]
// E8M0 bytes: one part of an expert record in the repack.
kernel void v4_matmul_mxfp4(device half* x [[buffer(0)]],
                            device uchar* blocks [[buffer(1)]],
                            device uchar* scales [[buffer(2)]],
                            device float* y [[buffer(3)]],
                            constant V4MatmulParams& p [[buffer(4)]],
                            uint2 group [[threadgroup_position_in_grid]]) {
    using namespace v4_matmul_detail;
    // The strides count elements: a row of W is cols codes.
    Fp4Tensor wt(blocks, Extents(int(p.cols), int(p.rows)),
                 metal::array<int32_t, 2>{1, int(p.cols)}, Fp4Scales(scales));
    tile(x, wt, y, p, group);
}

// hi = half(x) and lo = half(x - hi), for the input of a product that the reference does not
// round to FP8 (the grouped wo_a).
kernel void split_half(device const float* x [[buffer(0)]],
                       device half* hi [[buffer(1)]],
                       device half* lo [[buffer(2)]],
                       constant CountParams& p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i < p.count) {
        const half h = half(x[i]);
        hi[i] = h;
        lo[i] = half(x[i] - float(h));
    }
}
