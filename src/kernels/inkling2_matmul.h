// Matrix times matrix for the prompt passes of Inkling-2-Mini, through
// mpp::tensor_ops::matmul2d (design doc: Kernels, milestone 10, ADR-066, ADR-074). The CPU
// reference is linear() in src/model/inkling2/linear.hpp.
//
// For a pass of M tokens, each kernel computes Y = X W^T. X [M][K] holds one row per token,
// W [N][K] is a weight matrix as the repack stores it, and Y [M][N] is float32. The rows of X
// and Y can lie further apart than K and N (Inkling2MatmulParams). In the Metal Shading
// Language, extent 0 of a tensor is its innermost dimension. So X is a tensor with extents
// (K, M), Y one with extents (N, M), and W one with extents (K, N): W is the right operand,
// transposed.
//
//   inkling2_matmul_bf16      BF16 W, half X: the large projections of the attention.
//   inkling2_matmul_bf16_f32  BF16 W, float X: the small products (the router and its guess,
//                             the sinks, the relative states, the convolution taps and the
//                             message gates). They cost little, so they keep decode's inputs.
//   inkling2_matmul_mxfp8     the MXFP8 experts of layers 20 to 23, half X. E4M3 values with
//                             an E8M0 scale per 32 values fit matmul2d as stored (ADR-066).
//   inkling2_matmul_nvfp4     the NVFP4 experts of layers 0 to 19, half X. matmul2d takes no
//                             E4M3 scale per 16 values. So each step decodes 64 inputs of the
//                             tile's 128 rows into threadgroup memory as half: a code times
//                             its scale is exact there (ADR-066). The expert's factor
//                             multiplies the tile's sums, as in decode.
//
// Half X rounds each input to 11 bits, which is still more than the bf16 activations of
// transformers. The owner chose it for the large products on 2026-11-27 (ADR-074).
//
// Each threadgroup computes one tile of Y: 32 tokens by 128 outputs, with 4 SIMD groups,
// the tile of matmul.h. At the edges of Y, the slices end at the extents of the tensors, so a
// tile that sticks out is cut to fit.
#pragma once

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_tensor>

#include "inkling2_common.h"

namespace inkling2_matmul_detail {

using namespace metal;
using namespace mpp::tensor_ops;

using Extents = dextents<int32_t, 2>;
using Strides = metal::array<int32_t, 2>;
template <class T> using Device = tensor<device T, Extents, tensor_inline>;
template <class T> using Shared = tensor<threadgroup T, Extents, tensor_inline>;
using Mx8Scales = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
using Mxfp8Tensor = tensor<device metal_fp8_e4m3_format, Extents, tensor_inline, Mx8Scales>;

constant constexpr int kTileTokens = MACINFER_INKLING2_MATMUL_TILE_TOKENS;
constant constexpr int kTileOutputs = MACINFER_INKLING2_MATMUL_TILE_OUTPUTS;
constant constexpr int kSimdgroups = MACINFER_INKLING2_MATMUL_SIMDGROUPS;
constant constexpr int kBlock = MACINFER_INKLING2_MATMUL_BLOCK;

// Stores the tile's sums times p.factor.
template <class Sum> void store(thread Sum& sum, device float* y, constant Inkling2MatmulParams& p,
                                int output, int token) {
    if (p.factor != 1.0f) {
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sum.get_capacity(); ++i) {
            if (sum.is_valid_element(i)) {
                sum[i] *= p.factor;
            }
        }
    }
    Device<float> out(y, Extents(int(p.rows), int(p.tokens)), Strides{1, int(p.y_stride)});
    sum.store(out.slice(output, token));
}

// One tile of Y = X W^T. The threadgroup's position in the grid picks the tile: x for the
// outputs, y for the tokens.
template <class X, class W>
void tile(device X* x, thread W& w, device float* y, constant Inkling2MatmulParams& p,
          uint2 group) {
    constexpr auto descriptor = matmul2d_descriptor(
        kTileTokens, kTileOutputs,
        static_cast<int>(dynamic_extent), // K comes from the tensors
        /*transpose_left=*/false, /*transpose_right=*/true, /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<kSimdgroups>> op;
    const int token = int(group.y) * kTileTokens;
    const int output = int(group.x) * kTileOutputs;
    Device<X> xt(x, Extents(int(p.cols), int(p.tokens)), Strides{1, int(p.x_stride)});
    auto x_tile = xt.slice(0, token);
    auto w_tile = w.slice(0, output);
    auto sum = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(x_tile)>, remove_addrspace_t<decltype(w_tile)>, float>();
    op.run(x_tile, w_tile, sum);
    store(sum, y, p, output, token);
}

} // namespace inkling2_matmul_detail

kernel void inkling2_matmul_bf16(device half* x [[buffer(0)]],
                                 device bfloat* w [[buffer(1)]],
                                 device float* y [[buffer(2)]],
                                 constant Inkling2MatmulParams& p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]]) {
    using namespace inkling2_matmul_detail;
    Device<bfloat> wt(w, Extents(int(p.cols), int(p.rows)));
    tile(x, wt, y, p, group);
}

kernel void inkling2_matmul_bf16_f32(device float* x [[buffer(0)]],
                                     device bfloat* w [[buffer(1)]],
                                     device float* y [[buffer(2)]],
                                     constant Inkling2MatmulParams& p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]]) {
    using namespace inkling2_matmul_detail;
    Device<bfloat> wt(w, Extents(int(p.cols), int(p.rows)));
    tile(x, wt, y, p, group);
}

// values [rows][cols] E4M3 bytes and scales [rows][cols / 32] E8M0 bytes: two parts of an
// expert record in the repack (ADR-068).
kernel void inkling2_matmul_mxfp8(device half* x [[buffer(0)]],
                                  device uchar* values [[buffer(1)]],
                                  device uchar* scales [[buffer(2)]],
                                  device float* y [[buffer(3)]],
                                  constant Inkling2MatmulParams& p [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]]) {
    using namespace inkling2_matmul_detail;
    // The strides count elements: a row of W is cols values.
    Mxfp8Tensor wt(values, Extents(int(p.cols), int(p.rows)),
                   metal::array<int32_t, 2>{1, int(p.cols)}, Mx8Scales(scales));
    tile(x, wt, y, p, group);
}

// codes [rows][cols / 2] bytes, two E2M1 values per byte with the low nibble first, and
// scales [rows][cols / 16] E4M3 bytes: two parts of an expert record in the repack.
//
// Each of the 128 threads owns one row of the tile. Per step it decodes 64 values of its row,
// 32 code bytes and 4 scales, into the threadgroup's half tile. A row past the matrix's end
// gets zeros. Then the 4 SIMD groups multiply the step's 64 inputs of the 32 tokens with the
// tile and add the result to the sums. Barriers keep the decode of the next step from
// overwriting a tile that matmul2d still reads.
kernel void inkling2_matmul_nvfp4(device half* x [[buffer(0)]],
                                  device const uchar* codes [[buffer(1)]],
                                  device const uchar* scales [[buffer(2)]],
                                  device float* y [[buffer(3)]],
                                  constant Inkling2MatmulParams& p [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    using namespace inkling2_matmul_detail;
    constexpr auto descriptor = matmul2d_descriptor(
        kTileTokens, kTileOutputs, kBlock,
        /*transpose_left=*/false, /*transpose_right=*/true, /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<kSimdgroups>> op;
    threadgroup half w_tile[kTileOutputs * kBlock];

    const int token = int(group.y) * kTileTokens;
    const int output = int(group.x) * kTileOutputs;
    Device<half> xt(x, Extents(int(p.cols), int(p.tokens)), Strides{1, int(p.x_stride)});
    Shared<half> wt(w_tile, Extents(kBlock, kTileOutputs), Strides{1, kBlock});
    auto first_x = xt.template slice<kBlock, dynamic_extent>(0, token);
    auto sum = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(first_x)>, decltype(wt), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < sum.get_capacity(); ++i) {
        if (sum.is_valid_element(i)) {
            sum[i] = 0.0f;
        }
    }

    const uint row = uint(output) + tid; // this thread's row of W
    const bool real = row < p.rows;
    device const uint4* row_codes =
        reinterpret_cast<device const uint4*>(codes + ulong(row) * (p.cols / 2));
    device const uchar* row_scales = scales + ulong(row) * (p.cols / 16);
    threadgroup half* my_row = w_tile + tid * kBlock;
    for (int k0 = 0; k0 < int(p.cols); k0 += kBlock) {
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (tid < uint(kTileOutputs)) {
            for (uint g = 0; g < uint(kBlock) / 16; ++g) {
                // 16 values: 8 code bytes, one E4M3 scale. Byte j holds value 2j in its low
                // nibble and value 2j + 1 in its high nibble.
                const uint scale_index = uint(k0) / 16 + g;
                const float scale =
                    real ? kInkling2E2M1Unscale * inkling2_e4m3(row_scales[scale_index]) : 0.0f;
                const uint4 packed = real ? row_codes[scale_index / 2] : uint4(0);
                const uint2 pair = (scale_index % 2 == 0) ? packed.xy : packed.zw;
                for (uint w = 0; w < 2; ++w) {
                    const uint word = pair[w];
                    const ushort4 bytes =
                        ushort4(uint4(word, word >> 8, word >> 16, word >> 24) & 0xFF);
                    const float4 low = inkling2_e2m1x4_scaled(bytes & ushort4(15)) * scale;
                    const float4 high = inkling2_e2m1x4_scaled(bytes >> 4) * scale;
                    threadgroup half* out = my_row + g * 16 + w * 8;
                    out[0] = half(low.x);
                    out[1] = half(high.x);
                    out[2] = half(low.y);
                    out[3] = half(high.y);
                    out[4] = half(low.z);
                    out[5] = half(high.z);
                    out[6] = half(low.w);
                    out[7] = half(high.w);
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        auto x_block = xt.template slice<kBlock, dynamic_extent>(k0, token);
        op.run(x_block, wt, sum);
    }
    store(sum, y, p, output, token);
}
