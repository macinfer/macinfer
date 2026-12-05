// Matrix times matrix for the prompt passes of Qwen 4, through mpp::tensor_ops::matmul2d
// (design doc: Kernels, milestone 11). The CPU reference is linear() in
// src/model/qwen4/linear.hpp. A copy of the Inkling-2-Mini products (ADR-074), with Qwen 4's
// FP8 experts, so that the model families keep their own kernel code.
//
// For a pass of M tokens, each kernel computes Y = X W^T. X [M][K] holds one row per token,
// W [N][K] is a weight matrix as the repack stores it, and Y [M][N] is float32. The rows of X
// and Y can lie further apart than K and N (Qwen4MatmulParams). In the Metal Shading Language,
// extent 0 of a tensor is its innermost dimension. So X is a tensor with extents (K, M), Y
// one with extents (N, M), and W one with extents (K, N): W is the right operand, transposed.
//
//   qwen4_matmul_bf16       BF16 W, half X: the large products.
//   qwen4_matmul_bf16_f32   BF16 W, float X: the small products (the router, the DeltaNet's
//                           a and b), and every product with float inputs.
//   qwen4_matmul_fp8        the FP8 experts, half X, steps of 64 inputs.
//   qwen4_matmul_fp8_32     the same in steps of 32, for a matrix whose columns are not a
//                           multiple of 64, such as the small test model's.
//   qwen4_matmul_fp8_f32    the FP8 experts, float X and float W, steps of 32.
//
// FP8 experts. The checkpoint stores E4M3 codes with one float scale per block of 128 x 128
// values, and matmul2d takes no float scale per block. An E4M3 code fits a half exactly. So
// each step decodes 64 inputs of the tile's 128 rows into threadgroup memory as half, and
// matmul2d adds the step into a partial sum. After each block of 128 inputs, the partial sum
// times the block's scale goes into the tile's sum. The tile's 128 rows lie in one row of
// scale blocks, so one scale serves the whole tile.
//
// Half X rounds each input to 11 bits, more than the bfloat16 activations of transformers, as
// for the Inkling-2-Mini passes (ADR-074). The float kernels keep decode's inputs for tests.
//
// Each threadgroup computes one tile of Y: 32 tokens by 128 outputs, with 4 SIMD groups. At
// the edges of Y, the slices end at the extents of the tensors, so a tile that sticks out is
// cut to fit.
#pragma once

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_tensor>

#include "qwen4_common.h"

namespace qwen4_matmul_detail {

using namespace metal;
using namespace mpp::tensor_ops;

using Extents = dextents<int32_t, 2>;
using Strides = metal::array<int32_t, 2>;
template <class T> using Device = tensor<device T, Extents, tensor_inline>;
template <class T> using Shared = tensor<threadgroup T, Extents, tensor_inline>;

constant constexpr int kTileTokens = MACINFER_QWEN4_MATMUL_TILE_TOKENS;
constant constexpr int kTileOutputs = MACINFER_QWEN4_MATMUL_TILE_OUTPUTS;
constant constexpr int kSimdgroups = MACINFER_QWEN4_MATMUL_SIMDGROUPS;
constant constexpr int kScaleBlock = MACINFER_QWEN4_FP8_BLOCK;

template <class Sum>
void store(thread Sum& sum, device float* y, uint rows, uint tokens, uint y_stride, int output,
           int token) {
    Device<float> out(y, Extents(int(rows), int(tokens)), Strides{1, int(y_stride)});
    sum.store(out.slice(output, token));
}

// One tile of Y = X W^T. The threadgroup's position in the grid picks the tile: x for the
// outputs, y for the tokens.
template <class X, class W>
void tile(device X* x, thread W& w, device float* y, constant Qwen4MatmulParams& p,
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
    store(sum, y, p.rows, p.tokens, p.y_stride, output, token);
}

template <class Sum> void zero(thread Sum& sum) {
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < sum.get_capacity(); ++i) {
        if (sum.is_valid_element(i)) {
            sum[i] = 0.0f;
        }
    }
}

// Four E4M3 codes as half values, exactly: qwen4_e4m3x4 without the float.
inline half4 e4m3x4_half(uchar4 code) {
    const ushort4 c = ushort4(code);
    const ushort4 bits = ((c & ushort4(0x80)) << 8) | ((c & ushort4(0x7F)) << 7);
    return as_type<half4>(bits) * half(256.0h);
}

// One tile of the FP8 product. Each of the 128 threads owns one row of the tile and decodes
// Block codes of it per step into W, half or float. A row past the matrix's end gets zeros.
// The columns are a multiple of Block. Barriers keep the decode of the next step from
// overwriting a tile that matmul2d still reads.
template <int Block, class X, class W>
void fp8_tile(device X* x, device const uchar* codes, device const float* scales,
              device float* y, constant Qwen4Fp8MatmulParams& p, uint2 group, uint tid,
              threadgroup W* w_tile) {
    constexpr auto descriptor = matmul2d_descriptor(
        kTileTokens, kTileOutputs, Block,
        /*transpose_left=*/false, /*transpose_right=*/true, /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<kSimdgroups>> op;

    const int token = int(group.y) * kTileTokens;
    const int output = int(group.x) * kTileOutputs;
    Device<X> xt(x, Extents(int(p.cols), int(p.tokens)), Strides{1, int(p.x_stride)});
    Shared<W> wt(w_tile, Extents(Block, kTileOutputs), Strides{1, Block});
    auto first_x = xt.template slice<Block, dynamic_extent>(0, token);
    auto sum = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(first_x)>, decltype(wt), float>();
    auto part = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(first_x)>, decltype(wt), float>();
    zero(sum);
    zero(part);

    const uint row = uint(output) + tid; // this thread's row of W
    const bool real = row < p.rows;
    device const uchar4* row_codes =
        reinterpret_cast<device const uchar4*>(codes + ulong(real ? row : 0) * p.cols);
    device const float* scale_row = scales + ulong(uint(output) / kScaleBlock) * p.scale_cols;
    using W4 = metal::vec<W, 4>;
    threadgroup W4* my_row = reinterpret_cast<threadgroup W4*>(w_tile + tid * Block);
    for (int k0 = 0; k0 < int(p.cols); k0 += Block) {
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (tid < uint(kTileOutputs)) {
            for (uint q = 0; q < uint(Block) / 4; ++q) {
                my_row[q] = real ? W4(e4m3x4_half(row_codes[uint(k0) / 4 + q])) : W4(0);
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

} // namespace qwen4_matmul_detail

kernel void qwen4_matmul_bf16(device half* x [[buffer(0)]],
                              device bfloat* w [[buffer(1)]],
                              device float* y [[buffer(2)]],
                              constant Qwen4MatmulParams& p [[buffer(3)]],
                              uint2 group [[threadgroup_position_in_grid]]) {
    using namespace qwen4_matmul_detail;
    Device<bfloat> wt(w, Extents(int(p.cols), int(p.rows)));
    tile(x, wt, y, p, group);
}

kernel void qwen4_matmul_bf16_f32(device float* x [[buffer(0)]],
                                  device bfloat* w [[buffer(1)]],
                                  device float* y [[buffer(2)]],
                                  constant Qwen4MatmulParams& p [[buffer(3)]],
                                  uint2 group [[threadgroup_position_in_grid]]) {
    using namespace qwen4_matmul_detail;
    Device<bfloat> wt(w, Extents(int(p.cols), int(p.rows)));
    tile(x, wt, y, p, group);
}

// codes [rows][cols] E4M3 bytes and scales [rows / 128][cols / 128] floats: two parts of an
// expert record in the repack.
#define QWEN4_FP8_MATMUL(name, X, W, block)                                                       \
    kernel void name(device X* x [[buffer(0)]], device const uchar* codes [[buffer(1)]],         \
                     device const float* scales [[buffer(2)]], device float* y [[buffer(3)]],    \
                     constant Qwen4Fp8MatmulParams& p [[buffer(4)]],                             \
                     uint2 group [[threadgroup_position_in_grid]],                               \
                     uint tid [[thread_index_in_threadgroup]]) {                                 \
        using namespace qwen4_matmul_detail;                                                     \
        threadgroup W w_tile[kTileOutputs * block];                                              \
        fp8_tile<block>(x, codes, scales, y, p, group, tid, w_tile);                             \
    }

// matmul2d with float X and a half W loses float precision, so the float kernels decode W as
// float too, in steps of 32 that fit threadgroup memory: 128 rows x 32 floats is 16 KB.
QWEN4_FP8_MATMUL(qwen4_matmul_fp8, half, half, 64)
QWEN4_FP8_MATMUL(qwen4_matmul_fp8_32, half, half, 32)
QWEN4_FP8_MATMUL(qwen4_matmul_fp8_f32, float, float, 32)

#undef QWEN4_FP8_MATMUL
