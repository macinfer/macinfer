// The linear layers of Qwen 4 on the CPU (design doc: Models and weight formats). Milestone
// 11 ports them from the qwen4_moe code of transformers 5.26.0.
//
// The FP8 release stores three kinds of matrices:
//   BF16   every dense weight: the DeltaNet and attention projections, the gated residuals,
//          the router, the shared expert, the embedding and the output head.
//   FP8    the routed experts: E4M3 codes with one float32 scale per block of the matrix.
//          The release's blocks are 128 x 128. transformers takes the block size from the
//          scale grid (rows / scale rows), so a small test matrix can have one block.
//   FP8    the n-gram table: E4M3 codes with one bfloat16 scale for the whole table.
// When transformers loads an FP8 matrix on a Mac, it decodes it to code * scale in float32.
// It multiplies with no rounding of the input.
//
// This port decodes 128 weight rows at a time into float32 and multiplies them with
// Accelerate's sgemm, as the other ports do. The CPU reference is the check for the GPU
// kernels, not the fast path.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "core/quant.hpp"

namespace macinfer::qwen4 {

// A BF16 matrix as stored, two little-endian bytes per value. Bytes, not uint16 values,
// because the matrix can sit at any byte offset of a mapped file.
struct Bf16Matrix {
    std::span<const std::uint8_t> bytes; // [rows][cols] BF16
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// An FP8 E4M3 matrix with float32 block scales.
struct Fp8Matrix {
    std::span<const std::uint8_t> codes; // [rows][cols] E4M3
    std::span<const float> scales;       // [scale_rows][scale_cols]
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t scale_rows = 0;
    std::size_t scale_cols = 0;
};

// Decodes rows [first, first + count) into out, count * cols floats.
void decode_rows(const Bf16Matrix& w, std::size_t first, std::size_t count, std::span<float> out);
void decode_rows(const Fp8Matrix& w, std::size_t first, std::size_t count, std::span<float> out);

// The whole matrix decoded to float32 [rows][cols].
template <class Matrix> std::vector<float> decode(const Matrix& w) {
    std::vector<float> out(w.rows * w.cols);
    decode_rows(w, 0, w.rows, out);
    return out;
}

// y [tokens][rows] = x [tokens][cols] times the matrix transposed, tokens = x.size() / cols.
void linear(const Bf16Matrix& w, std::span<const float> x, std::span<float> y);
void linear(const Fp8Matrix& w, std::span<const float> x, std::span<float> y);

// The same, returning y.
template <class Matrix> std::vector<float> linear(const Matrix& w, std::span<const float> x) {
    std::vector<float> y(x.size() / w.cols * w.rows);
    linear(w, x, y);
    return y;
}

// One E4M3 code as a float. Inline so NgramTable::row avoids a cross-unit call per byte.
inline constexpr float e4m3(std::uint8_t code) noexcept {
    return kFp8E4M3Table[code];
}

} // namespace macinfer::qwen4
