// The linear layers of Inkling-2-Mini on the CPU (design doc: Models and weight formats).
// Milestone 10 ports them from the inkling2_loop code of transformers (ADR-066).
//
// The release stores three kinds of matrices:
//   BF16    every dense weight: the attention projections, the router, the embedding and
//           the output head.
//   NVFP4   the experts of most layers: two FP4 E2M1 codes per byte, low nibble first, one
//           E4M3 scale per 16 values of a row, and one float32 factor per expert.
//   MXFP8   the experts of the last layers: E4M3 values with one E8M0 scale per 32 values
//           of a row.
// When transformers loads the experts, it decodes them to float. It multiplies with no
// rounding of the input. A weight is code * scale * factor, computed in that order in
// float32. code * scale is exact, so the order of the two products does not change a bit.
//
// This port decodes 128 weight rows at a time into float32 and multiplies them with
// Accelerate's sgemm, as the DeepSeek-V4 port does (ADR-043). The CPU reference is the
// check for the GPU kernels, not the fast path.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace macinfer::inkling2 {

// NVFP4 and MXFP8 scale groups along a row.
inline constexpr std::size_t kNvfp4Group = 16;
inline constexpr std::size_t kMxfp8Group = 32;

// A BF16 matrix as stored, two little-endian bytes per value. Bytes, not uint16 values,
// because the matrix can sit at any byte offset of a mapped file.
struct Bf16Matrix {
    std::span<const std::uint8_t> bytes; // [rows][cols] BF16
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// One expert's NVFP4 matrix.
struct Nvfp4Matrix {
    std::span<const std::uint8_t> codes;  // [rows][cols / 2], two E2M1 codes per byte
    std::span<const std::uint8_t> scales; // [rows][cols / 16] E4M3
    float factor = 1.0f;                  // amax[expert] / outer_scale_denominator
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// One expert's MXFP8 matrix.
struct Mxfp8Matrix {
    std::span<const std::uint8_t> values; // [rows][cols] E4M3
    std::span<const std::uint8_t> scales; // [rows][cols / 32] E8M0
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// Decodes rows [first, first + count) into out, count * cols floats.
void decode_rows(const Bf16Matrix& w, std::size_t first, std::size_t count, std::span<float> out);
void decode_rows(const Nvfp4Matrix& w, std::size_t first, std::size_t count, std::span<float> out);
void decode_rows(const Mxfp8Matrix& w, std::size_t first, std::size_t count, std::span<float> out);

// The whole matrix decoded to float32 [rows][cols].
template <class Matrix> std::vector<float> decode(const Matrix& w) {
    std::vector<float> out(w.rows * w.cols);
    decode_rows(w, 0, w.rows, out);
    return out;
}

// y [tokens][rows] = x [tokens][cols] times the matrix transposed, tokens = x.size() / cols.
void linear(const Bf16Matrix& w, std::span<const float> x, std::span<float> y);
void linear(const Nvfp4Matrix& w, std::span<const float> x, std::span<float> y);
void linear(const Mxfp8Matrix& w, std::span<const float> x, std::span<float> y);
// The same with a float32 matrix w [rows][cols].
void linear(std::span<const float> w, std::size_t rows, std::span<const float> x,
            std::span<float> y);

} // namespace macinfer::inkling2
