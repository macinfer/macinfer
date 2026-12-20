// Linear layers for the Mistral 5 CPU reference (design doc: Models and weight formats).
//
// Mistral 5 checkpoints store fixed linear projections in BF16 and routed experts in OCP MXFP4
// (two FP4 E2M1 codes per byte, low nibble first, with one E8M0 power-of-two scale per 32
// values). Both matrix formats decode in row tiles and multiply with Accelerate sgemm.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace macinfer::mistral5 {

// A BF16 matrix as stored: two little-endian bytes per value.
struct Bf16Matrix {
    std::span<const std::uint8_t> bytes; // [rows][cols] BF16
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// An OCP MXFP4 matrix: two E2M1 codes per byte (low nibble first) and one E8M0 scale per 32
// elements along the inner dimension.
struct Mxfp4Matrix {
    std::span<const std::uint8_t> codes;  // [rows][cols / 2] U8
    std::span<const std::uint8_t> scales; // [rows][cols / 32] U8 (E8M0)
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// Decodes rows [first, first + count) into out (count * cols float32 values).
void decode_rows(const Bf16Matrix& w, std::size_t first, std::size_t count, std::span<float> out);
void decode_rows(const Mxfp4Matrix& w, std::size_t first, std::size_t count, std::span<float> out);

template <class Matrix> std::vector<float> decode(const Matrix& w) {
    std::vector<float> out(w.rows * w.cols);
    decode_rows(w, 0, w.rows, out);
    return out;
}

// y [tokens][rows] = x [tokens][cols] * W^T, where tokens = x.size() / cols.
void linear(const Bf16Matrix& w, std::span<const float> x, std::span<float> y);
void linear(const Mxfp4Matrix& w, std::span<const float> x, std::span<float> y);

template <class Matrix> std::vector<float> linear(const Matrix& w, std::span<const float> x) {
    std::vector<float> y(x.size() / w.cols * w.rows);
    linear(w, x, y);
    return y;
}

} // namespace macinfer::mistral5
