// The linear layers of GLM-5.3-Flash on the CPU (design doc: Models and weight formats).
// Stage 2 of issue #26 decodes BF16 and FP8 E4M3 (128 x 128 float32 block scales) matrices in
// row blocks and multiplies with Accelerate's sgemm.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace macinfer::glm5_next {

// A BF16 matrix as stored, two little-endian bytes per value.
struct Bf16Matrix {
    std::span<const std::uint8_t> bytes; // [rows][cols] BF16
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// An FP8 E4M3 matrix with a float32 scale for each block of 128 x 128 values. A size that is no
// multiple of 128 ends in a smaller block, so scale_rows is rows / 128 rounded up (scale_cols
// the same for cols).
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

template <class Matrix> std::vector<float> linear(const Matrix& w, std::span<const float> x) {
    std::vector<float> y(x.size() / w.cols * w.rows);
    linear(w, x, y);
    return y;
}

float e4m3(std::uint8_t code);

} // namespace macinfer::glm5_next
