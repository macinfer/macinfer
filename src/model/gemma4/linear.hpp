// The BF16 linear layers of Gemma 4 on the CPU (design doc: Models and weight formats;
// ADR-099).
//
// google/gemma-4-26B-A4B-it stores every weight matrix in BF16. This reference decodes 128
// rows at a time into float32 and multiplies them with Accelerate's sgemm, following the
// DeepSeek-V4 and Inkling-2-Mini CPU references (ADR-043, ADR-066).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace macinfer::gemma4 {

// A BF16 matrix as stored, two little-endian bytes per value.
struct Bf16Matrix {
    std::span<const std::uint8_t> bytes; // [rows][cols] BF16
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// Decodes rows [first, first + count) into out, count * cols floats.
void decode_rows(const Bf16Matrix& w, std::size_t first, std::size_t count, std::span<float> out);

// y [tokens][rows] = x [tokens][cols] times w transposed, tokens = x.size() / cols.
void linear(const Bf16Matrix& w, std::span<const float> x, std::span<float> y);

} // namespace macinfer::gemma4
