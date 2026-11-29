// The linear layers of DeepSeek-V4 on the CPU (design doc: Models and weight formats).
// Milestone 8 ports linear() of DeepSeek's reference code (ADR-042).
//
// The checkpoint stores two kinds of quantized matrices:
//   FP8   E4M3 values with one E8M0 scale per 128 x 128 tile: the attention projections and
//         the shared expert.
//   FP4   E2M1 values, two per byte with the low nibble first, and one E8M0 scale per 32
//         values of a row: the routed experts. This is the MXFP4 layout of gpt-oss.
// For both kinds, the reference first rounds the input to FP8 in blocks of 128
// (act_quant). Then it multiplies the codes, sums each tile in float32 and multiplies the
// sum by the two scales. Every scale is a power of two. So the result equals a float32
// product of the rounded input and the decoded weights, except for the order of the sums.
//
// This port decodes 128 weight rows at a time into float32 and multiplies them with
// Accelerate's sgemm. The CPU reference is the check for the GPU kernels, not the fast
// path, so it trades the bit-exact sum order of the gpt-oss CPU runner for simple code.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace macinfer::deepseek_v4 {

struct Fp8Matrix {
    std::span<const std::uint8_t> codes;  // [rows][cols] E4M3
    std::span<const std::uint8_t> scales; // [ceil(rows / 128)][ceil(cols / 128)] E8M0
    std::size_t rows = 0;
    std::size_t cols = 0;

    // Rows [first, first + count). first and count must be multiples of 128, so the slice
    // starts at a scale tile.
    Fp8Matrix row_slice(std::size_t first, std::size_t count) const;
};

struct Fp4Matrix {
    std::span<const std::uint8_t> codes;  // [rows][cols / 2], two E2M1 values per byte
    std::span<const std::uint8_t> scales; // [rows][cols / 32] E8M0
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// A BF16 matrix as stored, two little-endian bytes per value: the output head. The reference
// decodes it to float32 and multiplies with F.linear, with no rounding of the input. Bytes,
// not uint16 values, because the matrix can sit at any byte offset of a mapped file.
struct Bf16Matrix {
    std::span<const std::uint8_t> bytes; // [rows][cols] BF16
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// Whether a product rounds its input to FP8 first. Every FP8 and FP4 Linear of the
// reference does. wo_a does not: convert.py decodes it to BF16, and the reference
// multiplies it with torch.einsum.
enum class InputRounding { Fp8, None };

// y [tokens][rows] = fp8_round_trip(x, 128) [tokens][cols] times the matrix transposed,
// with tokens = x.size() / cols.
void linear(const Fp8Matrix& w, std::span<const float> x, std::span<float> y,
            InputRounding rounding = InputRounding::Fp8);
void linear(const Fp4Matrix& w, std::span<const float> x, std::span<float> y);
// y [tokens][rows] = x [tokens][cols] times the decoded matrix transposed, no rounding of x.
void linear(const Bf16Matrix& w, std::span<const float> x, std::span<float> y);

// y [tokens][rows] = x [tokens][cols] times w [rows][cols] transposed, all float32 and with
// no rounding of x: F.linear of the reference for its BF16 and float32 weights.
void linear(std::span<const float> w, std::size_t rows, std::span<const float> x,
            std::span<float> y);

// A matrix decoded to float32 [rows][cols], for a caller that multiplies it many times with
// few tokens: the DSpark drafter (dspark.hpp). The FP8 product above decodes the matrix at
// each call, and with one to five tokens the decoding takes most of its time.
std::vector<float> decode(const Fp8Matrix& w);
std::vector<float> decode(const Bf16Matrix& w);
// The rounding that the products above apply to their input, in place: with a decoded FP8
// matrix, round_input(x, Fp8) and then linear(w, rows, x, y) give the FP8 product.
void round_input(std::span<float> x, InputRounding rounding);

} // namespace macinfer::deepseek_v4
