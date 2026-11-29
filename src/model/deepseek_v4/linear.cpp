#include "model/deepseek_v4/linear.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <vector>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "core/quant.hpp"
#include "model/deepseek_v4/config.hpp"
#include "model/deepseek_v4/quant.hpp"

namespace macinfer::deepseek_v4 {
namespace {

constexpr std::size_t kRowBlock = 128;
constexpr auto kTile = static_cast<std::size_t>(kFp8Block);

const std::array<float, 256>& e4m3_table() {
    static const auto table = [] {
        std::array<float, 256> values{};
        for (std::size_t code = 0; code < values.size(); ++code) {
            values[code] = fp8_e4m3_to_float(static_cast<std::uint8_t>(code));
        }
        return values;
    }();
    return table;
}

// The two E2M1 values of each byte, low nibble first.
const std::array<std::array<float, 2>, 256>& e2m1_pair_table() {
    static const auto table = [] {
        std::array<std::array<float, 2>, 256> pairs{};
        for (std::size_t byte = 0; byte < pairs.size(); ++byte) {
            pairs[byte] = {fp4_e2m1_to_float(static_cast<std::uint8_t>(byte & 0x0FU)),
                           fp4_e2m1_to_float(static_cast<std::uint8_t>(byte >> 4U))};
        }
        return pairs;
    }();
    return table;
}

// y[:, first:first + count] = x * block^T, where block holds `count` decoded rows.
void multiply_block(std::span<const float> x, std::size_t tokens, std::size_t cols,
                    std::span<const float> block, std::size_t count, std::size_t first,
                    std::size_t rows, std::span<float> y) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<__LAPACK_int>(tokens),
                static_cast<__LAPACK_int>(count), static_cast<__LAPACK_int>(cols), 1.0f, x.data(),
                static_cast<__LAPACK_int>(cols), block.data(), static_cast<__LAPACK_int>(cols),
                0.0f, y.data() + first, static_cast<__LAPACK_int>(rows));
}

// The reference rounds the input of every FP8 and FP4 product to FP8 (act_quant).
std::vector<float> rounded_input(std::span<const float> x, [[maybe_unused]] std::size_t cols,
                                 InputRounding rounding) {
    assert(cols % kTile == 0 && x.size() % cols == 0);
    std::vector<float> rounded(x.begin(), x.end());
    if (rounding == InputRounding::Fp8) {
        fp8_round_trip(rounded, kTile);
    }
    return rounded;
}

// Runs decode(first_row, count, block) for each block of up to 128 rows, then multiplies.
template <class Decode>
void blocked_linear(std::size_t rows, std::size_t cols, std::span<const float> x,
                    std::span<float> y, InputRounding rounding, Decode decode) {
    const std::size_t tokens = x.size() / cols;
    assert(y.size() == tokens * rows);
    const auto input = rounded_input(x, cols, rounding);
    std::vector<float> block(kRowBlock * cols);
    for (std::size_t first = 0; first < rows; first += kRowBlock) {
        const std::size_t count = std::min(kRowBlock, rows - first);
        decode(first, count, std::span(block).first(count * cols));
        multiply_block(input, tokens, cols, block, count, first, rows, y);
    }
}

// Rows [first, first + count) of an FP8 matrix, decoded into out.
void decode_rows(const Fp8Matrix& w, std::size_t first, std::size_t count, std::span<float> out) {
    const std::size_t tile_cols = (w.cols + kTile - 1) / kTile;
    const auto& table = e4m3_table();
    for (std::size_t r = 0; r < count; ++r) {
        const std::size_t row = first + r;
        const auto codes = w.codes.subspan(row * w.cols, w.cols);
        const auto scales = w.scales.subspan((row / kTile) * tile_cols, tile_cols);
        float* values = out.data() + r * w.cols;
        // One scale per tile of 128 values: decoded once, not once per value.
        for (std::size_t tile = 0; tile < tile_cols; ++tile) {
            const float scale = e8m0_to_float(scales[tile]);
            const std::size_t end = std::min(w.cols, (tile + 1) * kTile);
            for (std::size_t c = tile * kTile; c < end; ++c) {
                values[c] = table[codes[c]] * scale;
            }
        }
    }
}

void decode_rows(const Bf16Matrix& w, std::size_t first, std::size_t count, std::span<float> out) {
    const auto bytes = w.bytes.subspan(first * w.cols * 2, count * w.cols * 2);
    for (std::size_t i = 0; i < count * w.cols; ++i) {
        const auto bits = static_cast<std::uint16_t>(
            bytes[2 * i] | (static_cast<unsigned>(bytes[2 * i + 1]) << 8U));
        out[i] = bf16_to_float(bits);
    }
}

} // namespace

Fp8Matrix Fp8Matrix::row_slice(std::size_t first, std::size_t count) const {
    assert(first % kTile == 0 && count % kTile == 0 && first + count <= rows);
    const std::size_t tile_cols = (cols + kTile - 1) / kTile;
    return {.codes = codes.subspan(first * cols, count * cols),
            .scales = scales.subspan(first / kTile * tile_cols, count / kTile * tile_cols),
            .rows = count,
            .cols = cols};
}

void linear(const Fp8Matrix& w, std::span<const float> x, std::span<float> y,
            InputRounding rounding) {
    assert(w.codes.size() == w.rows * w.cols);
    blocked_linear(w.rows, w.cols, x, y, rounding,
                   [&](std::size_t first, std::size_t count, auto block) {
                       decode_rows(w, first, count, block);
                   });
}

void linear(const Fp4Matrix& w, std::span<const float> x, std::span<float> y) {
    constexpr std::size_t kGroup = 32;
    assert(w.cols % kGroup == 0 && w.codes.size() == w.rows * w.cols / 2);
    const auto& pairs = e2m1_pair_table();
    blocked_linear(w.rows, w.cols, x, y, InputRounding::Fp8,
                   [&](std::size_t first, std::size_t count, auto block) {
                       const std::size_t groups = w.cols / kGroup;
                       for (std::size_t r = 0; r < count; ++r) {
                           const std::size_t row = first + r;
                           const std::uint8_t* codes = w.codes.data() + row * w.cols / 2;
                           const std::uint8_t* scales = w.scales.data() + row * groups;
                           float* out = block.data() + r * w.cols;
                           // One scale per 32 values, and two values per byte.
                           for (std::size_t g = 0; g < groups; ++g) {
                               const float scale = e8m0_to_float(scales[g]);
                               for (std::size_t i = 0; i < kGroup / 2; ++i) {
                                   const auto& pair = pairs[codes[g * kGroup / 2 + i]];
                                   out[g * kGroup + 2 * i] = pair[0] * scale;
                                   out[g * kGroup + 2 * i + 1] = pair[1] * scale;
                               }
                           }
                       }
                   });
}

void linear(const Bf16Matrix& w, std::span<const float> x, std::span<float> y) {
    assert(w.bytes.size() == w.rows * w.cols * 2);
    blocked_linear(w.rows, w.cols, x, y, InputRounding::None,
                   [&](std::size_t first, std::size_t count, auto block) {
                       decode_rows(w, first, count, block);
                   });
}

std::vector<float> decode(const Fp8Matrix& w) {
    std::vector<float> values(w.rows * w.cols);
    decode_rows(w, 0, w.rows, values);
    return values;
}

std::vector<float> decode(const Bf16Matrix& w) {
    std::vector<float> values(w.rows * w.cols);
    decode_rows(w, 0, w.rows, values);
    return values;
}

void round_input(std::span<float> x, InputRounding rounding) {
    if (rounding == InputRounding::Fp8) {
        fp8_round_trip(x, kTile);
    }
}

void linear(std::span<const float> w, std::size_t rows, std::span<const float> x,
            std::span<float> y) {
    const std::size_t cols = w.size() / rows;
    const std::size_t tokens = x.size() / cols;
    assert(y.size() == tokens * rows);
    multiply_block(x, tokens, cols, w, rows, 0, rows, y);
}

} // namespace macinfer::deepseek_v4
