// The linear layers of GLM-5.3-Flash on the CPU (model/glm5_next/linear.hpp; design doc: Models
// and weight formats).
#include "model/glm5_next/linear.hpp"

#include <algorithm>
#include <array>
#include <cassert>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "core/quant.hpp"

namespace macinfer::glm5_next {
namespace {

constexpr std::size_t kRowBlock = 128;
// The FP8 scale blocks are 128 x 128, as in the release, weights.cpp and the Metal kernels.
constexpr std::size_t kFp8Block = 128;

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

void multiply_block(std::span<const float> x, std::size_t tokens, std::size_t cols,
                    std::span<const float> block, std::size_t count, std::size_t first,
                    std::size_t rows, std::span<float> y) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<__LAPACK_int>(tokens),
                static_cast<__LAPACK_int>(count), static_cast<__LAPACK_int>(cols), 1.0f, x.data(),
                static_cast<__LAPACK_int>(cols), block.data(), static_cast<__LAPACK_int>(cols),
                0.0f, y.data() + first, static_cast<__LAPACK_int>(rows));
}

template <class Matrix>
void blocked_linear(const Matrix& w, std::span<const float> x, std::span<float> y) {
    const std::size_t tokens = x.size() / w.cols;
    assert(x.size() == tokens * w.cols && y.size() == tokens * w.rows);
    if (tokens == 0) {
        return;
    }
    std::vector<float> block(std::min(kRowBlock, w.rows) * w.cols);
    for (std::size_t first = 0; first < w.rows; first += kRowBlock) {
        const std::size_t count = std::min(kRowBlock, w.rows - first);
        decode_rows(w, first, count, std::span(block).first(count * w.cols));
        multiply_block(x, tokens, w.cols, block, count, first, w.rows, y);
    }
}

} // namespace

float e4m3(std::uint8_t code) {
    return e4m3_table()[code];
}

void decode_rows(const Bf16Matrix& w, std::size_t first, std::size_t count, std::span<float> out) {
    assert(first + count <= w.rows && out.size() == count * w.cols);
    const std::uint8_t* bytes = w.bytes.data() + first * w.cols * 2;
    for (std::size_t i = 0; i < count * w.cols; ++i) {
        const auto bits = static_cast<std::uint16_t>(bytes[2 * i] | (bytes[2 * i + 1] << 8U));
        out[i] = bf16_to_float(bits);
    }
}

void decode_rows(const Fp8Matrix& w, std::size_t first, std::size_t count, std::span<float> out) {
    assert(first + count <= w.rows && out.size() == count * w.cols);
    // A size that is no multiple of 128 ends in a smaller block, so the block size cannot come
    // from the scale grid: 320 rows have 3 scale rows of 128, 128 and 64 rows.
    assert(w.scale_rows == (w.rows + kFp8Block - 1) / kFp8Block &&
           w.scale_cols == (w.cols + kFp8Block - 1) / kFp8Block);
    const auto& table = e4m3_table();
    for (std::size_t r = 0; r < count; ++r) {
        const std::size_t row = first + r;
        const std::uint8_t* codes = w.codes.data() + row * w.cols;
        const float* scales = w.scales.data() + (row / kFp8Block) * w.scale_cols;
        float* dst = out.data() + r * w.cols;
        for (std::size_t c = 0; c < w.cols; ++c) {
            dst[c] = table[codes[c]] * scales[c / kFp8Block];
        }
    }
}

void linear(const Bf16Matrix& w, std::span<const float> x, std::span<float> y) {
    blocked_linear(w, x, y);
}

void linear(const Fp8Matrix& w, std::span<const float> x, std::span<float> y) {
    blocked_linear(w, x, y);
}

} // namespace macinfer::glm5_next
