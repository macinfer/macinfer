#include "model/inkling2/linear.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "core/quant.hpp"

namespace macinfer::inkling2 {
namespace {

constexpr std::size_t kRowBlock = 128;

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

// Decodes up to 128 rows at a time and multiplies them.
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

void decode_rows(const Bf16Matrix& w, std::size_t first, std::size_t count, std::span<float> out) {
    assert(first + count <= w.rows && out.size() == count * w.cols);
    const std::uint8_t* bytes = w.bytes.data() + first * w.cols * 2;
    for (std::size_t i = 0; i < count * w.cols; ++i) {
        const auto bits = static_cast<std::uint16_t>(bytes[2 * i] | (bytes[2 * i + 1] << 8U));
        out[i] = bf16_to_float(bits);
    }
}

void decode_rows(const Nvfp4Matrix& w, std::size_t first, std::size_t count, std::span<float> out) {
    assert(first + count <= w.rows && out.size() == count * w.cols && w.cols % kNvfp4Group == 0);
    const auto& pairs = e2m1_pair_table();
    const auto& e4m3 = e4m3_table();
    const std::size_t groups = w.cols / kNvfp4Group;
    for (std::size_t r = 0; r < count; ++r) {
        const std::size_t row = first + r;
        const std::uint8_t* codes = w.codes.data() + row * (w.cols / 2);
        const std::uint8_t* scales = w.scales.data() + row * groups;
        float* dst = out.data() + r * w.cols;
        for (std::size_t g = 0; g < groups; ++g) {
            const float scale = e4m3[scales[g]];
            for (std::size_t i = 0; i < kNvfp4Group / 2; ++i) {
                const auto& pair = pairs[codes[g * kNvfp4Group / 2 + i]];
                // transformers multiplies code * scale first, then the expert's factor.
                dst[g * kNvfp4Group + 2 * i] = pair[0] * scale * w.factor;
                dst[g * kNvfp4Group + 2 * i + 1] = pair[1] * scale * w.factor;
            }
        }
    }
}

void decode_rows(const Mxfp8Matrix& w, std::size_t first, std::size_t count, std::span<float> out) {
    assert(first + count <= w.rows && out.size() == count * w.cols && w.cols % kMxfp8Group == 0);
    const auto& e4m3 = e4m3_table();
    const std::size_t groups = w.cols / kMxfp8Group;
    for (std::size_t r = 0; r < count; ++r) {
        const std::size_t row = first + r;
        const std::uint8_t* values = w.values.data() + row * w.cols;
        const std::uint8_t* scales = w.scales.data() + row * groups;
        float* dst = out.data() + r * w.cols;
        for (std::size_t g = 0; g < groups; ++g) {
            const float scale = e8m0_to_float(scales[g]);
            for (std::size_t i = 0; i < kMxfp8Group; ++i) {
                dst[g * kMxfp8Group + i] = e4m3[values[g * kMxfp8Group + i]] * scale;
            }
        }
    }
}

void linear(const Bf16Matrix& w, std::span<const float> x, std::span<float> y) {
    blocked_linear(w, x, y);
}

void linear(const Nvfp4Matrix& w, std::span<const float> x, std::span<float> y) {
    blocked_linear(w, x, y);
}

void linear(const Mxfp8Matrix& w, std::span<const float> x, std::span<float> y) {
    blocked_linear(w, x, y);
}

void linear(std::span<const float> w, std::size_t rows, std::span<const float> x,
            std::span<float> y) {
    const std::size_t cols = w.size() / rows;
    const std::size_t tokens = x.size() / cols;
    assert(w.size() == rows * cols && x.size() == tokens * cols && y.size() == tokens * rows);
    if (tokens == 0) {
        return;
    }
    multiply_block(x, tokens, cols, w, rows, 0, rows, y);
}

} // namespace macinfer::inkling2
