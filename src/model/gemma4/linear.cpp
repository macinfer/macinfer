// The BF16 linear layers of Gemma 4 on the CPU (model/gemma4/linear.hpp; design doc: Models
// and weight formats; ADR-099).
#include "model/gemma4/linear.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstring>
#include <vector>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

namespace macinfer::gemma4 {
namespace {

constexpr std::size_t kRowBlock = 128;

} // namespace

void decode_rows(const Bf16Matrix& w, std::size_t first, std::size_t count, std::span<float> out) {
    assert(first + count <= w.rows && out.size() == count * w.cols);
    const std::uint8_t* bytes = w.bytes.data() + first * w.cols * 2;
    const std::size_t n = count * w.cols;
    float* dst = out.data();
    // Inline bit shift lets clang auto-vectorize BF16 widening with NEON instead of calling
    // bf16_to_float across translation units on every weight.
    for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, bytes + 2 * i, 2);
        dst[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
    }
}

void linear(const Bf16Matrix& w, std::span<const float> x, std::span<float> y) {
    const std::size_t tokens = x.size() / w.cols;
    assert(x.size() == tokens * w.cols && y.size() == tokens * w.rows);
    if (tokens == 0) {
        return;
    }
    // Reuse one decode buffer per thread across projections to avoid repeated heap churn.
    thread_local std::vector<float> block;
    const std::size_t needed = std::min(kRowBlock, w.rows) * w.cols;
    if (block.size() < needed) {
        block.resize(needed);
    }
    for (std::size_t first = 0; first < w.rows; first += kRowBlock) {
        const std::size_t count = std::min(kRowBlock, w.rows - first);
        decode_rows(w, first, count, std::span(block).first(count * w.cols));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<__LAPACK_int>(tokens),
                    static_cast<__LAPACK_int>(count), static_cast<__LAPACK_int>(w.cols), 1.0f,
                    x.data(), static_cast<__LAPACK_int>(w.cols), block.data(),
                    static_cast<__LAPACK_int>(w.cols), 0.0f, y.data() + first,
                    static_cast<__LAPACK_int>(w.rows));
    }
}

} // namespace macinfer::gemma4
