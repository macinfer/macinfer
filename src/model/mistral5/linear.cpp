// BF16 and MXFP4 linear layers for the Mistral 5 CPU reference (model/mistral5/linear.hpp;
// design doc: Models and weight formats).
#include "model/mistral5/linear.hpp"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cassert>
#include <cstring>

#include "core/quant.hpp"
#include "cpu/ops.hpp"

namespace macinfer::mistral5 {
namespace {

// Fallback tile limit for synthetic unaligned BF16 byte spans.
constexpr std::size_t kTileFloats = std::size_t{8} * 1024 * 1024;
constexpr std::size_t kMxfp4Block = 32;

void multiply_bf16_unaligned(const Bf16Matrix& w, std::span<const float> x, std::span<float> y) {
    const std::size_t tokens = x.size() / w.cols;
    const std::size_t chunk_rows = std::max<std::size_t>(1, std::min(w.rows, kTileFloats / w.cols));
    std::vector<float> tile(chunk_rows * w.cols);
    for (std::size_t first = 0; first < w.rows; first += chunk_rows) {
        const std::size_t count = std::min(chunk_rows, w.rows - first);
        decode_rows(w, first, count, std::span<float>(tile.data(), count * w.cols));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<__LAPACK_int>(tokens),
                    static_cast<__LAPACK_int>(count), static_cast<__LAPACK_int>(w.cols), 1.0f,
                    x.data(), static_cast<__LAPACK_int>(w.cols), tile.data(),
                    static_cast<__LAPACK_int>(w.cols), 0.0f, y.data() + first,
                    static_cast<__LAPACK_int>(w.rows));
    }
}

} // namespace

void decode_rows(const Bf16Matrix& w, std::size_t first, std::size_t count, std::span<float> out) {
    assert(first + count <= w.rows);
    assert(out.size() == count * w.cols);
    assert(w.bytes.size() == w.rows * w.cols * 2);

    const std::uint8_t* src = w.bytes.data() + first * w.cols * 2;
    const std::size_t n = count * w.cols;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, src + i * 2, 2);
        out[i] = bf16_to_float(bits);
    }
}

void decode_rows(const Mxfp4Matrix& w, std::size_t first, std::size_t count, std::span<float> out) {
    assert(first + count <= w.rows);
    assert(out.size() == count * w.cols);
    assert(w.cols % kMxfp4Block == 0);
    const std::size_t packed_cols = w.cols / 2;
    const std::size_t scale_cols = w.cols / kMxfp4Block;
    assert(w.codes.size() == w.rows * packed_cols);
    assert(w.scales.size() == w.rows * scale_cols);

    for (std::size_t r = 0; r < count; ++r) {
        const std::size_t row = first + r;
        const std::uint8_t* row_codes = w.codes.data() + row * packed_cols;
        const std::uint8_t* row_scales = w.scales.data() + row * scale_cols;
        float* dst = out.data() + r * w.cols;

        for (std::size_t g = 0; g < scale_cols; ++g) {
            const float scale = e8m0_to_float(row_scales[g]);
            const std::uint8_t* grp = row_codes + g * (kMxfp4Block / 2);
            float* out_grp = dst + g * kMxfp4Block;
            for (std::size_t i = 0; i < kMxfp4Block / 2; ++i) {
                const auto& pair = kFp4PairTable[grp[i]];
                out_grp[2 * i] = pair[0] * scale;
                out_grp[2 * i + 1] = pair[1] * scale;
            }
        }
    }
}

void linear(const Bf16Matrix& w, std::span<const float> x, std::span<float> y) {
    const std::size_t tokens = w.cols == 0 ? 0 : x.size() / w.cols;
    assert(x.size() == tokens * w.cols);
    assert(y.size() == tokens * w.rows);
    assert(w.bytes.size() == w.rows * w.cols * 2);
    if (tokens == 0 || w.rows == 0 || w.cols == 0) {
        return;
    }
    if ((reinterpret_cast<std::uintptr_t>(w.bytes.data()) % alignof(std::uint16_t)) != 0) {
        multiply_bf16_unaligned(w, x, y);
        return;
    }
    const auto* w_u16 = reinterpret_cast<const std::uint16_t*>(w.bytes.data());
    if (tokens == 1) {
        cpu::matvec_bf16(w_u16, w.rows, w.cols, x, {}, y);
        return;
    }
    const cpu::Bf16Product prod{.w = w_u16, .bias = {}, .x = x, .y = y};
    cpu::matmul_bf16(std::span(&prod, 1), w.cols, tokens);
}

void linear(const Mxfp4Matrix& w, std::span<const float> x, std::span<float> y) {
    const std::size_t tokens = w.cols == 0 ? 0 : x.size() / w.cols;
    assert(x.size() == tokens * w.cols);
    assert(y.size() == tokens * w.rows);
    assert(w.cols % kMxfp4Block == 0);
    assert(w.codes.size() == w.rows * (w.cols / 2));
    assert(w.scales.size() == w.rows * (w.cols / kMxfp4Block));
    if (tokens == 0 || w.rows == 0 || w.cols == 0) {
        return;
    }
    if (tokens == 1) {
        cpu::matvec_mxfp4(w.codes.data(), w.scales.data(), w.rows, w.cols, x, {}, y);
        return;
    }
    std::vector<const float*> xs(tokens);
    std::vector<float*> ys(tokens);
    for (std::size_t t = 0; t < tokens; ++t) {
        xs[t] = x.data() + t * w.cols;
        ys[t] = y.data() + t * w.rows;
    }
    const cpu::Mxfp4Tokens prod{
        .blocks = w.codes.data(), .scales = w.scales.data(), .bias = {}, .x = xs, .y = ys};
    cpu::matmul_mxfp4(std::span(&prod, 1), w.rows, w.cols);
}

} // namespace macinfer::mistral5
