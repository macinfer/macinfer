// Tests for the matrix-vector kernels (kernels/matvec.h) against the CPU reference
// (cpu/ops), which matches transformers (ADR-005, ADR-014). The GPU adds in another order,
// so each row may differ by sum_tolerance() of the row's absolute terms.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "core/quant.hpp"
#include "cpu/ops.hpp"
#include "kernels/gpu_fixture.hpp"
#include "kernels/params.h"

namespace macinfer {
namespace {

using kernels::MatvecParams;
using kernels::Mxfp4Params;
using kernels::Mxfp4Product;

constexpr std::size_t kRowsPerGroup = 8; // kMatvecRowsPerGroup in matvec.h
constexpr std::size_t kThreads = 256;

std::uint16_t to_bf16(float value) {
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
}

float from_bf16(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

class Matvec : public test::GpuFixture {
protected:
    std::mt19937 random_{20261120};

    float uniform(float low, float high) {
        return std::uniform_real_distribution<float>(low, high)(random_);
    }

    // y = W x + bias on the GPU, with W, x and bias as given.
    std::vector<float> gpu_bf16(const std::vector<std::uint16_t>& w, const std::vector<float>& x,
                                const std::vector<std::uint16_t>& bias, std::size_t rows) {
        auto* wb = buffer(w.size() * 2);
        auto* xb = buffer(x.size() * 4);
        auto* bb = buffer(std::max<std::size_t>(bias.size(), 1) * 2);
        auto* yb = buffer(rows * 4);
        std::ranges::copy(w, view<std::uint16_t>(wb).begin());
        std::ranges::copy(x, view<float>(xb).begin());
        std::ranges::copy(bias, view<std::uint16_t>(bb).begin());
        const MatvecParams p{.rows = static_cast<std::uint32_t>(rows),
                             .cols = static_cast<std::uint32_t>(x.size()),
                             .has_bias = bias.empty() ? 0u : 1u,
                             .pad = 0};
        run([&](auto* encoder, auto* table) {
            metal::dispatch(
                encoder, table, pipeline("matvec_bf16"),
                {wb->gpuAddress(), xb->gpuAddress(), bb->gpuAddress(), yb->gpuAddress(), param(p)},
                (rows + kRowsPerGroup - 1) / kRowsPerGroup, kThreads);
        });
        auto y = view<float>(yb);
        return {y.begin(), y.begin() + static_cast<std::ptrdiff_t>(rows)};
    }

    void check_bf16(std::size_t rows, std::size_t cols, bool with_bias) {
        std::vector<std::uint16_t> w(rows * cols);
        std::vector<float> x(cols);
        std::vector<std::uint16_t> bias(with_bias ? rows : 0);
        for (auto& v : w) {
            v = to_bf16(uniform(-1, 1));
        }
        for (auto& v : x) {
            v = uniform(-2, 2);
        }
        for (auto& v : bias) {
            v = to_bf16(uniform(-1, 1));
        }
        const auto y = gpu_bf16(w, x, bias, rows);
        std::vector<float> expected(rows);
        cpu::matvec_bf16(w.data(), rows, cols, x, bias, expected);
        for (std::size_t r = 0; r < rows; ++r) {
            double magnitude = with_bias ? std::abs(from_bf16(bias[r])) : 0.0;
            for (std::size_t c = 0; c < cols; ++c) {
                magnitude += std::abs(double{from_bf16(w[r * cols + c])} * x[c]);
            }
            ASSERT_NEAR(y[r], expected[r], test::sum_tolerance(magnitude))
                << "row " << r << " of " << rows << " x " << cols;
        }
    }
};

TEST_F(Matvec, Bf16MatchesTheCpu) {
    check_bf16(301, 2880, true); // the hidden size of gpt-oss-20b, rows not a multiple of 8
    check_bf16(64, 4096, false); // the o_proj input size
    check_bf16(9, 12, true);     // fewer columns than lanes: most lanes add nothing
}

// Two dependent products in one encoder: the second reads what the first wrote. This needs
// the barrier, and an argument table that the encoder copies at each dispatch.
TEST_F(Matvec, Bf16ChainWithABarrier) {
    constexpr std::size_t kSize = 256;
    std::vector<std::uint16_t> w1(kSize * kSize);
    std::vector<std::uint16_t> w2(kSize * kSize);
    std::vector<float> x(kSize);
    for (auto& v : w1) {
        v = to_bf16(uniform(-0.1f, 0.1f));
    }
    for (auto& v : w2) {
        v = to_bf16(uniform(-0.1f, 0.1f));
    }
    for (auto& v : x) {
        v = uniform(-1, 1);
    }
    auto* w1b = buffer(w1.size() * 2);
    auto* w2b = buffer(w2.size() * 2);
    auto* xb = buffer(kSize * 4);
    auto* hb = buffer(kSize * 4);
    auto* yb = buffer(kSize * 4);
    std::ranges::copy(w1, view<std::uint16_t>(w1b).begin());
    std::ranges::copy(w2, view<std::uint16_t>(w2b).begin());
    std::ranges::copy(x, view<float>(xb).begin());
    const MatvecParams p{.rows = kSize, .cols = kSize, .has_bias = 0, .pad = 0};
    run([&](auto* encoder, auto* table) {
        const auto params = param(p);
        metal::dispatch(
            encoder, table, pipeline("matvec_bf16"),
            {w1b->gpuAddress(), xb->gpuAddress(), w1b->gpuAddress(), hb->gpuAddress(), params},
            kSize / kRowsPerGroup, kThreads);
        metal::barrier(encoder);
        metal::dispatch(
            encoder, table, pipeline("matvec_bf16"),
            {w2b->gpuAddress(), hb->gpuAddress(), w2b->gpuAddress(), yb->gpuAddress(), params},
            kSize / kRowsPerGroup, kThreads);
    });
    std::vector<float> h(kSize);
    std::vector<float> expected(kSize);
    cpu::matvec_bf16(w1.data(), kSize, kSize, x, {}, h);
    cpu::matvec_bf16(w2.data(), kSize, kSize, h, {}, expected);
    const auto y = view<float>(yb);
    for (std::size_t r = 0; r < kSize; ++r) {
        ASSERT_NEAR(y[r], expected[r], 1e-4) << "row " << r;
    }
}

TEST_F(Matvec, Mxfp4BatchMatchesTheCpu) {
    // Three products of one shape, as the experts of a layer. Product 1 has no bias, and
    // products 0 and 2 share one x.
    constexpr std::size_t kRows = 301;
    constexpr std::size_t kCols = 2880;
    constexpr std::size_t kGroups = kCols / 32;
    constexpr std::size_t kProducts = 3;
    struct Host {
        std::vector<std::uint8_t> blocks, scales;
        std::vector<std::uint16_t> bias;
        std::size_t x = 0;
    };
    std::vector<Host> host(kProducts);
    std::vector<float> xs(2 * kCols);
    for (auto& v : xs) {
        v = uniform(-2, 2);
    }
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> scale(120, 130); // 2^-7 to 2^3
    for (std::size_t p = 0; p < kProducts; ++p) {
        host[p].blocks.resize(kRows * kGroups * 16);
        host[p].scales.resize(kRows * kGroups);
        for (auto& v : host[p].blocks) {
            v = static_cast<std::uint8_t>(byte(random_));
        }
        for (auto& v : host[p].scales) {
            v = static_cast<std::uint8_t>(scale(random_));
        }
        if (p != 1) {
            host[p].bias.resize(kRows);
            for (auto& v : host[p].bias) {
                v = to_bf16(uniform(-1, 1));
            }
        }
        host[p].x = p == 1 ? kCols : 0;
    }

    // Each product's parts in a buffer of its own, 16-byte aligned, as the slots of a pool
    // that spans several Metal buffers. The products table holds their GPU addresses.
    std::vector<Mxfp4Product> products(kProducts);
    for (std::size_t p = 0; p < kProducts; ++p) {
        std::vector<std::uint8_t> bytes;
        auto append = [&](const void* data, std::size_t size) {
            bytes.resize((bytes.size() + 15) / 16 * 16);
            const std::size_t at = bytes.size();
            bytes.resize(at + size);
            std::memcpy(bytes.data() + at, data, size);
            return std::uint64_t{at};
        };
        const auto blocks = append(host[p].blocks.data(), host[p].blocks.size());
        const auto scales = append(host[p].scales.data(), host[p].scales.size());
        const auto bias =
            host[p].bias.empty() ? 0 : append(host[p].bias.data(), host[p].bias.size() * 2);
        auto* wb = buffer(bytes.size());
        std::ranges::copy(bytes, view<std::uint8_t>(wb).begin());
        products[p].blocks = wb->gpuAddress() + blocks;
        products[p].scales = wb->gpuAddress() + scales;
        products[p].bias = host[p].bias.empty() ? 0 : wb->gpuAddress() + bias;
        products[p].x = static_cast<std::uint32_t>(host[p].x);
        products[p].y = static_cast<std::uint32_t>(p * kRows);
    }
    auto* xb = buffer(xs.size() * 4);
    auto* yb = buffer(kProducts * kRows * 4);
    auto* pb = buffer(products.size() * sizeof(Mxfp4Product));
    std::ranges::copy(xs, view<float>(xb).begin());
    std::ranges::copy(products, view<Mxfp4Product>(pb).begin());
    const std::uint32_t groups_per_product = (kRows + kRowsPerGroup - 1) / kRowsPerGroup;
    const Mxfp4Params params{.rows = kRows,
                             .cols = kCols,
                             .products = kProducts,
                             .groups_per_product = groups_per_product};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("matvec_mxfp4"),
                        {xb->gpuAddress(), yb->gpuAddress(), pb->gpuAddress(), param(params)},
                        kProducts * groups_per_product, kThreads);
    });

    const auto y = view<float>(yb);
    for (std::size_t p = 0; p < kProducts; ++p) {
        const std::span<const float> x(xs.data() + host[p].x, kCols);
        std::vector<float> expected(kRows);
        cpu::matvec_mxfp4(host[p].blocks.data(), host[p].scales.data(), kRows, kCols, x,
                          host[p].bias, expected);
        for (std::size_t r = 0; r < kRows; ++r) {
            double magnitude = host[p].bias.empty() ? 0.0 : std::abs(from_bf16(host[p].bias[r]));
            for (std::size_t c = 0; c < kCols; ++c) {
                const std::uint8_t packed =
                    host[p].blocks[(r * kGroups + c / 32) * 16 + c % 32 / 2];
                const std::uint8_t code = c % 2 == 0 ? packed & 15 : packed >> 4;
                magnitude += std::abs(double{fp4_e2m1_to_float(code)} *
                                      e8m0_to_float(host[p].scales[r * kGroups + c / 32]) * x[c]);
            }
            ASSERT_NEAR(y[p * kRows + r], expected[r], test::sum_tolerance(magnitude))
                << "product " << p << ", row " << r;
        }
    }
}

} // namespace
} // namespace macinfer
