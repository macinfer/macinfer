// Tests for the CPU math against plain double-precision loops: BF16 and MXFP4 matvec and
// their batch forms (the MXFP4 reference decodes through dequant_mxfp4, checked against
// ml_dtypes and NumPy), RMS norm, attention with sinks, the router's top-k and the clamped
// SwiGLU. The forms for several tokens at once must equal the one-token forms bit for bit.
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <random>
#include <vector>

#include "core/quant.hpp"
#include "cpu/ops.hpp"

namespace macinfer::cpu {
namespace {

std::uint16_t to_bf16(float value) {
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16); // truncate
}

struct Random {
    std::mt19937_64 rng{17}; // NOLINT(bugprone-random-generator-seed): repeatable failures
    std::normal_distribution<float> normal{0.0f, 1.0f};

    std::vector<float> floats(std::size_t n) {
        std::vector<float> out(n);
        for (auto& v : out) {
            v = normal(rng);
        }
        return out;
    }
    std::vector<std::uint16_t> bf16s(std::size_t n) {
        std::vector<std::uint16_t> out(n);
        for (auto& v : out) {
            v = to_bf16(normal(rng));
        }
        return out;
    }
};

// |got - want| relative to the sum of |terms|, the scale of float32 rounding in a dot product.
void expect_close(float got, double want, double magnitude, const char* what, std::size_t row) {
    EXPECT_NEAR(got, want, 1e-6 * magnitude + 1e-7) << what << " row " << row;
}

TEST(CpuOps, ParallelForCoversEveryIndexOnce) {
    std::vector<std::atomic<int>> hits(10'007);
    parallel_for(hits.size(), 64, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            hits[i].fetch_add(1);
        }
    });
    for (const auto& hit : hits) {
        ASSERT_EQ(hit.load(), 1);
    }
    parallel_for(0, 8, [](std::size_t, std::size_t) { FAIL() << "no work for count 0"; });
}

TEST(CpuOps, MatvecBf16) {
    Random random;
    for (const std::size_t cols : {std::size_t{2880}, std::size_t{37}}) {
        const std::size_t rows = 101;
        const auto w = random.bf16s(rows * cols);
        const auto bias = random.bf16s(rows);
        const auto x = random.floats(cols);
        std::vector<float> y(rows);
        matvec_bf16(w.data(), rows, cols, x, bias, y);
        std::vector<float> no_bias(rows);
        matvec_bf16(w.data(), rows, cols, x, {}, no_bias);
        for (std::size_t r = 0; r < rows; ++r) {
            double want = 0;
            double magnitude = 0;
            for (std::size_t c = 0; c < cols; ++c) {
                const double term = static_cast<double>(bf16_to_float(w[r * cols + c])) * x[c];
                want += term;
                magnitude += std::abs(term);
            }
            expect_close(no_bias[r], want, magnitude, "no bias", r);
            expect_close(y[r], want + bf16_to_float(bias[r]), magnitude, "bias", r);
        }
    }
}

// A BF16 batch runs products with different row counts in one parallel loop, with ranges
// that cross from one product into the next, and skips a product with no rows. Every row
// must still match a call of its own, bit for bit.
TEST(CpuOps, MatvecBf16BatchEqualsOneCallPerProduct) {
    const std::size_t cols = 80; // not a multiple of 16: the dot product's tail runs too
    const std::vector<std::size_t> rows = {70, 0, 9, 130};
    Random random;
    std::vector<std::vector<std::uint16_t>> weights(rows.size());
    std::vector<std::vector<std::uint16_t>> biases(rows.size());
    std::vector<std::vector<float>> xs(rows.size());
    std::vector<std::vector<float>> batch_y(rows.size());
    std::vector<Bf16Product> products(rows.size());
    for (std::size_t p = 0; p < rows.size(); ++p) {
        weights[p] = random.bf16s(rows[p] * cols);
        if (p != 2) { // product 2 has no bias
            biases[p] = random.bf16s(rows[p]);
        }
        xs[p] = random.floats(cols);
        batch_y[p].assign(rows[p], -1.0f);
        products[p] = {weights[p].data(), biases[p], xs[p], batch_y[p]};
    }
    matvec_bf16(products, cols);
    for (std::size_t p = 0; p < rows.size(); ++p) {
        std::vector<float> y(rows[p]);
        matvec_bf16(weights[p].data(), rows[p], cols, xs[p], biases[p], y);
        for (std::size_t r = 0; r < rows[p]; ++r) {
            EXPECT_EQ(std::bit_cast<std::uint32_t>(batch_y[p][r]),
                      std::bit_cast<std::uint32_t>(y[r]))
                << "product " << p << ", row " << r;
        }
    }
}

TEST(CpuOps, MatvecMxfp4MatchesTheDecoder) {
    std::mt19937_64 rng(5); // NOLINT(bugprone-random-generator-seed): repeatable failures
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> scale(117, 130); // 2^-10 .. 2^3, as in real weights
    const std::size_t rows = 67;
    const std::size_t cols = 2880;
    const std::size_t groups = cols / 32;
    std::vector<std::uint8_t> blocks(rows * groups * 16);
    std::vector<std::uint8_t> scales(rows * groups);
    for (auto& b : blocks) {
        b = static_cast<std::uint8_t>(byte(rng));
    }
    for (auto& s : scales) {
        s = static_cast<std::uint8_t>(scale(rng));
    }
    Random random;
    const auto x = random.floats(cols);
    const auto bias = random.bf16s(rows);
    std::vector<float> y(rows);
    matvec_mxfp4(blocks.data(), scales.data(), rows, cols, x, bias, y);

    std::vector<float> decoded(rows * cols);
    ASSERT_TRUE(dequant_mxfp4(blocks, scales, decoded));
    for (std::size_t r = 0; r < rows; ++r) {
        double want = bf16_to_float(bias[r]);
        double magnitude = 0;
        for (std::size_t c = 0; c < cols; ++c) {
            const double term = static_cast<double>(decoded[r * cols + c]) * x[c];
            want += term;
            magnitude += std::abs(term);
        }
        expect_close(y[r], want, magnitude, "mxfp4", r);
    }
}

// The NEON kernel decodes codes through byte tables (ADR-007). Each code, at even and odd
// positions and in both blocks, must give its exact E2M1 value times the block's scale.
TEST(CpuOps, MatvecMxfp4DecodesEveryCodeExactly) {
    const std::size_t rows = 16;
    const std::size_t cols = 64;
    std::vector<std::uint8_t> blocks(rows * 32);
    std::vector<std::uint8_t> scales(rows * 2);
    for (std::size_t r = 0; r < rows; ++r) {
        std::fill_n(blocks.begin() + static_cast<std::ptrdiff_t>(r * 32), 32,
                    static_cast<std::uint8_t>(r * 0x11)); // code r in both nibbles
        scales[r * 2] = 127;                              // 1
        scales[r * 2 + 1] = 129;                          // 4
    }
    for (const std::size_t j : std::to_array<std::size_t>({0, 1, 2, 17, 30, 31, 32, 33, 62, 63})) {
        std::vector<float> x(cols, 0.0f);
        x[j] = 1.0f;
        std::vector<float> y(rows);
        matvec_mxfp4(blocks.data(), scales.data(), rows, cols, x, {}, y);
        for (std::size_t r = 0; r < rows; ++r) {
            const float want =
                fp4_e2m1_to_float(static_cast<std::uint8_t>(r)) * (j < 32 ? 1.0f : 4.0f);
            EXPECT_EQ(y[r], want) << "code " << r << ", position " << j;
        }
    }
}

TEST(CpuOps, MatvecMxfp4NanScaleGivesNan) {
    std::vector<std::uint8_t> blocks(std::size_t{2} * 16, 0x22); // 1.0 everywhere
    std::vector<std::uint8_t> scales = {127, 0xFF};              // row 1 has the E8M0 NaN
    const std::vector<float> x(32, 1.0f);
    std::vector<float> y(2);
    matvec_mxfp4(blocks.data(), scales.data(), 2, 32, x, {}, y);
    EXPECT_EQ(y[0], 32.0f);
    EXPECT_TRUE(std::isnan(y[1]));
}

// A batch runs all its rows in one parallel loop, with ranges that cross from one product
// into the next when rows is not a multiple of the range size. Every row must still match
// a call of its own, bit for bit.
TEST(CpuOps, MatvecMxfp4BatchEqualsOneCallPerProduct) {
    std::mt19937_64 rng(9); // NOLINT(bugprone-random-generator-seed): repeatable failures
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> scale(117, 130);
    const std::size_t count = 3;
    const std::size_t rows = 45; // odd, and not a multiple of 32
    const std::size_t cols = 96;
    const std::size_t groups = cols / 32;
    Random random;
    std::vector<std::vector<std::uint8_t>> blocks(count);
    std::vector<std::vector<std::uint8_t>> scales(count);
    std::vector<std::vector<float>> xs(count);
    std::vector<std::vector<std::uint16_t>> biases(count);
    std::vector<float> batch_y(count * rows, -1.0f);
    std::vector<Mxfp4Product> products(count);
    for (std::size_t p = 0; p < count; ++p) {
        blocks[p].resize(rows * groups * 16);
        scales[p].resize(rows * groups);
        for (auto& b : blocks[p]) {
            b = static_cast<std::uint8_t>(byte(rng));
        }
        for (auto& s : scales[p]) {
            s = static_cast<std::uint8_t>(scale(rng));
        }
        xs[p] = random.floats(cols);
        if (p != 1) { // product 1 has no bias
            biases[p] = random.bf16s(rows);
        }
        products[p] = {blocks[p].data(), scales[p].data(), biases[p], xs[p],
                       std::span(batch_y).subspan(p * rows, rows)};
    }
    matvec_mxfp4(products, rows, cols);
    for (std::size_t p = 0; p < count; ++p) {
        std::vector<float> y(rows);
        matvec_mxfp4(blocks[p].data(), scales[p].data(), rows, cols, xs[p], biases[p], y);
        for (std::size_t r = 0; r < rows; ++r) {
            EXPECT_EQ(std::bit_cast<std::uint32_t>(batch_y[p * rows + r]),
                      std::bit_cast<std::uint32_t>(y[r]))
                << "product " << p << ", row " << r;
        }
    }
}

// Prefill in chunks (ADR-016): products for several tokens at once must give each token the
// same bits as a call for that token alone. 1 to 9 tokens cover every size of the groups of
// 4 and their remainders, and 80 columns run the dot product's tail.
TEST(CpuOps, MatmulBf16EqualsOneCallPerToken) {
    const std::size_t cols = 80;
    const std::vector<std::size_t> rows = {70, 0, 9, 130};
    Random random;
    std::vector<std::vector<std::uint16_t>> weights(rows.size());
    std::vector<std::vector<std::uint16_t>> biases(rows.size());
    for (std::size_t p = 0; p < rows.size(); ++p) {
        weights[p] = random.bf16s(rows[p] * cols);
        if (p != 2) { // product 2 has no bias
            biases[p] = random.bf16s(rows[p]);
        }
    }
    for (std::size_t tokens = 1; tokens <= 9; ++tokens) {
        std::vector<std::vector<float>> xs(rows.size());
        std::vector<std::vector<float>> ys(rows.size());
        std::vector<Bf16Product> products(rows.size());
        for (std::size_t p = 0; p < rows.size(); ++p) {
            xs[p] = random.floats(tokens * cols);
            ys[p].assign(tokens * rows[p], -1.0f);
            products[p] = {weights[p].data(), biases[p], xs[p], ys[p]};
        }
        matmul_bf16(products, cols, tokens);
        for (std::size_t p = 0; p < rows.size(); ++p) {
            for (std::size_t t = 0; t < tokens; ++t) {
                std::vector<float> y(rows[p]);
                matvec_bf16(weights[p].data(), rows[p], cols,
                            std::span(xs[p]).subspan(t * cols, cols), biases[p], y);
                for (std::size_t r = 0; r < rows[p]; ++r) {
                    ASSERT_EQ(std::bit_cast<std::uint32_t>(ys[p][t * rows[p] + r]),
                              std::bit_cast<std::uint32_t>(y[r]))
                        << tokens << " tokens: product " << p << ", token " << t << ", row " << r;
                }
            }
        }
    }
}

// The same for MXFP4: experts with different token counts in one parallel loop. 11 tokens
// make a group of 8 and a group of 3, and 1 token takes the pairs-of-rows path of decode.
// The tokens' rows lie in reverse order in memory, as scattered as in the runner.
TEST(CpuOps, MatmulMxfp4EqualsOneCallPerToken) {
    std::mt19937_64 rng(11); // NOLINT(bugprone-random-generator-seed): repeatable failures
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> scale(117, 130);
    const std::vector<std::size_t> tokens = {11, 1, 5, 8};
    const std::size_t rows = 45; // odd, and not a multiple of 32
    const std::size_t cols = 96;
    const std::size_t groups = cols / 32;
    Random random;
    const std::size_t count = tokens.size();
    std::vector<std::vector<std::uint8_t>> blocks(count);
    std::vector<std::vector<std::uint8_t>> scales(count);
    std::vector<std::vector<std::uint16_t>> biases(count);
    std::vector<std::vector<float>> xs(count);
    std::vector<std::vector<float>> ys(count);
    std::vector<std::vector<const float*>> x_rows(count);
    std::vector<std::vector<float*>> y_rows(count);
    std::vector<Mxfp4Tokens> products(count);
    for (std::size_t p = 0; p < count; ++p) {
        blocks[p].resize(rows * groups * 16);
        scales[p].resize(rows * groups);
        for (auto& b : blocks[p]) {
            b = static_cast<std::uint8_t>(byte(rng));
        }
        for (auto& s : scales[p]) {
            s = static_cast<std::uint8_t>(scale(rng));
        }
        if (p != 1) { // product 1 has no bias
            biases[p] = random.bf16s(rows);
        }
        xs[p] = random.floats(tokens[p] * cols);
        ys[p].assign(tokens[p] * rows, -1.0f);
        for (std::size_t t = 0; t < tokens[p]; ++t) {
            const std::size_t slot = tokens[p] - 1 - t; // token t lives in row slot
            x_rows[p].push_back(xs[p].data() + slot * cols);
            y_rows[p].push_back(ys[p].data() + slot * rows);
        }
        products[p] = {.blocks = blocks[p].data(),
                       .scales = scales[p].data(),
                       .bias = biases[p],
                       .x = x_rows[p],
                       .y = y_rows[p]};
    }
    matmul_mxfp4(products, rows, cols);
    for (std::size_t p = 0; p < count; ++p) {
        for (std::size_t slot = 0; slot < tokens[p]; ++slot) {
            std::vector<float> y(rows);
            matvec_mxfp4(blocks[p].data(), scales[p].data(), rows, cols,
                         std::span(xs[p]).subspan(slot * cols, cols), biases[p], y);
            for (std::size_t r = 0; r < rows; ++r) {
                ASSERT_EQ(std::bit_cast<std::uint32_t>(ys[p][slot * rows + r]),
                          std::bit_cast<std::uint32_t>(y[r]))
                    << "product " << p << ", token row " << slot << ", row " << r;
            }
        }
    }
}

TEST(CpuOps, RmsNorm) {
    Random random;
    const auto x = random.floats(2880);
    const auto w = random.bf16s(2880);
    std::vector<float> out(2880);
    rms_norm(x, w, 1e-5f, out);
    double sum = 0;
    for (const float v : x) {
        sum += static_cast<double>(v) * v;
    }
    const double scale = 1.0 / std::sqrt(sum / 2880.0 + 1e-5);
    for (std::size_t i = 0; i < x.size(); ++i) {
        EXPECT_NEAR(out[i], x[i] * scale * bf16_to_float(w[i]),
                    1e-5 * std::abs(x[i] * scale) + 1e-7);
    }
}

TEST(CpuOps, AttentionWithSinksAndGroupedHeads) {
    constexpr std::size_t kHeads = 4;
    constexpr std::size_t kKvHeads = 2;
    constexpr std::size_t kDim = 16;
    constexpr std::size_t kPositions = 5;
    Random random;
    const auto q = random.floats(kHeads * kDim);
    std::vector<std::vector<float>> k(kPositions);
    std::vector<std::vector<float>> v(kPositions);
    std::vector<const float*> keys;
    std::vector<const float*> values;
    for (std::size_t p = 0; p < kPositions; ++p) {
        k[p] = random.floats(kKvHeads * kDim);
        v[p] = random.floats(kKvHeads * kDim);
        keys.push_back(k[p].data());
        values.push_back(v[p].data());
    }
    const std::vector<std::uint16_t> sinks{to_bf16(0.5f), to_bf16(-1.0f), to_bf16(2.0f),
                                           to_bf16(30.0f)};
    std::vector<float> out(kHeads * kDim);
    attention(q, keys, values, sinks, kHeads, kKvHeads, kDim, out);

    for (std::size_t h = 0; h < kHeads; ++h) {
        const std::size_t g = h / (kHeads / kKvHeads);
        std::vector<double> score(kPositions);
        double total = std::exp(static_cast<double>(bf16_to_float(sinks[h])));
        for (std::size_t p = 0; p < kPositions; ++p) {
            double dot = 0;
            for (std::size_t d = 0; d < kDim; ++d) {
                dot += static_cast<double>(q[h * kDim + d]) * k[p][g * kDim + d];
            }
            score[p] = std::exp(dot / 4.0); // 1 / sqrt(16)
            total += score[p];
        }
        for (std::size_t d = 0; d < kDim; ++d) {
            double want = 0;
            for (std::size_t p = 0; p < kPositions; ++p) {
                want += score[p] / total * v[p][g * kDim + d];
            }
            EXPECT_NEAR(out[h * kDim + d], want, 1e-5) << "head " << h << " dim " << d;
        }
    }
    // Head 3 has a sink of 30: almost all weight goes to the sink, so the output is near 0.
    for (std::size_t d = 0; d < kDim; ++d) {
        EXPECT_NEAR(out[3 * kDim + d], 0.0f, 1e-6);
    }
}

TEST(CpuOps, TopKSoftmax) {
    const std::vector<float> logits{0.5f, 3.0f, -1.0f, 3.0f, 2.0f, 0.0f};
    std::vector<int> ids(3);
    std::vector<float> weights(3);
    top_k_softmax(logits, ids, weights);
    EXPECT_EQ(ids, (std::vector<int>{1, 3, 4})) << "on a tie the lower index comes first";
    const double total = 2 * std::exp(0.0) + std::exp(-1.0);
    EXPECT_NEAR(weights[0], 1.0 / total, 1e-6);
    EXPECT_NEAR(weights[1], 1.0 / total, 1e-6);
    EXPECT_NEAR(weights[2], std::exp(-1.0) / total, 1e-6);
}

TEST(CpuOps, SwiGluClampsAndInterleaves) {
    // Pairs of (gate, up).
    const std::vector<float> gate_up{1.0f, 2.0f, 9.0f, 0.0f, -3.0f, -9.0f, 0.0f, 0.5f};
    std::vector<float> out(4);
    swiglu(gate_up, 1.702f, 7.0f, out);
    const auto expected = [](double gate, double up) {
        gate = std::min(gate, 7.0);
        up = std::clamp(up, -7.0, 7.0);
        return gate / (1.0 + std::exp(-1.702 * gate)) * (up + 1.0);
    };
    EXPECT_NEAR(out[0], expected(1, 2), 1e-6);
    EXPECT_NEAR(out[1], expected(9, 0), 1e-5) << "gate clamped at 7";
    EXPECT_NEAR(out[2], expected(-3, -9), 1e-6) << "up clamped at -7";
    EXPECT_EQ(out[3], 0.0f) << "gate 0 gives 0";
}

} // namespace
} // namespace macinfer::cpu
