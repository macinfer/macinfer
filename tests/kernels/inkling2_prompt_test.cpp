// Tests for the prompt-pass kernels of Inkling-2-Mini (kernels/inkling2_matmul.h and
// inkling2_prompt.h, ADR-074), on random data.
//
// The matrix products must match a double-precision sum on the CPU, with the inputs rounded
// as the kernel rounds them. The block mix, the length limits and the router must give the
// same bits as the decode kernels run token by token. The convolutions and the attention
// must match them to float32 rounding, and the stored keys, values and states must be the
// rows that decode writes. The KV caches hold bfloat16 (ADR-080): the keys and values of a
// pass are rounded to bfloat16 values before the attention, as the runner rounds them.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "core/quant.hpp"
#include "experts/token_groups.hpp"
#include "kernels/gpu_fixture.hpp"
#include "kernels/inkling2_params.h"
#include "model/inkling2/ops.hpp"

namespace macinfer {
namespace {

using namespace kernels;

constexpr std::size_t kThreads = 256;
constexpr std::size_t kMatmulThreads = std::size_t{32} * MACINFER_INKLING2_MATMUL_SIMDGROUPS;

MTL::Size tiles(std::size_t tokens, std::size_t outputs) {
    return {(outputs + MACINFER_INKLING2_MATMUL_TILE_OUTPUTS - 1) /
                MACINFER_INKLING2_MATMUL_TILE_OUTPUTS,
            (tokens + MACINFER_INKLING2_MATMUL_TILE_TOKENS - 1) /
                MACINFER_INKLING2_MATMUL_TILE_TOKENS,
            1};
}

std::size_t groups_of(std::size_t values) {
    return (values + kThreads - 1) / kThreads;
}

std::uint32_t u32(std::size_t value) {
    return static_cast<std::uint32_t>(value);
}

// The bfloat16 bits of values that are bfloat16 values already, for example after
// inkling2::round_to_bf16.
std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        bits[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(values[i]) >> 16);
    }
    return bits;
}

class Inkling2PassKernels : public test::GpuFixture {
protected:
    std::mt19937 random_{20261127};

    std::vector<float> normal(std::size_t count, float scale = 1.0f) {
        std::normal_distribution<float> dist(0.0f, scale);
        std::vector<float> values(count);
        for (auto& v : values) {
            v = dist(random_);
        }
        return values;
    }

    std::vector<std::uint8_t> bytes(std::size_t count, int low = 0, int high = 255) {
        std::uniform_int_distribution<int> dist(low, high);
        std::vector<std::uint8_t> values(count);
        for (auto& v : values) {
            v = static_cast<std::uint8_t>(dist(random_));
        }
        return values;
    }

    // E4M3 codes without the NaN codes 0x7F and 0xFF, as in the release (ADR-069).
    std::vector<std::uint8_t> e4m3_codes(std::size_t count) {
        auto codes = bytes(count);
        for (auto& c : codes) {
            if ((c & 0x7F) == 0x7F) {
                c &= 0xFE;
            }
        }
        return codes;
    }

    // Random values that bfloat16 holds exactly, as the runner's keys and values of a pass.
    std::vector<float> normal_bf16(std::size_t count, float scale = 1.0f) {
        auto values = normal(count, scale);
        inkling2::round_to_bf16(values);
        return values;
    }

    // BF16 bits of random values, rounded to nearest.
    std::vector<std::uint16_t> bf16_values(std::size_t count) {
        const auto values = normal(count, 0.05f);
        std::vector<std::uint16_t> bits(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto u = std::bit_cast<std::uint32_t>(values[i]);
            bits[i] = static_cast<std::uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
        }
        return bits;
    }

    static float to_half(float v) { return static_cast<float>(static_cast<_Float16>(v)); }

    // Y = X W^T in double, with w(r, c) the weight, and the sum of the absolute terms.
    template <class W>
    static void reference(std::span<const float> x, std::size_t tokens, std::size_t rows,
                          std::size_t cols, W w, double factor, std::vector<double>& y,
                          std::vector<double>& magnitude) {
        y.assign(tokens * rows, 0.0);
        magnitude.assign(tokens * rows, 0.0);
        for (std::size_t t = 0; t < tokens; ++t) {
            for (std::size_t r = 0; r < rows; ++r) {
                double sum = 0.0;
                double m = 0.0;
                for (std::size_t c = 0; c < cols; ++c) {
                    const double term = w(r, c) * double{x[t * cols + c]};
                    sum += term;
                    m += std::abs(term);
                }
                y[t * rows + r] = sum * factor;
                magnitude[t * rows + r] = m * std::abs(factor);
            }
        }
    }

    static void expect_rows(std::span<const float> y, std::size_t y_stride,
                            const std::vector<double>& expected,
                            const std::vector<double>& magnitude, std::size_t tokens,
                            std::size_t rows) {
        for (std::size_t t = 0; t < tokens; ++t) {
            for (std::size_t r = 0; r < rows; ++r) {
                ASSERT_NEAR(y[t * y_stride + r], expected[t * rows + r],
                            test::sum_tolerance(magnitude[t * rows + r]))
                    << "token " << t << ", row " << r;
            }
        }
    }

    // A BF16 product: half or float inputs.
    void check_bf16(const char* kernel, std::size_t tokens, std::size_t rows, std::size_t cols,
                    bool half_inputs) {
        const auto w = bf16_values(rows * cols);
        auto x = normal(tokens * cols);
        if (half_inputs) {
            std::ranges::transform(x, x.begin(), to_half);
        }
        const std::size_t y_stride = rows + 7;
        std::vector<double> expected;
        std::vector<double> magnitude;
        reference(
            x, tokens, rows, cols,
            [&](std::size_t r, std::size_t c) { return double{bf16_to_float(w[r * cols + c])}; },
            1.0, expected, magnitude);
        std::vector<_Float16> halves(x.begin(), x.end());
        auto* xb = half_inputs ? upload(halves) : upload(x);
        auto* wb = upload(w);
        auto* yb = buffer(tokens * y_stride * 4);
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline(kernel),
                            {xb->gpuAddress(), wb->gpuAddress(), yb->gpuAddress(),
                             param(Inkling2MatmulParams{.tokens = u32(tokens),
                                                        .rows = u32(rows),
                                                        .cols = u32(cols),
                                                        .x_stride = u32(cols),
                                                        .y_stride = u32(y_stride),
                                                        .factor = 1.0f})},
                            tiles(tokens, rows), kMatmulThreads);
        });
        expect_rows(view<float>(yb), y_stride, expected, magnitude, tokens, rows);
    }
};

// 37 tokens and 200 outputs: two tiles of tokens and two of outputs, each cut at the edge.
TEST_F(Inkling2PassKernels, Bf16ProductsMatchTheCpu) {
    check_bf16("inkling2_matmul_bf16", 37, 200, 128, true);
    check_bf16("inkling2_matmul_bf16_f32", 37, 200, 128, false);
}

// The small products of the small model have as few as 8 inputs: a message gate of rank 8.
TEST_F(Inkling2PassKernels, FloatProductsTakeFewInputs) {
    check_bf16("inkling2_matmul_bf16_f32", 37, 64, 8, false);
    check_bf16("inkling2_matmul_bf16_f32", 5, 24, 64, false);
}

// An NVFP4 expert part of 192 x 128: two tiles of outputs, the second cut after 64 rows, and
// two steps of 64 inputs. The factor multiplies every output.
TEST_F(Inkling2PassKernels, Nvfp4ProductMatchesTheCpu) {
    const std::size_t tokens = 45;
    const std::size_t rows = 192;
    const std::size_t cols = 128;
    const float factor = 0.37f;
    const auto codes = bytes(rows * cols / 2);
    const auto scales = e4m3_codes(rows * cols / 16);
    auto x = normal(tokens * cols);
    std::ranges::transform(x, x.begin(), to_half);
    const auto weight = [&](std::size_t r, std::size_t c) {
        const std::uint8_t byte = codes[r * cols / 2 + c / 2];
        const std::uint8_t code = c % 2 == 0 ? byte & 15 : byte >> 4;
        return double{fp4_e2m1_to_float(code)} * fp8_e4m3_to_float(scales[r * cols / 16 + c / 16]);
    };
    std::vector<double> expected;
    std::vector<double> magnitude;
    reference(x, tokens, rows, cols, weight, factor, expected, magnitude);
    std::vector<_Float16> halves(x.begin(), x.end());
    auto* xb = upload(halves);
    auto* cb = upload(codes);
    auto* sb = upload(scales);
    auto* yb = buffer(tokens * rows * 4);
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("inkling2_matmul_nvfp4"),
                        {xb->gpuAddress(), cb->gpuAddress(), sb->gpuAddress(), yb->gpuAddress(),
                         param(Inkling2MatmulParams{.tokens = u32(tokens),
                                                    .rows = u32(rows),
                                                    .cols = u32(cols),
                                                    .x_stride = u32(cols),
                                                    .y_stride = u32(rows),
                                                    .factor = factor})},
                        tiles(tokens, rows), kMatmulThreads);
    });
    expect_rows(view<float>(yb), rows, expected, magnitude, tokens, rows);
}

// An MXFP8 expert part of 128 x 96: E4M3 values with an E8M0 scale per 32 values.
TEST_F(Inkling2PassKernels, Mxfp8ProductMatchesTheCpu) {
    const std::size_t tokens = 33;
    const std::size_t rows = 128;
    const std::size_t cols = 96;
    const auto values = e4m3_codes(rows * cols);
    const auto scales = bytes(rows * cols / 32, 120, 130);
    auto x = normal(tokens * cols);
    std::ranges::transform(x, x.begin(), to_half);
    const auto weight = [&](std::size_t r, std::size_t c) {
        return double{fp8_e4m3_to_float(values[r * cols + c])} *
               e8m0_to_float(scales[r * cols / 32 + c / 32]);
    };
    std::vector<double> expected;
    std::vector<double> magnitude;
    reference(x, tokens, rows, cols, weight, 1.0, expected, magnitude);
    std::vector<_Float16> halves(x.begin(), x.end());
    auto* xb = upload(halves);
    auto* vb = upload(values);
    auto* sb = upload(scales);
    auto* yb = buffer(tokens * rows * 4);
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("inkling2_matmul_mxfp8"),
                        {xb->gpuAddress(), vb->gpuAddress(), sb->gpuAddress(), yb->gpuAddress(),
                         param(Inkling2MatmulParams{.tokens = u32(tokens),
                                                    .rows = u32(rows),
                                                    .cols = u32(cols),
                                                    .x_stride = u32(cols),
                                                    .y_stride = u32(rows),
                                                    .factor = 1.0f})},
                        tiles(tokens, rows), kMatmulThreads);
    });
    expect_rows(view<float>(yb), rows, expected, magnitude, tokens, rows);
}

// The convolutions of a pass against the decode kernels token by token. The state is the
// same, bit for bit. The outputs can differ in the last bit: with fast math, the compiler
// fuses the products of the two kernels in other ways.
TEST_F(Inkling2PassKernels, ConvolutionsMatchDecode) {
    const std::size_t tokens = 13;
    const std::size_t channels = 40;
    const std::size_t taps = 4;
    const std::size_t heads = 4;
    for (const bool dynamic : {false, true}) {
        const auto x = normal(tokens * channels);
        const auto state = normal((taps - 1) * channels);
        const auto weight = normal(taps * channels, 0.5f);
        const auto token_taps = normal(tokens * heads * taps, 0.5f);
        const float norm = std::sqrt(static_cast<float>(dynamic ? 2 * taps + 1 : taps + 1));
        auto* pass_x = upload(x);
        auto* pass_state = upload(state);
        auto* decode_x = upload(x);
        auto* decode_state = upload(state);
        auto* wb = upload(weight);
        auto* tb = upload(token_taps);
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("inkling2_conv_pass"),
                            {pass_x->gpuAddress(), pass_state->gpuAddress(), wb->gpuAddress(),
                             tb->gpuAddress(),
                             param(Inkling2ConvPassParams{.channels = u32(channels),
                                                          .taps = u32(taps),
                                                          .heads = u32(dynamic ? heads : 1),
                                                          .dynamic = dynamic ? 1U : 0U,
                                                          .tokens = u32(tokens),
                                                          .norm = norm})},
                            groups_of(channels), kThreads);
            for (std::size_t t = 0; t < tokens; ++t) {
                const Inkling2ConvParams p{.channels = u32(channels),
                                           .taps = u32(taps),
                                           .heads = u32(dynamic ? heads : 1),
                                           .dynamic = dynamic ? 1U : 0U,
                                           .norm = norm,
                                           .pad = 0};
                const MTL::GPUAddress row = decode_x->gpuAddress() + t * channels * 4;
                if (dynamic) {
                    metal::dispatch(encoder, table, pipeline("inkling2_dynamic_conv"),
                                    {row, decode_state->gpuAddress(), wb->gpuAddress(),
                                     tb->gpuAddress() + t * heads * taps * 4, param(p)},
                                    groups_of(channels), kThreads);
                } else {
                    metal::dispatch(encoder, table, pipeline("inkling2_short_conv"),
                                    {row, decode_state->gpuAddress(), wb->gpuAddress(), param(p)},
                                    groups_of(channels), kThreads);
                }
                metal::barrier(encoder);
            }
        });
        const auto pass_out = view<float>(pass_x);
        const auto decode_out = view<float>(decode_x);
        for (std::size_t i = 0; i < pass_out.size(); ++i) {
            ASSERT_NEAR(pass_out[i], decode_out[i], 1e-6 * (1.0 + std::abs(decode_out[i])))
                << "dynamic " << dynamic << ", token " << i / channels << ", channel "
                << i % channels;
        }
        EXPECT_TRUE(std::ranges::equal(view<float>(pass_state), view<float>(decode_state)))
            << "dynamic " << dynamic;
    }
}

// The block mix of 5 tokens with 3 blocks, the extra row and 2 queries, against the decode
// kernel token by token. The pass keeps the blocks of all tokens block after block.
TEST_F(Inkling2PassKernels, BlockMixMatchesDecodeBitForBit) {
    const std::size_t tokens = 5;
    const std::size_t dim = 300;
    const std::size_t blocks = 3;
    const std::size_t queries = 2;
    const auto pass_blocks = normal(blocks * tokens * dim); // [block][token][dim]
    const auto extra = normal(tokens * dim);
    const auto query = normal(queries * dim);
    // The decode kernel reads one token's blocks next to each other.
    std::vector<float> token_blocks(tokens * blocks * dim);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t s = 0; s < blocks; ++s) {
            std::copy_n(pass_blocks.begin() + static_cast<std::ptrdiff_t>((s * tokens + t) * dim),
                        dim,
                        token_blocks.begin() + static_cast<std::ptrdiff_t>((t * blocks + s) * dim));
        }
    }
    auto* bb = upload(pass_blocks);
    auto* tb = upload(token_blocks);
    auto* eb = upload(extra);
    auto* qb = upload(query);
    auto* pass_out = buffer(queries * tokens * dim * 4);
    auto* decode_out = buffer(tokens * queries * dim * 4);
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("inkling2_block_mix_pass"),
                        {bb->gpuAddress(), eb->gpuAddress(), qb->gpuAddress(),
                         pass_out->gpuAddress(),
                         param(Inkling2BlockMixPassParams{.dim = u32(dim),
                                                          .blocks = u32(blocks),
                                                          .has_extra = 1,
                                                          .queries = u32(queries),
                                                          .tokens = u32(tokens),
                                                          .block_stride = u32(tokens * dim),
                                                          .eps = 1e-6f,
                                                          .pad = 0})},
                        MTL::Size{tokens, queries, 1}, kThreads);
        for (std::size_t t = 0; t < tokens; ++t) {
            metal::dispatch(encoder, table, pipeline("inkling2_block_mix"),
                            {tb->gpuAddress() + t * blocks * dim * 4,
                             eb->gpuAddress() + t * dim * 4, qb->gpuAddress(),
                             decode_out->gpuAddress() + t * queries * dim * 4,
                             param(Inkling2BlockMixParams{.dim = u32(dim),
                                                          .blocks = u32(blocks),
                                                          .has_extra = 1,
                                                          .queries = u32(queries),
                                                          .eps = 1e-6f,
                                                          .pad = 0})},
                            queries, kThreads);
        }
    });
    const auto got = view<float>(pass_out);
    const auto want = view<float>(decode_out);
    for (std::size_t q = 0; q < queries; ++q) {
        for (std::size_t t = 0; t < tokens; ++t) {
            for (std::size_t i = 0; i < dim; ++i) {
                ASSERT_EQ(got[(q * tokens + t) * dim + i], want[(t * queries + q) * dim + i])
                    << "query " << q << ", token " << t << ", value " << i;
            }
        }
    }
}

// The length limits of 6 tokens with 3 heads each: the queries with a learned scale and
// each token's log scaling (mode 0), and the values' RMS norm (mode 1).
TEST_F(Inkling2PassKernels, HeadLimitsMatchDecodeBitForBit) {
    const std::size_t tokens = 6;
    const std::size_t per_token = 3;
    const std::size_t dim = 128;
    const auto x = normal(tokens * per_token * dim, 4.0f);
    const auto scale = normal(per_token * dim, 1.0f);
    const std::vector<float> factors{1.0f, 1.0f, 1.03f, 1.07f, 1.1f, 1.2f};
    for (const std::uint32_t mode : {0U, 1U}) {
        auto* in = upload(x);
        auto* sb = upload(scale);
        auto* fb = upload(factors);
        auto* pass_out = buffer(x.size() * 4);
        auto* decode_out = buffer(x.size() * 4);
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("inkling2_head_limit_pass"),
                            {in->gpuAddress(), sb->gpuAddress(), fb->gpuAddress(),
                             pass_out->gpuAddress(),
                             param(Inkling2HeadLimitPassParams{.rows = u32(tokens * per_token),
                                                               .dim = u32(dim),
                                                               .mode = mode,
                                                               .has_scale = mode == 0 ? 1U : 0U,
                                                               .per_token = u32(per_token),
                                                               .has_factors = mode == 0 ? 1U : 0U,
                                                               .limit = 5.0f,
                                                               .eps = 1e-6f})},
                            tokens * per_token, 32);
            for (std::size_t t = 0; t < tokens; ++t) {
                const std::uint64_t at = t * per_token * dim * 4;
                metal::dispatch(
                    encoder, table, pipeline("inkling2_head_limit"),
                    {in->gpuAddress() + at, sb->gpuAddress(), decode_out->gpuAddress() + at,
                     param(Inkling2HeadLimitParams{.rows = u32(per_token),
                                                   .dim = u32(dim),
                                                   .mode = mode,
                                                   .has_scale = mode == 0 ? 1U : 0U,
                                                   .limit = 5.0f,
                                                   .factor = mode == 0 ? factors[t] : 1.0f,
                                                   .eps = 1e-6f,
                                                   .pad = 0})},
                    per_token, 32);
            }
        });
        EXPECT_TRUE(std::ranges::equal(view<float>(pass_out), view<float>(decode_out)))
            << "mode " << mode;
    }
}

// The keys and values go into the bfloat16 cache (ADR-080). Decode writes them with
// inkling2_head_limit_bf16, a pass rounds them in place with inkling2_head_limit_pass_rounded.
// Both must give the float32 kernel's result rounded as the CPU reference rounds it.
TEST_F(Inkling2PassKernels, KeyAndValueLimitsRoundLikeTheCpu) {
    const std::size_t rows = 12;
    const std::size_t dim = 128;
    const auto x = normal(rows * dim, 4.0f);
    for (const std::uint32_t mode : {0U, 1U}) {
        auto* in = upload(x);
        auto* exact = buffer(x.size() * 4);
        auto* decode_out = buffer(x.size() * 2);
        auto* pass_out = buffer(x.size() * 4);
        const Inkling2HeadLimitParams decode{.rows = u32(rows),
                                             .dim = u32(dim),
                                             .mode = mode,
                                             .has_scale = 0,
                                             .limit = 5.0f,
                                             .factor = 1.0f,
                                             .eps = 1e-6f,
                                             .pad = 0};
        run([&](auto* encoder, auto* table) {
            for (const auto& [kernel, out] : {std::pair{"inkling2_head_limit", exact},
                                              {"inkling2_head_limit_bf16", decode_out}}) {
                metal::dispatch(
                    encoder, table, pipeline(kernel),
                    {in->gpuAddress(), in->gpuAddress(), out->gpuAddress(), param(decode)}, rows,
                    32);
            }
            metal::dispatch(encoder, table, pipeline("inkling2_head_limit_pass_rounded"),
                            {in->gpuAddress(), in->gpuAddress(), in->gpuAddress(),
                             pass_out->gpuAddress(),
                             param(Inkling2HeadLimitPassParams{.rows = u32(rows),
                                                               .dim = u32(dim),
                                                               .mode = mode,
                                                               .has_scale = 0,
                                                               .per_token = u32(rows),
                                                               .has_factors = 0,
                                                               .limit = 5.0f,
                                                               .eps = 1e-6f})},
                            rows, 32);
        });
        const auto e = view<float>(exact);
        std::vector<float> want(e.begin(), e.end());
        inkling2::round_to_bf16(want);
        const auto pass = view<float>(pass_out);
        EXPECT_TRUE(std::ranges::equal(pass, want)) << "mode " << mode;
        EXPECT_TRUE(std::ranges::equal(view<std::uint16_t>(decode_out), bf16_bits(want)))
            << "mode " << mode;
    }
}

// The router of 7 tokens over 128 experts, 8 each, against the decode kernel token by token.
TEST_F(Inkling2PassKernels, RouterMatchesDecodeBitForBit) {
    const std::size_t tokens = 7;
    const std::size_t experts = 128;
    const std::size_t k = 8;
    const auto logits = normal(tokens * experts, 2.0f);
    const auto bias = normal(experts, 0.1f);
    auto* lb = upload(logits);
    auto* bb = upload(bias);
    auto* pass_ids = buffer(tokens * k * 4);
    auto* pass_weights = buffer(tokens * k * 4);
    auto* decode_ids = buffer(tokens * k * 4);
    auto* decode_weights = buffer(tokens * k * 4);
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("inkling2_route_pass"),
                        {lb->gpuAddress(), bb->gpuAddress(), pass_ids->gpuAddress(),
                         pass_weights->gpuAddress(),
                         param(Inkling2RoutePassParams{.experts = u32(experts),
                                                       .k = u32(k),
                                                       .route_scale = 8.0f,
                                                       .tokens = u32(tokens)})},
                        tokens, MACINFER_INKLING2_ROUTER_THREADS);
        for (std::size_t t = 0; t < tokens; ++t) {
            metal::dispatch(
                encoder, table, pipeline("inkling2_route"),
                {lb->gpuAddress() + t * experts * 4, bb->gpuAddress(), lb->gpuAddress(),
                 decode_ids->gpuAddress() + t * k * 4, decode_weights->gpuAddress() + t * k * 4,
                 param(Inkling2RouteParams{
                     .experts = u32(experts), .k = u32(k), .route_scale = 8.0f, .has_bonus = 0})},
                1, MACINFER_INKLING2_ROUTER_THREADS);
        }
    });
    EXPECT_TRUE(std::ranges::equal(view<std::int32_t>(pass_ids), view<std::int32_t>(decode_ids)));
    EXPECT_TRUE(std::ranges::equal(view<float>(pass_weights), view<float>(decode_weights)));
}

// The attention of a pass of 20 tokens after 9 positions in the cache, against the decode
// kernel token by token. A window layer keeps a ring of 6 rows, so the pass reads the ring
// only for the first tokens. A global layer keeps every row. Then the stored rows must be
// those that decode wrote. Decode stores each token's row with inkling2_kv_store_pass of one
// token, which converts it to bfloat16 as inkling2_head_limit_bf16 does.
TEST_F(Inkling2PassKernels, AttentionMatchesDecode) {
    const std::size_t before = 9;
    const std::size_t tokens = 20;
    const std::size_t heads = 6;
    const std::size_t kv_heads = 2;
    const std::size_t dim = 128;
    const std::size_t rel_dim = 16;
    const std::size_t extent = 8;
    const std::size_t kv = kv_heads * dim;
    for (const std::size_t ring : {std::size_t{6}, std::size_t{0}}) {
        const std::size_t rows = ring > 0 ? ring : before + tokens;
        const auto cache_k = bf16_bits(normal_bf16(rows * kv));
        const auto cache_v = bf16_bits(normal_bf16(rows * kv));
        const auto pass_k = normal_bf16(tokens * kv);
        const auto pass_v = normal_bf16(tokens * kv);
        const auto q = normal(tokens * heads * dim, 0.2f);
        const auto rel = normal(tokens * heads * rel_dim, 0.5f);
        const auto rel_proj = normal(rel_dim * extent, 0.5f);
        const auto sinks = normal(tokens * heads);
        const auto gate = normal(tokens * heads * dim);
        auto* pkb = upload(pass_k);
        auto* pvb = upload(pass_v);
        auto* qb = upload(q);
        auto* rb = upload(rel);
        auto* rpb = upload(rel_proj);
        auto* sb = upload(sinks);
        auto* gb = upload(gate);
        auto* pass_ck = upload(cache_k);
        auto* pass_cv = upload(cache_v);
        auto* decode_ck = upload(cache_k);
        auto* decode_cv = upload(cache_v);
        auto* pass_out = buffer(tokens * heads * dim * 4);
        auto* decode_out = buffer(tokens * heads * dim * 4);
        const float scaling = 1.0f / std::sqrt(static_cast<float>(dim));
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("inkling2_attention_pass"),
                            {qb->gpuAddress(), pass_ck->gpuAddress(), pass_cv->gpuAddress(),
                             pkb->gpuAddress(), pvb->gpuAddress(), rb->gpuAddress(),
                             rpb->gpuAddress(), sb->gpuAddress(), gb->gpuAddress(),
                             pass_out->gpuAddress(),
                             param(Inkling2AttentionPassParams{.heads = u32(heads),
                                                               .kv_heads = u32(kv_heads),
                                                               .head_dim = u32(dim),
                                                               .rel_dim = u32(rel_dim),
                                                               .extent = u32(extent),
                                                               .tokens = u32(tokens),
                                                               .start = u32(before),
                                                               .ring = u32(ring),
                                                               .window = u32(ring),
                                                               .scaling = scaling})},
                            MTL::Size{kv_heads,
                                      (tokens + MACINFER_INKLING2_PASS_TOKENS - 1) /
                                          MACINFER_INKLING2_PASS_TOKENS,
                                      1},
                            std::size_t{32} * MACINFER_INKLING2_PASS_TOKENS);
            metal::barrier(encoder);
            metal::dispatch(encoder, table, pipeline("inkling2_kv_store_pass"),
                            {pkb->gpuAddress(), pvb->gpuAddress(), pass_ck->gpuAddress(),
                             pass_cv->gpuAddress(),
                             param(Inkling2KvStoreParams{.dim = u32(kv),
                                                         .tokens = u32(tokens),
                                                         .start = u32(before),
                                                         .ring = u32(ring)})},
                            groups_of(tokens * kv), kThreads);
            for (std::size_t t = 0; t < tokens; ++t) {
                const std::size_t position = before + t;
                metal::dispatch(
                    encoder, table, pipeline("inkling2_kv_store_pass"),
                    {pkb->gpuAddress() + t * kv * 4, pvb->gpuAddress() + t * kv * 4,
                     decode_ck->gpuAddress(), decode_cv->gpuAddress(),
                     param(Inkling2KvStoreParams{
                         .dim = u32(kv), .tokens = 1, .start = u32(position), .ring = u32(ring)})},
                    groups_of(kv), kThreads);
                metal::barrier(encoder);
                const std::size_t seen = position + 1;
                const std::size_t count = ring > 0 ? std::min(seen, ring) : seen;
                metal::dispatch(encoder, table, pipeline("inkling2_attention"),
                                {qb->gpuAddress() + t * heads * dim * 4, decode_ck->gpuAddress(),
                                 decode_cv->gpuAddress(),
                                 rb->gpuAddress() + t * heads * rel_dim * 4, rpb->gpuAddress(),
                                 sb->gpuAddress() + t * heads * 4,
                                 gb->gpuAddress() + t * heads * dim * 4,
                                 decode_out->gpuAddress() + t * heads * dim * 4,
                                 param(Inkling2AttentionParams{.heads = u32(heads),
                                                               .kv_heads = u32(kv_heads),
                                                               .head_dim = u32(dim),
                                                               .rel_dim = u32(rel_dim),
                                                               .extent = u32(extent),
                                                               .count = u32(count),
                                                               .position = u32(position),
                                                               .ring = u32(ring),
                                                               .scaling = scaling,
                                                               .pad = 0})},
                                heads, kThreads);
                metal::barrier(encoder);
            }
        });
        const auto got = view<float>(pass_out);
        const auto want = view<float>(decode_out);
        for (std::size_t i = 0; i < got.size(); ++i) {
            ASSERT_NEAR(got[i], want[i], 2e-6 + 2e-6 * std::abs(want[i]))
                << "ring " << ring << ", token " << i / (heads * dim) << ", value "
                << i % (heads * dim);
        }
        EXPECT_TRUE(
            std::ranges::equal(view<std::uint16_t>(pass_ck), view<std::uint16_t>(decode_ck)))
            << "ring " << ring;
        EXPECT_TRUE(
            std::ranges::equal(view<std::uint16_t>(pass_cv), view<std::uint16_t>(decode_cv)))
            << "ring " << ring;
    }
}

// The attention on the matrix units against inkling2_attention_pass, for a pass of 100 tokens
// after 200 positions. A window layer of 96 positions reads its staged keys and values: the
// ring's rows before the pass, the pass's own rows, and zeros where the ring has no row. A
// global layer reads its cache, with the pass's rows stored first. The extent of 80 leaves
// the farthest keys without a bias. The half weights round each weight to 11 bits.
TEST_F(Inkling2PassKernels, TiledAttentionMatchesThePassKernel) {
    const std::size_t before = 200;
    const std::size_t tokens = 100;
    const std::size_t heads = 6;
    const std::size_t kv_heads = 2;
    const std::size_t dim = 128;
    const std::size_t rel_dim = 16;
    const std::size_t extent = 80;
    const std::size_t kv = kv_heads * dim;
    const std::size_t keys_tile = MACINFER_INKLING2_TILED_KEYS;
    const auto q = normal(tokens * heads * dim, 0.2f);
    const auto rel = normal(tokens * heads * rel_dim, 0.5f);
    const auto rel_proj = normal(rel_dim * extent, 0.5f);
    std::vector<float> rel_profiles(extent * rel_dim);
    for (std::size_t r = 0; r < rel_dim; ++r) {
        for (std::size_t d = 0; d < extent; ++d) {
            rel_profiles[d * rel_dim + r] = rel_proj[r * extent + d];
        }
    }
    const auto sinks = normal(tokens * heads);
    const auto gate = normal(tokens * heads * dim);
    const auto pass_k = normal_bf16(tokens * kv);
    const auto pass_v = normal_bf16(tokens * kv);
    const float scaling = 1.0f / std::sqrt(static_cast<float>(dim));
    for (const std::size_t window : {std::size_t{96}, std::size_t{0}}) {
        const std::size_t cache_rows =
            window > 0 ? window : (before + tokens + keys_tile - 1) / keys_tile * keys_tile;
        auto cache_k = normal_bf16(cache_rows * kv);
        auto cache_v = normal_bf16(cache_rows * kv);
        if (window == 0) {
            // The global cache past the pass's rows is cleared, as the runner does.
            std::fill(cache_k.begin() + static_cast<std::ptrdiff_t>(before * kv), cache_k.end(),
                      0.0f);
            std::fill(cache_v.begin() + static_cast<std::ptrdiff_t>(before * kv), cache_v.end(),
                      0.0f);
        }
        const std::size_t first = window > 0 && before + 1 > window ? before + 1 - window : 0;
        const std::size_t base = window > 0 ? first / keys_tile * keys_tile : 0;
        const std::size_t staged = (before + tokens - base + keys_tile - 1) / keys_tile * keys_tile;
        auto* qb = upload(q);
        auto* rb = upload(rel);
        auto* rpb = upload(rel_proj);
        auto* rtb = upload(rel_profiles);
        auto* sb = upload(sinks);
        auto* gb = upload(gate);
        auto* pkb = upload(pass_k);
        auto* pvb = upload(pass_v);
        auto* ckb = upload(bf16_bits(cache_k));
        auto* cvb = upload(bf16_bits(cache_v));
        auto* stage_k = buffer(staged * kv * 2);
        auto* stage_v = buffer(staged * kv * 2);
        auto* want = buffer(tokens * heads * dim * 4);
        auto* got = buffer(tokens * heads * dim * 4);
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("inkling2_attention_pass"),
                            {qb->gpuAddress(), ckb->gpuAddress(), cvb->gpuAddress(),
                             pkb->gpuAddress(), pvb->gpuAddress(), rb->gpuAddress(),
                             rpb->gpuAddress(), sb->gpuAddress(), gb->gpuAddress(),
                             want->gpuAddress(),
                             param(Inkling2AttentionPassParams{.heads = u32(heads),
                                                               .kv_heads = u32(kv_heads),
                                                               .head_dim = u32(dim),
                                                               .rel_dim = u32(rel_dim),
                                                               .extent = u32(extent),
                                                               .tokens = u32(tokens),
                                                               .start = u32(before),
                                                               .ring = u32(window),
                                                               .window = u32(window),
                                                               .scaling = scaling})},
                            MTL::Size{kv_heads,
                                      (tokens + MACINFER_INKLING2_PASS_TOKENS - 1) /
                                          MACINFER_INKLING2_PASS_TOKENS,
                                      1},
                            std::size_t{32} * MACINFER_INKLING2_PASS_TOKENS);
            metal::barrier(encoder);
            MTL::GPUAddress keys = ckb->gpuAddress();
            MTL::GPUAddress values = cvb->gpuAddress();
            std::size_t capacity = cache_rows;
            if (window > 0) {
                metal::dispatch(encoder, table, pipeline("inkling2_stage_pass"),
                                {ckb->gpuAddress(), cvb->gpuAddress(), pkb->gpuAddress(),
                                 pvb->gpuAddress(), stage_k->gpuAddress(), stage_v->gpuAddress(),
                                 param(Inkling2StageParams{.dim = u32(kv),
                                                           .rows = u32(staged),
                                                           .base = u32(base),
                                                           .start = u32(before),
                                                           .ring = u32(window),
                                                           .tokens = u32(tokens)})},
                                groups_of(staged * kv), kThreads);
                keys = stage_k->gpuAddress();
                values = stage_v->gpuAddress();
                capacity = staged;
            } else {
                metal::dispatch(
                    encoder, table, pipeline("inkling2_kv_store_pass"),
                    {pkb->gpuAddress(), pvb->gpuAddress(), ckb->gpuAddress(), cvb->gpuAddress(),
                     param(Inkling2KvStoreParams{
                         .dim = u32(kv), .tokens = u32(tokens), .start = u32(before), .ring = 0})},
                    groups_of(tokens * kv), kThreads);
            }
            metal::barrier(encoder);
            metal::dispatch(encoder, table, pipeline("inkling2_attention_tiled"),
                            {qb->gpuAddress(), keys, values, rb->gpuAddress(), rtb->gpuAddress(),
                             sb->gpuAddress(), gb->gpuAddress(), got->gpuAddress(),
                             param(Inkling2TiledAttentionParams{.heads = u32(heads),
                                                                .kv_heads = u32(kv_heads),
                                                                .rel_dim = u32(rel_dim),
                                                                .extent = u32(extent),
                                                                .tokens = u32(tokens),
                                                                .start = u32(before),
                                                                .window = u32(window),
                                                                .base = u32(base),
                                                                .capacity = u32(capacity),
                                                                .scaling = scaling})},
                            MTL::Size{heads,
                                      (tokens + MACINFER_INKLING2_TILED_ROWS - 1) /
                                          MACINFER_INKLING2_TILED_ROWS,
                                      1},
                            std::size_t{32} * MACINFER_INKLING2_TILED_SIMDGROUPS);
        });
        const auto g = view<float>(got);
        const auto w = view<float>(want);
        double worst = 0.0;
        for (std::size_t i = 0; i < w.size(); ++i) {
            worst = std::max(worst, std::abs(double{g[i]} - w[i]) / (1.0 + std::abs(w[i])));
        }
        // Measured on 2026-11-28 on the M5 Pro: 9.7e-5 with the window, 6.8e-5 without.
        EXPECT_LE(worst, 5e-4) << "window " << window;
    }
}

// The experts of 6 tokens, 3 each of 5 experts, in two chunks of groups. Each token's sum
// must add its experts' outputs times their weights in order of expert id.
TEST_F(Inkling2PassKernels, ExpertSumsAddInExpertOrder) {
    const std::size_t tokens = 6;
    const std::size_t k = 3;
    const std::size_t hidden = 40;
    const std::vector<std::int32_t> ids{4, 0, 2, 1, 3, 0, 2, 4, 1, 0, 1, 2, 3, 4, 0, 1, 4, 3};
    auto grouped = experts::group_tokens(ids, k, 5);
    ASSERT_TRUE(grouped) << grouped.error().describe();
    const auto weights = normal(tokens * k);
    const std::size_t choices = tokens * k;
    const auto down = normal(choices * hidden);
    std::vector<float> expected(tokens * hidden, 0.0f);
    for (std::size_t t = 0; t < tokens; ++t) {
        std::vector<std::size_t> order{0, 1, 2};
        std::ranges::sort(
            order, [&](std::size_t a, std::size_t b) { return ids[t * k + a] < ids[t * k + b]; });
        for (std::size_t d = 0; d < hidden; ++d) {
            float sum = 0.0f;
            for (const std::size_t r : order) {
                sum += down[grouped->rows[t * k + r] * hidden + d] * weights[t * k + r];
            }
            expected[t * hidden + d] = sum;
        }
    }
    auto* ib = upload(ids);
    auto* rb = upload(grouped->rows);
    auto* wb = upload(weights);
    auto* db = upload(down);
    auto* sum = buffer(tokens * hidden * 4);
    std::ranges::fill(view<float>(sum), 1e9f); // a first chunk must not add to an old value
    const auto& groups = grouped->groups;
    run([&](auto* encoder, auto* table) {
        for (const auto [first, end] : {std::pair<std::size_t, std::size_t>{0, 2}, {2, 5}}) {
            const std::uint32_t row0 = groups[first].first;
            const std::uint32_t rows = groups[end - 1].first + groups[end - 1].count - row0;
            metal::dispatch(encoder, table, pipeline("inkling2_expert_accumulate"),
                            {ib->gpuAddress(), rb->gpuAddress(), wb->gpuAddress(),
                             db->gpuAddress() + std::uint64_t{row0} * hidden * 4, sum->gpuAddress(),
                             param(Inkling2ExpertAccumulateParams{.k = u32(k),
                                                                  .hidden = u32(hidden),
                                                                  .tokens = u32(tokens),
                                                                  .first = row0,
                                                                  .rows = rows,
                                                                  .pad = 0})},
                            groups_of(tokens * hidden), kThreads);
            metal::barrier(encoder);
        }
    });
    const auto got = view<float>(sum);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        ASSERT_NEAR(got[i], expected[i], 1e-5 * (1.0 + std::abs(expected[i]))) << "value " << i;
    }
}

} // namespace
} // namespace macinfer
