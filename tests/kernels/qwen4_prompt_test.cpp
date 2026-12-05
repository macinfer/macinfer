// Tests for the kernels of the Qwen 4 prompt passes on random data (kernels/qwen4_matmul.h,
// kernels/qwen4_prompt.h): the BF16 and FP8 products against linear() in
// src/model/qwen4/linear.hpp, and the passes of the convolution and the DeltaNet against their
// decode kernels run token by token. The runner's own test (qwen4_gpu_test.cpp) checks a whole
// pass against decode.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "kernels/gpu_fixture.hpp"
#include "kernels/qwen4_params.h"
#include "model/deepseek_v4_fixture.hpp"
#include "model/qwen4/linear.hpp"
#include "test_support.hpp"

namespace macinfer {
namespace {

using namespace kernels;

constexpr std::size_t kThreads = MACINFER_QWEN4_THREADS;
constexpr std::size_t kMatmulThreads = std::size_t{32} * MACINFER_QWEN4_MATMUL_SIMDGROUPS;

std::uint32_t u32(std::size_t value) {
    return static_cast<std::uint32_t>(value);
}

std::uint16_t to_bf16(float value) {
    const auto u = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

std::uint16_t to_half_bits(float value) {
    return std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
}

MTL::Size tiles(std::size_t tokens, std::size_t outputs) {
    return {(outputs + MACINFER_QWEN4_MATMUL_TILE_OUTPUTS - 1) / MACINFER_QWEN4_MATMUL_TILE_OUTPUTS,
            (tokens + MACINFER_QWEN4_MATMUL_TILE_TOKENS - 1) / MACINFER_QWEN4_MATMUL_TILE_TOKENS,
            1};
}

class Qwen4PromptKernels : public test::GpuFixture {
protected:
    std::mt19937 random_{20261205};

    std::vector<float> normal(std::size_t count, float scale = 1.0f) {
        std::normal_distribution<float> dist(0.0f, scale);
        std::vector<float> values(count);
        for (auto& v : values) {
            v = dist(random_);
        }
        return values;
    }

    // The largest error of a row, relative to the row's largest value.
    static float row_error(std::span<const float> got, std::span<const float> want,
                           std::size_t row) {
        float worst = 0.0f;
        for (std::size_t begin = 0; begin < want.size(); begin += row) {
            float peak = 1e-30f;
            float error = 0.0f;
            for (std::size_t i = begin; i < begin + row; ++i) {
                peak = std::max(peak, std::fabs(want[i]));
                error = std::max(error, std::fabs(got[i] - want[i]));
            }
            worst = std::max(worst, error / peak);
        }
        return worst;
    }

    // Y = X W^T with a BF16 W, on float and on half inputs.
    void bf16_matmul(std::size_t tokens, std::size_t rows, std::size_t cols) {
        const auto w = normal(rows * cols, 0.05f);
        std::vector<std::uint16_t> wb(w.size());
        std::ranges::transform(w, wb.begin(), to_bf16);
        const auto x = normal(tokens * cols);
        std::vector<float> expected(tokens * rows);
        const qwen4::Bf16Matrix matrix{
            .bytes = std::span(reinterpret_cast<const std::uint8_t*>(wb.data()), wb.size() * 2),
            .rows = rows,
            .cols = cols};
        for (std::size_t t = 0; t < tokens; ++t) {
            const auto y = qwen4::linear(matrix, std::span(x).subspan(t * cols, cols));
            std::ranges::copy(y, expected.begin() + static_cast<std::ptrdiff_t>(t * rows));
        }
        std::vector<std::uint16_t> xh(x.size());
        std::ranges::transform(x, xh.begin(), to_half_bits);
        auto* wbuf = upload(wb);
        auto* xf = upload(x);
        auto* xhb = upload(xh);
        for (const bool half : {false, true}) {
            auto* yb = buffer(tokens * rows * sizeof(float));
            const Qwen4MatmulParams p{.tokens = u32(tokens),
                                      .rows = u32(rows),
                                      .cols = u32(cols),
                                      .x_stride = u32(cols),
                                      .y_stride = u32(rows),
                                      .pad = 0};
            run([&](auto* encoder, auto* table) {
                metal::dispatch(encoder, table,
                                pipeline(half ? "qwen4_matmul_bf16" : "qwen4_matmul_bf16_f32"),
                                {(half ? xhb : xf)->gpuAddress(), wbuf->gpuAddress(),
                                 yb->gpuAddress(), param(p)},
                                tiles(tokens, rows), kMatmulThreads);
            });
            const auto y = view<float>(yb).first(tokens * rows);
            EXPECT_LT(row_error(y, expected, rows), half ? 2e-3f : 1e-5f)
                << tokens << " x " << rows << " x " << cols << (half ? " half" : " float");
        }
    }

    // The FP8 product with 128 x 128 scale blocks, on float and on half inputs.
    void fp8_matmul(std::size_t tokens, std::size_t rows, std::size_t cols) {
        std::uniform_int_distribution<int> code(0, 0x7E);
        std::vector<std::uint8_t> codes(rows * cols);
        for (auto& c : codes) {
            c = static_cast<std::uint8_t>(static_cast<unsigned>(code(random_)) |
                                          ((random_() & 1U) << 7U));
        }
        const std::size_t scale_rows = (rows + 127) / 128;
        const std::size_t scale_cols = (cols + 127) / 128;
        std::vector<float> scales(scale_rows * scale_cols);
        std::uniform_real_distribution<float> s(1e-4f, 1e-2f);
        for (auto& v : scales) {
            v = s(random_);
        }
        const auto x = normal(tokens * cols);
        const qwen4::Fp8Matrix w{.codes = codes,
                                 .scales = scales,
                                 .rows = rows,
                                 .cols = cols,
                                 .scale_rows = scale_rows,
                                 .scale_cols = scale_cols};
        std::vector<float> expected(tokens * rows);
        for (std::size_t t = 0; t < tokens; ++t) {
            const auto y = qwen4::linear(w, std::span(x).subspan(t * cols, cols));
            std::ranges::copy(y, expected.begin() + static_cast<std::ptrdiff_t>(t * rows));
        }
        std::vector<std::uint16_t> xh(x.size());
        std::ranges::transform(x, xh.begin(), to_half_bits);
        auto* cb = upload(codes);
        auto* sb = upload(scales);
        auto* xf = upload(x);
        auto* xhb = upload(xh);

        for (const bool half : {false, true}) {
            auto* yb = buffer(tokens * rows * sizeof(float));
            const Qwen4Fp8MatmulParams p{.tokens = u32(tokens),
                                         .rows = u32(rows),
                                         .cols = u32(cols),
                                         .x_stride = u32(cols),
                                         .y_stride = u32(rows),
                                         .scale_cols = u32(scale_cols)};
            const std::string kernel = !half            ? "qwen4_matmul_fp8_f32"
                                       : cols % 64 == 0 ? "qwen4_matmul_fp8"
                                                        : "qwen4_matmul_fp8_32";
            run([&](auto* encoder, auto* table) {
                metal::dispatch(encoder, table, pipeline(kernel),
                                {(half ? xhb : xf)->gpuAddress(), cb->gpuAddress(),
                                 sb->gpuAddress(), yb->gpuAddress(), param(p)},
                                tiles(tokens, rows), kMatmulThreads);
            });
            const auto y = view<float>(yb).first(tokens * rows);
            EXPECT_LT(row_error(y, expected, rows), half ? 2e-3f : 1e-6f)
                << kernel << ": " << tokens << " x " << rows << " x " << cols;
        }
    }

    // The convolution of a pass against qwen4_conv_step token by token, from the same state.
    void conv(std::size_t tokens, std::size_t taps, std::size_t dilation, std::uint32_t first) {
        constexpr std::size_t channels = 300;
        const std::size_t rows = (taps - 1) * dilation;
        const auto x = normal(tokens * channels);
        const auto weight = normal(channels * taps, 0.5f);
        const auto state0 = normal(rows * channels);
        auto* wb = upload(weight);
        // Token by token.
        auto* step_state = upload(state0);
        auto* xb = buffer(channels * sizeof(float));
        auto* yb = buffer(channels * sizeof(float));
        std::vector<float> expected(tokens * channels);
        for (std::size_t t = 0; t < tokens; ++t) {
            std::ranges::copy(std::span(x).subspan(t * channels, channels),
                              view<float>(xb).begin());
            const Qwen4ConvParams p{.channels = u32(channels),
                                    .taps = u32(taps),
                                    .dilation = u32(dilation),
                                    .state_rows = u32(rows),
                                    .head = u32((first + t) % rows),
                                    .pad = 0};
            run([&](auto* encoder, auto* table) {
                metal::dispatch(encoder, table, pipeline("qwen4_conv_step"),
                                {xb->gpuAddress(), step_state->gpuAddress(), wb->gpuAddress(),
                                 yb->gpuAddress(), param(p)},
                                (channels + kThreads - 1) / kThreads, kThreads);
            });
            std::ranges::copy(view<float>(yb).first(channels),
                              expected.begin() + static_cast<std::ptrdiff_t>(t * channels));
        }
        // One pass.
        auto* pass_state = upload(state0);
        auto* pass_x = upload(x);
        auto* pass_y = buffer(tokens * channels * sizeof(float));
        const Qwen4ConvPassParams p{.tokens = u32(tokens),
                                    .channels = u32(channels),
                                    .taps = u32(taps),
                                    .dilation = u32(dilation),
                                    .state_rows = u32(rows),
                                    .first = first};
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("qwen4_conv_pass"),
                            {pass_x->gpuAddress(), pass_state->gpuAddress(), wb->gpuAddress(),
                             pass_y->gpuAddress(), param(p)},
                            (tokens * channels + kThreads - 1) / kThreads, kThreads);
            metal::barrier(encoder);
            metal::dispatch(encoder, table, pipeline("qwen4_conv_state_pass"),
                            {pass_x->gpuAddress(), pass_state->gpuAddress(), param(p)},
                            (tokens * channels + kThreads - 1) / kThreads, kThreads);
        });
        const std::string at = std::to_string(tokens) + " tokens, " + std::to_string(taps) +
                               " taps, dilation " + std::to_string(dilation);
        test::expect_close(std::vector<float>(view<float>(pass_y).begin(),
                                              view<float>(pass_y).begin() +
                                                  static_cast<std::ptrdiff_t>(tokens * channels)),
                           expected, 1e-6f, "conv " + at);
        const auto got_state = view<float>(pass_state).first(rows * channels);
        const auto want_state = view<float>(step_state).first(rows * channels);
        EXPECT_TRUE(std::ranges::equal(got_state, want_state)) << "conv state " << at;
    }
};

TEST_F(Qwen4PromptKernels, Bf16MatmulMatchesLinear) {
    bf16_matmul(37, 200, 2048); // tiles cut at both edges
    bf16_matmul(64, 512, 2048);
    bf16_matmul(5, 4, 8192); // the inject rows of the gated residual
    bf16_matmul(9, 64, 64);  // the small test model
}

TEST_F(Qwen4PromptKernels, Fp8MatmulMatchesLinear) {
    fp8_matmul(45, 512, 2048); // gate and up of an expert
    fp8_matmul(33, 2048, 512); // down
    fp8_matmul(7, 32, 64);     // the small test model: one scale block, steps of 64
    fp8_matmul(7, 64, 32);     // steps of 32
}

TEST_F(Qwen4PromptKernels, ConvPassMatchesTheDecodeSteps) {
    conv(7, 4, 1, 5);   // the DeltaNet's convolution, fewer tokens than the ring holds
    conv(2, 4, 1, 0);   // the first tokens of a sequence
    conv(20, 4, 3, 11); // the n-gram convolution: dilation 3, a ring of 9 rows
    conv(5, 4, 3, 2);
}

TEST_F(Qwen4PromptKernels, DeltaNetPassMatchesTheDecodeSteps) {
    constexpr std::size_t key_heads = 16, value_heads = 32, key_dim = 128, value_dim = 128;
    constexpr std::size_t tokens = 6;
    constexpr std::size_t key_size = key_heads * key_dim;
    constexpr std::size_t value_size = value_heads * value_dim;
    constexpr std::size_t channels = 2 * key_size + value_size;
    const auto qkv = normal(tokens * channels);
    const auto z = normal(tokens * value_size);
    const auto a = normal(tokens * value_heads);
    const auto b = normal(tokens * value_heads);
    const auto a_log = normal(value_heads, 0.5f);
    const auto dt_bias = normal(value_heads, 0.5f);
    auto norm = normal(value_dim, 0.2f);
    for (auto& v : norm) {
        v += 1.0f;
    }
    const auto state0 = normal(value_heads * key_dim * value_dim, 0.1f);
    auto* alb = upload(a_log);
    auto* dtb = upload(dt_bias);
    auto* nb = upload(norm);
    const Qwen4DeltaNetParams dp{.key_heads = key_heads,
                                 .value_heads = value_heads,
                                 .key_dim = key_dim,
                                 .value_dim = value_dim,
                                 .eps = 1e-6f,
                                 .pad = 0};
    const std::size_t threads = value_dim * MACINFER_QWEN4_DELTANET_PARTS;
    // Token by token.
    auto* step_state = upload(state0);
    auto* qb = buffer(channels * sizeof(float));
    auto* zb = buffer(value_size * sizeof(float));
    auto* ab = buffer(value_heads * sizeof(float));
    auto* bb = buffer(value_heads * sizeof(float));
    auto* ob = buffer(value_size * sizeof(float));
    std::vector<float> expected(tokens * value_size);
    for (std::size_t t = 0; t < tokens; ++t) {
        std::ranges::copy(std::span(qkv).subspan(t * channels, channels), view<float>(qb).begin());
        std::ranges::copy(std::span(z).subspan(t * value_size, value_size),
                          view<float>(zb).begin());
        std::ranges::copy(std::span(a).subspan(t * value_heads, value_heads),
                          view<float>(ab).begin());
        std::ranges::copy(std::span(b).subspan(t * value_heads, value_heads),
                          view<float>(bb).begin());
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("qwen4_deltanet_step"),
                            {qb->gpuAddress(), ab->gpuAddress(), bb->gpuAddress(), zb->gpuAddress(),
                             alb->gpuAddress(), dtb->gpuAddress(), nb->gpuAddress(),
                             step_state->gpuAddress(), ob->gpuAddress(), param(dp)},
                            value_heads, threads);
        });
        std::ranges::copy(view<float>(ob).first(value_size),
                          expected.begin() + static_cast<std::ptrdiff_t>(t * value_size));
    }
    // One pass.
    auto* pass_state = upload(state0);
    auto* pq = upload(qkv);
    auto* pz = upload(z);
    auto* pa = upload(a);
    auto* pb = upload(b);
    auto* po = buffer(tokens * value_size * sizeof(float));
    const Qwen4DeltaNetPassParams pp{.tokens = tokens,
                                     .key_heads = key_heads,
                                     .value_heads = value_heads,
                                     .key_dim = key_dim,
                                     .value_dim = value_dim,
                                     .eps = 1e-6f};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("qwen4_deltanet_pass"),
                        {pq->gpuAddress(), pa->gpuAddress(), pb->gpuAddress(), pz->gpuAddress(),
                         alb->gpuAddress(), dtb->gpuAddress(), nb->gpuAddress(),
                         pass_state->gpuAddress(), po->gpuAddress(), param(pp)},
                        value_heads, threads);
    });
    const auto out = view<float>(po).first(tokens * value_size);
    test::expect_close_rows(std::vector<float>(out.begin(), out.end()), expected, value_dim, 1e-6f,
                            "deltanet pass");
    test::expect_close_rows(std::vector<float>(view<float>(pass_state).begin(),
                                               view<float>(pass_state).begin() +
                                                   static_cast<std::ptrdiff_t>(state0.size())),
                            std::vector<float>(view<float>(step_state).begin(),
                                               view<float>(step_state).begin() +
                                                   static_cast<std::ptrdiff_t>(state0.size())),
                            value_dim, 1e-6f, "deltanet state");
}

} // namespace
} // namespace macinfer
