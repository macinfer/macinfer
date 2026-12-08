#include "cpu/ops.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <bit>
#include <cmath>
#include <dispatch/dispatch.h>
#include <numeric>
#include <vector>

#include "core/quant.hpp"

namespace macinfer::cpu {
namespace {

float bf16(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

struct ForContext {
    const std::function<void(std::size_t, std::size_t)>* body;
    std::size_t count;
    std::size_t grain;
};

void run_range(void* context, std::size_t index) {
    const auto& c = *static_cast<const ForContext*>(context);
    const std::size_t begin = index * c.grain;
    (*c.body)(begin, std::min(begin + c.grain, c.count));
}

// One row of a BF16 matrix times the x of T tokens; token t's x starts at x + t * x_stride.
// Four float32x4 sums per token, so that four independent FMA chains keep the NEON units
// busy; then the tail one value at a time. The weights are loaded once for all T tokens,
// and each token's sums run in the same order for every T, so T = 4 gives the same bits
// as T = 1 (ADR-016). Four tokens use 16 sum registers and four weight registers.
template <std::size_t T>
void dot_bf16_tokens(const std::uint16_t* w, const float* x, std::size_t x_stride, std::size_t cols,
                     float* out) {
    std::array<float32x4_t, T> sum0;
    std::array<float32x4_t, T> sum1;
    std::array<float32x4_t, T> sum2;
    std::array<float32x4_t, T> sum3;
    for (std::size_t t = 0; t < T; ++t) {
        sum0[t] = vdupq_n_f32(0);
        sum1[t] = vdupq_n_f32(0);
        sum2[t] = vdupq_n_f32(0);
        sum3[t] = vdupq_n_f32(0);
    }
    std::size_t c = 0;
    for (; c + 16 <= cols; c += 16) {
        const uint16x8_t a = vld1q_u16(w + c);
        const uint16x8_t b = vld1q_u16(w + c + 8);
        // A BF16 value shifted left by 16 is the float32 with the same bits.
        const float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a), 16));
        const float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(a), 16));
        const float32x4_t w2 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
        const float32x4_t w3 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16));
        for (std::size_t t = 0; t < T; ++t) {
            const float* xt = x + t * x_stride + c;
            sum0[t] = vfmaq_f32(sum0[t], w0, vld1q_f32(xt));
            sum1[t] = vfmaq_f32(sum1[t], w1, vld1q_f32(xt + 4));
            sum2[t] = vfmaq_f32(sum2[t], w2, vld1q_f32(xt + 8));
            sum3[t] = vfmaq_f32(sum3[t], w3, vld1q_f32(xt + 12));
        }
    }
    for (std::size_t t = 0; t < T; ++t) {
        const float* xt = x + t * x_stride;
        float sum = vaddvq_f32(vaddq_f32(vaddq_f32(sum0[t], sum1[t]), vaddq_f32(sum2[t], sum3[t])));
        for (std::size_t i = c; i < cols; ++i) {
            sum += bf16(w[i]) * xt[i];
        }
        out[t] = sum;
    }
}

// `count` tokens (1 to 4) of dot_bf16_tokens.
void dot_bf16_count(std::size_t count, const std::uint16_t* w, const float* x, std::size_t x_stride,
                    std::size_t cols, float* out) {
    switch (count) {
    case 1:
        return dot_bf16_tokens<1>(w, x, x_stride, cols, out);
    case 2:
        return dot_bf16_tokens<2>(w, x, x_stride, cols, out);
    case 3:
        return dot_bf16_tokens<3>(w, x, x_stride, cols, out);
    default:
        return dot_bf16_tokens<4>(w, x, x_stride, cols, out);
    }
}

// MXFP4 decoding (ADR-007).
//
// An E2M1 value (0, 0.5, 1, 1.5, 2, 3, 4, 6 and the negatives) has at most two significant
// bits, so its float32 has two zero low bytes: only bytes 2 and 3 differ between the 16
// codes. One TBL (a table lookup of 16 bytes at once) per byte gives those bytes for 16
// codes, and a TBL over both results then places them in four float32 lanes. That is
// 1.5 instructions for four values, where the int8 path before (a lookup, two widenings
// and an int-to-float conversion) took 3.5.
struct Fp4Tables {
    alignas(16) std::array<std::uint8_t, 16> byte2{}; // byte 2 of each code's float32
    alignas(16) std::array<std::uint8_t, 16> byte3{}; // byte 3: the sign and most of the exponent
};

// Built at compile time from the core decoders, which the quant tests check against ml_dtypes.
consteval Fp4Tables make_fp4_tables() {
    Fp4Tables t;
    for (std::uint8_t code = 0; code < 16; ++code) {
        const auto bits = std::bit_cast<std::uint32_t>(fp4_e2m1_to_float(code));
        t.byte2[code] = static_cast<std::uint8_t>(bits >> 16U);
        t.byte3[code] = static_cast<std::uint8_t>(bits >> 24U);
    }
    return t;
}

constexpr Fp4Tables kFp4Tables = make_fp4_tables();

// Indices for the second lookup, whose table is {byte 2 of 16 values, byte 3 of the same}.
// Lane k of float32 vector j takes value 4j + k: index 4j + k gives its byte 2, and
// 16 + 4j + k its byte 3. 0xFF is out of range, so the lookup writes 0 to bytes 0 and 1.
alignas(16) constexpr std::uint8_t kSpread[4][16] = {
    {0xFF, 0xFF, 0, 16, 0xFF, 0xFF, 1, 17, 0xFF, 0xFF, 2, 18, 0xFF, 0xFF, 3, 19},
    {0xFF, 0xFF, 4, 20, 0xFF, 0xFF, 5, 21, 0xFF, 0xFF, 6, 22, 0xFF, 0xFF, 7, 23},
    {0xFF, 0xFF, 8, 24, 0xFF, 0xFF, 9, 25, 0xFF, 0xFF, 10, 26, 0xFF, 0xFF, 11, 27},
    {0xFF, 0xFF, 12, 28, 0xFF, 0xFF, 13, 29, 0xFF, 0xFF, 14, 30, 0xFF, 0xFF, 15, 31}};

// Byte i of a block holds value 2i in its low nibble and value 2i + 1 in its high nibble.
// The kernel decodes all low nibbles, then all high nibbles, so it needs x in that order:
// per block of 32, x[0], x[2], ..., x[30], then x[1], x[3], ..., x[31]. This runs once per
// product, and all rows share the result.
void split_even_odd(const float* x, std::size_t cols, float* out) {
    for (std::size_t b = 0; b < cols; b += 32) {
        for (std::size_t i = 0; i < 32; i += 8) {
            const float32x4x2_t pair = vld2q_f32(x + b + i); // de-interleaves 8 floats
            vst1q_f32(out + b + i / 2, pair.val[0]);
            vst1q_f32(out + b + 16 + i / 2, pair.val[1]);
        }
    }
}

// `Rows` consecutive rows of an MXFP4 matrix times the reordered x. Two rows share each
// load of x and give the core two independent chains of work; four rows were no faster.
// Each block sums into its own accumulators, and the block's scale then multiplies that
// sum once, in the FMA that adds it to the row total.
template <std::size_t Rows>
void dot_mxfp4_rows(const std::uint8_t* blocks, const std::uint8_t* scales, std::size_t groups,
                    const float* x_split, float* out) {
    const uint8x16_t byte2 = vld1q_u8(kFp4Tables.byte2.data());
    const uint8x16_t byte3 = vld1q_u8(kFp4Tables.byte3.data());
    const std::array<uint8x16_t, 4> spread = {vld1q_u8(kSpread[0]), vld1q_u8(kSpread[1]),
                                              vld1q_u8(kSpread[2]), vld1q_u8(kSpread[3])};
    const uint8x16_t low_mask = vdupq_n_u8(0x0F);
    std::array<float32x4_t, Rows> total{};
    for (std::size_t g = 0; g < groups; ++g) {
        std::array<float32x4_t, 8> xv{};
        for (std::size_t i = 0; i < 8; ++i) {
            xv[i] = vld1q_f32(x_split + g * 32 + 4 * i);
        }
        for (std::size_t r = 0; r < Rows; ++r) {
            const uint8x16_t bytes = vld1q_u8(blocks + (r * groups + g) * 16);
            // The 16 even values (low nibbles), then the 16 odd values (high nibbles).
            const std::array<uint8x16_t, 2> codes = {vandq_u8(bytes, low_mask),
                                                     vshrq_n_u8(bytes, 4)};
            // Two sums, so that two FMA chains run side by side.
            float32x4_t sum0 = vdupq_n_f32(0);
            float32x4_t sum1 = vdupq_n_f32(0);
            for (std::size_t h = 0; h < 2; ++h) {
                const uint8x16x2_t parts = {vqtbl1q_u8(byte2, codes[h]),
                                            vqtbl1q_u8(byte3, codes[h])};
                sum0 =
                    vfmaq_f32(sum0, vreinterpretq_f32_u8(vqtbl2q_u8(parts, spread[0])), xv[4 * h]);
                sum1 = vfmaq_f32(sum1, vreinterpretq_f32_u8(vqtbl2q_u8(parts, spread[1])),
                                 xv[4 * h + 1]);
                sum0 = vfmaq_f32(sum0, vreinterpretq_f32_u8(vqtbl2q_u8(parts, spread[2])),
                                 xv[4 * h + 2]);
                sum1 = vfmaq_f32(sum1, vreinterpretq_f32_u8(vqtbl2q_u8(parts, spread[3])),
                                 xv[4 * h + 3]);
            }
            total[r] =
                vfmaq_n_f32(total[r], vaddq_f32(sum0, sum1), kE8M0Table[scales[r * groups + g]]);
        }
    }
    for (std::size_t r = 0; r < Rows; ++r) {
        out[r] = vaddvq_f32(total[r]);
    }
}

// One row of an MXFP4 matrix times the reordered x of T tokens; token t's x starts at
// x_split + t * x_stride. Each block is decoded once, into 8 registers, and then serves all
// T tokens. Each token's sums run in exactly the order of dot_mxfp4_rows, so the results
// are the same bits as one token at a time (ADR-016). Eight tokens use 8 decoded values,
// 8 totals, 2 sums and 7 table registers of the 32.
template <std::size_t T>
void dot_mxfp4_tokens(const std::uint8_t* blocks, const std::uint8_t* scales, std::size_t groups,
                      const float* x_split, std::size_t x_stride, float* out) {
    const uint8x16_t byte2 = vld1q_u8(kFp4Tables.byte2.data());
    const uint8x16_t byte3 = vld1q_u8(kFp4Tables.byte3.data());
    const std::array<uint8x16_t, 4> spread = {vld1q_u8(kSpread[0]), vld1q_u8(kSpread[1]),
                                              vld1q_u8(kSpread[2]), vld1q_u8(kSpread[3])};
    const uint8x16_t low_mask = vdupq_n_u8(0x0F);
    std::array<float32x4_t, T> total;
    for (std::size_t t = 0; t < T; ++t) {
        total[t] = vdupq_n_f32(0);
    }
    for (std::size_t g = 0; g < groups; ++g) {
        const uint8x16_t bytes = vld1q_u8(blocks + g * 16);
        const std::array<uint8x16_t, 2> codes = {vandq_u8(bytes, low_mask), vshrq_n_u8(bytes, 4)};
        // w[4h + j]: half h (even values, then odd values), lanes of spread j.
        std::array<float32x4_t, 8> w{};
        for (std::size_t h = 0; h < 2; ++h) {
            const uint8x16x2_t parts = {vqtbl1q_u8(byte2, codes[h]), vqtbl1q_u8(byte3, codes[h])};
            for (std::size_t j = 0; j < 4; ++j) {
                w[4 * h + j] = vreinterpretq_f32_u8(vqtbl2q_u8(parts, spread[j]));
            }
        }
        const float scale = kE8M0Table[scales[g]];
        for (std::size_t t = 0; t < T; ++t) {
            const float* xt = x_split + t * x_stride + g * 32;
            float32x4_t sum0 = vdupq_n_f32(0);
            float32x4_t sum1 = vdupq_n_f32(0);
            for (std::size_t h = 0; h < 2; ++h) {
                sum0 = vfmaq_f32(sum0, w[4 * h], vld1q_f32(xt + 16 * h));
                sum1 = vfmaq_f32(sum1, w[4 * h + 1], vld1q_f32(xt + 16 * h + 4));
                sum0 = vfmaq_f32(sum0, w[4 * h + 2], vld1q_f32(xt + 16 * h + 8));
                sum1 = vfmaq_f32(sum1, w[4 * h + 3], vld1q_f32(xt + 16 * h + 12));
            }
            total[t] = vfmaq_n_f32(total[t], vaddq_f32(sum0, sum1), scale);
        }
    }
    for (std::size_t t = 0; t < T; ++t) {
        out[t] = vaddvq_f32(total[t]);
    }
}

// `count` tokens (1 to 8) of dot_mxfp4_tokens.
void dot_mxfp4_count(std::size_t count, const std::uint8_t* blocks, const std::uint8_t* scales,
                     std::size_t groups, const float* x_split, std::size_t x_stride, float* out) {
    switch (count) {
    case 1:
        return dot_mxfp4_tokens<1>(blocks, scales, groups, x_split, x_stride, out);
    case 2:
        return dot_mxfp4_tokens<2>(blocks, scales, groups, x_split, x_stride, out);
    case 3:
        return dot_mxfp4_tokens<3>(blocks, scales, groups, x_split, x_stride, out);
    case 4:
        return dot_mxfp4_tokens<4>(blocks, scales, groups, x_split, x_stride, out);
    case 5:
        return dot_mxfp4_tokens<5>(blocks, scales, groups, x_split, x_stride, out);
    case 6:
        return dot_mxfp4_tokens<6>(blocks, scales, groups, x_split, x_stride, out);
    case 7:
        return dot_mxfp4_tokens<7>(blocks, scales, groups, x_split, x_stride, out);
    default:
        return dot_mxfp4_tokens<8>(blocks, scales, groups, x_split, x_stride, out);
    }
}

} // namespace

void parallel_for(std::size_t count, std::size_t grain,
                  const std::function<void(std::size_t, std::size_t)>& body) {
    if (count == 0) {
        return;
    }
    grain = std::max<std::size_t>(grain, 1);
    ForContext context{&body, count, grain};
    const std::size_t ranges = (count + grain - 1) / grain;
    if (ranges == 1) {
        body(0, count);
        return;
    }
    // A global concurrent queue spreads the ranges over all cores. (DISPATCH_APPLY_AUTO
    // does the same, but its macro uses a Clang-only nullability annotation that
    // -Wpedantic rejects.)
    dispatch_apply_f(ranges, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &context,
                     run_range);
}

void matvec_bf16(const std::uint16_t* w, std::size_t rows, std::size_t cols,
                 std::span<const float> x, std::span<const std::uint16_t> bias,
                 std::span<float> y) {
    const std::array<Bf16Product, 1> one = {Bf16Product{w, bias, x, y.first(rows)}};
    matvec_bf16(one, cols);
}

void matvec_bf16(std::span<const Bf16Product> products, std::size_t cols) {
    matmul_bf16(products, cols, 1);
}

void matmul_bf16(std::span<const Bf16Product> products, std::size_t cols, std::size_t tokens) {
    if (tokens == 0) {
        return;
    }
    // One index space over the rows of all products: product p owns [first[p], first[p + 1]).
    thread_local std::vector<std::size_t> first; // reused: no allocation per call
    first.assign(products.size() + 1, 0);
    for (std::size_t p = 0; p < products.size(); ++p) {
        first[p + 1] = first[p] + products[p].y.size() / tokens;
    }
    const std::size_t* starts = first.data();
    parallel_for(first.back(), 64, [&](std::size_t begin, std::size_t end) {
        std::size_t p = 0;
        while (begin < end) {
            while (starts[p + 1] <= begin) {
                ++p; // skips products before the range, and products with no rows
            }
            const Bf16Product& product = products[p];
            const std::size_t rows = starts[p + 1] - starts[p];
            const std::size_t stop = std::min(end, starts[p + 1]);
            // Token groups outside, rows inside: the x of 4 tokens stays in the L1 cache
            // while the range's weight rows pass, and the range's rows stay in L2.
            const auto run_bf16 = [&]<bool HasBias>() {
                for (std::size_t t0 = 0; t0 < tokens; t0 += 4) {
                    const std::size_t count = std::min<std::size_t>(4, tokens - t0);
                    const float* x = product.x.data() + t0 * cols;
                    for (std::size_t r = begin - starts[p]; r < stop - starts[p]; ++r) {
                        std::array<float, 4> sums{};
                        dot_bf16_count(count, product.w + r * cols, x, cols, cols, sums.data());
                        if constexpr (HasBias) {
                            const float b = bf16(product.bias[r]);
                            for (std::size_t i = 0; i < count; ++i) {
                                product.y[(t0 + i) * rows + r] = sums[i] + b;
                            }
                        } else {
                            for (std::size_t i = 0; i < count; ++i) {
                                product.y[(t0 + i) * rows + r] = sums[i];
                            }
                        }
                    }
                }
            };
            if (product.bias.empty()) {
                run_bf16.template operator()<false>();
            } else {
                run_bf16.template operator()<true>();
            }
            begin = stop;
        }
    });
}

void matvec_mxfp4(const std::uint8_t* blocks, const std::uint8_t* scales, std::size_t rows,
                  std::size_t cols, std::span<const float> x, std::span<const std::uint16_t> bias,
                  std::span<float> y) {
    const std::array<Mxfp4Product, 1> one = {Mxfp4Product{blocks, scales, bias, x, y}};
    matvec_mxfp4(one, rows, cols);
}

void matvec_mxfp4(std::span<const Mxfp4Product> products, std::size_t rows, std::size_t cols) {
    // One token per product: matmul_mxfp4 with one pointer each.
    thread_local std::vector<const float*> xs; // reused: no allocation per call
    thread_local std::vector<float*> ys;
    thread_local std::vector<Mxfp4Tokens> batch;
    xs.resize(products.size());
    ys.resize(products.size());
    batch.resize(products.size());
    for (std::size_t p = 0; p < products.size(); ++p) {
        xs[p] = products[p].x.data();
        ys[p] = products[p].y.data();
        batch[p] = {.blocks = products[p].blocks,
                    .scales = products[p].scales,
                    .bias = products[p].bias,
                    .x = std::span(&xs[p], 1),
                    .y = std::span(&ys[p], 1)};
    }
    matmul_mxfp4(batch, rows, cols);
}

void matmul_mxfp4(std::span<const Mxfp4Tokens> products, std::size_t rows, std::size_t cols) {
    const std::size_t groups = cols / 32;
    // Each token's x in the kernel's order, product after product and token after token:
    // token t of product p at x_split + (first[p] + t) * cols.
    thread_local std::vector<std::size_t> first; // reused: no allocation per call
    thread_local std::vector<float> x_split;
    first.assign(products.size() + 1, 0);
    for (std::size_t p = 0; p < products.size(); ++p) {
        first[p + 1] = first[p] + products[p].x.size();
    }
    x_split.resize(first.back() * cols);
    for (std::size_t p = 0; p < products.size(); ++p) {
        for (std::size_t t = 0; t < products[p].x.size(); ++t) {
            split_even_odd(products[p].x[t], cols, x_split.data() + (first[p] + t) * cols);
        }
    }
    const float* split = x_split.data();
    const std::size_t* starts = first.data();

    // Rows first_row..last_row of one product, for all its tokens.
    auto run_rows_impl = [&]<bool HasBias>(std::size_t p, std::size_t first_row,
                                           std::size_t last_row) {
        const Mxfp4Tokens& product = products[p];
        const float* xs = split + starts[p] * cols;
        const std::size_t tokens = product.x.size();
        auto store = [&](std::size_t t, std::size_t r, float value) {
            if constexpr (HasBias) {
                product.y[t][r] = value + bf16(product.bias[r]);
            } else {
                product.y[t][r] = value;
            }
        };
        if (tokens == 1) {
            // Pairs of rows share each load of x, then an odd last row alone (ADR-007).
            std::size_t r = first_row;
            for (; r + 2 <= last_row; r += 2) {
                std::array<float, 2> sums{};
                dot_mxfp4_rows<2>(product.blocks + r * groups * 16, product.scales + r * groups,
                                  groups, xs, sums.data());
                store(0, r, sums[0]);
                store(0, r + 1, sums[1]);
            }
            for (; r < last_row; ++r) {
                float sum = 0;
                dot_mxfp4_rows<1>(product.blocks + r * groups * 16, product.scales + r * groups,
                                  groups, xs, &sum);
                store(0, r, sum);
            }
            return;
        }
        // Token groups outside, rows inside: the x of 8 tokens stays in the L1 cache while
        // the range's rows pass, and each block is decoded once for the group.
        for (std::size_t t0 = 0; t0 < tokens; t0 += 8) {
            const std::size_t count = std::min<std::size_t>(8, tokens - t0);
            for (std::size_t r = first_row; r < last_row; ++r) {
                std::array<float, 8> sums{};
                dot_mxfp4_count(count, product.blocks + r * groups * 16,
                                product.scales + r * groups, groups, xs + t0 * cols, cols,
                                sums.data());
                if constexpr (HasBias) {
                    const float b = bf16(product.bias[r]);
                    for (std::size_t i = 0; i < count; ++i) {
                        product.y[t0 + i][r] = sums[i] + b;
                    }
                } else {
                    for (std::size_t i = 0; i < count; ++i) {
                        product.y[t0 + i][r] = sums[i];
                    }
                }
            }
        }
    };
    auto run_rows = [&](std::size_t p, std::size_t first_row, std::size_t last_row) {
        if (products[p].bias.empty()) {
            run_rows_impl.template operator()<false>(p, first_row, last_row);
        } else {
            run_rows_impl.template operator()<true>(p, first_row, last_row);
        }
    };
    // One index space over the rows of all products: index i is row i % rows of product
    // i / rows. A range can cross from one product into the next.
    parallel_for(products.size() * rows, 64, [&](std::size_t begin, std::size_t end) {
        while (begin < end) {
            const std::size_t p = begin / rows;
            const std::size_t stop = std::min(end, (p + 1) * rows);
            run_rows(p, begin - p * rows, stop - p * rows);
            begin = stop;
        }
    });
}

void rms_norm(std::span<const float> x, std::span<const std::uint16_t> weight, float eps,
              std::span<float> out) {
    float sum = 0;
    for (const float v : x) {
        sum += v * v;
    }
    const float scale = 1.0f / std::sqrt(sum / static_cast<float>(x.size()) + eps);
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = x[i] * scale * bf16(weight[i]);
    }
}

void attention(std::span<const float> q, std::span<const float* const> keys,
               std::span<const float* const> values, std::span<const std::uint16_t> sinks,
               int heads, int kv_heads, int head_dim, std::span<float> out) {
    const auto dim = static_cast<std::size_t>(head_dim);
    const int group = heads / kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const std::size_t n = keys.size();
    parallel_for(static_cast<std::size_t>(heads), 1, [&](std::size_t begin, std::size_t end) {
        std::vector<float> scores(n);
        for (std::size_t h = begin; h < end; ++h) {
            const float* qh = q.data() + h * dim;
            const std::size_t kv_offset = (h / static_cast<std::size_t>(group)) * dim;
            const float sink = bf16(sinks[h]);
            float max_score = sink;
            for (std::size_t i = 0; i < n; ++i) {
                float dot = 0;
                for (std::size_t d = 0; d < dim; ++d) {
                    dot += qh[d] * keys[i][kv_offset + d];
                }
                scores[i] = dot * scale;
                max_score = std::max(max_score, scores[i]);
            }
            // The softmax denominator includes the sink, the numerators do not.
            float total = std::exp(sink - max_score);
            for (std::size_t i = 0; i < n; ++i) {
                scores[i] = std::exp(scores[i] - max_score);
                total += scores[i];
            }
            float* oh = out.data() + h * dim;
            std::fill(oh, oh + dim, 0.0f);
            for (std::size_t i = 0; i < n; ++i) {
                const float p = scores[i] / total;
                for (std::size_t d = 0; d < dim; ++d) {
                    oh[d] += p * values[i][kv_offset + d];
                }
            }
        }
    });
}

void top_k_softmax(std::span<const float> logits, std::span<int> ids, std::span<float> weights) {
    std::vector<int> order(logits.size());
    std::ranges::iota(order, 0);
    const auto k = static_cast<std::ptrdiff_t>(ids.size());
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
        const float la = logits[static_cast<std::size_t>(a)];
        const float lb = logits[static_cast<std::size_t>(b)];
        return la != lb ? la > lb : a < b;
    });
    const float top = logits[static_cast<std::size_t>(order[0])];
    float total = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = order[i];
        weights[i] = std::exp(logits[static_cast<std::size_t>(order[i])] - top);
        total += weights[i];
    }
    for (float& w : weights) {
        w /= total;
    }
}

void swiglu(std::span<const float> gate_up, float alpha, float limit, std::span<float> out) {
    for (std::size_t i = 0; i < out.size(); ++i) {
        const float gate = std::min(gate_up[2 * i], limit);
        const float up = std::clamp(gate_up[2 * i + 1], -limit, limit);
        const float glu = gate / (1.0f + std::exp(-alpha * gate));
        out[i] = (up + 1.0f) * glu;
    }
}

} // namespace macinfer::cpu
