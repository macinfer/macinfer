// Tests for the split decode attention of Inkling-2-Mini on random data
// (kernels/inkling2_attention_split.h, ADR-079).
//
// inkling2_attention_split and inkling2_attention_merge must give what inkling2_attention
// gives, to float32 rounding. The tests compare both kernels with a double-precision sum on
// the CPU. It computes the scores with the relative bias, the softmax with the sink, the mix
// of the values and the output gate of attention.cpp.
//
// The cases cover a window ring before and after it wraps, and global caches from 1 to 33,000
// positions. They also cover keys inside and past the relative extent, and chunks of 1 to 701
// positions. Large scores and 1, 3 and 4 query heads per key head are in them too.
//
// The KV cache holds bfloat16 (ADR-080). The CPU's sum reads the same bfloat16 values.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "kernels/gpu_fixture.hpp"
#include "kernels/inkling2_params.h"

namespace macinfer {
namespace {

using namespace kernels;

constexpr std::size_t kDim = MACINFER_INKLING2_SPLIT_DIM;
constexpr std::size_t kStride = MACINFER_INKLING2_SPLIT_STRIDE;

std::uint32_t u32(std::size_t value) {
    return static_cast<std::uint32_t>(value);
}

// The bfloat16 bits of each value, rounded to nearest, ties to even, as the GPU converts.
std::vector<std::uint16_t> to_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto u = std::bit_cast<std::uint32_t>(values[i]);
        bits[i] = static_cast<std::uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
    }
    return bits;
}

std::vector<float> from_bf16(const std::vector<std::uint16_t>& bits) {
    std::vector<float> values(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        values[i] = std::bit_cast<float>(std::uint32_t{bits[i]} << 16);
    }
    return values;
}

// One token's attention. A window layer has ring > 0 and keeps position p in row p % ring. A
// global layer has ring = 0 and keeps row p. chunk = 0 picks the chunk as the runner does,
// with kAttentionChunks (16) chunks at most.
struct Case {
    std::size_t heads = 24;
    std::size_t kv_heads = 8;
    std::size_t rel_dim = 16;
    std::size_t extent = 80;
    std::size_t ring = 0;
    std::size_t position = 0;
    std::size_t chunk = 0;
    float query_scale = 1.0f;
};

// The largest differences of the two kernels from the CPU's double sum, relative to
// 1 + |expected|, and between the two kernels.
struct Errors {
    double split = 0.0;
    double current = 0.0;
    double between = 0.0;
};

class Inkling2DecodeAttention : public test::GpuFixture {
protected:
    std::mt19937 random_{20261128};

    std::vector<float> normal(std::size_t count, float scale = 1.0f) {
        std::normal_distribution<float> dist(0.0f, scale);
        std::vector<float> values(count);
        for (auto& v : values) {
            v = dist(random_);
        }
        return values;
    }

    Errors run_case(const Case& c) {
        const std::size_t kv = c.kv_heads * kDim;
        const std::size_t group = c.heads / c.kv_heads;
        const std::size_t seen = c.position + 1;
        const std::size_t count = c.ring > 0 ? std::min(seen, c.ring) : seen;
        const std::size_t rows = c.ring > 0 ? c.ring : seen;
        const auto key_bits = to_bf16(normal(rows * kv));
        const auto value_bits = to_bf16(normal(rows * kv));
        const auto keys = from_bf16(key_bits);
        const auto values = from_bf16(value_bits);
        const auto q = normal(c.heads * kDim, c.query_scale);
        const auto rel = normal(c.heads * c.rel_dim, 0.5f);
        const auto rel_proj = normal(c.rel_dim * c.extent, 0.5f);
        std::vector<float> rel_profiles(c.extent * c.rel_dim);
        for (std::size_t r = 0; r < c.rel_dim; ++r) {
            for (std::size_t d = 0; d < c.extent; ++d) {
                rel_profiles[d * c.rel_dim + r] = rel_proj[r * c.extent + d];
            }
        }
        const auto sinks = normal(c.heads);
        const auto gate = normal(c.heads * kDim);
        const float scaling = 1.0f / std::sqrt(static_cast<float>(kDim));

        std::size_t chunk = c.chunk;
        if (chunk == 0) {
            const std::size_t most = 16;
            chunk = ((count + most - 1) / most + 31) / 32 * 32;
        }
        const std::size_t chunks = (count + chunk - 1) / chunk;

        auto* qb = upload(q);
        auto* kb = upload(key_bits);
        auto* vb = upload(value_bits);
        auto* rb = upload(rel);
        auto* rpb = upload(rel_proj);
        auto* rtb = upload(rel_profiles);
        auto* sb = upload(sinks);
        auto* gb = upload(gate);
        auto* partials = buffer(c.heads * chunks * kStride * 4);
        auto* split_out = buffer(c.heads * kDim * 4);
        auto* current_out = buffer(c.heads * kDim * 4);
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("inkling2_attention"),
                            {qb->gpuAddress(), kb->gpuAddress(), vb->gpuAddress(), rb->gpuAddress(),
                             rpb->gpuAddress(), sb->gpuAddress(), gb->gpuAddress(),
                             current_out->gpuAddress(),
                             param(Inkling2AttentionParams{.heads = u32(c.heads),
                                                           .kv_heads = u32(c.kv_heads),
                                                           .head_dim = u32(kDim),
                                                           .rel_dim = u32(c.rel_dim),
                                                           .extent = u32(c.extent),
                                                           .count = u32(count),
                                                           .position = u32(c.position),
                                                           .ring = u32(c.ring),
                                                           .scaling = scaling,
                                                           .pad = 0})},
                            c.heads, 256);
            metal::dispatch(encoder, table, pipeline("inkling2_attention_split"),
                            {qb->gpuAddress(), kb->gpuAddress(), vb->gpuAddress(), rb->gpuAddress(),
                             rtb->gpuAddress(), partials->gpuAddress(),
                             param(Inkling2SplitAttentionParams{.heads = u32(c.heads),
                                                                .kv_heads = u32(c.kv_heads),
                                                                .rel_dim = u32(c.rel_dim),
                                                                .extent = u32(c.extent),
                                                                .count = u32(count),
                                                                .position = u32(c.position),
                                                                .ring = u32(c.ring),
                                                                .chunk = u32(chunk),
                                                                .chunks = u32(chunks),
                                                                .scaling = scaling})},
                            MTL::Size{c.kv_heads, chunks, 1},
                            std::size_t{32} * MACINFER_INKLING2_SPLIT_SIMDGROUPS);
            metal::barrier(encoder);
            metal::dispatch(
                encoder, table, pipeline("inkling2_attention_merge"),
                {partials->gpuAddress(), sb->gpuAddress(), gb->gpuAddress(),
                 split_out->gpuAddress(),
                 param(Inkling2AttentionMergeParams{.heads = u32(c.heads), .chunks = u32(chunks)})},
                MTL::Size{c.heads, 1, 1}, 32);
        });

        // The CPU's attention in double.
        const auto split = view<float>(split_out);
        const auto current = view<float>(current_out);
        Errors errors;
        const std::size_t first = c.position + 1 - count;
        std::vector<double> scores(count);
        for (std::size_t h = 0; h < c.heads; ++h) {
            const std::size_t kh = h / group;
            double best = sinks[h];
            for (std::size_t j = 0; j < count; ++j) {
                const std::size_t position = first + j;
                const std::size_t row = c.ring > 0 ? position % c.ring : position;
                double dot = 0.0;
                for (std::size_t i = 0; i < kDim; ++i) {
                    dot += double{q[h * kDim + i]} * keys[row * kv + kh * kDim + i];
                }
                double bias = 0.0;
                const std::size_t distance = c.position - position;
                if (distance < c.extent) {
                    for (std::size_t r = 0; r < c.rel_dim; ++r) {
                        bias += double{rel[h * c.rel_dim + r]} * rel_proj[r * c.extent + distance];
                    }
                }
                scores[j] = dot * scaling + bias;
                best = std::max(best, scores[j]);
            }
            double sum = std::exp(sinks[h] - best);
            std::vector<double> mixed(kDim, 0.0);
            for (std::size_t j = 0; j < count; ++j) {
                const std::size_t position = first + j;
                const std::size_t row = c.ring > 0 ? position % c.ring : position;
                const double weight = std::exp(scores[j] - best);
                sum += weight;
                for (std::size_t i = 0; i < kDim; ++i) {
                    mixed[i] += weight * values[row * kv + kh * kDim + i];
                }
            }
            for (std::size_t i = 0; i < kDim; ++i) {
                const std::size_t at = h * kDim + i;
                const double opened = 1.0 / (1.0 + std::exp(-double{gate[at]}));
                const double want = mixed[i] / sum * opened;
                const double scale = 1.0 + std::abs(want);
                errors.split = std::max(errors.split, std::abs(split[at] - want) / scale);
                errors.current = std::max(errors.current, std::abs(current[at] - want) / scale);
                errors.between =
                    std::max(errors.between, double{std::abs(split[at] - current[at])} / scale);
            }
        }
        return errors;
    }

    // The split kernels must be as close to the CPU's sum as the current kernel, and within
    // float32 rounding of it. Measured on 2026-11-28 on the M5 Pro: at most 8.4e-7 for the
    // split kernels and 1.3e-6 for the current kernel, both with the large scores.
    void check(const Case& c, double limit) {
        const Errors e = run_case(c);
        EXPECT_LE(e.split, limit) << "position " << c.position << ", ring " << c.ring << ", chunk "
                                  << c.chunk << ", heads " << c.heads << "/" << c.kv_heads
                                  << "; current kernel " << e.current;
        EXPECT_LE(e.split, std::max(2.0 * e.current, 1e-6))
            << "position " << c.position << ", ring " << c.ring << ", chunk " << c.chunk;
        EXPECT_LE(e.between, 2.0 * limit) << "position " << c.position << ", ring " << c.ring;
    }
};

// A window ring of 96 rows: before it fills, and after it wraps three times. The extent is the
// window, so every key has a bias.
TEST_F(Inkling2DecodeAttention, WindowRingMatchesTheCurrentKernel) {
    for (const std::size_t position :
         {std::size_t{0}, std::size_t{40}, std::size_t{95}, std::size_t{300}}) {
        check({.extent = 96, .ring = 96, .position = position}, 2e-6);
    }
}

// A global cache of 1 to 4,100 positions with an extent of 80. The first chunks have keys
// without a bias, and the last chunk has keys with one. Chunks of 1, 5 and 32 positions, and
// the runner's choice.
TEST_F(Inkling2DecodeAttention, GlobalCacheMatchesTheCurrentKernel) {
    for (const std::size_t position : {std::size_t{0}, std::size_t{6}, std::size_t{63},
                                       std::size_t{999}, std::size_t{1024}, std::size_t{4099}}) {
        check({.position = position}, 2e-6);
    }
    for (const std::size_t chunk : {std::size_t{1}, std::size_t{5}, std::size_t{32}}) {
        check({.position = 200, .chunk = chunk}, 2e-6);
    }
    // One chunk for the whole cache, as a very short context gets.
    check({.position = 700, .chunk = 701}, 2e-6);
}

// Larger scores, so that the running softmaxes rescale often.
TEST_F(Inkling2DecodeAttention, LargeScoresMatchTheCurrentKernel) {
    check({.position = 2000, .query_scale = 6.0f}, 2e-6);
    check({.extent = 96, .ring = 96, .position = 500, .query_scale = 6.0f}, 2e-6);
}

// 1 and 4 query heads per key head, and a long cache of 33,000 positions with an extent of
// 1,024, as a global layer of Inkling-2-Mini sees near the server's default context.
TEST_F(Inkling2DecodeAttention, OtherGroupsAndLongCachesMatchTheCurrentKernel) {
    check({.heads = 4, .kv_heads = 4, .position = 500}, 2e-6);
    check({.heads = 8, .kv_heads = 2, .position = 500}, 2e-6);
    check({.heads = 8, .kv_heads = 2, .extent = 1024, .position = 32999}, 2e-6);
}

} // namespace
} // namespace macinfer
