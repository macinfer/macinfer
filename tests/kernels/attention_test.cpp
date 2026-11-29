// Tests for RoPE (kernels/rope.h), the KV write and attention (kernels/attention.h and the
// tiled prompt attention of kernels/attention_prefill.h) against the CPU reference: Rope in
// model/gpt_oss/rope.hpp and cpu::attention.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "cpu/ops.hpp"
#include "kernels/gpu_fixture.hpp"
#include "kernels/params.h"
#include "model/gpt_oss/rope.hpp"

namespace macinfer {
namespace {

using namespace kernels;

constexpr std::size_t kThreads = 256;

std::size_t groups_for(std::size_t values) {
    return (values + kThreads - 1) / kThreads;
}

std::uint16_t to_bf16(float value) {
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
}

class Attention : public test::GpuFixture {
protected:
    std::mt19937 random_{20261122};

    std::vector<float> uniform(std::size_t n, float low, float high) {
        std::uniform_real_distribution<float> dist(low, high);
        std::vector<float> v(n);
        for (auto& x : v) {
            x = dist(random_);
        }
        return v;
    }

    // Runs an attention kernel on a cache filled with random rows, and compares each head
    // with cpu::attention over the same rows. With tiled, the kernel is attention_prefill.
    void check_attention(int heads, int kv_heads, int head_dim, std::uint64_t capacity,
                         std::uint64_t window, std::uint64_t start, std::uint32_t tokens,
                         bool tiled = false) {
        const auto dim = static_cast<std::size_t>(head_dim);
        const std::size_t row_floats = static_cast<std::size_t>(kv_heads) * dim;
        const auto q = uniform(tokens * static_cast<std::size_t>(heads) * dim, -1, 1);
        const auto keys = uniform(capacity * row_floats, -1, 1);
        const auto values = uniform(capacity * row_floats, -2, 2);
        std::vector<std::uint16_t> sinks(static_cast<std::size_t>(heads));
        for (auto& s : sinks) {
            s = to_bf16(uniform(1, -2, 2)[0]);
        }
        auto* qb = upload(q);
        auto* kb = upload(keys);
        auto* vb = upload(values);
        auto* sb = upload(sinks);
        auto* ob = buffer(q.size() * 4);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const AttentionParams p{.heads = static_cast<std::uint32_t>(heads),
                                .kv_heads = static_cast<std::uint32_t>(kv_heads),
                                .head_dim = static_cast<std::uint32_t>(head_dim),
                                .tokens = tokens,
                                .start_position = start,
                                .capacity = capacity,
                                .window = window,
                                .scale = scale,
                                .pad = 0};
        run([&](auto* encoder, auto* table) {
            const std::initializer_list<MTL::GPUAddress> args = {qb->gpuAddress(), kb->gpuAddress(),
                                                                 vb->gpuAddress(), sb->gpuAddress(),
                                                                 ob->gpuAddress(), param(p)};
            if (tiled) {
                const std::size_t tiles = (tokens + MACINFER_PREFILL_ATTENTION_ROWS - 1) /
                                          MACINFER_PREFILL_ATTENTION_ROWS;
                metal::dispatch(encoder, table, pipeline("attention_prefill"), args,
                                MTL::Size(static_cast<std::size_t>(heads), tiles, 1),
                                std::size_t{32} * MACINFER_PREFILL_ATTENTION_SIMDGROUPS);
            } else {
                metal::dispatch(encoder, table, pipeline("attention"), args,
                                tokens * static_cast<std::size_t>(heads), kThreads);
            }
        });
        const auto out = view<float>(ob);
        double largest_error = 0;
        double error_sum = 0;
        for (std::uint32_t t = 0; t < tokens; ++t) {
            const std::uint64_t position = start + t;
            const std::uint64_t first =
                window == 0 || position + 1 <= window ? 0 : position + 1 - window;
            std::vector<const float*> key_rows;
            std::vector<const float*> value_rows;
            for (std::uint64_t pos = first; pos <= position; ++pos) {
                key_rows.push_back(keys.data() + pos % capacity * row_floats);
                value_rows.push_back(values.data() + pos % capacity * row_floats);
            }
            std::vector<float> expected(static_cast<std::size_t>(heads) * dim);
            cpu::attention({q.data() + t * expected.size(), expected.size()}, key_rows, value_rows,
                           sinks, heads, kv_heads, head_dim, expected);
            for (std::size_t i = 0; i < expected.size(); ++i) {
                const double error = std::abs(out[t * expected.size() + i] - expected[i]);
                largest_error = std::max(largest_error, error);
                error_sum += error;
                if (!tiled) {
                    // The output is a weighted mean of values in [-2, 2], so 2 is its scale.
                    ASSERT_NEAR(out[t * expected.size() + i], expected[i], 2e-5 * 2 + 1e-7)
                        << "token " << t << " at position " << position << ", value " << i;
                }
            }
        }
        if (tiled) {
            // The tiled kernel multiplies half copies of the weights and the values, about 3
            // decimal digits each, and sums in float32. The bounds leave a margin of about 4
            // over the errors measured on these random rows (ADR-036). They catch a mask or a
            // softmax that is off by one position.
            const double mean_error = error_sum / static_cast<double>(out.size());
            EXPECT_LT(largest_error, 3e-3);
            EXPECT_LT(mean_error, 2e-4);
            std::cout << "tiled attention: largest error " << largest_error << ", mean "
                      << mean_error << "\n";
        }
    }
};

TEST_F(Attention, RopeMatchesTheCpu) {
    constexpr int kHeads = 64;
    constexpr int kKvHeads = 8;
    constexpr int kDim = 64;
    constexpr std::uint32_t kTokens = 3;
    gpt_oss::Rope rope;
    for (int i = 0; i < kDim / 2; ++i) {
        rope.inv_freq.push_back(static_cast<float>(std::pow(150000.0, -2.0 * i / kDim)));
    }
    rope.attention_scaling = 1.3466f;
    auto* fb = upload(rope.inv_freq);
    // Position 0 turns nothing, and 100,000 turns the fast pairs by about 10^5 radians.
    for (const std::uint64_t start :
         {std::uint64_t{0}, std::uint64_t{17}, std::uint64_t{100'000}}) {
        const auto q = uniform(kTokens * kHeads * kDim, -1, 1);
        const auto k = uniform(kTokens * kKvHeads * kDim, -1, 1);
        auto* qb = upload(q);
        auto* kb = upload(k);
        const RopeParams p{.heads = kHeads,
                           .kv_heads = kKvHeads,
                           .head_dim = kDim,
                           .tokens = kTokens,
                           .start_position = start,
                           .attention_scaling = rope.attention_scaling,
                           .pad = 0};
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("rope"),
                            {qb->gpuAddress(), kb->gpuAddress(), fb->gpuAddress(), param(p)},
                            groups_for(kTokens * (kHeads + kKvHeads) * kDim / 2), kThreads);
        });
        std::vector<float> cos(kDim / 2);
        std::vector<float> sin(kDim / 2);
        auto expect_rotated = [&](const std::vector<float>& before, MTL::Buffer* after, int heads,
                                  std::uint32_t t) {
            rope.cos_sin(static_cast<std::int64_t>(start + t), cos, sin);
            const auto gpu = view<float>(after);
            for (int h = 0; h < heads; ++h) {
                const std::size_t at =
                    (t * static_cast<std::size_t>(heads) + static_cast<std::size_t>(h)) * kDim;
                std::vector<float> head(before.begin() + static_cast<std::ptrdiff_t>(at),
                                        before.begin() + static_cast<std::ptrdiff_t>(at + kDim));
                gpt_oss::Rope::rotate(head, cos, sin);
                for (int i = 0; i < kDim; ++i) {
                    const double size =
                        std::abs(before[at + static_cast<std::size_t>(i % 32)]) +
                        std::abs(before[at + 32 + static_cast<std::size_t>(i % 32)]);
                    ASSERT_NEAR(gpu[at + static_cast<std::size_t>(i)],
                                head[static_cast<std::size_t>(i)], 1e-5 * size * 1.3466 + 1e-7)
                        << "position " << start + t << ", head " << h << ", value " << i;
                }
            }
        };
        for (std::uint32_t t = 0; t < kTokens; ++t) {
            expect_rotated(q, qb, kHeads, t);
            expect_rotated(k, kb, kKvHeads, t);
        }
    }
}

TEST_F(Attention, KvWriteFillsTheRingRows) {
    constexpr std::uint32_t kRowFloats = 512; // 8 kv heads of 64
    constexpr std::uint64_t kCapacity = 5;
    constexpr std::uint32_t kTokens = 3;
    constexpr std::uint64_t kStart = 9; // positions 9, 10, 11 go to rows 4, 0, 1
    const auto k = uniform(kTokens * kRowFloats, -1, 1);
    const auto v = uniform(kTokens * kRowFloats, -1, 1);
    auto* kb = upload(k);
    auto* vb = upload(v);
    auto* keys = buffer(kCapacity * kRowFloats * 4);
    auto* values = buffer(kCapacity * kRowFloats * 4);
    const KvWriteParams p{.row_floats = kRowFloats,
                          .tokens = kTokens,
                          .start_position = kStart,
                          .capacity = kCapacity};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("kv_write"),
                        {kb->gpuAddress(), vb->gpuAddress(), keys->gpuAddress(),
                         values->gpuAddress(), param(p)},
                        groups_for(kTokens * kRowFloats), kThreads);
    });
    const auto key_rows = view<float>(keys);
    const auto value_rows = view<float>(values);
    for (std::uint32_t t = 0; t < kTokens; ++t) {
        const std::uint64_t row = (kStart + t) % kCapacity;
        for (std::uint32_t c = 0; c < kRowFloats; ++c) {
            ASSERT_EQ(key_rows[row * kRowFloats + c], k[t * kRowFloats + c]);
            ASSERT_EQ(value_rows[row * kRowFloats + c], v[t * kRowFloats + c]);
        }
    }
    EXPECT_EQ(key_rows[2 * kRowFloats], 0.0f) << "row 2 holds no position of this pass";
}

TEST_F(Attention, SlidingWindowOverARing) {
    // gpt-oss shapes: 64 heads share 8 kv heads. Window 128 in a ring of 140 rows, at
    // positions 300 to 302, so the visible rows wrap around the end of the ring.
    check_attention(64, 8, 64, 140, 128, 300, 3);
}

TEST_F(Attention, FullAttentionOverALongContext) {
    check_attention(64, 8, 64, 2048, 0, 1500, 2);
}

TEST_F(Attention, FewerPositionsThanSimdGroups) {
    // Position 0 sees one key, and position 3 four: most SIMD groups see nothing.
    check_attention(8, 2, 64, 16, 0, 0, 4);
}

TEST_F(Attention, HeadDim128) {
    check_attention(4, 4, 128, 64, 0, 40, 2);
}

// The tiled prompt attention (ADR-036), with gpt-oss shapes first: 64 heads share 8 KV heads.
TEST_F(Attention, TiledSlidingWindowOverARing) {
    // A pass of 37 tokens at positions 300 to 336, in the ring that a window of 128 and a
    // pass of 37 need, rounded up to a multiple of 64 rows (ADR-039). The last tile is cut,
    // and the visible rows wrap around the ring.
    check_attention(64, 8, 64, 192, 128, 300, 37, true);
}

TEST_F(Attention, TiledFullAttentionFromPositionZero) {
    // The first pass of a prompt: token 0 sees only itself, and 515 tokens end in a cut tile.
    check_attention(64, 8, 64, 640, 0, 0, 515, true);
}

TEST_F(Attention, TiledFullAttentionAfterAnEarlierPass) {
    check_attention(64, 8, 64, 2048, 0, 1000, 100, true);
}

TEST_F(Attention, TiledOtherHeadGroups) {
    // 4 query heads per KV head, and 64 query heads with one KV head.
    check_attention(16, 4, 64, 256, 0, 5, 40, true);
    check_attention(64, 1, 64, 256, 100, 120, 9, true);
}

} // namespace
} // namespace macinfer
