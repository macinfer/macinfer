// Tests for the DeepSeek-V4 attention kernels (kernels/v4_attention.h) against the CPU
// reference of milestone 8 (model/deepseek_v4): the compressor on the small model's
// weights, the indexer's scores, the top-k choice and the attention with the sink. The
// window ring and the compressed entries hold bfloat16 (ADR-082), so the tests give the
// readers bfloat16 rows and the CPU the same values.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include "core/quant.hpp"
#include "kernels/gpu_fixture.hpp"
#include "kernels/params.h"
#include "model/deepseek_v4/compressor.hpp"
#include "model/deepseek_v4/quant.hpp"
#include "model/deepseek_v4/rope.hpp"
#include "model/deepseek_v4/weights.hpp"
#include "model/deepseek_v4_fixture.hpp"

namespace macinfer {
namespace {

using namespace kernels;
namespace v4 = deepseek_v4;

constexpr std::size_t kThreads = 256;

std::size_t groups_of(std::size_t values) {
    return (values + kThreads - 1) / kThreads;
}

// The bfloat16 bits of values that bfloat16 holds exactly, for example after
// deepseek_v4::round_to_bf16.
std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        bits[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(values[i]) >> 16);
    }
    return bits;
}

class V4Attention : public test::GpuFixture {
protected:
    std::mt19937 random_{20261122};

    std::vector<float> normal(std::size_t count, float scale = 1.0f) {
        std::vector<float> values(count);
        std::normal_distribution<float> dist(0.0f, scale);
        for (auto& v : values) {
            v = dist(random_);
        }
        return values;
    }

    // Random values that bfloat16 holds exactly, as the rows of the caches.
    std::vector<float> normal_bf16(std::size_t count, float scale = 1.0f) {
        auto values = normal(count, scale);
        v4::round_to_bf16(values);
        return values;
    }
};

// A compressor of the small model, token by token on the GPU as the runner encodes it, and
// the CPU's Compressor on the same inputs. base: the tensor name prefix, for example
// "layers.1.attn.compressor".
struct CompressorCase {
    std::string base;
    int ratio;
    std::size_t dim;
    bool rotate;
    std::size_t tokens;
};

TEST_F(V4Attention, CompressorMatchesTheCpu) {
    const auto config = test::small_v4_config();
    const test::V4Fixture fixture("small_model");
    const std::size_t hidden = 256;
    for (const CompressorCase& c :
         {CompressorCase{"layers.1.attn.compressor", 4, 128, false, 14},
          CompressorCase{"layers.1.attn.indexer.compressor", 4, 128, true, 14},
          CompressorCase{"layers.2.attn.compressor", 8, 128, false, 19}}) {
        SCOPED_TRACE(c.base);
        const bool overlap = c.ratio == 4;
        const std::size_t width = (overlap ? 2 : 1) * c.dim;
        const std::size_t rows = (overlap ? 2 : 1) * static_cast<std::size_t>(c.ratio);
        // The CPU side decodes the BF16 weights through the loader's rules.
        const auto decode = [&](const std::string& name) {
            const auto bytes = fixture.raw(name);
            std::vector<float> values(bytes.size() / 2);
            for (std::size_t i = 0; i < values.size(); ++i) {
                values[i] = bf16_to_float(
                    static_cast<std::uint16_t>(bytes[2 * i] | (bytes[2 * i + 1] << 8U)));
            }
            return values;
        };
        const auto wkv_f = decode(c.base + ".wkv.weight");
        const auto wgate_f = decode(c.base + ".wgate.weight");
        const auto norm_f = decode(c.base + ".norm.weight");
        const auto ape = fixture.floats(c.base + ".ape");
        const auto rope = v4::RopeTable::compressed(config);
        v4::Compressor cpu(config, c.ratio, c.dim, c.rotate,
                           {.wkv = wkv_f, .wgate = wgate_f, .ape = ape, .norm = norm_f}, rope);

        auto* wkv_b = upload(fixture.raw(c.base + ".wkv.weight"));
        auto* wgate_b = upload(fixture.raw(c.base + ".wgate.weight"));
        auto* norm_b = upload(fixture.raw(c.base + ".norm.weight"));
        auto* ape_b = upload(ape);
        auto* freq_b = upload(std::vector<float>(rope.inverse_frequencies().begin(),
                                                 rope.inverse_frequencies().end()));
        auto* state_kv = buffer(rows * width * 4);
        auto* state_score =
            upload(std::vector<float>(rows * width, -std::numeric_limits<float>::infinity()));
        auto* kv = buffer(width * 4);
        auto* score = buffer(width * 4);
        auto* entries = buffer(c.tokens / static_cast<std::size_t>(c.ratio) * c.dim * 4 + 4);
        auto* none = buffer(16);

        for (std::size_t t = 0; t < c.tokens; ++t) {
            const auto x = normal(hidden);
            cpu.forward(x, static_cast<std::int64_t>(t));
            auto* xb = upload(x);
            const auto slot = static_cast<std::uint32_t>(t % static_cast<std::size_t>(c.ratio));
            const bool completes = slot == static_cast<std::uint32_t>(c.ratio - 1);
            const std::size_t chunk = t / static_cast<std::size_t>(c.ratio);
            const MTL::GPUAddress entry = entries->gpuAddress() + chunk * c.dim * 4;
            const MatvecParams mv{.rows = static_cast<std::uint32_t>(width),
                                  .cols = static_cast<std::uint32_t>(hidden),
                                  .has_bias = 0,
                                  .pad = 0};
            const CompressorUpdateParams update{
                .width = static_cast<std::uint32_t>(width),
                .row = (overlap ? static_cast<std::uint32_t>(c.ratio) : 0U) + slot,
                .slot = slot,
                .pad = 0};
            const CompressorEmitParams emit{.dim = static_cast<std::uint32_t>(c.dim),
                                            .width = static_cast<std::uint32_t>(width),
                                            .rows = static_cast<std::uint32_t>(rows),
                                            .ratio = static_cast<std::uint32_t>(c.ratio),
                                            .overlap = overlap ? 1U : 0U,
                                            .pad0 = 0,
                                            .pad1 = 0,
                                            .pad2 = 0};
            const RmsNormParams norm{.cols = static_cast<std::uint32_t>(c.dim),
                                     .tokens = 1,
                                     .eps = 1e-6f,
                                     .no_weight = 0};
            const RopePairsParams rope_p{.rows = 1,
                                         .row_stride = static_cast<std::uint32_t>(c.dim),
                                         .offset = static_cast<std::uint32_t>(c.dim - 64),
                                         .pairs = 32,
                                         .position = static_cast<std::uint32_t>(chunk) *
                                                     static_cast<std::uint32_t>(c.ratio),
                                         .inverse = 0,
                                         .rows_per_position = 0,
                                         .position_step = 0};
            const HadamardParams hadamard{.rows = 1,
                                          .row_stride = 128,
                                          .scale = static_cast<float>(1.0 / std::sqrt(128.0)),
                                          .pad = 0};
            const RoundTripParams round{
                .rows = 1,
                .row_stride = static_cast<std::uint32_t>(c.dim),
                .count = static_cast<std::uint32_t>(c.rotate ? c.dim : c.dim - 64),
                .block = c.rotate ? 32U : 64U,
                .format = c.rotate ? 1U : 0U,
                .pad0 = 0,
                .pad1 = 0,
                .pad2 = 0};
            run([&](auto* encoder, auto* table) {
                metal::dispatch(encoder, table, pipeline("matvec_bf16"),
                                {wkv_b->gpuAddress(), xb->gpuAddress(), none->gpuAddress(),
                                 kv->gpuAddress(), param(mv)},
                                (width + 7) / 8, kThreads);
                metal::dispatch(encoder, table, pipeline("matvec_bf16"),
                                {wgate_b->gpuAddress(), xb->gpuAddress(), none->gpuAddress(),
                                 score->gpuAddress(), param(mv)},
                                (width + 7) / 8, kThreads);
                metal::barrier(encoder);
                metal::dispatch(encoder, table, pipeline("compressor_update"),
                                {kv->gpuAddress(), score->gpuAddress(), ape_b->gpuAddress(),
                                 state_kv->gpuAddress(), state_score->gpuAddress(), param(update)},
                                groups_of(width), kThreads);
                if (!completes) {
                    return;
                }
                metal::barrier(encoder);
                metal::dispatch(
                    encoder, table, pipeline("compressor_emit"),
                    {state_kv->gpuAddress(), state_score->gpuAddress(), entry, param(emit)},
                    groups_of(c.dim), kThreads);
                metal::barrier(encoder);
                metal::dispatch(encoder, table, pipeline("rms_norm"),
                                {entry, norm_b->gpuAddress(), entry, param(norm)}, 1, kThreads);
                metal::barrier(encoder);
                metal::dispatch(encoder, table, pipeline("rope_pairs"),
                                {entry, freq_b->gpuAddress(), param(rope_p)}, 1, kThreads);
                metal::barrier(encoder);
                if (c.rotate) {
                    metal::dispatch(encoder, table, pipeline("hadamard"), {entry, param(hadamard)},
                                    1, kThreads);
                    metal::barrier(encoder);
                }
                metal::dispatch(encoder, table, pipeline("round_trip"), {entry, param(round)}, 1,
                                kThreads);
            });
        }
        const auto expected = cpu.entries();
        ASSERT_EQ(expected.size(), c.tokens / static_cast<std::size_t>(c.ratio) * c.dim);
        const float error =
            test::max_row_error(view<float>(entries).first(expected.size()), expected, c.dim);
        EXPECT_LE(error, 1e-5f) << "entries";
    }
}

// The same compressors in prompt passes of mixed sizes, as the runner encodes them:
// matmul_bf16_f32 for the candidates and scores of all the pass's tokens, then
// compressor_pass_emit, compressor_pass_state, and the RMS norm, RoPE and round trips on the
// rows of the chunks that the pass completes. The passes start and end inside chunks, and some
// hold one token. The CPU's Compressor runs the same passes.
TEST_F(V4Attention, CompressorPassesMatchTheCpu) {
    const auto config = test::small_v4_config();
    const test::V4Fixture fixture("small_model");
    const std::size_t hidden = 256;
    const std::vector<std::size_t> passes = {5, 1, 1, 9, 3, 13, 2, 7};
    for (const CompressorCase& c :
         {CompressorCase{"layers.1.attn.compressor", 4, 128, false, 0},
          CompressorCase{"layers.1.attn.indexer.compressor", 4, 128, true, 0},
          CompressorCase{"layers.2.attn.compressor", 8, 128, false, 0}}) {
        SCOPED_TRACE(c.base);
        const bool overlap = c.ratio == 4;
        const auto ratio = static_cast<std::uint32_t>(c.ratio);
        const auto dim = static_cast<std::uint32_t>(c.dim);
        const auto width = (overlap ? 2U : 1U) * dim;
        const auto rows = (overlap ? 2U : 1U) * ratio;
        const auto decode = [&](const std::string& name) {
            const auto bytes = fixture.raw(name);
            std::vector<float> values(bytes.size() / 2);
            for (std::size_t i = 0; i < values.size(); ++i) {
                values[i] = bf16_to_float(
                    static_cast<std::uint16_t>(bytes[2 * i] | (bytes[2 * i + 1] << 8U)));
            }
            return values;
        };
        const auto wkv_f = decode(c.base + ".wkv.weight");
        const auto wgate_f = decode(c.base + ".wgate.weight");
        const auto norm_f = decode(c.base + ".norm.weight");
        const auto ape = fixture.floats(c.base + ".ape");
        const auto rope = v4::RopeTable::compressed(config);
        v4::Compressor cpu(config, c.ratio, c.dim, c.rotate,
                           {.wkv = wkv_f, .wgate = wgate_f, .ape = ape, .norm = norm_f}, rope);

        auto* wkv_b = upload(fixture.raw(c.base + ".wkv.weight"));
        auto* wgate_b = upload(fixture.raw(c.base + ".wgate.weight"));
        auto* norm_b = upload(fixture.raw(c.base + ".norm.weight"));
        auto* ape_b = upload(ape);
        auto* freq_b = upload(std::vector<float>(rope.inverse_frequencies().begin(),
                                                 rope.inverse_frequencies().end()));
        auto* state_kv = buffer(std::size_t{rows} * width * 4);
        auto* state_score = upload(
            std::vector<float>(std::size_t{rows} * width, -std::numeric_limits<float>::infinity()));
        std::size_t total = 0;
        for (const std::size_t n : passes) {
            total += n;
        }
        auto* entries = buffer(total / ratio * c.dim * 4 + 4);

        std::uint32_t start = 0;
        for (const std::size_t n : passes) {
            const auto tokens = static_cast<std::uint32_t>(n);
            const auto x = normal(n * hidden);
            cpu.forward(x, start);
            auto* xb = upload(x);
            auto* kv = buffer(n * width * 4);
            auto* score = buffer(n * width * 4);
            const std::uint32_t end = start + tokens;
            const std::uint32_t first = start / ratio;
            const std::uint32_t chunks = end / ratio - first;
            const V4MatmulParams mm{.tokens = tokens,
                                    .rows = width,
                                    .cols = static_cast<std::uint32_t>(hidden),
                                    .x_stride = static_cast<std::uint32_t>(hidden),
                                    .y_stride = width,
                                    .has_low = 0,
                                    .pad0 = 0,
                                    .pad1 = 0};
            const CompressorPassParams pass{.dim = dim,
                                            .width = width,
                                            .rows = rows,
                                            .ratio = ratio,
                                            .overlap = overlap ? 1U : 0U,
                                            .start = start,
                                            .tokens = tokens,
                                            .first_chunk = first,
                                            .chunks = chunks,
                                            .pad0 = 0,
                                            .pad1 = 0,
                                            .pad2 = 0};
            const MTL::GPUAddress entry = entries->gpuAddress() + std::size_t{first} * c.dim * 4;
            const MTL::Size tiles{
                (width + MACINFER_MATMUL_TILE_OUTPUTS - 1) / MACINFER_MATMUL_TILE_OUTPUTS,
                (n + MACINFER_MATMUL_TILE_TOKENS - 1) / MACINFER_MATMUL_TILE_TOKENS, 1};
            run([&](auto* encoder, auto* table) {
                metal::dispatch(
                    encoder, table, pipeline("matmul_bf16_f32"),
                    {xb->gpuAddress(), wkv_b->gpuAddress(), kv->gpuAddress(), param(mm)}, tiles,
                    std::size_t{32} * MACINFER_MATMUL_SIMDGROUPS);
                metal::dispatch(
                    encoder, table, pipeline("matmul_bf16_f32"),
                    {xb->gpuAddress(), wgate_b->gpuAddress(), score->gpuAddress(), param(mm)},
                    tiles, std::size_t{32} * MACINFER_MATMUL_SIMDGROUPS);
                metal::barrier(encoder);
                if (chunks > 0) {
                    metal::dispatch(encoder, table, pipeline("compressor_pass_emit"),
                                    {kv->gpuAddress(), score->gpuAddress(), ape_b->gpuAddress(),
                                     state_kv->gpuAddress(), state_score->gpuAddress(), entry,
                                     param(pass)},
                                    groups_of(std::size_t{chunks} * dim), kThreads);
                    metal::barrier(encoder);
                }
                metal::dispatch(encoder, table, pipeline("compressor_pass_state"),
                                {kv->gpuAddress(), score->gpuAddress(), ape_b->gpuAddress(),
                                 state_kv->gpuAddress(), state_score->gpuAddress(), param(pass)},
                                groups_of(std::size_t{ratio} * width), kThreads);
                if (chunks == 0) {
                    return;
                }
                metal::dispatch(encoder, table, pipeline("rms_norm"),
                                {entry, norm_b->gpuAddress(), entry,
                                 param(RmsNormParams{
                                     .cols = dim, .tokens = chunks, .eps = 1e-6f, .no_weight = 0})},
                                chunks, kThreads);
                metal::barrier(encoder);
                metal::dispatch(encoder, table, pipeline("rope_pairs"),
                                {entry, freq_b->gpuAddress(),
                                 param(RopePairsParams{.rows = chunks,
                                                       .row_stride = dim,
                                                       .offset = dim - 64,
                                                       .pairs = 32,
                                                       .position = first * ratio,
                                                       .inverse = 0,
                                                       .rows_per_position = 1,
                                                       .position_step = ratio})},
                                groups_of(std::size_t{chunks} * 32), kThreads);
                metal::barrier(encoder);
                if (c.rotate) {
                    metal::dispatch(encoder, table, pipeline("hadamard"),
                                    {entry, param(HadamardParams{
                                                .rows = chunks,
                                                .row_stride = 128,
                                                .scale = static_cast<float>(1.0 / std::sqrt(128.0)),
                                                .pad = 0})},
                                    (chunks + 7) / 8, kThreads);
                    metal::barrier(encoder);
                }
                metal::dispatch(
                    encoder, table, pipeline("round_trip"),
                    {entry, param(RoundTripParams{.rows = chunks,
                                                  .row_stride = dim,
                                                  .count = c.rotate ? dim : dim - 64,
                                                  .block = c.rotate ? 32U : 64U,
                                                  .format = c.rotate ? 1U : 0U,
                                                  .pad0 = 0,
                                                  .pad1 = 0,
                                                  .pad2 = 0})},
                    (chunks * ((c.rotate ? dim : dim - 64) / (c.rotate ? 32 : 64)) + 7) / 8,
                    kThreads);
            });
            start = end;
        }
        const auto expected = cpu.entries();
        ASSERT_EQ(expected.size(), total / ratio * c.dim);
        const float error =
            test::max_row_error(view<float>(entries).first(expected.size()), expected, c.dim);
        EXPECT_LE(error, 1e-5f) << "entries";
    }
}

// The cache rows hold bfloat16 (ADR-082). v4_store_bf16 converts a float32 row into a cache
// row, and v4_round_bf16 rounds a pass's rows in place. Both must round as the CPU reference
// rounds, bit for bit, also at ties and large values.
TEST_F(V4Attention, Bf16RowsRoundLikeTheCpu) {
    auto values = normal(4096, 3.0f);
    values[0] = 1.0f + 0x1p-8f;        // a tie: rounds down to even
    values[1] = 1.0f + 3.0f * 0x1p-8f; // a tie: rounds up to even
    values[2] = 3.0e38f;               // near the float32 limit
    values[3] = 1.0e-40f;              // subnormal
    values[4] = -0.0f;
    auto expected = values;
    v4::round_to_bf16(expected);
    // Metal flushes subnormal floats to zero, and the CPU keeps them. A cache row comes out of
    // an RMS norm and an FP8 or FP4 round trip, so its values are never that small.
    expected[3] = 0.0f;
    auto* in = upload(values);
    auto* stored = buffer(values.size() * 2);
    auto* in_place = upload(values);
    const CountParams p{.count = static_cast<std::uint32_t>(values.size()), .pad = 0};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("v4_store_bf16"),
                        {in->gpuAddress(), stored->gpuAddress(), param(p)},
                        groups_of(values.size()), kThreads);
        metal::dispatch(encoder, table, pipeline("v4_round_bf16"),
                        {in_place->gpuAddress(), param(p)}, groups_of(values.size()), kThreads);
    });
    const auto bits = view<std::uint16_t>(stored).first(values.size());
    EXPECT_TRUE(std::ranges::equal(bits, bf16_bits(expected)));
    const auto got = view<float>(in_place).first(values.size());
    std::size_t different = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        different +=
            std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(expected[i]);
    }
    EXPECT_EQ(different, 0U);
}

// The indexer's scores against the CPU formula: the sum over heads of
// relu(q_h . key) * w_h * scale, in the order of the heads.
TEST_F(V4Attention, IndexerScoresMatchTheCpu) {
    const std::size_t heads = 64;
    const std::size_t dim = 128;
    const std::size_t entries = 700;
    const auto q = normal(heads * dim);
    const auto keys = normal_bf16(entries * dim);
    const auto w = normal(heads);
    const float scale = static_cast<float>(1.0 / std::sqrt(128.0) / std::sqrt(64.0));
    std::vector<float> expected(entries, 0.0f);
    for (std::size_t e = 0; e < entries; ++e) {
        for (std::size_t h = 0; h < heads; ++h) {
            float dot = 0.0f;
            for (std::size_t d = 0; d < dim; ++d) {
                dot += q[h * dim + d] * keys[e * dim + d];
            }
            expected[e] += std::max(dot, 0.0f) * (w[h] * scale);
        }
    }
    auto* qb = upload(q);
    auto* kb = upload(bf16_bits(keys));
    auto* wb = upload(w);
    auto* sb = buffer(entries * 4);
    const IndexerScoresParams p{.heads = 64,
                                .dim = 128,
                                .entries = static_cast<std::uint32_t>(entries),
                                .weight_scale = scale};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(
            encoder, table, pipeline("indexer_scores"),
            {qb->gpuAddress(), kb->gpuAddress(), wb->gpuAddress(), sb->gpuAddress(), param(p)},
            (entries + 7) / 8, kThreads);
    });
    test::expect_close(view<float>(sb).first(entries), expected, 1e-5f, "scores");
}

// top_k against a CPU partial sort with the same tie rule, on the same scores: few distinct
// values (many ties), negative values, zeros of both signs, and fewer scores than k.
TEST_F(V4Attention, TopKMatchesTheCpu) {
    for (const std::size_t count : {300U, 513U, 5000U, 70000U}) {
        SCOPED_TRACE(count);
        std::vector<float> scores(count);
        std::uniform_int_distribution<int> level(-40, 40);
        for (std::size_t i = 0; i < count; ++i) {
            const int l = level(random_);
            scores[i] = l == 0 ? (i % 2 == 0 ? 0.0f : -0.0f) : static_cast<float>(l) * 0.25f;
        }
        const std::size_t k = 512;
        std::vector<std::int32_t> order(count);
        std::iota(order.begin(), order.end(), 0);
        const std::size_t take = std::min(k, count);
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(take),
                          order.end(), [&](std::int32_t a, std::int32_t b) {
                              const float sa = scores[static_cast<std::size_t>(a)];
                              const float sb = scores[static_cast<std::size_t>(b)];
                              return sa > sb || (sa == sb && a < b);
                          });
        const std::set<std::int32_t> expected(order.begin(),
                                              order.begin() + static_cast<std::ptrdiff_t>(take));

        auto* sb = upload(scores);
        auto* cb = upload(std::vector<std::int32_t>(k, -1));
        const TopKParams p{
            .count = static_cast<std::uint32_t>(count), .k = 512, .pad0 = 0, .pad1 = 0};
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("top_k"),
                            {sb->gpuAddress(), cb->gpuAddress(), param(p)}, 1, 1024);
        });
        const auto chosen = view<std::int32_t>(cb).first(take);
        const std::set<std::int32_t> got(chosen.begin(), chosen.end());
        EXPECT_EQ(got.size(), take) << "every chosen index once";
        EXPECT_EQ(got, expected);
        EXPECT_TRUE(std::is_sorted(chosen.begin(), chosen.end())) << "index order";
    }
}

// Attention for one token against a CPU softmax with the sink: 4 heads of 512, a window of
// 128 at position 200 (more keys than one step of 64), with all compressed entries or a
// chosen list, and a short window at position 3.
TEST_F(V4Attention, AttentionMatchesTheCpu) {
    const std::size_t heads = 4;
    const std::size_t dim = 512;
    struct Case {
        std::uint32_t window;
        std::uint32_t position;
        std::size_t entries;
        std::vector<std::int32_t> chosen; // empty: all entries
    };
    for (const Case& c :
         {Case{128, 200, 100, {}}, Case{128, 200, 30, {29, 3, 17, 0, 8}}, Case{8, 3, 0, {}}}) {
        SCOPED_TRACE(c.position);
        const auto q = normal(heads * dim, 0.05f);
        const auto ring = normal_bf16(std::size_t{c.window} * dim);
        const auto entries = normal_bf16(std::max<std::size_t>(c.entries, 1) * dim);
        const auto sink = normal(heads);
        // The CPU: keys in the CPU's order, then one softmax with the sink.
        std::vector<const float*> keys;
        const std::uint32_t first = c.position + 1 > c.window ? c.position + 1 - c.window : 0;
        for (std::uint32_t pos = first; pos <= c.position; ++pos) {
            keys.push_back(ring.data() + std::size_t{pos % c.window} * dim);
        }
        const std::size_t compressed = c.chosen.empty() ? c.entries : c.chosen.size();
        for (std::size_t j = 0; j < compressed; ++j) {
            const std::size_t e = c.chosen.empty() ? j : static_cast<std::size_t>(c.chosen[j]);
            keys.push_back(entries.data() + e * dim);
        }
        const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(dim));
        std::vector<float> expected(heads * dim, 0.0f);
        for (std::size_t h = 0; h < heads; ++h) {
            std::vector<float> s(keys.size());
            float best = sink[h];
            for (std::size_t j = 0; j < keys.size(); ++j) {
                float dot = 0.0f;
                for (std::size_t d = 0; d < dim; ++d) {
                    dot += q[h * dim + d] * keys[j][d];
                }
                s[j] = dot * softmax_scale;
                best = std::max(best, s[j]);
            }
            float sum = std::exp(sink[h] - best);
            for (auto& v : s) {
                v = std::exp(v - best);
                sum += v;
            }
            for (std::size_t j = 0; j < keys.size(); ++j) {
                for (std::size_t d = 0; d < dim; ++d) {
                    expected[h * dim + d] += s[j] / sum * keys[j][d];
                }
            }
        }

        auto* qb = upload(q);
        auto* rb = upload(bf16_bits(ring));
        auto* eb = upload(bf16_bits(entries));
        auto* cb = upload(c.chosen);
        auto* sb = upload(sink);
        auto* ob = buffer(heads * dim * 4);
        const V4AttentionParams p{.heads = static_cast<std::uint32_t>(heads),
                                  .dim = static_cast<std::uint32_t>(dim),
                                  .window = c.window,
                                  .position = c.position,
                                  .compressed = static_cast<std::uint32_t>(compressed),
                                  .use_chosen = c.chosen.empty() ? 0U : 1U,
                                  .softmax_scale = softmax_scale,
                                  .pad = 0};
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("v4_attention"),
                            {qb->gpuAddress(), rb->gpuAddress(), eb->gpuAddress(), cb->gpuAddress(),
                             sb->gpuAddress(), ob->gpuAddress(), param(p)},
                            heads, kThreads);
        });
        test::expect_close(view<float>(ob).first(expected.size()), expected, 1e-5f, "attention");
    }
}

} // namespace
} // namespace macinfer
