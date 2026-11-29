// Tests for the prompt-pass kernels of DeepSeek-V4 (kernels/v4_prompt.h). Each pass kernel
// must give every token of a pass the same bits as the decode kernel of v4_attention.h or
// v4_ops.h gives that token alone. The decode kernels have their own tests against the CPU
// reference (v4_attention_test.cpp, v4_ops_test.cpp). The compressor's pass kernels are in
// v4_attention_test.cpp, against the CPU's Compressor. The window ring and the compressed
// entries hold bfloat16 (ADR-082), and the kv rows of a pass hold bfloat16 values as float32.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "experts/token_groups.hpp"
#include "kernels/gpu_fixture.hpp"
#include "kernels/params.h"
#include "model/deepseek_v4/quant.hpp"

namespace macinfer {
namespace {

using namespace kernels;

constexpr std::size_t kThreads = 256;

// The values rounded to bfloat16, and the bfloat16 bits of such values.
std::vector<float> rounded(std::vector<float> values) {
    deepseek_v4::round_to_bf16(values);
    return values;
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        bits[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(values[i]) >> 16);
    }
    return bits;
}

std::size_t mismatches(std::span<const float> a, std::span<const float> b) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        count += std::bit_cast<std::uint32_t>(a[i]) == std::bit_cast<std::uint32_t>(b[i]) ? 0 : 1;
    }
    return count;
}

class V4Prompt : public test::GpuFixture {
protected:
    std::mt19937 random_{20261123};

    void attention_pass_case(std::uint32_t heads);

    std::vector<float> normal(std::size_t count, float scale = 1.0f) {
        std::vector<float> values(count);
        std::normal_distribution<float> dist(0.0f, scale);
        for (auto& v : values) {
            v = dist(random_);
        }
        return values;
    }
};

// 40 tokens from position 600, 64 heads of 128, ratio 4: each token sees 150 to 160 entries
// and keeps the top 64. Per token, indexer_scores and top_k as decode runs them give the
// expected scores and choice.
TEST_F(V4Prompt, IndexerPassMatchesDecodeTokenByToken) {
    const std::uint32_t heads = 64;
    const std::uint32_t dim = 128;
    const std::uint32_t start = 600;
    const std::uint32_t tokens = 40;
    const std::uint32_t ratio = 4;
    const std::uint32_t k = 64;
    const std::uint32_t entries = (start + tokens) / ratio;
    const std::uint32_t stride = entries;
    const auto q = normal(std::size_t{tokens} * heads * dim);
    const auto keys = rounded(normal(std::size_t{entries} * dim));
    const auto w = normal(std::size_t{tokens} * heads);
    const float scale = 0.01f;

    auto* qb = upload(q);
    auto* kb = upload(bf16_bits(keys));
    auto* wb = upload(w);
    auto* scores = buffer(std::size_t{tokens} * stride * 4);
    auto* chosen = upload(std::vector<std::int32_t>(std::size_t{tokens} * k, -1));
    const IndexerPassParams p{.heads = heads,
                              .dim = dim,
                              .stride = stride,
                              .weight_scale = scale,
                              .start = start,
                              .tokens = tokens,
                              .ratio = ratio,
                              .k = k};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(
            encoder, table, pipeline("indexer_pass_scores"),
            {qb->gpuAddress(), kb->gpuAddress(), wb->gpuAddress(), scores->gpuAddress(), param(p)},
            MTL::Size{(entries + 7) / 8, tokens, 1}, kThreads);
        metal::barrier(encoder);
        metal::dispatch(encoder, table, pipeline("top_k_pass"),
                        {scores->gpuAddress(), chosen->gpuAddress(), param(p)}, tokens, 1024);
    });

    for (std::uint32_t t = 0; t < tokens; ++t) {
        SCOPED_TRACE(t);
        const std::uint32_t visible = (start + t + 1) / ratio;
        auto* qt = upload(std::vector<float>(q.begin() + std::ptrdiff_t{t} * heads * dim,
                                             q.begin() + std::ptrdiff_t{t + 1} * heads * dim));
        auto* wt = upload(std::vector<float>(w.begin() + std::ptrdiff_t{t} * heads,
                                             w.begin() + std::ptrdiff_t{t + 1} * heads));
        auto* st = buffer(std::size_t{visible} * 4);
        auto* ct = upload(std::vector<std::int32_t>(k, -1));
        run([&](auto* encoder, auto* table) {
            metal::dispatch(
                encoder, table, pipeline("indexer_scores"),
                {qt->gpuAddress(), kb->gpuAddress(), wt->gpuAddress(), st->gpuAddress(),
                 param(IndexerScoresParams{
                     .heads = heads, .dim = dim, .entries = visible, .weight_scale = scale})},
                (visible + 7) / 8, kThreads);
            metal::barrier(encoder);
            metal::dispatch(encoder, table, pipeline("top_k"),
                            {st->gpuAddress(), ct->gpuAddress(),
                             param(TopKParams{.count = visible, .k = k, .pad0 = 0, .pad1 = 0})},
                            1, 1024);
        });
        EXPECT_EQ(mismatches(view<float>(scores).subspan(std::size_t{t} * stride, visible),
                             view<float>(st).first(visible)),
                  0U)
            << "scores";
        const auto got = view<std::int32_t>(chosen).subspan(std::size_t{t} * k, k);
        const auto expected = view<std::int32_t>(ct).first(k);
        EXPECT_TRUE(std::equal(got.begin(), got.end(), expected.begin())) << "chosen";
    }
}

// 70 tokens from position 150 with a window of 128: the first tokens read window rows from
// the ring, the later ones only the pass's own rows. Three kinds: compressed entries every 8
// positions (HCA), a chosen list per token (CSA, at most 16), and none (window layers). With
// 4 heads, 4 SIMD groups of one head each; with 40, 32 SIMD groups, of which 8 take a second
// head; with 70, two threadgroups, the second with 6 heads.
// Per token, v4_attention with a ring that holds that token's window gives the expected bits.
// After the pass, v4_ring_store leaves the ring of the last position.
TEST_F(V4Prompt, AttentionPassMatchesDecodeTokenByToken) {
    for (const std::uint32_t heads : {4U, 40U, 70U}) {
        SCOPED_TRACE(heads);
        attention_pass_case(heads);
    }
}

void V4Prompt::attention_pass_case(std::uint32_t heads) {
    const std::uint32_t dim = 512;
    const std::uint32_t window = 128;
    const std::uint32_t start = 150;
    const std::uint32_t tokens = 70;
    const std::uint32_t end = start + tokens;
    struct Case {
        std::uint32_t ratio;
        bool chosen;
    };
    for (const Case c : {Case{8, false}, Case{4, true}, Case{0, false}}) {
        SCOPED_TRACE(c.ratio);
        const std::uint32_t topk = 16;
        const auto kv = rounded(normal(std::size_t{end} * dim)); // every position's kv row
        const auto q = normal(std::size_t{tokens} * heads * dim, 0.05f);
        const std::uint32_t entry_count = c.ratio == 0 ? 1 : end / c.ratio;
        const auto entries = rounded(normal(std::size_t{entry_count} * dim));
        const auto sink = normal(heads);
        // Each token's chosen list: sorted distinct visible entries, as top_k writes them.
        std::vector<std::int32_t> chosen(std::size_t{tokens} * topk, -1);
        if (c.chosen) {
            for (std::uint32_t t = 0; t < tokens; ++t) {
                const std::uint32_t visible = (start + t + 1) / c.ratio;
                std::vector<std::int32_t> all(visible);
                std::iota(all.begin(), all.end(), 0);
                std::shuffle(all.begin(), all.end(), random_);
                const std::uint32_t take = std::min(visible, topk);
                std::sort(all.begin(), all.begin() + take);
                std::copy_n(all.begin(), take, chosen.begin() + std::ptrdiff_t{t} * topk);
            }
        }
        // The ring before the pass: the rows of the last `window` positions before start.
        std::vector<float> ring(std::size_t{window} * dim, 0.0f);
        for (std::uint32_t pos = start - window; pos < start; ++pos) {
            std::copy_n(kv.begin() + std::ptrdiff_t{pos} * dim, dim,
                        ring.begin() + std::ptrdiff_t{pos % window} * dim);
        }
        auto* qb = upload(q);
        auto* rb = upload(bf16_bits(ring));
        auto* pb = upload(std::vector<float>(kv.begin() + std::ptrdiff_t{start} * dim, kv.end()));
        auto* eb = upload(bf16_bits(entries));
        auto* cb = upload(chosen);
        auto* sb = upload(sink);
        auto* ob = buffer(std::size_t{tokens} * heads * dim * 4);
        const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(dim));
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("v4_attention_pass"),
                            {qb->gpuAddress(), rb->gpuAddress(), pb->gpuAddress(), eb->gpuAddress(),
                             cb->gpuAddress(), sb->gpuAddress(), ob->gpuAddress(),
                             param(V4AttentionPassParams{.heads = heads,
                                                         .dim = dim,
                                                         .window = window,
                                                         .start = start,
                                                         .tokens = tokens,
                                                         .ratio = c.ratio,
                                                         .use_chosen = c.chosen ? 1U : 0U,
                                                         .topk = topk,
                                                         .softmax_scale = softmax_scale,
                                                         .first = 0,
                                                         .pad0 = 0,
                                                         .pad1 = 0})},
                            MTL::Size{(heads + 63) / 64, tokens, 1},
                            std::size_t{32} * std::min(heads, 32U));
            metal::barrier(encoder);
            metal::dispatch(encoder, table, pipeline("v4_ring_store"),
                            {pb->gpuAddress(), rb->gpuAddress(),
                             param(V4RingStoreParams{
                                 .dim = dim, .window = window, .start = start, .tokens = tokens})},
                            (std::size_t{window} * dim + kThreads - 1) / kThreads, kThreads);
        });

        for (std::uint32_t t = 0; t < tokens; ++t) {
            SCOPED_TRACE(t);
            const std::uint32_t position = start + t;
            std::vector<float> token_ring(std::size_t{window} * dim, 0.0f);
            for (std::uint32_t pos = position + 1 - window; pos <= position; ++pos) {
                std::copy_n(kv.begin() + std::ptrdiff_t{pos} * dim, dim,
                            token_ring.begin() + std::ptrdiff_t{pos % window} * dim);
            }
            std::uint32_t compressed = 0;
            if (c.ratio != 0) {
                compressed = (position + 1) / c.ratio;
                if (c.chosen) {
                    compressed = std::min(compressed, topk);
                }
            }
            auto* qt = upload(std::vector<float>(q.begin() + std::ptrdiff_t{t} * heads * dim,
                                                 q.begin() + std::ptrdiff_t{t + 1} * heads * dim));
            auto* rt = upload(bf16_bits(token_ring));
            auto* ct =
                upload(std::vector<std::int32_t>(chosen.begin() + std::ptrdiff_t{t} * topk,
                                                 chosen.begin() + std::ptrdiff_t{t + 1} * topk));
            auto* ot = buffer(std::size_t{heads} * dim * 4);
            run([&](auto* encoder, auto* table) {
                metal::dispatch(encoder, table, pipeline("v4_attention"),
                                {qt->gpuAddress(), rt->gpuAddress(), eb->gpuAddress(),
                                 ct->gpuAddress(), sb->gpuAddress(), ot->gpuAddress(),
                                 param(V4AttentionParams{.heads = heads,
                                                         .dim = dim,
                                                         .window = window,
                                                         .position = position,
                                                         .compressed = compressed,
                                                         .use_chosen = c.chosen ? 1U : 0U,
                                                         .softmax_scale = softmax_scale,
                                                         .pad = 0})},
                                heads, kThreads);
            });
            EXPECT_EQ(mismatches(view<float>(ob).subspan(std::size_t{t} * heads * dim, heads * dim),
                                 view<float>(ot).first(heads * dim)),
                      0U);
        }
        std::vector<float> expected_ring(std::size_t{window} * dim, 0.0f);
        for (std::uint32_t pos = end - window; pos < end; ++pos) {
            std::copy_n(kv.begin() + std::ptrdiff_t{pos} * dim, dim,
                        expected_ring.begin() + std::ptrdiff_t{pos % window} * dim);
        }
        const auto expected_bits = bf16_bits(expected_ring);
        const auto ring_bits = view<std::uint16_t>(rb).first(expected_bits.size());
        EXPECT_TRUE(std::equal(ring_bits.begin(), ring_bits.end(), expected_bits.begin()))
            << "ring";
    }
}

// 9 tokens with 6 of 16 experts each, their outputs grouped by expert as a pass's hand-off
// groups them (experts::group_tokens). The groups run in three chunks; each chunk's
// v4_expert_accumulate adds into the running sums, and add() then adds the shared expert.
// Per token, v4_expert_sum on the token's own outputs gives the expected bits.
TEST_F(V4Prompt, ExpertAccumulateMatchesExpertSumTokenByToken) {
    const std::uint32_t tokens = 9;
    const std::uint32_t k = 6;
    const std::uint32_t hidden = 300;
    std::vector<std::int32_t> ids(std::size_t{tokens} * k);
    for (std::uint32_t t = 0; t < tokens; ++t) {
        std::vector<std::int32_t> experts(16);
        std::iota(experts.begin(), experts.end(), 0);
        std::shuffle(experts.begin(), experts.end(), random_);
        std::copy_n(experts.begin(), k, ids.begin() + std::ptrdiff_t{t} * k);
    }
    auto grouped = experts::group_tokens(ids, k, 16);
    ASSERT_TRUE(grouped) << grouped.error().describe();
    const auto& groups = grouped->groups;
    ASSERT_GE(groups.size(), 3U);
    const auto rows = static_cast<std::uint32_t>(ids.size());
    const auto down = normal(std::size_t{rows} * hidden);
    const auto shared = normal(std::size_t{tokens} * hidden);
    // Three chunks of consecutive groups.
    const std::vector<std::size_t> cuts = {0, groups.size() / 3, 2 * groups.size() / 3,
                                           groups.size()};

    auto* ib = upload(ids);
    auto* rb = upload(grouped->rows);
    auto* db = upload(down);
    auto* sb = upload(shared);
    auto* ob = upload(std::vector<float>(std::size_t{tokens} * hidden, 12345.0f));
    const auto n = static_cast<std::uint32_t>(std::size_t{tokens} * hidden);
    run([&](auto* encoder, auto* table) {
        for (std::size_t c = 0; c + 1 < cuts.size(); ++c) {
            const std::uint32_t first = groups[cuts[c]].first;
            const std::uint32_t end = groups[cuts[c + 1] - 1].first + groups[cuts[c + 1] - 1].count;
            metal::dispatch(encoder, table, pipeline("v4_expert_accumulate"),
                            {ib->gpuAddress(), rb->gpuAddress(),
                             db->gpuAddress() + std::size_t{first} * hidden * 4, ob->gpuAddress(),
                             param(V4ExpertAccumulateParams{.k = k,
                                                            .hidden = hidden,
                                                            .tokens = tokens,
                                                            .first = first,
                                                            .rows = end - first,
                                                            .pad0 = 0,
                                                            .pad1 = 0,
                                                            .pad2 = 0})},
                            (n + kThreads - 1) / kThreads, kThreads);
            metal::barrier(encoder);
        }
        metal::dispatch(
            encoder, table, pipeline("add"),
            {ob->gpuAddress(), sb->gpuAddress(), param(CountParams{.count = n, .pad = 0})},
            (n + kThreads - 1) / kThreads, kThreads);
    });
    for (std::uint32_t t = 0; t < tokens; ++t) {
        SCOPED_TRACE(t);
        std::vector<float> routed(std::size_t{k} * hidden);
        for (std::uint32_t r = 0; r < k; ++r) {
            const std::uint32_t row = grouped->rows[std::size_t{t} * k + r];
            std::copy_n(down.begin() + std::ptrdiff_t{row} * hidden, hidden,
                        routed.begin() + std::ptrdiff_t{r} * hidden);
        }
        auto* it = upload(std::vector<std::int32_t>(ids.begin() + std::ptrdiff_t{t} * k,
                                                    ids.begin() + std::ptrdiff_t{t + 1} * k));
        auto* rt = upload(routed);
        auto* st = upload(std::vector<float>(shared.begin() + std::ptrdiff_t{t} * hidden,
                                             shared.begin() + std::ptrdiff_t{t + 1} * hidden));
        auto* ot = buffer(std::size_t{hidden} * 4);
        run([&](auto* encoder, auto* table) {
            metal::dispatch(
                encoder, table, pipeline("v4_expert_sum"),
                {it->gpuAddress(), rt->gpuAddress(), st->gpuAddress(), ot->gpuAddress(),
                 param(V4ExpertSumParams{.k = k, .hidden = hidden, .pad0 = 0, .pad1 = 0})},
                (hidden + kThreads - 1) / kThreads, kThreads);
        });
        EXPECT_EQ(mismatches(view<float>(ob).subspan(std::size_t{t} * hidden, hidden),
                             view<float>(ot).first(hidden)),
                  0U);
    }
}

} // namespace
} // namespace macinfer
