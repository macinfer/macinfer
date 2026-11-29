// The exit gate of milestone 8 (ADR-042): one layer of each DeepSeek-V4-Flash kind on the
// real weights, against Block.forward of DeepSeek's reference code. The layers:
//
//   0  window attention, hash routing      3  HCA, scored routing
//   2  CSA, hash routing                   4  CSA, scored routing
//
// Each layer reads the embeddings of 2,310 tokens of real text (BOS and docs/design.md) in
// its 4 streams: a prompt pass of 2,302 tokens, then 8 decode steps. Near the end of the
// prompt a token sees more than 512 CSA entries, so the indexer must choose. The decode
// steps complete chunks of both compressed kinds. The reference values are kept at 37
// positions: chunk edges, the end of the prompt and the decode steps.
//
// The port sums in other orders than torch, so its values differ from the reference's by
// float32 noise, about 1e-7. The FP8 and FP4 roundings of the model amplify that noise:
// when a value lands on the other side of a rounding edge, the next product moves by one
// FP8 step of that value. The reference does the same to its own noise. With its input
// moved by one float32 step, its expert output moves by up to 1 - 4.4e-4 in cosine
// similarity (make_deepseek_v4_fixtures.py --noise). So the gate has two kinds of checks:
//
//   exact     Checks where the noise cannot grow: the experts on the reference's own
//             input, the sets of experts and of indexer entries, and the compressed cache
//             entries. The limits sit just above float32 noise or ask for equality.
//   whole     The attention, expert and layer outputs over the whole run. The limits sit
//             about 10 times above the reference's own noise floor of this fixture.
//
// The test needs the checkpoint in models/deepseek-v4-flash-0731 and the reference values
// from tools/fixtures/make_deepseek_v4_fixtures.py --real; without them it is skipped. It
// loads one layer at a time, about 3.7 GB. A debug build (sanitizers, no optimization)
// skips it, because a layer takes about 4 minutes there. The small model in
// deepseek_v4_layer_test.cpp runs the same code paths under the sanitizers.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/safetensors.hpp"
#include "model/deepseek_v4/layer.hpp"
#include "model/deepseek_v4/weights.hpp"
#include "model/deepseek_v4_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::deepseek_v4 {
namespace {

constexpr std::size_t kPrompt = 2302;

// The limits of the whole-run checks, from the measurements of 2026-11-22 on the M5 Pro
// (port / reference against itself with its input moved by one float32 step):
//   attention   lowest cosine 1 - 3.2e-6 / 1 - 3.2e-6, largest row error 1.9e-3 / 2.0e-3
//   experts     lowest cosine 1 - 4.1e-4 / 1 - 4.4e-4
//   output      lowest cosine 1 - 9.9e-5 / 1 - 1.1e-4
constexpr double kAttentionCosine = 1.0 - 2e-5;
constexpr float kAttentionRowError = 1e-2f;
constexpr double kExpertsCosine = 1.0 - 4e-3;
constexpr double kOutputCosine = 1.0 - 1e-3;

template <class T> std::vector<T> read(const SafetensorsFile& file, const std::string& name) {
    const TensorInfo* info = file.find(name);
    if (info == nullptr) {
        throw std::runtime_error("the fixture has no tensor " + name);
    }
    auto bytes = file.read_all(*info);
    if (!bytes) {
        throw std::runtime_error(bytes.error().describe());
    }
    std::vector<T> values(bytes->size() / sizeof(T));
    std::memcpy(values.data(), bytes->data(), bytes->size());
    return values;
}

double cosine(std::span<const float> a, std::span<const float> b) {
    double dot = 0;
    double aa = 0;
    double bb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
    }
    return dot / std::sqrt(aa * bb);
}

// The lowest cosine similarity over rows of `row` values, and its row.
std::pair<double, std::size_t> lowest_cosine(std::span<const float> actual,
                                             std::span<const float> expected, std::size_t row) {
    std::pair<double, std::size_t> lowest{1.0, 0};
    for (std::size_t begin = 0; begin + row <= expected.size(); begin += row) {
        const double c = cosine(actual.subspan(begin, row), expected.subspan(begin, row));
        if (c < lowest.first) {
            lowest = {c, begin / row};
        }
    }
    return lowest;
}

// Each token's experts with their weights, sorted by expert. The router orders them by
// score, and two experts with nearly the same score can swap places. The sum over the
// experts does not depend on that order.
std::vector<std::pair<std::int32_t, float>>
by_expert(std::span<const std::int32_t> experts, std::span<const float> weights, std::size_t k) {
    std::vector<std::pair<std::int32_t, float>> pairs;
    for (std::size_t i = 0; i < experts.size(); ++i) {
        pairs.emplace_back(experts[i], weights[i]);
    }
    for (std::size_t begin = 0; begin < pairs.size(); begin += k) {
        std::sort(pairs.begin() + static_cast<std::ptrdiff_t>(begin),
                  pairs.begin() + static_cast<std::ptrdiff_t>(begin + k));
    }
    return pairs;
}

// Expects the same experts per token and weights within `tolerance` (relative to 1 + w).
void expect_same_routing(const Routing& actual, std::span<const std::int32_t> experts,
                         std::span<const float> weights, std::size_t k, float tolerance,
                         const std::string& what) {
    const auto a = by_expert(actual.experts, actual.weights, k);
    const auto e = by_expert(experts, weights, k);
    ASSERT_EQ(a.size(), e.size()) << what;
    std::size_t other = 0;
    float worst = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        other += a[i].first == e[i].first ? 0 : 1;
        worst = std::max(worst, std::fabs(a[i].second - e[i].second) / (1.0f + e[i].second));
    }
    std::cout << std::format("  {}: {} other experts, largest weight difference {:.1e}\n", what,
                             other, worst);
    EXPECT_EQ(other, 0U) << what;
    EXPECT_LE(worst, tolerance) << what;
}

// Expects the same set of entries per token: [tokens][topk], -1 for none.
void expect_same_entries(std::vector<std::int32_t> actual, std::vector<std::int32_t> expected,
                         std::size_t topk, const std::string& what) {
    ASSERT_EQ(actual.size(), expected.size()) << what;
    std::size_t tokens = 0;
    for (std::size_t begin = 0; begin < expected.size(); begin += topk) {
        const auto a = actual.begin() + static_cast<std::ptrdiff_t>(begin);
        const auto e = expected.begin() + static_cast<std::ptrdiff_t>(begin);
        const auto n = static_cast<std::ptrdiff_t>(topk);
        std::sort(a, a + n);
        std::sort(e, e + n);
        tokens += std::equal(a, a + n, e) ? 0 : 1;
    }
    std::cout << std::format("  {}: {} positions with other entries\n", what, tokens);
    EXPECT_EQ(tokens, 0U) << what;
}

// What the port gives at the kept positions.
struct Kept {
    std::vector<float> out;           // [positions][hc][hidden]
    std::vector<float> attention_out; // [positions][hidden]
    std::vector<float> moe_out;       // [positions][hidden]
    Routing routing;
    std::vector<std::int32_t> chosen; // [positions][index_topk], CSA layers
};

class DeepseekV4RealLayer : public ::testing::TestWithParam<int> {};

TEST_P(DeepseekV4RealLayer, MatchesTheReference) {
#ifndef NDEBUG
    GTEST_SKIP() << "a layer takes minutes in a debug build; run the release build: "
                    "ctest --preset release -R DeepseekV4RealLayer";
#endif
    const int layer = GetParam();
    const auto model = test::model_dir("deepseek-v4-flash-0731");
    const auto fixture_path = test::test_data("deepseek-v4-flash/layers.safetensors");
    if (!std::filesystem::exists(model / "config.json") || !std::filesystem::exists(fixture_path)) {
        GTEST_SKIP() << "needs the checkpoint in " << model << " and " << fixture_path
                     << "; run uv run --group fixtures "
                        "tools/fixtures/make_deepseek_v4_fixtures.py --real";
    }
    if (test::is_lfs_pointer(fixture_path)) {
        GTEST_SKIP() << fixture_path << " is a Git LFS pointer. Run git lfs pull";
    }
    auto config = DeepseekV4Config::load(model / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    // The reference values come from the reference run in float32, whose caches kept float32.
    // The CPU model does the same here (ADR-082).
    config->bf16_kv_cache = false;
    auto checkpoint = Checkpoint::open(model);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    auto fixture = SafetensorsFile::open(fixture_path);
    ASSERT_TRUE(fixture) << fixture.error().describe();
    const std::string key = std::format("layer{}.", layer);
    if (fixture->find(key + "out") == nullptr) {
        GTEST_SKIP() << fixture_path << " has no values for layer " << layer;
    }

    const auto lookup = lookup_in(*checkpoint);
    const auto ids = read<std::int32_t>(*fixture, "ids");
    const auto positions = read<std::int32_t>(*fixture, "positions");
    const auto hidden = static_cast<std::size_t>(config->hidden_size);
    const auto hc = static_cast<std::size_t>(config->hc_mult);
    const std::size_t stream = hc * hidden;
    const auto k = static_cast<std::size_t>(config->experts_per_token);
    const auto topk = static_cast<std::size_t>(config->index_topk);

    // The 4 streams of each token start as copies of its embedding, as in
    // Transformer.forward.
    auto embedded = embed_tokens(lookup, *config, ids);
    ASSERT_TRUE(embedded) << embedded.error().describe();
    std::vector<float> streams(ids.size() * stream);
    for (std::size_t t = 0; t < ids.size(); ++t) {
        for (std::size_t j = 0; j < hc; ++j) {
            std::copy_n(embedded->begin() + static_cast<std::ptrdiff_t>(t * hidden), hidden,
                        streams.begin() + static_cast<std::ptrdiff_t>((t * hc + j) * hidden));
        }
    }

    const auto load_start = std::chrono::steady_clock::now();
    auto store = LayerWeightStore::load(lookup, *config, layer);
    ASSERT_TRUE(store) << store.error().describe();
    auto decoder = DecoderLayer::create(*config, layer, store->weights());
    ASSERT_TRUE(decoder) << decoder.error().describe();
    const auto run_start = std::chrono::steady_clock::now();

    Kept kept;
    const auto append = [](auto& to, auto from) { to.insert(to.end(), from.begin(), from.end()); };
    const auto keep = [&](std::size_t first, std::size_t count, std::span<const float> out) {
        for (const std::int32_t position : positions) {
            const auto p = static_cast<std::size_t>(position);
            if (p < first || p >= first + count) {
                continue;
            }
            const std::size_t i = p - first;
            append(kept.out, out.subspan(i * stream, stream));
            append(kept.attention_out, decoder->last_attention_out().subspan(i * hidden, hidden));
            append(kept.moe_out, decoder->last_moe_out().subspan(i * hidden, hidden));
            const Routing& routing = decoder->moe().last_routing();
            append(kept.routing.experts, std::span(routing.experts).subspan(i * k, k));
            append(kept.routing.weights, std::span(routing.weights).subspan(i * k, k));
            if (!decoder->attention().last_chosen().empty()) {
                append(kept.chosen, decoder->attention().last_chosen().subspan(i * topk, topk));
            }
        }
    };
    for (std::size_t first = 0; first < ids.size();) {
        const std::size_t count = first == 0 ? kPrompt : 1;
        std::vector<float> out(count * stream);
        decoder->forward(std::span(streams).subspan(first * stream, count * stream),
                         std::span(ids).subspan(first, count), static_cast<std::int64_t>(first),
                         out);
        keep(first, count, out);
        first += count;
    }
    const auto end = std::chrono::steady_clock::now();

    // ----- Exact checks -----

    // The experts alone, on the reference's own input at the kept positions.
    {
        auto moe = MoeLayer::create(*config, layer, store->weights().moe);
        ASSERT_TRUE(moe) << moe.error().describe();
        const auto ffn_in = read<float>(*fixture, key + "ffn_in");
        std::vector<std::int32_t> kept_ids;
        for (const std::int32_t position : positions) {
            kept_ids.push_back(ids[static_cast<std::size_t>(position)]);
        }
        std::vector<float> moe_out(ffn_in.size());
        moe->forward(ffn_in, kept_ids, moe_out);
        const auto expected = read<float>(*fixture, key + "ffn_out");
        const auto [lowest, row] = lowest_cosine(moe_out, expected, hidden);
        const float error = test::max_row_error(moe_out, expected, hidden);
        std::cout << std::format("  layer {} experts on the reference's input: lowest cosine "
                                 "1 - {:.1e}, largest row error {:.1e}\n",
                                 layer, 1.0 - lowest, error);
        EXPECT_GE(lowest, 1.0 - 1e-9) << "experts at position " << positions[row];
        EXPECT_LE(error, 1e-5f) << "experts";
        expect_same_routing(moe->last_routing(),
                            read<std::int32_t>(*fixture, key + "route_experts"),
                            read<float>(*fixture, key + "route_weights"), k, 1e-5f,
                            std::format("layer {} routing on the reference's input", layer));

        // The same experts from the repack (ADR-046), when it exists. The repack only moves
        // bytes, so the output is the same bits.
        const auto repack_dir = model / "macinfer";
        if (std::filesystem::exists(repack_dir / "experts.json")) {
            auto repacked = RepackedExperts::open(repack_dir, *config);
            ASSERT_TRUE(repacked) << repacked.error().describe();
            std::vector<RoutedExpertWeights> experts;
            for (int e = 0; e < config->num_experts; ++e) {
                experts.push_back(repacked->expert(layer, e));
            }
            MoeWeights weights = store->weights().moe;
            weights.experts = experts;
            auto from_repack = MoeLayer::create(*config, layer, weights);
            ASSERT_TRUE(from_repack) << from_repack.error().describe();
            std::vector<float> repack_out(ffn_in.size());
            from_repack->forward(ffn_in, kept_ids, repack_out);
            EXPECT_EQ(repack_out, moe_out) << "experts from the repack";
            std::cout << std::format("  layer {} experts from the repack: {}\n", layer,
                                     repack_out == moe_out ? "the same bits" : "OTHER VALUES");
        }
    }

    // The routing and the indexer over the whole run pick the same sets.
    expect_same_routing(kept.routing, read<std::int32_t>(*fixture, key + "route_experts"),
                        read<float>(*fixture, key + "route_weights"), k, 5e-3f,
                        std::format("layer {} routing", layer));
    if (const Indexer* indexer = decoder->attention().indexer(); indexer != nullptr) {
        expect_same_entries(kept.chosen, read<std::int32_t>(*fixture, key + "chosen"), topk,
                            std::format("layer {} indexer", layer));
        const auto expected = read<float>(*fixture, key + "index_entries");
        const auto row = static_cast<std::size_t>(config->index_head_dim);
        const auto [lowest, entry] = lowest_cosine(indexer->compressor().entries(), expected, row);
        std::cout << std::format("  layer {} index keys: lowest cosine 1 - {:.1e} (entry {})\n",
                                 layer, 1.0 - lowest, entry);
        EXPECT_GE(lowest, 1.0 - 1e-3) << "index key " << entry;
    }
    // A compressed entry goes through an FP8 round trip, like the window cache. Where a
    // value sits next to a rounding edge, the port can round it to the neighbor value.
    if (const Compressor* compressor = decoder->attention().compressor(); compressor != nullptr) {
        const auto expected = read<float>(*fixture, key + "entries");
        const auto row = static_cast<std::size_t>(config->head_dim);
        ASSERT_EQ(compressor->entries().size(), expected.size());
        const auto [lowest, entry] = lowest_cosine(compressor->entries(), expected, row);
        std::cout << std::format("  layer {} entries: lowest cosine 1 - {:.1e} (entry {})\n", layer,
                                 1.0 - lowest, entry);
        EXPECT_GE(lowest, 1.0 - 1e-4) << "entry " << entry;
    }

    // ----- Whole-run checks -----

    // max_error < 0: no limit on the row error.
    const auto check = [&](const std::vector<float>& actual, const std::string& name,
                           const std::string& label, std::size_t row, double min_cosine,
                           float max_error) {
        const auto expected = read<float>(*fixture, key + name);
        ASSERT_EQ(actual.size(), expected.size()) << name;
        const auto [lowest, index] = lowest_cosine(actual, expected, row);
        const float error = test::max_row_error(actual, expected, row);
        std::cout << std::format("  layer {} {}: lowest cosine 1 - {:.1e} (position {}), "
                                 "largest row error {:.1e}\n",
                                 layer, label, 1.0 - lowest, positions[index], error);
        EXPECT_GE(lowest, min_cosine) << label << " at position " << positions[index];
        if (max_error >= 0.0f) {
            EXPECT_LE(error, max_error) << label;
        }
    };
    check(kept.attention_out, "attn_out", "attention", hidden, kAttentionCosine,
          kAttentionRowError);
    check(kept.moe_out, "ffn_out", "experts", hidden, kExpertsCosine, -1.0f);
    check(kept.out, "out", "layer output", stream, kOutputCosine, -1.0f);

    std::cout << std::format("  layer {}: load {:.1f} s, run {:.1f} s, {:.2f} GB of weights\n",
                             layer, std::chrono::duration<double>(run_start - load_start).count(),
                             std::chrono::duration<double>(end - run_start).count(),
                             static_cast<double>(store->size_bytes()) / 1e9);
}

INSTANTIATE_TEST_SUITE_P(EachKind, DeepseekV4RealLayer, ::testing::Values(0, 2, 3, 4),
                         [](const auto& info) { return std::format("Layer{}", info.param); });

} // namespace
} // namespace macinfer::deepseek_v4
