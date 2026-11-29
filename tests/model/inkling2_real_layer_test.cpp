// The one-layer gate of milestone 10 (ADR-066): Inkling-2-Mini layers on the real weights,
// against the decoder layers of transformers' inkling2_loop port. The layers:
//
//   1   window attention, NVFP4 experts       11  global, in the loop, with messages
//   5   global attention, NVFP4 experts       20  window, MXFP8 experts
//   7   window, in the loop, with messages    23  global, MXFP8 experts
//
// The real inputs of a deep layer depend on every layer before it. So each layer gets
// inputs that the test builds from the normed embeddings of 1,304 tokens of docs/design.md
// (make_inkling2_fixtures.py, real_layer_inputs). The running sum is the embedding. Block b
// is the embedding b + 1 tokens back. Message m is the embedding m + 5 tokens back. The
// tokens pass the 1,024-token window and the extent of the relative bias.
//
// The reference runs all tokens in one pass. The port runs a prompt pass of 1,300 tokens,
// then 4 decode steps, so the gate also checks its caches on the real weights. The small
// model in inkling2_layer_test.cpp checks them against the reference's own decode steps.
// The reference values are kept at 21 positions.
//
// When the repack in models/inkling-2-mini/macinfer exists, the gate also runs the layer's
// experts from it (ADR-068).
//
// The test needs the release in models/inkling-2-mini and the reference values from
// tools/fixtures/make_inkling2_fixtures.py --real. Without them it is skipped. A debug build
// skips it too: the small model runs the same code paths under the sanitizers.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "core/safetensors.hpp"
#include "model/inkling2/layer.hpp"
#include "model/inkling2/weights.hpp"
#include "model/inkling2_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::inkling2 {
namespace {

constexpr std::size_t kSteps = 4;

// The limits sit about 10 times above the reference's own noise. Measured on 2026-11-25 on
// the M5 Pro over the six layers and their attention, expert input, expert and layer
// outputs (port / reference against itself with its input moved by float32 noise,
// make_inkling2_fixtures.py --real --noise):
//   lowest cosine       1 - 5.2e-12 / 1 - 3.1e-12
//   largest row error   3.9e-6 / 3.8e-6
// The model rounds no input, so a small difference stays small. Only a near tie in the
// choice of experts can make it grow, and none appeared.
constexpr double kCosine = 1.0 - 5e-11;
constexpr float kRowError = 4e-5f;
// A token's experts can differ from the reference's only at a near tie: the reference's own
// scores of its last chosen expert and its first other expert are this close.
constexpr float kNearTie = 1e-4f;

double lowest_cosine(std::span<const float> a, std::span<const float> b, std::size_t row) {
    double lowest = 1.0;
    for (std::size_t begin = 0; begin + row <= a.size(); begin += row) {
        double dot = 0;
        double na = 0;
        double nb = 0;
        for (std::size_t i = begin; i < begin + row; ++i) {
            dot += static_cast<double>(a[i]) * b[i];
            na += static_cast<double>(a[i]) * a[i];
            nb += static_cast<double>(b[i]) * b[i];
        }
        lowest = std::min(lowest, dot / std::sqrt(na * nb));
    }
    return lowest;
}

// Row t of the result is row max(t - back, 0) of x, with rows of `row` values.
std::vector<float> shifted(std::span<const float> x, std::size_t row, std::size_t back) {
    const std::size_t tokens = x.size() / row;
    std::vector<float> out(x.size());
    for (std::size_t t = 0; t < tokens; ++t) {
        const std::size_t from = t >= back ? t - back : 0;
        std::copy_n(x.data() + from * row, row, out.data() + t * row);
    }
    return out;
}

// Rows [first, first + count) of each of the `count_of_parts` parts, each [tokens][row].
std::vector<float> slice_parts(const std::vector<std::vector<float>>& parts, std::size_t row,
                               std::size_t first, std::size_t count) {
    std::vector<float> out;
    for (const auto& part : parts) {
        out.insert(out.end(), part.begin() + static_cast<std::ptrdiff_t>(first * row),
                   part.begin() + static_cast<std::ptrdiff_t>((first + count) * row));
    }
    return out;
}

class Inkling2RealLayer : public ::testing::TestWithParam<int> {};

TEST_P(Inkling2RealLayer, MatchesTheReference) {
#ifndef NDEBUG
    GTEST_SKIP() << "a debug build skips the real-weight gate";
#endif
    const int layer = GetParam();
    const auto model_dir = test::model_dir("inkling-2-mini");
    const auto data = test::test_data("inkling-2-mini/layers.safetensors");
    if (!std::filesystem::exists(model_dir / "model-00001-of-00001.safetensors") ||
        !std::filesystem::exists(data) || test::is_lfs_pointer(data)) {
        GTEST_SKIP() << "needs " << model_dir << " and " << data;
    }
    auto config = Inkling2Config::load(model_dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    // make_inkling2_fixtures.py --real runs the layers in float32, so the reference's cache
    // kept float32. The port's CPU reference does the same here (ADR-080).
    config->bf16_kv_cache = false;
    auto checkpoint = Checkpoint::open(model_dir);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    auto reference = SafetensorsFile::open(data);
    ASSERT_TRUE(reference) << reference.error().describe();
    const auto read_floats = [&](const std::string& name) {
        const TensorInfo* info = reference->find(name);
        if (info == nullptr) {
            throw std::runtime_error("no tensor " + name);
        }
        auto bytes = reference->read_all(*info);
        std::vector<float> values(bytes->size() / sizeof(float));
        std::memcpy(values.data(), bytes->data(), bytes->size());
        return values;
    };
    const auto read_ints = [&](const std::string& name) {
        auto bytes = reference->read_all(*reference->find(name));
        std::vector<std::int32_t> values(bytes->size() / sizeof(std::int32_t));
        std::memcpy(values.data(), bytes->data(), bytes->size());
        return values;
    };

    FileMaps maps;
    const auto lookup = lookup_in(*checkpoint);
    auto model = ModelWeightStore::load(lookup, *config, &maps);
    ASSERT_TRUE(model) << model.error().describe();
    auto store = LayerWeightStore::load(lookup, *config, layer, &maps);
    ASSERT_TRUE(store) << store.error().describe();

    const auto hidden = static_cast<std::size_t>(config->hidden_size);
    const auto ids = read_ints("ids");
    const auto positions = read_ints("positions");
    const std::size_t tokens = ids.size();
    std::vector<float> base(tokens * hidden);
    for (std::size_t t = 0; t < tokens; ++t) {
        decode_rows(model->weights().embed, static_cast<std::size_t>(ids[t]), 1,
                    std::span(base).subspan(t * hidden, hidden));
    }
    rms_norm(base, model->weights().embed_norm, config->rms_norm_eps);
    std::vector<std::vector<float>> blocks;
    for (int b = 0; b < (layer + 5) / 6; ++b) {
        blocks.push_back(shifted(base, hidden, static_cast<std::size_t>(b) + 1));
    }
    std::vector<std::vector<float>> messages;
    if (config->looped(layer)) {
        for (std::size_t m = 0; m < 4; ++m) {
            messages.push_back(shifted(base, hidden, m + 5));
        }
    }

    // The prompt pass, then the decode steps. Each pass keeps its results at the positions.
    LayerState state(*config);
    std::vector<float> out, attn, moe_in, moe_out, weights, logits;
    std::vector<int> experts;
    const auto started = std::chrono::steady_clock::now();
    for (std::size_t first = 0; first < tokens;) {
        const std::size_t count = first == 0 ? tokens - kSteps : 1;
        std::vector<float> pass_out(count * hidden);
        std::vector<float> pass_attn, pass_moe_in, pass_moe_out;
        Routing routing;
        const LayerTrace trace{.attn_out = &pass_attn,
                               .moe_in = &pass_moe_in,
                               .moe_out = &pass_moe_out,
                               .routing = &routing};
        const auto pass_blocks = slice_parts(blocks, hidden, first, count);
        const auto pass_messages = slice_parts(messages, hidden, first, count);
        const auto pass_hidden = std::span(base).subspan(first * hidden, count * hidden);
        run_layer(*config, store->weights(), state,
                  {.hidden = pass_hidden, .blocks = pass_blocks, .messages = pass_messages},
                  pass_out, trace);
        const auto k = static_cast<std::size_t>(config->experts_per_token);
        const auto e = static_cast<std::size_t>(config->num_experts);
        for (const std::int32_t p : positions) {
            const auto position = static_cast<std::size_t>(p);
            if (position < first || position >= first + count) {
                continue;
            }
            const std::size_t t = position - first;
            const auto row = [&](const std::vector<float>& v, std::size_t width) {
                return std::span(v).subspan(t * width, width);
            };
            for (auto [to, from, width] :
                 {std::tuple{&out, &pass_out, hidden}, std::tuple{&attn, &pass_attn, hidden},
                  std::tuple{&moe_in, &pass_moe_in, hidden},
                  std::tuple{&moe_out, &pass_moe_out, hidden},
                  std::tuple{&weights, &routing.weights, k},
                  std::tuple{&logits, &routing.logits, e}}) {
                const auto r = row(*from, width);
                to->insert(to->end(), r.begin(), r.end());
            }
            experts.insert(experts.end(),
                           routing.experts.begin() + static_cast<std::ptrdiff_t>(t * k),
                           routing.experts.begin() + static_cast<std::ptrdiff_t>((t + 1) * k));
        }
        first += count;
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    const auto key = [&](const char* name) { return std::format("layer{}.{}", layer, name); };
    const auto check = [&](const char* name, const std::vector<float>& actual) {
        const auto expected = read_floats(key(name));
        ASSERT_EQ(actual.size(), expected.size()) << name;
        const double cos = lowest_cosine(actual, expected, hidden);
        const float err = test::max_row_error(actual, expected, hidden);
        std::cout << std::format(
            "layer {} {}: lowest cosine 1 - {:.2e}, largest row error {:.2e}\n", layer, name,
            1.0 - cos, err);
        EXPECT_GE(cos, kCosine) << name;
        EXPECT_LE(err, kRowError) << name;
    };
    check("attn.out", attn);
    check("moe.in", moe_in);
    check("moe.out", moe_out);
    check("out", out);
    std::cout << std::format("layer {}: {} tokens in {:.1f} s\n", layer, tokens, seconds);

    // When the repack exists (ADR-068), the layer's experts also run from it. The repack
    // only moves bytes, so on the same input the experts give the same bits.
    const auto repack_dir = model_dir / "macinfer";
    if (std::filesystem::exists(repack_dir / "experts.json")) {
        auto repacked = RepackedExperts::open(repack_dir, *config);
        ASSERT_TRUE(repacked) << repacked.error().describe();
        auto fixed = SafetensorsFile::open(repack_dir / "fixed.safetensors");
        ASSERT_TRUE(fixed) << fixed.error().describe();
        auto from_repack =
            LayerWeightStore::load(lookup_in(*fixed), *config, layer, &maps, &*repacked);
        ASSERT_TRUE(from_repack) << from_repack.error().describe();
        std::vector<float> expected(moe_in.size());
        std::vector<float> actual(moe_in.size());
        moe(*config, store->weights().moe, moe_in, expected);
        moe(*config, from_repack->weights().moe, moe_in, actual);
        EXPECT_EQ(actual, expected) << "experts from the repack";
        std::cout << std::format("layer {} experts from the repack: {}\n", layer,
                                 actual == expected ? "the same bits" : "OTHER VALUES");
    }

    // The experts: the same set for each kept position, unless the reference's own scores
    // nearly tie at the edge of its choice.
    const auto k = static_cast<std::size_t>(config->experts_per_token);
    const auto e = static_cast<std::size_t>(config->num_experts);
    const auto expected_experts = read_ints(key("router.experts"));
    const auto expected_logits = read_floats(key("router.logits"));
    const auto bias = store->weights().moe.bias;
    test::expect_close_rows(logits, expected_logits, e, 1e-4f, "router logits");
    std::size_t differ = 0;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const std::set<int> mine(experts.begin() + static_cast<std::ptrdiff_t>(i * k),
                                 experts.begin() + static_cast<std::ptrdiff_t>((i + 1) * k));
        const std::set<int> theirs(expected_experts.begin() + static_cast<std::ptrdiff_t>(i * k),
                                   expected_experts.begin() +
                                       static_cast<std::ptrdiff_t>((i + 1) * k));
        if (mine == theirs) {
            continue;
        }
        ++differ;
        std::vector<float> scores(e);
        for (std::size_t j = 0; j < e; ++j) {
            scores[j] = 1.0f / (1.0f + std::exp(-expected_logits[i * e + j])) + bias[j];
        }
        std::ranges::sort(scores, std::greater<>());
        EXPECT_LT(scores[k - 1] - scores[k], kNearTie) << "position " << positions[i];
    }
    std::cout << std::format("layer {}: {} of {} positions chose other experts\n", layer, differ,
                             positions.size());
}

INSTANTIATE_TEST_SUITE_P(EachKind, Inkling2RealLayer, ::testing::Values(1, 5, 7, 11, 20, 23),
                         [](const auto& info) { return std::format("Layer{}", info.param); });

} // namespace
} // namespace macinfer::inkling2
