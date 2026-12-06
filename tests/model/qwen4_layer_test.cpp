// Tests for one Qwen 4 layer on the CPU: each layer of the fixture script's small model gets
// the reference's own input for the prompt and for each decode step, so an error in one
// layer does not reach the next. Each part's output is checked against transformers.
#include <gtest/gtest.h>

#include <algorithm>
#include <format>
#include <string>
#include <vector>

#include "model/qwen4/layer.hpp"
#include "model/qwen4_fixture.hpp"

namespace macinfer::qwen4 {
namespace {

constexpr int kSteps = 6; // the prompt, then 5 decode steps
// transformers runs a prompt's DeltaNet in chunks, the port token by token: the same math
// with another float32 rounding order.
constexpr float kTolerance = 2e-5f;

// The positions of each token, as a sorted set: transformers gives the groups by score, and
// equal scores can come in any order.
std::vector<std::vector<std::int32_t>> position_sets(std::span<const std::int32_t> picks,
                                                     std::size_t width) {
    std::vector<std::vector<std::int32_t>> sets;
    for (std::size_t begin = 0; begin < picks.size(); begin += width) {
        std::vector<std::int32_t> set;
        for (std::size_t i = begin; i < begin + width; ++i) {
            if (picks[i] >= 0) {
                set.push_back(picks[i]);
            }
        }
        std::sort(set.begin(), set.end());
        sets.push_back(std::move(set));
    }
    return sets;
}

const test::SmallQwen4& small_model() {
    static const test::SmallQwen4 small;
    return small;
}

class Qwen4LayerTest : public ::testing::TestWithParam<int> {};

TEST_P(Qwen4LayerTest, MatchesTheReferenceForTheWholeRun) {
    const test::SmallQwen4& small = small_model();
    const test::Qwen4Fixture run("small_run");
    const Qwen4Config& config = small.config;
    const int layer = GetParam();
    const auto tokens = run.ints("tokens");
    const Rope rope(config.rotary_dim, config.rope_theta);
    LayerState state(config, layer);
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const auto hc = static_cast<std::size_t>(config.hc_count);

    std::size_t first = 0;
    for (int step = 0; step < kSteps; ++step) {
        const std::string at = std::format("s{}.layer{}.", step, layer);
        auto streams = run.floats(at + "in");
        const std::size_t count = streams.size() / (hc * hidden);
        const auto step_tokens = std::span(tokens).subspan(first, count);
        first += count;
        LayerTrace trace;
        run_layer(small.layers[static_cast<std::size_t>(layer)].weights(), config, rope, layer,
                  state, streams, step_tokens, &trace);
        const auto check = [&](const std::vector<float>& actual, const std::string& name,
                               std::size_t row) {
            test::expect_close_rows(actual, run.floats(at + name), row, kTolerance, at + name);
        };
        if (layer == config.ple_layer) {
            check(trace.ngram, "ngram.out0", static_cast<std::size_t>(config.ple_embed_dim));
            check(trace.ple, "ple.out0", hc * hidden);
        }
        check(trace.attn_mix, "attn_hc.out0", hidden);
        check(trace.attn_inject, "attn_hc.out2", hc);
        check(trace.attn_out, "attn.out0", hidden);
        if (config.kind(layer) == LayerKind::SparseAttention) {
            const std::size_t width =
                static_cast<std::size_t>(config.index_budget + config.compress_ratio - 1);
            EXPECT_EQ(position_sets(trace.picks, width),
                      position_sets(run.ints(at + "indexer.out0"), width))
                << at << "indexer";
        }
        check(trace.mlp_mix, "mlp_hc.out0", hidden);
        check(trace.mlp_inject, "mlp_hc.out2", hc);
        check(trace.router, "router.out0", static_cast<std::size_t>(config.num_experts));
        EXPECT_EQ(trace.experts, run.ints(at + "router.out2")) << at << "experts";
        check(trace.mlp_out, "mlp.out0", hidden);
        check(trace.out, "out0", hc * hidden);
    }
}

INSTANTIATE_TEST_SUITE_P(EachLayer, Qwen4LayerTest, ::testing::Range(0, 8));

} // namespace
} // namespace macinfer::qwen4
