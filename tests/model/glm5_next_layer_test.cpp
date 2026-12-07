// Tests for one GLM-5.3-Flash layer on the CPU: each layer of the small fixture model receives
// transformers' own input for the prompt and each decode step, so errors cannot compound across
// layers. Every submodule output is verified against transformers 5.26.0.
#include <gtest/gtest.h>

#include <algorithm>
#include <format>
#include <string>
#include <vector>

#include "model/glm5_next/layer.hpp"
#include "model/glm5_next_fixture.hpp"

namespace macinfer::glm5_next {
namespace {

constexpr int kSteps = 6; // 23-token prompt, then 5 decode steps
// transformers runs prompt KDA in chunks while the CPU reference runs token by token: same math
// with a different float32 accumulation order.
constexpr float kTolerance = 2e-5f;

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

const test::SmallGlm5Next& small_model() {
    static const test::SmallGlm5Next small;
    return small;
}

class Glm5NextLayerTest : public ::testing::TestWithParam<int> {};

TEST_P(Glm5NextLayerTest, MatchesTheReferenceForTheWholeRun) {
    const test::SmallGlm5Next& small = small_model();
    const test::Glm5NextFixture run("small_run");
    const Glm5NextConfig& config = small.config;
    const int layer = GetParam();
    LayerState state(config, layer);
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const auto hc = static_cast<std::size_t>(config.hc_mult);

    for (int step = 0; step < kSteps; ++step) {
        const std::string at = std::format("s{}.layer{}.", step, layer);
        auto streams = run.floats(at + "in");
        LayerTrace trace;
        run_layer(small.layers[static_cast<std::size_t>(layer)].weights(), config, layer, state,
                  streams, &trace);

        const auto check = [&](const std::vector<float>& actual, const std::string& name,
                               std::size_t row) {
            test::expect_close_rows(actual, run.floats(at + name), row, kTolerance, at + name);
        };
        check(trace.attn_post, "attn_hc.out0", hc);
        check(trace.attn_comb, "attn_hc.out1", hc * hc);
        check(trace.attn_collapsed, "attn_hc.out2", hidden);
        check(trace.attn_out, "attn.out0", hidden);
        if (config.attention_kind(layer) == AttentionKind::Dsa) {
            const auto width = static_cast<std::size_t>(config.index_pick_width());
            EXPECT_EQ(position_sets(trace.picks, width),
                      position_sets(run.ints(at + "indexer.out0"), width))
                << at << "indexer";
        }
        check(trace.ffn_post, "ffn_hc.out0", hc);
        check(trace.ffn_comb, "ffn_hc.out1", hc * hc);
        check(trace.ffn_collapsed, "ffn_hc.out2", hidden);
        if (config.is_moe(layer)) {
            check(trace.router_logits, "router.out0", static_cast<std::size_t>(config.num_experts));
            EXPECT_EQ(trace.experts, run.ints(at + "router.out2")) << at << "experts";
        }
        check(trace.mlp_out, "mlp.out0", hidden);
        check(trace.out, "out0", hc * hidden);
    }
}

INSTANTIATE_TEST_SUITE_P(EachLayer, Glm5NextLayerTest, ::testing::Range(0, 6));

} // namespace
} // namespace macinfer::glm5_next
