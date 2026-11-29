// Tests for whole Inkling-2-Mini layers on the CPU, against the decoder layers of
// transformers' inkling2_loop port on the fixture script's small model. Its 8 layers have
// both attention kinds inside and outside the loop, and NVFP4 and MXFP8 experts.
// tests/fixtures/inkling2/small_model.safetensors holds the weights with the release's
// names and formats, so the tests read them with the checkpoint loader. small_run.safetensors
// holds one run: a 20-token prompt, then 5 decode steps. It keeps the inputs of each of the
// 16 layer runs at each step: the running sum, the block sums and the messages. It also
// keeps the outputs of the parts of each layer run.
#include <gtest/gtest.h>

#include <algorithm>
#include <format>
#include <string>
#include <vector>

#include "model/inkling2/layer.hpp"
#include "model/inkling2_fixture.hpp"
#include "model/inkling2_small_model.hpp"

namespace macinfer::inkling2 {
namespace {

constexpr int kSteps = 6; // the prompt, then 5 decode steps

// The layer of a layer run, in the order of the reference: the layers before the loop, the
// loop layers once per pass, then the layers after the loop.
int layer_of_run(const Inkling2Config& config, int run) {
    const LoopConfig& loop = config.loop;
    if (run < loop.start) {
        return run;
    }
    const int loop_runs = loop.passes * loop.layers();
    if (run < loop.start + loop_runs) {
        return loop.start + (run - loop.start) % loop.layers();
    }
    return loop.end + (run - loop.start - loop_runs);
}

// The reference's choice can list a token's experts in any order (topk with sorted=False).
// Sorts each token's experts and carries the weights along.
void sort_choices(std::vector<int>& experts, std::vector<float>& weights, std::size_t k) {
    for (std::size_t begin = 0; begin < experts.size(); begin += k) {
        std::vector<std::pair<int, float>> pairs;
        for (std::size_t i = begin; i < begin + k; ++i) {
            pairs.emplace_back(experts[i], weights[i]);
        }
        std::ranges::sort(pairs);
        for (std::size_t i = 0; i < k; ++i) {
            experts[begin + i] = pairs[i].first;
            weights[begin + i] = pairs[i].second;
        }
    }
}

class Inkling2LayerTest : public ::testing::Test {
protected:
    test::SmallInkling2 small;
    test::Inkling2Fixture run{"small_run"};
};

TEST_F(Inkling2LayerTest, EveryRunMatchesTheReference) {
    const Inkling2Config& config = small.config;
    const auto k = static_cast<std::size_t>(config.experts_per_token);
    for (int r = 0; r < config.layer_runs(); ++r) {
        const int layer = layer_of_run(config, r);
        const LayerWeights& w = small.layers[static_cast<std::size_t>(layer)].weights();
        LayerState state(config);
        for (int step = 0; step < kSteps; ++step) {
            const auto key = [&](const char* name) {
                return std::format("s{}.r{}.{}", step, r, name);
            };
            const std::string what = std::format("run {} (layer {}), step {}", r, layer, step);
            const auto hidden = run.floats(key("layer.in"));
            const auto blocks = run.floats(key("layer.blocks"));
            const auto messages = run.has(key("layer.messages")) ? run.floats(key("layer.messages"))
                                                                 : std::vector<float>{};

            std::vector<float> out(hidden.size());
            std::vector<float> q, kk, v, attn_out, moe_in, moe_out;
            Routing routing;
            const LayerTrace trace{.attn = {.q = &q, .k = &kk, .v = &v},
                                   .attn_out = &attn_out,
                                   .moe_in = &moe_in,
                                   .moe_out = &moe_out,
                                   .routing = &routing};
            run_layer(config, w, state, {.hidden = hidden, .blocks = blocks, .messages = messages},
                      out, trace);

            test::expect_close(q, run.floats(key("attn.q")), 1e-5f, what + " queries");
            test::expect_close(kk, run.floats(key("attn.k")), 1e-5f, what + " keys");
            test::expect_close(v, run.floats(key("attn.v")), 1e-5f, what + " values");
            test::expect_close(attn_out, run.floats(key("attn.out")), 1e-5f, what + " attention");
            test::expect_close(moe_in, run.floats(key("moe.in")), 1e-5f, what + " expert input");

            auto expected_experts = run.ints(key("router.experts"));
            auto expected_weights = run.floats(key("router.weights"));
            std::vector<int> experts(expected_experts.begin(), expected_experts.end());
            std::vector<int> actual_experts = routing.experts;
            std::vector<float> actual_weights = routing.weights;
            sort_choices(experts, expected_weights, k);
            sort_choices(actual_experts, actual_weights, k);
            EXPECT_EQ(actual_experts, experts) << what;
            test::expect_close(actual_weights, expected_weights, 1e-5f, what + " routing weights");
            test::expect_close(routing.logits, run.floats(key("router.logits")), 1e-5f,
                               what + " router logits");

            test::expect_close(moe_out, run.floats(key("moe.out")), 1e-5f, what + " experts");
            test::expect_close(out, run.floats(key("layer.out")), 1e-5f, what + " output");
        }
    }
}

// Each layer kind appears among the runs: the test above covers all of them.
TEST_F(Inkling2LayerTest, RunsCoverEveryKind) {
    const Inkling2Config& config = small.config;
    bool seen[2][2][2] = {}; // [global][looped][messages]
    for (int r = 0; r < config.layer_runs(); ++r) {
        const int layer = layer_of_run(config, r);
        const bool messages = run.has(std::format("s0.r{}.layer.messages", r));
        seen[config.attention(layer) == AttentionKind::Global][config.looped(layer)][messages] =
            true;
    }
    for (int global = 0; global < 2; ++global) {
        EXPECT_TRUE(seen[global][0][0]) << "outside the loop, global " << global;
        EXPECT_TRUE(seen[global][1][0]) << "first pass, global " << global;
        EXPECT_TRUE(seen[global][1][1]) << "later passes, global " << global;
    }
    EXPECT_EQ(small.layers[6].expert_format(), ExpertFormat::Mxfp8);
    EXPECT_EQ(small.layers[5].expert_format(), ExpertFormat::Nvfp4);
}

} // namespace
} // namespace macinfer::inkling2
