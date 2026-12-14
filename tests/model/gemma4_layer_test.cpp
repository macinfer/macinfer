// Per-layer CPU reference tests for Gemma 4 against Gemma4ForCausalLM of transformers v5.24.1
// (ADR-099). Checks attention, dense MLP, router indices and weights, routed experts, and
// final layer outputs across both sliding-window and full k_eq_v global layers on a 12-token
// prompt followed by 5 decode steps.
#include <gtest/gtest.h>

#include <format>
#include <vector>

#include "model/gemma4/layer.hpp"
#include "model/gemma4_fixture.hpp"

namespace macinfer::gemma4 {
namespace {

constexpr int kSteps = 5;
constexpr float kTolerance = 2e-5f;

TEST(Gemma4Layer, EveryLayerAndComponentMatchesTransformers) {
    const test::SmallGemma4 small;
    const test::Gemma4Fixture run("small_run");
    const auto hidden = static_cast<std::size_t>(small.config.hidden_size);
    const auto top_k = static_cast<std::size_t>(small.config.top_k_experts);

    for (int layer = 0; layer < small.config.num_layers; ++layer) {
        LayerState state;
        for (int step = 0; step <= kSteps; ++step) {
            const std::string tag = std::format("s{}.l{}", step, layer);
            const auto in = run.floats(tag + ".in");
            std::vector<float> out(in.size());
            std::vector<float> attn_out;
            std::vector<float> mlp_out;
            Routing routing;
            std::vector<float> moe_out;
            const LayerTrace trace{
                .attn_out = &attn_out,
                .mlp_out = &mlp_out,
                .routing = &routing,
                .moe_out = &moe_out,
            };

            run_layer(small.config, small.layers[static_cast<std::size_t>(layer)].weights(), state,
                      in, out, trace);

            test::expect_close_rows(attn_out, run.floats(tag + ".attn_out"), hidden, kTolerance,
                                    tag + " attn_out");
            test::expect_close_rows(mlp_out, run.floats(tag + ".mlp_out"), hidden, kTolerance,
                                    tag + " mlp_out");
            EXPECT_EQ(routing.experts, run.ints(tag + ".router_idx")) << tag << " router_idx";
            test::expect_close_rows(routing.weights, run.floats(tag + ".router_weights"), top_k,
                                    kTolerance, tag + " router_weights");
            test::expect_close_rows(moe_out, run.floats(tag + ".moe_out"), hidden, kTolerance,
                                    tag + " moe_out");
            test::expect_close_rows(out, run.floats(tag + ".out"), hidden, kTolerance,
                                    tag + " out");
        }
    }
}

TEST(Gemma4Layer, LoadsSingleNonZeroLayerWithoutEmbedOrLayer0) {
    const auto cfg = Gemma4Config::load(test::fixture("gemma4/small_config.json"));
    ASSERT_TRUE(cfg) << cfg.error().describe();
    const test::Gemma4Fixture ckpt("small_model");
    const TensorLookup full_lookup = lookup_in(ckpt.file());
    // Expose only layer 2's tensors to mimic a per-layer safetensors fixture.
    const TensorLookup layer2_only =
        [&](std::string_view name) -> std::optional<Checkpoint::Entry> {
        if (!name.starts_with("model.language_model.layers.2.")) {
            return std::nullopt;
        }
        return full_lookup(name);
    };
    const auto store = LayerWeightStore::load(layer2_only, *cfg, 2);
    ASSERT_TRUE(store) << store.error().describe();
    EXPECT_EQ(store->weights().layer, 2);
    EXPECT_TRUE(store->weights().attn.wv.bytes.empty());
}

} // namespace
} // namespace macinfer::gemma4
