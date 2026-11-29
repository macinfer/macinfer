// Tests for the gpt-oss forward plan: its segments and hand-offs, the order of the data
// flow, the weight bytes against decode_byte_budget(), and the workspace size.
#include <gtest/gtest.h>

#include <map>
#include <nlohmann/json.hpp>
#include <set>

#include "core/file_io.hpp"
#include "core/safetensors.hpp"
#include "model/gpt_oss/plan.hpp"
#include "model/gpt_oss/weights.hpp"
#include "model/synthetic_gpt_oss.hpp"
#include "test_support.hpp"

namespace macinfer::gpt_oss {
namespace {

using Sizes = std::map<std::string, std::uint64_t, std::less<>>;

TensorBytes lookup(const Sizes& sizes) {
    return [&sizes](std::string_view name) -> std::optional<std::uint64_t> {
        const auto it = sizes.find(name);
        return it == sizes.end() ? std::nullopt : std::optional(it->second);
    };
}

struct Model {
    GptOssConfig config;
    Sizes sizes;
};

Model synthetic(const test::TempDir& dir, int layers = 3) {
    test::write_synthetic_gpt_oss(dir.path(), {.layers = layers});
    auto config = GptOssConfig::load(dir / "config.json");
    auto checkpoint = Checkpoint::open(dir.path());
    if (!config || !checkpoint) {
        throw std::runtime_error("the synthetic model does not load");
    }
    Model model{*config, {}};
    for (const auto& entry : checkpoint->entries()) {
        model.sizes[entry.tensor->name] = entry.tensor->size;
    }
    return model;
}

TEST(DecodePlan, SegmentsEndAtEachRouterThenAtTheLogits) {
    const test::TempDir dir;
    const auto model = synthetic(dir);
    auto plan = decode_plan(model.config, lookup(model.sizes));
    ASSERT_TRUE(plan) << plan.error().describe();
    ASSERT_EQ(plan->segments.size(), 4u) << "3 layers: 3 router hand-offs and the logits";
    for (int s = 0; s < 3; ++s) {
        const auto& segment = plan->segments[static_cast<std::size_t>(s)];
        EXPECT_EQ(segment.handoff, Handoff::RouterChoice);
        EXPECT_EQ(segment.handoff_layer, s);
        EXPECT_EQ(segment.steps.back().op, s < 2 ? Op::RouterGuess : Op::Router);
    }
    EXPECT_EQ(plan->segments.back().handoff, Handoff::Logits);
    EXPECT_EQ(plan->segments.front().steps.front().op, Op::Embed);
    EXPECT_EQ(plan->segments[1].steps.front().op, Op::ExpertGateUp)
        << "a segment starts with the expert block of the layer before";
    EXPECT_EQ(plan->segments.back().steps.back().label, "lm_head");
}

TEST(DecodePlan, AttentionFollowsTheLayerTypes) {
    const test::TempDir dir;
    const auto model = synthetic(dir, 4);
    auto plan = decode_plan(model.config, lookup(model.sizes));
    ASSERT_TRUE(plan);
    std::vector<std::int64_t> windows;
    for (const auto& segment : plan->segments) {
        for (const auto& step : segment.steps) {
            if (step.op == Op::Attention) {
                windows.push_back(step.window);
            }
        }
    }
    // The synthetic config has sliding window 8 on the even layers, as gpt-oss has on its.
    EXPECT_EQ(windows, (std::vector<std::int64_t>{8, 0, 8, 0}));
}

TEST(DecodePlan, EveryInputIsWrittenBeforeItIsRead) {
    const test::TempDir dir;
    const auto model = synthetic(dir);
    auto plan = decode_plan(model.config, lookup(model.sizes));
    ASSERT_TRUE(plan);
    std::set<std::string> known{"token", "position"}; // the CPU writes these first
    std::set<std::string> declared;
    for (const auto& activation : plan->activations) {
        declared.insert(activation.name);
    }
    for (const auto& segment : plan->segments) {
        for (const auto& step : segment.steps) {
            for (const auto& input : step.inputs) {
                EXPECT_TRUE(known.contains(input))
                    << step.label << " reads " << input << " before any step writes it";
            }
            for (const auto& output : step.outputs) {
                known.insert(output);
                if (!output.starts_with("kv.")) {
                    EXPECT_TRUE(declared.contains(output)) << output << " has no buffer";
                }
            }
        }
        if (segment.handoff == Handoff::RouterChoice) {
            known.insert("expert_slots"); // the CPU writes the slot addresses
        }
    }
}

TEST(DecodePlan, WeightBytesMatchTheDecodeBudget) {
    const test::TempDir dir;
    const auto model = synthetic(dir);
    auto budget = decode_byte_budget(model.config, lookup(model.sizes));
    ASSERT_TRUE(budget);
    auto plain = decode_plan(model.config, lookup(model.sizes), {.prefetch_guess = false});
    ASSERT_TRUE(plain);
    EXPECT_EQ(plain->weight_bytes_per_token(), budget->total());

    // The guess reads the next layer's router once more: layers 1 and 2 here.
    auto with_guess = decode_plan(model.config, lookup(model.sizes));
    ASSERT_TRUE(with_guess);
    std::uint64_t extra = 0;
    for (int l = 1; l < 3; ++l) {
        extra += model.sizes.at(layer_tensor(l, "mlp.router.weight")) +
                 model.sizes.at(layer_tensor(l, "mlp.router.bias"));
    }
    EXPECT_EQ(with_guess->weight_bytes_per_token(), budget->total() + extra);
    EXPECT_EQ(with_guess->step_count(), plain->step_count() + 2);

    for (const auto& segment : with_guess->segments) {
        for (const auto& step : segment.steps) {
            for (const auto& name : step.weights) {
                EXPECT_TRUE(model.sizes.contains(name)) << name;
            }
        }
    }
}

TEST(DecodePlan, WorkspaceGrowsWithTheTokensButLogitsStayOne) {
    const test::TempDir dir;
    const auto model = synthetic(dir);
    auto plan = decode_plan(model.config, lookup(model.sizes));
    ASSERT_TRUE(plan);
    const std::uint64_t one = plan->workspace_bytes(1);
    const std::uint64_t per_token = plan->workspace_bytes(2) - one;
    EXPECT_EQ(plan->workspace_bytes(512), one + 511 * per_token);
    EXPECT_EQ(one - per_token, 64u * 4u) << "the logits of the last token: vocabulary x float32";
}

TEST(DecodePlan, MissingTensorsAndBadConfigsFail) {
    const test::TempDir dir;
    auto model = synthetic(dir);
    model.sizes.erase(layer_tensor(1, "self_attn.sinks"));
    auto plan = decode_plan(model.config, lookup(model.sizes));
    ASSERT_FALSE(plan);
    EXPECT_NE(plan.error().message.find("self_attn.sinks"), std::string::npos);
    model.config.sliding_layers.pop_back();
    EXPECT_FALSE(decode_plan(model.config, lookup(model.sizes)));
}

TEST(DecodePlan, KvLayers) {
    const test::TempDir dir;
    const auto model = synthetic(dir, 4);
    const auto layers = kv_layers(model.config);
    ASSERT_EQ(layers.size(), 4u);
    EXPECT_EQ(layers[0].window, 8);
    EXPECT_EQ(layers[1].window, 0);
    EXPECT_EQ(layers[0].kv_heads, 2);
    EXPECT_EQ(layers[0].head_dim, 16);
}

TEST(DecodePlan, RealGptOss) {
    const auto dir = test::model_dir("gpt-oss-20b");
    auto config = GptOssConfig::load(dir / "config.json");
    if (!config || !std::filesystem::exists(dir / "headers")) {
        GTEST_SKIP() << "no gpt-oss-20b config and headers in " << dir;
    }
    Sizes sizes;
    for (const auto& item : std::filesystem::directory_iterator(dir / "headers")) {
        const auto root = nlohmann::json::parse(*read_text_file(item.path()));
        for (const auto& [name, value] : root.items()) {
            if (name != "__metadata__") {
                sizes[name] = value["data_offsets"][1].get<std::uint64_t>() -
                              value["data_offsets"][0].get<std::uint64_t>();
            }
        }
    }
    auto plan = decode_plan(*config, lookup(sizes), {.prefetch_guess = false});
    ASSERT_TRUE(plan) << plan.error().describe();
    EXPECT_EQ(plan->segments.size(), 25u);
    EXPECT_EQ(plan->weight_bytes_per_token(), decode_byte_budget(*config, lookup(sizes))->total());
    EXPECT_NEAR(static_cast<double>(plan->weight_bytes_per_token()) / 1e9, 3.708, 0.001);
}

} // namespace
} // namespace macinfer::gpt_oss
