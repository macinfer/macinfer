// Tests for whole DeepSeek-V4 layers on the CPU, against Block.forward of the reference on a
// small 4-layer model with random weights. Its layers have the 4 layer kinds of V4-Flash.
// tests/fixtures/deepseek_v4/small_model.safetensors holds the weights with the names and
// formats of the real checkpoint, so the tests read them with the checkpoint loader.
// small_run.safetensors holds one run of the reference: a 30-token prompt from position 0,
// then 6 decode steps, with each layer's input and outputs.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <format>
#include <iostream>
#include <string>
#include <vector>

#include "model/deepseek_v4/layer.hpp"
#include "model/deepseek_v4/weights.hpp"
#include "model/deepseek_v4_fixture.hpp"

namespace macinfer::deepseek_v4 {
namespace {

constexpr std::size_t kPrompt = 30;
constexpr std::size_t kSteps = 6;

// What one layer gives over the prompt pass and the decode steps.
struct LayerRun {
    std::vector<float> out;
    std::vector<float> attention_out;
    std::vector<float> moe_out;
    std::vector<std::int32_t> route_experts;
    std::vector<float> route_weights;
    std::vector<std::int32_t> chosen; // CSA layers
};

// Runs the layer on x ([tokens][hc][hidden]) as the reference did: one pass over the first
// `prompt` tokens, then one pass per remaining token.
LayerRun run_layer(DecoderLayer& layer, const DeepseekV4Config& config, std::span<const float> x,
                   std::span<const std::int32_t> ids, std::size_t prompt) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const std::size_t stream = static_cast<std::size_t>(config.hc_mult) * hidden;
    const std::size_t tokens = ids.size();
    LayerRun run;
    const auto append = [](auto& to, auto from) { to.insert(to.end(), from.begin(), from.end()); };
    for (std::size_t first = 0; first < tokens;) {
        const std::size_t count = first == 0 ? prompt : 1;
        std::vector<float> out(count * stream);
        layer.forward(x.subspan(first * stream, count * stream), ids.subspan(first, count),
                      static_cast<std::int64_t>(first), out);
        append(run.out, out);
        append(run.attention_out, layer.last_attention_out());
        append(run.moe_out, layer.last_moe_out());
        append(run.route_experts, layer.moe().last_routing().experts);
        append(run.route_weights, layer.moe().last_routing().weights);
        append(run.chosen, layer.attention().last_chosen());
        first += count;
    }
    return run;
}

// Expects the same set of entries per token. The order is the order of the scores, which
// the reference does not fix for equal scores.
void expect_same_entries(std::vector<std::int32_t> actual, std::vector<std::int32_t> expected,
                         std::size_t topk, const std::string& what) {
    ASSERT_EQ(actual.size(), expected.size()) << what;
    std::size_t differ = 0;
    for (std::size_t begin = 0; begin < actual.size(); begin += topk) {
        const auto a = actual.begin() + static_cast<std::ptrdiff_t>(begin);
        const auto e = expected.begin() + static_cast<std::ptrdiff_t>(begin);
        std::sort(a, a + static_cast<std::ptrdiff_t>(topk));
        std::sort(e, e + static_cast<std::ptrdiff_t>(topk));
        differ += std::equal(a, a + static_cast<std::ptrdiff_t>(topk), e) ? 0 : 1;
    }
    EXPECT_EQ(differ, 0U) << what << ": tokens with other entries";
}

class DeepseekV4SmallModel : public ::testing::Test {
protected:
    DeepseekV4SmallModel()
        : model_("small_model"), run_("small_run"), config_(test::small_v4_config()),
          lookup_(lookup_in(model_.file())) {}

    test::V4Fixture model_;
    test::V4Fixture run_;
    DeepseekV4Config config_;
    TensorLookup lookup_;
};

TEST_F(DeepseekV4SmallModel, LoaderReadsEveryLayerKind) {
    for (int layer = 0; layer < config_.num_layers; ++layer) {
        SCOPED_TRACE(std::format("layer {}", layer));
        auto store = LayerWeightStore::load(lookup_, config_, layer);
        ASSERT_TRUE(store) << store.error().describe();
        const LayerWeights& w = store->weights();
        const AttentionKind kind = config_.attention(layer);
        EXPECT_EQ(w.attention.compressor.wkv.empty(), kind == AttentionKind::Window);
        EXPECT_EQ(w.attention.indexer.weights_proj.empty(), kind != AttentionKind::Csa);
        EXPECT_EQ(w.moe.tid2eid.empty(), !config_.hash_routed(layer));
        EXPECT_EQ(w.moe.gate_bias.empty(), config_.hash_routed(layer));
        EXPECT_EQ(w.moe.experts.size(), 8U);
        // CSA compressors overlap their chunks: twice the width of the HCA compressor.
        if (kind != AttentionKind::Window) {
            const std::size_t width = (kind == AttentionKind::Csa ? 2 : 1) * 128;
            EXPECT_EQ(w.attention.compressor.wkv.size(), width * 256);
        }
    }
}

TEST_F(DeepseekV4SmallModel, LoaderNamesTheTensorItCannotUse) {
    // A tensor that is not there.
    const TensorLookup missing = [&](std::string_view name) -> std::optional<Checkpoint::Entry> {
        if (name == "layers.2.attn.compressor.ape") {
            return std::nullopt;
        }
        return lookup_(name);
    };
    auto store = LayerWeightStore::load(missing, config_, 2);
    ASSERT_FALSE(store);
    EXPECT_EQ(store.error().code, ErrorCode::NotFound);
    EXPECT_NE(store.error().message.find("layers.2.attn.compressor.ape"), std::string::npos);

    // A tensor with another shape: the q_norm weights (128) in place of attn_norm (256).
    const TensorLookup swapped = [&](std::string_view name) {
        return lookup_(name == "layers.0.attn_norm.weight" ? "layers.0.attn.q_norm.weight" : name);
    };
    store = LayerWeightStore::load(swapped, config_, 0);
    ASSERT_FALSE(store);
    EXPECT_EQ(store.error().code, ErrorCode::Format);
}

// Each layer on the reference's input of that layer. The outputs differ from the
// reference by float32 noise only: the port copies every FP8 and FP4 step, and the sums
// run in other orders. On the random weights the streams grow to about 500, so the layer
// output is compared relative to the largest value of each token's streams. In that
// measure, the reference's float32 output differs from a float64 run by up to 1.5e-6.
// The port differs by 6e-7 in a debug build and 1.3e-6 in a release build, where the
// compiler fuses multiplies and adds.
TEST_F(DeepseekV4SmallModel, EachLayerMatchesTheReference) {
    const auto ids = run_.ints("ids");
    ASSERT_EQ(ids.size(), kPrompt + kSteps);
    for (int layer = 0; layer < config_.num_layers; ++layer) {
        SCOPED_TRACE(std::format("layer {}", layer));
        const std::string key = std::format("layer{}.", layer);
        auto store = LayerWeightStore::load(lookup_, config_, layer);
        ASSERT_TRUE(store) << store.error().describe();
        auto decoder = DecoderLayer::create(config_, layer, store->weights());
        ASSERT_TRUE(decoder) << decoder.error().describe();

        const auto x = run_.floats(key + "x");
        const LayerRun run = run_layer(*decoder, config_, x, ids, kPrompt);

        EXPECT_EQ(run.route_experts, run_.ints(key + "route_experts"));
        test::expect_close(run.route_weights, run_.floats(key + "route_weights"), 1e-6f,
                           "routing weights");
        test::expect_close(run.attention_out, run_.floats(key + "attn_out"), 1e-5f, "attention");
        test::expect_close(run.moe_out, run_.floats(key + "ffn_out"), 1e-5f, "experts");
        const std::size_t stream = static_cast<std::size_t>(config_.hc_mult * config_.hidden_size);
        test::expect_close_rows(run.out, run_.floats(key + "out"), stream, 5e-6f, "layer output");
        std::cout << std::format(
            "  layer {}: attention {:.1e}, experts {:.1e}, output {:.1e}\n", layer,
            test::max_relative_error(run.attention_out, run_.floats(key + "attn_out")),
            test::max_relative_error(run.moe_out, run_.floats(key + "ffn_out")),
            test::max_row_error(run.out, run_.floats(key + "out"), stream));

        const Compressor* compressor = decoder->attention().compressor();
        ASSERT_EQ(compressor != nullptr, run_.has(key + "entries"));
        if (compressor != nullptr) {
            test::expect_close(compressor->entries(), run_.floats(key + "entries"), 1e-5f,
                               "compressed entries");
        }
        const Indexer* indexer = decoder->attention().indexer();
        ASSERT_EQ(indexer != nullptr, run_.has(key + "chosen"));
        if (indexer != nullptr) {
            test::expect_close(indexer->compressor().entries(), run_.floats(key + "index_entries"),
                               1e-5f, "index keys");
            expect_same_entries(run.chosen, run_.ints(key + "chosen"),
                                static_cast<std::size_t>(config_.index_topk), "chosen entries");
        }
    }
}

// A pass may start anywhere: the prompt in 3 passes of 10 tokens gives what one pass of 30
// gives, up to float32 noise. The reference itself only reads a prompt from position 0.
TEST_F(DeepseekV4SmallModel, APromptInSeveralPassesGivesTheSameLayer) {
    const auto ids = run_.ints("ids");
    const int layer = 3; // CSA with scored routing: every step of the port
    auto store = LayerWeightStore::load(lookup_, config_, layer);
    ASSERT_TRUE(store) << store.error().describe();
    const auto x = run_.floats("layer3.x");
    const std::span<const std::int32_t> prompt_ids = std::span(ids).first(kPrompt);

    auto whole = DecoderLayer::create(config_, layer, store->weights());
    ASSERT_TRUE(whole);
    const LayerRun one = run_layer(*whole, config_, x, prompt_ids, kPrompt);

    auto split = DecoderLayer::create(config_, layer, store->weights());
    ASSERT_TRUE(split);
    const std::size_t stream = 4 * 256;
    std::vector<float> out(kPrompt * stream);
    for (std::size_t first = 0; first < kPrompt; first += 10) {
        split->forward(std::span(x).subspan(first * stream, 10 * stream),
                       prompt_ids.subspan(first, 10), static_cast<std::int64_t>(first),
                       std::span(out).subspan(first * stream, 10 * stream));
    }
    test::expect_close_rows(out, one.out, stream, 5e-6f, "three passes");
}

} // namespace
} // namespace macinfer::deepseek_v4
