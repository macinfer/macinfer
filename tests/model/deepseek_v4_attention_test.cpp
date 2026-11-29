// Tests for the window attention of DeepSeek-V4, against Attention.forward of the reference
// on a small model with random weights (tests/fixtures/deepseek_v4/window.safetensors). The
// compressed kinds are tested inside whole layers, in deepseek_v4_layer_test.cpp.
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "model/deepseek_v4/attention.hpp"
#include "model/deepseek_v4_fixture.hpp"

namespace macinfer::deepseek_v4 {
namespace {

// The weights of one fixture, kept alive for the spans of AttentionWeights.
struct FixtureWeights {
    explicit FixtureWeights(const test::V4Fixture& fixture) {
        for (const char* name : {"wq_a", "wq_b", "wkv", "wo_a", "wo_b"}) {
            codes.push_back(fixture.u8(std::string("weights.") + name + ".weight"));
            scales.push_back(fixture.u8(std::string("weights.") + name + ".scale"));
        }
        q_norm = fixture.floats("weights.q_norm.weight");
        kv_norm = fixture.floats("weights.kv_norm.weight");
        sink = fixture.floats("weights.attn_sink");
    }

    Fp8Matrix matrix(std::size_t index, std::size_t rows, std::size_t cols) const {
        return {.codes = codes[index], .scales = scales[index], .rows = rows, .cols = cols};
    }

    AttentionWeights attention() const {
        return {.wq_a = matrix(0, 128, 256),
                .q_norm = q_norm,
                .wq_b = matrix(1, 512, 128),
                .wkv = matrix(2, 128, 256),
                .kv_norm = kv_norm,
                .attn_sink = sink,
                .wo_a = matrix(3, 256, 256),
                .wo_b = matrix(4, 256, 256)};
    }

    std::vector<std::vector<std::uint8_t>> codes;
    std::vector<std::vector<std::uint8_t>> scales;
    std::vector<float> q_norm;
    std::vector<float> kv_norm;
    std::vector<float> sink;
};

// A 20-token prompt pass, then 3 decode steps. With a window of 8, the prompt's last 12
// tokens no longer see its first ones, and the decode steps read the window ring.
TEST(DeepseekV4Attention, WindowLayerMatchesTheReference) {
    const test::V4Fixture fixture("window");
    const auto config = test::small_v4_config();
    const FixtureWeights weights(fixture);
    auto layer = AttentionLayer::create(config, 0, weights.attention());
    ASSERT_TRUE(layer) << layer.error().describe();

    const auto prompt = fixture.floats("prompt");
    std::vector<float> out(prompt.size());
    layer->forward(prompt, 0, out);
    // On the M5 Pro the outputs differ from the reference by at most 1e-7 (relative):
    // float32 noise. Every FP8 rounding on the way lands on the same value. The limit
    // leaves room for sgemm sum orders of other chips, not for a flipped FP8 rounding.
    test::expect_close(out, fixture.floats("prompt_out"), 1e-5f, "prompt pass");

    const auto steps = fixture.floats("steps");
    std::vector<float> step_out(steps.size());
    for (std::size_t i = 0; i < 3; ++i) {
        layer->forward(std::span(steps).subspan(i * 256, 256), 20 + static_cast<std::int64_t>(i),
                       std::span(step_out).subspan(i * 256, 256));
    }
    test::expect_close(step_out, fixture.floats("steps_out"), 1e-5f, "decode steps");
}

} // namespace
} // namespace macinfer::deepseek_v4
