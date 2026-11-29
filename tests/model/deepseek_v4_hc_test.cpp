// Tests for the hyper-connections of DeepSeek-V4, against Block.hc_pre, Block.hc_post and
// Block.hc_head of the reference (tests/fixtures/deepseek_v4/hc.safetensors).
#include <gtest/gtest.h>

#include <vector>

#include "model/deepseek_v4/hyper_connections.hpp"
#include "model/deepseek_v4_fixture.hpp"

namespace macinfer::deepseek_v4 {
namespace {

// The fixture: 5 tokens, 4 streams of 256 values, the real Sinkhorn settings.
HcParams fixture_params() {
    return {.hc = 4, .dim = 256, .norm_eps = 1e-6f, .sinkhorn_iters = 20, .hc_eps = 1e-6f};
}

TEST(DeepseekV4Hc, PreMatchesTheReference) {
    const test::V4Fixture fixture("hc");
    const auto params = fixture_params();
    const auto streams = fixture.floats("x");
    const auto fn = fixture.floats("fn");
    const auto base = fixture.floats("base");
    const auto scale = fixture.floats("scale");
    const std::size_t tokens = 5;
    std::vector<float> y(tokens * params.dim);
    std::vector<float> post(tokens * 4);
    std::vector<float> comb(tokens * 16);
    hc_pre(params, {.fn = fn, .base = base, .scale = scale}, streams, y, post, comb);
    // The mix is a dot product of 1,024 float32 values: the reference sums them in
    // another order.
    test::expect_close(y, fixture.floats("pre_y"), 2e-6f, "y");
    test::expect_close(post, fixture.floats("post"), 2e-6f, "post");
    test::expect_close(comb, fixture.floats("comb"), 2e-6f, "comb");
    // The last Sinkhorn step normalizes the columns, so they sum to 1. On these random
    // weights the rows are still up to 0.3% off after 20 steps.
    for (std::size_t t = 0; t < tokens; ++t) {
        for (int k = 0; k < 4; ++k) {
            float column = 0.0f;
            float row = 0.0f;
            for (int j = 0; j < 4; ++j) {
                column += comb[t * 16 + static_cast<std::size_t>(j * 4 + k)];
                row += comb[t * 16 + static_cast<std::size_t>(k * 4 + j)];
            }
            EXPECT_NEAR(column, 1.0f, 1e-5f);
            EXPECT_NEAR(row, 1.0f, 1e-2f);
        }
    }
}

TEST(DeepseekV4Hc, PostMatchesTheReference) {
    const test::V4Fixture fixture("hc");
    const auto params = fixture_params();
    const auto streams = fixture.floats("x");
    const auto layer_out = fixture.floats("layer_out");
    // The reference's own post and comb, so this test checks hc_post alone.
    const auto post = fixture.floats("post");
    const auto comb = fixture.floats("comb");
    std::vector<float> out(streams.size());
    hc_post(params, layer_out, streams, post, comb, out);
    test::expect_close(out, fixture.floats("post_y"), 1e-6f, "hc_post");
}

TEST(DeepseekV4Hc, HeadMatchesTheReference) {
    const test::V4Fixture fixture("hc");
    const auto params = fixture_params();
    const auto streams = fixture.floats("x");
    const auto fn = fixture.floats("fn");
    const auto base = fixture.floats("base");
    const auto scale = fixture.floats("scale");
    // The fixture's head uses the first 4 rows of fn, the first 4 base values and the
    // first scale.
    const HcWeights head{.fn = std::span(fn).first(4 * 4 * params.dim),
                         .base = std::span(base).first(4),
                         .scale = std::span(scale).first(1)};
    std::vector<float> y(5 * params.dim);
    hc_head(params, head, streams, y);
    test::expect_close(y, fixture.floats("head_y"), 2e-6f, "hc_head");
}

} // namespace
} // namespace macinfer::deepseek_v4
