// Tests for the small DeepSeek-V4 kernels (kernels/v4_ops.h) and the per-head norm, against
// the CPU reference of milestone 8 (model/deepseek_v4). The kernels keep the CPU's order of
// operations, so the results differ by float32 noise: sin, cos and exp of the GPU, other
// sum orders, and fused multiply-adds.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "core/safetensors.hpp"
#include "kernels/gpu_fixture.hpp"
#include "kernels/params.h"
#include "model/deepseek_v4/hyper_connections.hpp"
#include "model/deepseek_v4/moe.hpp"
#include "model/deepseek_v4/norm.hpp"
#include "model/deepseek_v4/rope.hpp"
#include "model/deepseek_v4/weights.hpp"
#include "model/deepseek_v4_fixture.hpp"

namespace macinfer {
namespace {

using namespace kernels;
namespace v4 = deepseek_v4;

constexpr std::size_t kThreads = 256;

std::size_t groups_of(std::size_t values) {
    return (values + kThreads - 1) / kThreads;
}

class V4Ops : public test::GpuFixture {
protected:
    std::mt19937 random_{20261122};

    std::vector<float> normal(std::size_t count, float scale = 1.0f) {
        std::vector<float> values(count);
        std::normal_distribution<float> dist(0.0f, scale);
        for (auto& v : values) {
            v = dist(random_);
        }
        return values;
    }
};

// Both tables, forward and back, at positions up to 70,000: 2 rows of 128 values, RoPE on
// the last 64 of each.
TEST_F(V4Ops, RopePairsMatchesTheCpu) {
    const auto config = test::small_v4_config();
    for (const auto& table : {v4::RopeTable::window(config), v4::RopeTable::compressed(config)}) {
        auto* freq = upload(std::vector<float>(table.inverse_frequencies().begin(),
                                               table.inverse_frequencies().end()));
        for (const std::uint32_t position : {0U, 1U, 4095U, 70000U}) {
            for (const std::uint32_t inverse : {0U, 1U}) {
                const auto x = normal(2 * 128);
                auto* b = upload(x);
                const RopePairsParams p{.rows = 2,
                                        .row_stride = 128,
                                        .offset = 64,
                                        .pairs = 32,
                                        .position = position,
                                        .inverse = inverse,
                                        .rows_per_position = 0,
                                        .position_step = 0};
                run([&](auto* encoder, auto* t) {
                    metal::dispatch(encoder, t, pipeline("rope_pairs"),
                                    {b->gpuAddress(), freq->gpuAddress(), param(p)}, 1, kThreads);
                });
                auto expected = x;
                for (std::size_t row = 0; row < 2; ++row) {
                    table.rotate(std::span(expected).subspan(row * 128 + 64, 64), position,
                                 inverse != 0);
                }
                test::expect_close(view<float>(b).first(x.size()), expected, 1e-6f, "rope");
            }
        }
    }
}

// One position per group of rows, for prompt passes: 3 tokens of 2 heads each from
// position 4094 (rows_per_position 2, step 1), and 3 compressed entries 4 positions apart
// (rows_per_position 1, step 4). Both against the CPU's rotation of each row.
TEST_F(V4Ops, RopePairsTurnsEachRowGroupToItsPosition) {
    const auto config = test::small_v4_config();
    const auto table = v4::RopeTable::compressed(config);
    auto* freq = upload(
        std::vector<float>(table.inverse_frequencies().begin(), table.inverse_frequencies().end()));
    for (const auto& [rows_per_position, step] : {std::pair{2U, 1U}, std::pair{1U, 4U}}) {
        const std::uint32_t rows = 6;
        const std::uint32_t first = 4094;
        const auto x = normal(rows * 128);
        auto* b = upload(x);
        const RopePairsParams p{.rows = rows,
                                .row_stride = 128,
                                .offset = 64,
                                .pairs = 32,
                                .position = first,
                                .inverse = 0,
                                .rows_per_position = rows_per_position,
                                .position_step = step};
        run([&](auto* encoder, auto* t) {
            metal::dispatch(encoder, t, pipeline("rope_pairs"),
                            {b->gpuAddress(), freq->gpuAddress(), param(p)}, 1, kThreads);
        });
        auto expected = x;
        for (std::uint32_t row = 0; row < rows; ++row) {
            table.rotate(std::span(expected).subspan(row * 128 + 64, 64),
                         first + row / rows_per_position * step, false);
        }
        test::expect_close(view<float>(b).first(x.size()), expected, 1e-6f, "rope rows");
    }
}

// The per-head query norm: rms_norm with no weight, 4 heads of 512.
TEST_F(V4Ops, NormWithoutWeightMatchesTheCpu) {
    const auto x = normal(4 * 512, 3.0f);
    auto* xb = upload(x);
    auto* wb = buffer(4);
    auto* ob = buffer(x.size() * 4);
    const RmsNormParams p{.cols = 512, .tokens = 4, .eps = 1e-6f, .no_weight = 1};
    run([&](auto* encoder, auto* t) {
        metal::dispatch(encoder, t, pipeline("rms_norm"),
                        {xb->gpuAddress(), wb->gpuAddress(), ob->gpuAddress(), param(p)}, 4,
                        kThreads);
    });
    auto expected = x;
    for (std::size_t h = 0; h < 4; ++h) {
        auto head = std::span(expected).subspan(h * 512, 512);
        const float scale = v4::inverse_rms(head, 1e-6f);
        for (float& v : head) {
            v *= scale;
        }
    }
    test::expect_close(view<float>(ob).first(x.size()), expected, 1e-6f, "norm");
}

// hc_pre, hc_post and hc_head on the reference's fixture: 5 tokens, 4 streams of 256.
TEST_F(V4Ops, HyperConnectionsMatchTheCpu) {
    const test::V4Fixture fixture("hc");
    const v4::HcParams params{
        .hc = 4, .dim = 256, .norm_eps = 1e-6f, .sinkhorn_iters = 20, .hc_eps = 1e-6f};
    const auto x = fixture.floats("x");
    const auto fn = fixture.floats("fn");
    const auto base = fixture.floats("base");
    const auto scale = fixture.floats("scale");
    const auto layer_out = fixture.floats("layer_out");
    const std::size_t tokens = 5;

    std::vector<float> y(tokens * 256);
    std::vector<float> post(tokens * 4);
    std::vector<float> comb(tokens * 16);
    v4::hc_pre(params, {.fn = fn, .base = base, .scale = scale}, x, y, post, comb);
    std::vector<float> mixed(x.size());
    v4::hc_post(params, layer_out, x, post, comb, mixed);
    std::vector<float> head(tokens * 256);
    v4::hc_head(params,
                {.fn = std::span(fn).first(4 * 1024),
                 .base = std::span(base).first(4),
                 .scale = std::span(scale).first(1)},
                x, head);

    auto* xb = upload(x);
    auto* fnb = upload(fn);
    auto* baseb = upload(base);
    auto* scaleb = upload(scale);
    auto* outb = upload(layer_out);
    auto* yb = buffer(y.size() * 4);
    auto* postb = buffer(post.size() * 4);
    auto* combb = buffer(comb.size() * 4);
    auto* mixedb = buffer(mixed.size() * 4);
    auto* headb = buffer(head.size() * 4);
    const HcPreParams pre{.tokens = 5,
                          .hc = 4,
                          .dim = 256,
                          .mixes = 24,
                          .sinkhorn_iters = 20,
                          .head = 0,
                          .norm_eps = 1e-6f,
                          .hc_eps = 1e-6f};
    HcPreParams head_params = pre;
    head_params.mixes = 4;
    head_params.head = 1;
    const HcPostParams post_params{.tokens = 5, .hc = 4, .dim = 256, .pad = 0};
    // hc_pre on the GPU is two kernels: hc_mixes, one threadgroup per token and mix row, then
    // hc_pre on the mixes.
    auto* mixes = buffer(tokens * 24 * 4);
    auto* head_mixes = buffer(tokens * 4 * 4);
    run([&](auto* encoder, auto* t) {
        metal::dispatch(encoder, t, pipeline("hc_mixes"),
                        {xb->gpuAddress(), fnb->gpuAddress(), mixes->gpuAddress(), param(pre)},
                        tokens * 24, kThreads);
        metal::dispatch(
            encoder, t, pipeline("hc_mixes"),
            {xb->gpuAddress(), fnb->gpuAddress(), head_mixes->gpuAddress(), param(head_params)},
            tokens * 4, kThreads);
        metal::barrier(encoder);
        metal::dispatch(encoder, t, pipeline("hc_pre"),
                        {xb->gpuAddress(), mixes->gpuAddress(), scaleb->gpuAddress(),
                         baseb->gpuAddress(), yb->gpuAddress(), postb->gpuAddress(),
                         combb->gpuAddress(), param(pre)},
                        tokens, kThreads);
        metal::dispatch(encoder, t, pipeline("hc_pre"),
                        {xb->gpuAddress(), head_mixes->gpuAddress(), scaleb->gpuAddress(),
                         baseb->gpuAddress(), headb->gpuAddress(), postb->gpuAddress(),
                         combb->gpuAddress(), param(head_params)},
                        tokens, kThreads);
        metal::barrier(encoder);
        metal::dispatch(encoder, t, pipeline("hc_post"),
                        {outb->gpuAddress(), xb->gpuAddress(), postb->gpuAddress(),
                         combb->gpuAddress(), mixedb->gpuAddress(), param(post_params)},
                        groups_of(mixed.size()), kThreads);
    });
    test::expect_close(view<float>(yb).first(y.size()), y, 2e-6f, "hc_pre y");
    test::expect_close(view<float>(postb).first(post.size()), post, 2e-6f, "post");
    test::expect_close(view<float>(combb).first(comb.size()), comb, 2e-6f, "comb");
    // hc_post sums comb times the old streams, so its noise follows the token's largest
    // stream value, not the output value: one float step in comb moves a small output by
    // more than 2e-6 of itself.
    test::expect_close_rows(view<float>(mixedb).first(mixed.size()), mixed, 4 * 256, 2e-6f,
                            "hc_post");
    test::expect_close(view<float>(headb).first(head.size()), head, 2e-6f, "hc_head");
}

// The router against MoeLayer::route() on 256 experts: scores from the logits, the bias for
// the choice, and the hash table of the first layers. A unit gate makes the logits the input.
TEST_F(V4Ops, RouterMatchesTheCpu) {
    auto config = test::small_v4_config();
    config.num_experts = 256;
    config.hidden_size = 256;
    config.experts_per_token = 6;
    std::vector<float> gate(256 * 256, 0.0f);
    for (std::size_t e = 0; e < 256; ++e) {
        gate[e * 256 + e] = 1.0f;
    }
    const auto bias = normal(256, 0.1f);
    std::vector<std::int64_t> tid2eid(512 * 6);
    for (std::size_t t = 0; t < 512; ++t) {
        std::vector<std::int64_t> experts(256);
        std::iota(experts.begin(), experts.end(), 0);
        std::shuffle(experts.begin(), experts.end(), random_);
        std::copy_n(experts.begin(), 6, tid2eid.begin() + static_cast<std::ptrdiff_t>(t * 6));
    }
    const std::vector<v4::RoutedExpertWeights> experts(256);
    const std::size_t tokens = 16;
    auto logits = normal(tokens * 256, 2.0f);
    logits[3] = 25.0f; // above softplus's threshold of 20
    std::vector<std::int32_t> ids(tokens);
    for (std::size_t t = 0; t < tokens; ++t) {
        ids[t] = static_cast<std::int32_t>((t * 37) % 512);
    }
    for (const int layer : {0, 2}) { // layer 0 routes by token id, layer 2 by score
        SCOPED_TRACE(layer == 0 ? "hash" : "scored");
        const v4::MoeWeights weights{.gate = gate,
                                     .gate_bias = layer == 0 ? std::span<const float>{} : bias,
                                     .tid2eid = tid2eid,
                                     .experts = experts};
        auto moe = v4::MoeLayer::create(config, layer, weights);
        ASSERT_TRUE(moe) << moe.error().describe();
        const v4::Routing expected = moe->route(logits, ids);

        auto* lb = upload(logits);
        auto* bb = upload(bias);
        auto* tb = upload(tid2eid);
        auto* ib = upload(ids);
        auto* idb = buffer(tokens * 6 * 4);
        auto* wb = buffer(tokens * 6 * 4);
        const V4RouteParams p{.tokens = static_cast<std::uint32_t>(tokens),
                              .experts = 256,
                              .k = 6,
                              .score_function = 2,
                              .hash = layer == 0 ? 1U : 0U,
                              .has_bias = layer == 0 ? 0U : 1U,
                              .route_scale = 1.5f,
                              .has_bonus = 0};
        run([&](auto* encoder, auto* t) {
            metal::dispatch(encoder, t, pipeline("v4_route"),
                            {lb->gpuAddress(), bb->gpuAddress(), tb->gpuAddress(), ib->gpuAddress(),
                             idb->gpuAddress(), wb->gpuAddress(), param(p), lb->gpuAddress()},
                            tokens, kThreads); // one threadgroup per token
        });
        const auto got = view<std::int32_t>(idb).first(tokens * 6);
        EXPECT_TRUE(std::equal(got.begin(), got.end(), expected.experts.begin()));
        test::expect_close(view<float>(wb).first(tokens * 6), expected.weights, 1e-6f, "weights");
    }
}

// One token through the experts of the small model's layer 2 on the GPU, against
// MoeLayer::forward: the BF16 router, v4_route, the FP4 experts (matvec_mxfp4), the FP8
// shared expert, the clamped SwiGLU, the FP8 rounding of both inputs, and the sum in the
// order of the expert ids.
// Cache-aware routing (ADR-057): the bonus moves the choice to an expert that scores a little
// lower, and the weights stay the chosen experts' own scores. Logits 3.0, 2.9 and 2.8 give
// sqrt(softplus) scores of about 1.74, 1.71 and 1.68; a bonus of 0.1 on expert 2 lifts it
// above expert 1, and a bonus of 0 changes nothing.
TEST_F(V4Ops, RouterBonusChangesOnlyTheChoice) {
    const std::vector<float> logits = {3.0f, 2.9f, 2.8f, 0.0f, -1.0f, -2.0f, -3.0f, -4.0f};
    const auto score = [](float x) { return std::sqrt(std::log1p(std::exp(x))); };
    auto* lb = upload(logits);
    auto* bias = upload(std::vector<float>(8, 0.0f));
    auto* none = buffer(16);
    const auto route = [&](const std::vector<float>& bonus) {
        auto* bb = upload(bonus);
        auto* idb = buffer(2 * 4);
        auto* wb = buffer(2 * 4);
        const V4RouteParams p{.tokens = 1,
                              .experts = 8,
                              .k = 2,
                              .score_function = 2,
                              .hash = 0,
                              .has_bias = 1,
                              .route_scale = 1.5f,
                              .has_bonus = 1};
        run([&](auto* encoder, auto* t) {
            metal::dispatch(encoder, t, pipeline("v4_route"),
                            {lb->gpuAddress(), bias->gpuAddress(), none->gpuAddress(),
                             none->gpuAddress(), idb->gpuAddress(), wb->gpuAddress(), param(p),
                             bb->gpuAddress()},
                            1, kThreads);
        });
        const auto ids = view<std::int32_t>(idb).first(2);
        const auto weights = view<float>(wb).first(2);
        return std::pair(std::vector<int>(ids.begin(), ids.end()),
                         std::vector<float>(weights.begin(), weights.end()));
    };
    const auto [exact_ids, exact_weights] = route(std::vector<float>(8, 0.0f));
    EXPECT_EQ(exact_ids, (std::vector<int>{0, 1}));
    std::vector<float> bonus(8, 0.0f);
    bonus[2] = 0.1f;
    const auto [ids, weights] = route(bonus);
    EXPECT_EQ(ids, (std::vector<int>{2, 0})) << "expert 2 with its bonus scores highest";
    const float s0 = score(3.0f);
    const float s2 = score(2.8f);
    EXPECT_NEAR(weights[0], 1.5f * s2 / (s0 + s2), 1e-6f) << "the weight has no bonus in it";
    EXPECT_NEAR(weights[1], 1.5f * s0 / (s0 + s2), 1e-6f);
}

TEST_F(V4Ops, ExpertsMatchTheCpu) {
    const auto config = test::small_v4_config();
    const int layer = 2;
    const test::V4Fixture fixture("small_model");
    const auto lookup = v4::lookup_in(fixture.file());
    auto store = v4::LayerWeightStore::load(lookup, config, layer);
    ASSERT_TRUE(store) << store.error().describe();
    const v4::MoeWeights& w = store->weights().moe;
    const std::size_t hidden = 256;
    const std::size_t inter = 128;
    const std::size_t k = 2;
    // The gate in its stored BF16 bytes, for matvec_bf16.
    const auto gate_bytes = fixture.raw("layers.2.ffn.gate.weight");

    auto x = normal(hidden, 1.0f);
    std::vector<float> expected(hidden);
    {
        auto moe = v4::MoeLayer::create(config, layer, w);
        ASSERT_TRUE(moe);
        moe->forward(x, std::vector<std::int32_t>{7}, expected);
    }

    // First command buffer: the router.
    auto* xb = upload(x);
    auto* gb = upload(gate_bytes);
    auto* biasb = upload(std::vector<float>(w.gate_bias.begin(), w.gate_bias.end()));
    auto* logits = buffer(8 * 4);
    auto* idb = buffer(k * 4);
    auto* wb = buffer(k * 4);
    auto* none = buffer(16);
    const MatvecParams router{.rows = 8, .cols = 256, .has_bias = 0, .pad = 0};
    const V4RouteParams route{.tokens = 1,
                              .experts = 8,
                              .k = 2,
                              .score_function = 2,
                              .hash = 0,
                              .has_bias = 1,
                              .route_scale = 1.5f,
                              .has_bonus = 0};
    run([&](auto* encoder, auto* t) {
        metal::dispatch(encoder, t, pipeline("matvec_bf16"),
                        {gb->gpuAddress(), xb->gpuAddress(), none->gpuAddress(),
                         logits->gpuAddress(), param(router)},
                        1, kThreads);
        metal::barrier(encoder);
        metal::dispatch(encoder, t, pipeline("v4_route"),
                        {logits->gpuAddress(), biasb->gpuAddress(), none->gpuAddress(),
                         none->gpuAddress(), idb->gpuAddress(), wb->gpuAddress(), param(route),
                         none->gpuAddress()},
                        1, kThreads);
    });
    const auto ids = view<std::int32_t>(idb).first(k);

    // The hand-off: the product tables of the chosen experts, as the runner's CPU writes
    // them. Each part gets a buffer of its own, so it starts at an aligned address.
    std::vector<Mxfp4Product> gate_up(2 * k);
    std::vector<Mxfp4Product> down(k);
    const auto address = [&](std::span<const std::uint8_t> bytes) {
        return upload(std::vector<std::uint8_t>(bytes.begin(), bytes.end()))->gpuAddress();
    };
    for (std::size_t r = 0; r < k; ++r) {
        const v4::RoutedExpertWeights& e = w.experts[static_cast<std::size_t>(ids[r])];
        const auto y = static_cast<std::uint32_t>(r * 2 * inter);
        gate_up[2 * r] = {address(e.w1.codes), address(e.w1.scales), 0, 0, y};
        gate_up[2 * r + 1] = {address(e.w3.codes), address(e.w3.scales), 0, 0,
                              y + static_cast<std::uint32_t>(inter)};
        down[r] = {address(e.w2.codes), address(e.w2.scales), 0,
                   static_cast<std::uint32_t>(r * inter), static_cast<std::uint32_t>(r * hidden)};
    }
    auto* gate_up_b = upload(gate_up);
    auto* down_b = upload(down);
    auto* xr = upload(x);
    auto* gu = buffer(k * 2 * inter * 4);
    auto* h = buffer(k * inter * 4);
    auto* routed = buffer(k * hidden * 4);
    auto* shared_gu = buffer(2 * inter * 4);
    auto* shared_h = buffer(inter * 4);
    auto* shared_out = buffer(hidden * 4);
    auto* out = buffer(hidden * 4);
    const auto upload_matrix = [&](const v4::Fp8Matrix& m) {
        return std::pair{address(m.codes), address(m.scales)};
    };
    const auto [s1, s1s] = upload_matrix(w.shared.w1);
    const auto [s3, s3s] = upload_matrix(w.shared.w3);
    const auto [s2, s2s] = upload_matrix(w.shared.w2);

    const RoundTripParams round_x{.rows = 1,
                                  .row_stride = 256,
                                  .count = 256,
                                  .block = 128,
                                  .format = 0,
                                  .pad0 = 0,
                                  .pad1 = 0,
                                  .pad2 = 0};
    const RoundTripParams round_h{.rows = static_cast<std::uint32_t>(k),
                                  .row_stride = 128,
                                  .count = 128,
                                  .block = 128,
                                  .format = 0,
                                  .pad0 = 0,
                                  .pad1 = 0,
                                  .pad2 = 0};
    RoundTripParams round_shared = round_h;
    round_shared.rows = 1;
    const Mxfp4Params up{.rows = 128,
                         .cols = 256,
                         .products = static_cast<std::uint32_t>(2 * k),
                         .groups_per_product = 16};
    const Mxfp4Params dn{.rows = 256,
                         .cols = 128,
                         .products = static_cast<std::uint32_t>(k),
                         .groups_per_product = 32};
    const Fp8MatvecParams shared_up{.rows = 128, .cols = 256, .rows_per_input = 128, .pad = 0};
    const Fp8MatvecParams shared_down{.rows = 256, .cols = 128, .rows_per_input = 256, .pad = 0};
    const V4SwigluParams swiglu{
        .rows = static_cast<std::uint32_t>(k), .inter = 128, .has_weights = 1, .limit = 10.0f};
    const V4SwigluParams swiglu_shared{.rows = 1, .inter = 128, .has_weights = 0, .limit = 10.0f};
    const V4ExpertSumParams sum{
        .k = static_cast<std::uint32_t>(k), .hidden = 256, .pad0 = 0, .pad1 = 0};
    run([&](auto* encoder, auto* t) {
        metal::dispatch(encoder, t, pipeline("round_trip"), {xr->gpuAddress(), param(round_x)}, 1,
                        kThreads);
        metal::barrier(encoder);
        metal::dispatch(encoder, t, pipeline("matvec_mxfp4"),
                        {xr->gpuAddress(), gu->gpuAddress(), gate_up_b->gpuAddress(), param(up)},
                        2 * k * 16, kThreads);
        metal::dispatch(encoder, t, pipeline("fp8_matvec"),
                        {xr->gpuAddress(), shared_gu->gpuAddress(), s1, s1s, param(shared_up)}, 16,
                        kThreads);
        metal::dispatch(
            encoder, t, pipeline("fp8_matvec"),
            {xr->gpuAddress(), shared_gu->gpuAddress() + inter * 4, s3, s3s, param(shared_up)}, 16,
            kThreads);
        metal::barrier(encoder);
        metal::dispatch(encoder, t, pipeline("v4_swiglu"),
                        {gu->gpuAddress(), wb->gpuAddress(), h->gpuAddress(), param(swiglu)},
                        groups_of(k * inter), kThreads);
        metal::dispatch(encoder, t, pipeline("v4_swiglu"),
                        {shared_gu->gpuAddress(), wb->gpuAddress(), shared_h->gpuAddress(),
                         param(swiglu_shared)},
                        groups_of(inter), kThreads);
        metal::barrier(encoder);
        metal::dispatch(encoder, t, pipeline("round_trip"), {h->gpuAddress(), param(round_h)}, 1,
                        kThreads);
        metal::dispatch(encoder, t, pipeline("round_trip"),
                        {shared_h->gpuAddress(), param(round_shared)}, 1, kThreads);
        metal::barrier(encoder);
        metal::dispatch(encoder, t, pipeline("matvec_mxfp4"),
                        {h->gpuAddress(), routed->gpuAddress(), down_b->gpuAddress(), param(dn)},
                        k * 32, kThreads);
        metal::dispatch(
            encoder, t, pipeline("fp8_matvec"),
            {shared_h->gpuAddress(), shared_out->gpuAddress(), s2, s2s, param(shared_down)}, 32,
            kThreads);
        metal::barrier(encoder);
        metal::dispatch(encoder, t, pipeline("v4_expert_sum"),
                        {idb->gpuAddress(), routed->gpuAddress(), shared_out->gpuAddress(),
                         out->gpuAddress(), param(sum)},
                        1, kThreads);
    });
    const float error = test::max_row_error(view<float>(out).first(hidden), expected, hidden);
    EXPECT_LE(error, 1e-5f) << "experts";
}

} // namespace
} // namespace macinfer
