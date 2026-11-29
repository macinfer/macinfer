// Tests for the router's top k (kernels/routers.h) against cpu::top_k_softmax: the same
// experts in the same order, also on ties, and the same weights up to rounding. Then the
// expert tables of the resident fast path, against the tables that the CPU hand-off writes.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include "cpu/ops.hpp"
#include "kernels/gpu_fixture.hpp"
#include "kernels/params.h"

namespace macinfer {
namespace {

using namespace kernels;

class Router : public test::GpuFixture {
protected:
    void check(const std::vector<float>& logits, std::uint32_t experts, std::uint32_t k) {
        const auto tokens = static_cast<std::uint32_t>(logits.size() / experts);
        auto* lb = buffer(logits.size() * 4);
        auto* ib = buffer(tokens * k * 4);
        auto* wb = buffer(tokens * k * 4);
        std::ranges::copy(logits, view<float>(lb).begin());
        const RouterParams p{.experts = experts, .k = k, .tokens = tokens, .pad = 0};
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("router_top_k"),
                            {lb->gpuAddress(), ib->gpuAddress(), wb->gpuAddress(), param(p)},
                            (tokens + 63) / 64, 64);
        });
        const auto ids = view<std::int32_t>(ib);
        const auto weights = view<float>(wb);
        for (std::uint32_t t = 0; t < tokens; ++t) {
            std::vector<int> expected_ids(k);
            std::vector<float> expected_weights(k);
            cpu::top_k_softmax({logits.data() + t * experts, experts}, expected_ids,
                               expected_weights);
            for (std::uint32_t r = 0; r < k; ++r) {
                ASSERT_EQ(ids[t * k + r], expected_ids[r]) << "token " << t << ", rank " << r;
                ASSERT_NEAR(weights[t * k + r], expected_weights[r], 1e-6)
                    << "token " << t << ", rank " << r;
            }
        }
    }
};

TEST_F(Router, TopFourOfThirtyTwoMatchesTheCpu) {
    std::mt19937 random(20261123);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    std::vector<float> logits(7 * 32);
    for (auto& l : logits) {
        l = dist(random);
    }
    check(logits, 32, 4);
}

TEST_F(Router, TiesGoToTheLowerExpert) {
    // All equal: experts 0 to 3 with weight 1/4 each. Then a tie between experts 5 and 9 for
    // the first place, and between 2 and 30 for the last.
    std::vector<float> logits(32, 1.0f);
    std::vector<float> ties(32, -1.0f);
    ties[9] = 3.0f;
    ties[5] = 3.0f;
    ties[17] = 2.0f;
    ties[30] = 0.5f;
    ties[2] = 0.5f;
    logits.insert(logits.end(), ties.begin(), ties.end());
    check(logits, 32, 4);
}

// The GPU-built tables must be the bytes that GpuRunner::hand_off() writes on the CPU: the
// expert kernels read them the same way on both paths.
TEST_F(Router, ExpertTablesMatchTheHandOffLayout) {
    constexpr std::uint32_t kLayers = 3;
    constexpr std::uint32_t kExperts = 32;
    constexpr std::uint32_t kK = 4;
    constexpr std::uint32_t kInter = 2880;
    constexpr std::uint32_t kHidden = 2880;
    const std::vector<std::int32_t> ids = {7, 31, 0, 12};
    auto* ib = buffer(ids.size() * 4);
    auto* rb = buffer(kLayers * kExperts * 8);
    auto* gb = buffer(kK * sizeof(Mxfp4Product));
    auto* db = buffer(kK * sizeof(Mxfp4Product));
    std::ranges::copy(ids, view<std::int32_t>(ib).begin());
    auto records = view<std::uint64_t>(rb);
    for (std::uint32_t i = 0; i < kLayers * kExperts; ++i) {
        records[i] = 0x1'0000'0000ull + i * 0x100'0000ull; // made-up slot addresses
    }
    const ExpertTablesParams p{.gate_up_blocks = 0x1000,
                               .gate_up_scales = 0x2000,
                               .gate_up_bias = 0x3000,
                               .down_blocks = 0x4000,
                               .down_scales = 0x5000,
                               .down_bias = 0x6000,
                               .layer = 2,
                               .experts = kExperts,
                               .k = kK,
                               .inter = kInter,
                               .hidden = kHidden,
                               .pad = 0};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(
            encoder, table, pipeline("expert_tables"),
            {ib->gpuAddress(), rb->gpuAddress(), gb->gpuAddress(), db->gpuAddress(), param(p)}, 1,
            32);
    });
    const auto gate_up = view<Mxfp4Product>(gb);
    const auto down = view<Mxfp4Product>(db);
    for (std::uint32_t r = 0; r < kK; ++r) {
        const std::uint64_t slot = records[2 * kExperts + static_cast<std::uint32_t>(ids[r])];
        EXPECT_EQ(gate_up[r].blocks, slot + 0x1000) << "rank " << r;
        EXPECT_EQ(gate_up[r].scales, slot + 0x2000);
        EXPECT_EQ(gate_up[r].bias, slot + 0x3000);
        EXPECT_EQ(gate_up[r].x, 0u);
        EXPECT_EQ(gate_up[r].y, r * 2 * kInter);
        EXPECT_EQ(down[r].blocks, slot + 0x4000);
        EXPECT_EQ(down[r].scales, slot + 0x5000);
        EXPECT_EQ(down[r].bias, slot + 0x6000);
        EXPECT_EQ(down[r].x, r * kInter);
        EXPECT_EQ(down[r].y, r * kHidden);
    }
}

} // namespace
} // namespace macinfer
