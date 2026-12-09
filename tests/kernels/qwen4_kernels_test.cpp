// Tests for the Qwen 4 decode kernels at the sizes of Qwen4-35B-A3B, on random data: the FP8
// products with 128 x 128 scale blocks, the DeltaNet step with heads of 128 values, the
// router over 256 experts, the indexer's top-k over up to 262,144 groups (a 1M context) with
// many equal scores, and the sparse attention with heads of 256 values over 2,051 positions.
// The small model of qwen4_layer_gpu_test.cpp has none of these sizes.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "kernels/gpu_fixture.hpp"
#include "kernels/qwen4_params.h"
#include "model/deepseek_v4_fixture.hpp"
#include "model/qwen4/layer.hpp"
#include "model/qwen4/linear.hpp"

namespace macinfer {
namespace {

using namespace kernels;

constexpr std::size_t kThreads = MACINFER_QWEN4_THREADS;
constexpr std::size_t kRowsPerGroup = MACINFER_QWEN4_ROWS_PER_GROUP;

std::uint32_t u32(std::size_t value) {
    return static_cast<std::uint32_t>(value);
}

std::uint16_t to_bf16(float value) {
    const auto u = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

float from_bf16(std::uint16_t bits) {
    return std::bit_cast<float>(std::uint32_t{bits} << 16);
}

class Qwen4Kernels : public test::GpuFixture {
protected:
    std::mt19937 random_{20261205};

    std::vector<float> normal(std::size_t count, float scale = 1.0f) {
        std::normal_distribution<float> dist(0.0f, scale);
        std::vector<float> values(count);
        for (auto& v : values) {
            v = dist(random_);
        }
        return values;
    }

    void fp8_matvec(std::size_t rows, std::size_t cols) {
        std::uniform_int_distribution<int> code(0, 0x7E); // finite codes; the sign comes next
        std::vector<std::uint8_t> codes(rows * cols);
        for (auto& c : codes) {
            c = static_cast<std::uint8_t>(static_cast<unsigned>(code(random_)) |
                                          ((random_() & 1U) << 7U));
        }
        const std::size_t scale_rows = rows / 128;
        const std::size_t scale_cols = cols / 128;
        std::vector<float> scales(scale_rows * scale_cols);
        std::uniform_real_distribution<float> s(1e-4f, 1e-2f);
        for (auto& v : scales) {
            v = s(random_);
        }
        const auto x = normal(cols);
        const qwen4::Fp8Matrix w{.codes = codes,
                                 .scales = scales,
                                 .rows = rows,
                                 .cols = cols,
                                 .scale_rows = scale_rows,
                                 .scale_cols = scale_cols};
        const auto expected = qwen4::linear(w, x);
        auto* cb = upload(codes);
        auto* sb = upload(scales);
        auto* xb = upload(x);
        auto* yb = buffer(rows * sizeof(float));
        const Qwen4Fp8MatvecParams p{.rows = u32(rows),
                                     .cols = u32(cols),
                                     .block_rows = 128,
                                     .block_cols = 128,
                                     .scale_cols = u32(scale_cols),
                                     .pad = 0};
        run([&](auto* encoder, auto* table) {
            metal::dispatch(
                encoder, table, pipeline("qwen4_matvec_fp8"),
                {cb->gpuAddress(), sb->gpuAddress(), xb->gpuAddress(), yb->gpuAddress(), param(p)},
                (rows + kRowsPerGroup - 1) / kRowsPerGroup, kThreads);
        });
        const auto y = view<float>(yb).first(rows);
        test::expect_close(std::vector<float>(y.begin(), y.end()), expected, 1e-5f, "fp8 matvec");
    }

    // The groups that the CPU picks: a stable sort by falling score, the first `pick`.
    std::set<std::int32_t> cpu_topk(const std::vector<float>& scores, std::size_t pick) {
        std::vector<std::size_t> order(scores.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });
        std::set<std::int32_t> picked;
        for (std::size_t i = 0; i < std::min(pick, order.size()); ++i) {
            picked.insert(static_cast<std::int32_t>(order[i]));
        }
        return picked;
    }

    void topk(std::size_t groups, float zero_share) {
        constexpr std::size_t pick = 512;
        constexpr std::size_t ratio = 4;
        std::vector<float> scores(groups);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        for (auto& s : scores) {
            // Exact zeros (all index heads clipped by the ReLU) and some repeated values.
            const float u = unit(random_);
            s = u < zero_share ? 0.0f : (u < zero_share + 0.1f ? 0.5f : unit(random_) * 4.0f);
        }
        const std::uint32_t position = u32(groups * ratio + 1); // two unfinished-group tokens
        auto* sb = upload(scores);
        auto* pb = upload(std::vector<std::int32_t>(pick * ratio + ratio - 1, 7));
        const Qwen4TopkParams p{
            .groups = u32(groups), .pick = u32(pick), .ratio = u32(ratio), .position = position};
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("qwen4_topk"),
                            {sb->gpuAddress(), pb->gpuAddress(), param(p)}, 1,
                            MACINFER_QWEN4_TOPK_THREADS);
        });
        const auto positions = view<std::int32_t>(pb);
        const std::size_t chosen = std::min(pick, groups);
        std::set<std::int32_t> picked;
        for (std::size_t i = 0; i < chosen; ++i) {
            const std::int32_t first = positions[i * ratio];
            EXPECT_EQ(first % static_cast<std::int32_t>(ratio), 0) << "pick " << i;
            for (std::size_t o = 1; o < ratio; ++o) {
                EXPECT_EQ(positions[i * ratio + o], first + static_cast<std::int32_t>(o));
            }
            picked.insert(first / static_cast<std::int32_t>(ratio));
        }
        EXPECT_EQ(picked, cpu_topk(scores, pick)) << groups << " groups";
        // The unfinished group right after the picks: positions groups * 4 and groups * 4 + 1.
        // The kernel writes nothing after them.
        EXPECT_EQ(positions[chosen * ratio], static_cast<std::int32_t>(groups * ratio));
        EXPECT_EQ(positions[chosen * ratio + 1], static_cast<std::int32_t>(groups * ratio + 1));
        EXPECT_EQ(positions[chosen * ratio + 2], 7);
    }

    void sparse_attention(std::size_t count);
};

TEST_F(Qwen4Kernels, Fp8MatvecUsesTheScaleOfEachBlock) {
    fp8_matvec(512, 2048); // gate and up: 4 x 16 blocks
    fp8_matvec(2048, 512); // down: 16 x 4 blocks
}

TEST_F(Qwen4Kernels, TopkKeepsTheLowerGroupOnEqualScores) {
    topk(300, 0.3f);    // fewer groups than picks: every group
    topk(600, 0.3f);    // 512 picks of 600, ties at the threshold
    topk(4097, 0.6f);   // most scores at 0
    topk(262144, 0.3f); // a 1M context
}

TEST_F(Qwen4Kernels, RouterPicksTheBestExperts) {
    constexpr std::size_t experts = 256;
    constexpr std::size_t top = 8;
    auto logits = normal(experts, 2.0f);
    logits[17] = logits[200] = 9.0f; // a tie: the lower expert comes first
    auto* lb = upload(logits);
    auto* eb = upload(std::vector<std::uint32_t>(top, 0));
    auto* wb = upload(std::vector<float>(top, 0.0f));
    const Qwen4RouterParams p{.experts = u32(experts), .top_k = u32(top), .normalize = 1, .pad = 0};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("qwen4_router"),
                        {lb->gpuAddress(), eb->gpuAddress(), wb->gpuAddress(), param(p)}, 1,
                        MACINFER_QWEN4_ROUTER_THREADS);
    });
    // moe.cpp: softmax, a stable sort, the first 8, weights that sum to 1.
    const float peak = *std::max_element(logits.begin(), logits.end());
    std::vector<float> probs(experts);
    float sum = 0.0f;
    for (std::size_t e = 0; e < experts; ++e) {
        probs[e] = std::exp(logits[e] - peak);
        sum += probs[e];
    }
    for (auto& v : probs) {
        v /= sum;
    }
    std::vector<std::size_t> order(experts);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return probs[a] > probs[b]; });
    float chosen = 0.0f;
    for (std::size_t k = 0; k < top; ++k) {
        chosen += probs[order[k]];
    }
    const auto picked = view<std::uint32_t>(eb);
    const auto weights = view<float>(wb);
    for (std::size_t k = 0; k < top; ++k) {
        EXPECT_EQ(picked[k], order[k]) << k;
        EXPECT_NEAR(weights[k], probs[order[k]] / chosen, 1e-6f) << k;
    }
}

TEST_F(Qwen4Kernels, DeltaNetStepAtTheReleaseSizes) {
    qwen4::Qwen4Config config;
    config.linear_key_heads = 16;
    config.linear_value_heads = 32;
    config.linear_key_dim = 128;
    config.linear_value_dim = 128;
    config.linear_conv_kernel = 4;
    config.rms_norm_eps = 1e-6f;
    const std::size_t value_size = 32 * 128;
    const std::size_t channels = 2 * 16 * 128 + value_size;
    const auto a_log = normal(32, 0.5f);
    const auto dt_bias = normal(32, 0.5f);
    auto norm = normal(128, 0.2f);
    for (auto& v : norm) {
        v += 1.0f;
    }
    qwen4::DeltaNetWeights w;
    w.a_log = a_log;
    w.dt_bias = dt_bias;
    w.norm = norm;
    qwen4::DeltaNetState cpu_state(config);
    auto* state = upload(std::vector<float>(32 * 128 * 128, 0.0f));
    auto* alb = upload(a_log);
    auto* dtb = upload(dt_bias);
    auto* nb = upload(norm);
    auto* ob = buffer(value_size * sizeof(float));
    for (int token = 0; token < 4; ++token) {
        const auto qkv = normal(channels);
        const auto z = normal(value_size);
        const auto a = normal(32);
        const auto b = normal(32);
        const auto expected = qwen4::deltanet_core(w, config, cpu_state, qkv, z, a, b);
        auto* qb = upload(qkv);
        auto* zb = upload(z);
        auto* ab = upload(a);
        auto* bb = upload(b);
        const Qwen4DeltaNetParams p{.key_heads = 16,
                                    .value_heads = 32,
                                    .key_dim = 128,
                                    .value_dim = 128,
                                    .eps = 1e-6f,
                                    .pad = 0};
        run([&](auto* encoder, auto* table) {
            metal::dispatch(encoder, table, pipeline("qwen4_deltanet_step"),
                            {qb->gpuAddress(), ab->gpuAddress(), bb->gpuAddress(), zb->gpuAddress(),
                             alb->gpuAddress(), dtb->gpuAddress(), nb->gpuAddress(),
                             state->gpuAddress(), ob->gpuAddress(), param(p)},
                            32, 128 * MACINFER_QWEN4_DELTANET_PARTS);
        });
        const auto out = view<float>(ob).first(value_size);
        test::expect_close_rows(std::vector<float>(out.begin(), out.end()), expected, 128, 1e-5f,
                                "deltanet token " + std::to_string(token));
    }
}

TEST_F(Qwen4Kernels, SparseAttentionAtHeadDim256) {
    // Three positions leave most SIMD groups without one; 2,051 is a full budget.
    for (const std::size_t count : {std::size_t{3}, std::size_t{130}, std::size_t{2051}}) {
        sparse_attention(count);
    }
}

void Qwen4Kernels::sparse_attention(std::size_t count) {
    constexpr std::size_t heads = 16;
    constexpr std::size_t kv_heads = 2;
    constexpr std::size_t dim = 256;
    constexpr std::size_t rows = 4096;
    const std::size_t row = kv_heads * dim;
    std::vector<std::uint16_t> keys(rows * row);
    std::vector<std::uint16_t> values(rows * row);
    for (auto* table : {&keys, &values}) {
        for (auto& v : *table) {
            v = to_bf16(normal(1)[0]);
        }
    }
    const auto q = normal(heads * dim, 0.2f);
    const auto gate = normal(heads * dim);
    std::vector<std::int32_t> positions(count);
    std::uniform_int_distribution<std::int32_t> any(0, static_cast<std::int32_t>(rows - 1));
    for (std::size_t i = 0; i < count; ++i) {
        positions[i] = i % 97 == 50 ? -1 : any(random_);
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    auto* qb = upload(q);
    auto* kb = upload(keys);
    auto* vb = upload(values);
    auto* pb = upload(positions);
    auto* gb = upload(gate);
    auto* ob = buffer(heads * dim * sizeof(float));
    const Qwen4AttentionParams p{.heads = heads,
                                 .kv_heads = kv_heads,
                                 .head_dim = dim,
                                 .count = u32(count),
                                 .scale = scale,
                                 .pad = 0};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("qwen4_sparse_attention"),
                        {qb->gpuAddress(), kb->gpuAddress(), vb->gpuAddress(), pb->gpuAddress(),
                         gb->gpuAddress(), ob->gpuAddress(), param(p)},
                        heads, MACINFER_QWEN4_ATTENTION_SIMDGROUPS * 32);
    });
    // attention.cpp in double precision, on the same bfloat16 keys and values.
    std::vector<float> expected(heads * dim);
    for (std::size_t h = 0; h < heads; ++h) {
        const std::size_t kv = h / (heads / kv_heads);
        std::vector<double> scores;
        for (const std::int32_t pos : positions) {
            if (pos < 0) {
                continue;
            }
            double dot = 0.0;
            for (std::size_t i = 0; i < dim; ++i) {
                dot += double(q[h * dim + i]) *
                       from_bf16(keys[static_cast<std::size_t>(pos) * row + kv * dim + i]);
            }
            scores.push_back(dot * scale);
        }
        const double top = *std::max_element(scores.begin(), scores.end());
        double sum = 0.0;
        for (auto& s : scores) {
            s = std::exp(s - top);
            sum += s;
        }
        for (std::size_t i = 0; i < dim; ++i) {
            double acc = 0.0;
            std::size_t j = 0;
            for (const std::int32_t pos : positions) {
                if (pos < 0) {
                    continue;
                }
                acc += scores[j++] / sum *
                       from_bf16(values[static_cast<std::size_t>(pos) * row + kv * dim + i]);
            }
            const double g = 1.0 / (1.0 + std::exp(-double(gate[h * dim + i])));
            expected[h * dim + i] = static_cast<float>(acc * g);
        }
    }
    const auto out = view<float>(ob).first(heads * dim);
    test::expect_close(std::vector<float>(out.begin(), out.end()), expected, 1e-5f,
                       "attention over " + std::to_string(count) + " positions");

    // Verify the GQA-shared split-KV decode kernels produce the same output.
    constexpr std::size_t splits = 16;
    auto* split_out = buffer(heads * splits * dim * sizeof(float));
    auto* split_meta = buffer(heads * splits * 2 * sizeof(float));
    auto* gqa_out = buffer(heads * dim * sizeof(float));
    const Qwen4AttentionGqaSplitParams sp{.heads = heads,
                                          .kv_heads = kv_heads,
                                          .head_dim = dim,
                                          .count = u32(count),
                                          .scale = scale,
                                          .splits = splits};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(encoder, table, pipeline("qwen4_sparse_attention_gqa_split"),
                        {qb->gpuAddress(), kb->gpuAddress(), vb->gpuAddress(), pb->gpuAddress(),
                         split_out->gpuAddress(), split_meta->gpuAddress(), param(sp)},
                        MTL::Size{kv_heads, splits, 1}, (heads / kv_heads) * 32);
        metal::barrier(encoder);
        metal::dispatch(encoder, table, pipeline("qwen4_sparse_attention_gqa_reduce"),
                        {split_out->gpuAddress(), split_meta->gpuAddress(), gb->gpuAddress(),
                         gqa_out->gpuAddress(), param(sp)},
                        heads, dim / 4);
    });
    const auto gqa_res = view<float>(gqa_out).first(heads * dim);
    test::expect_close(std::vector<float>(gqa_res.begin(), gqa_res.end()), expected, 1e-5f,
                       "gqa split attention over " + std::to_string(count) + " positions");
}

TEST_F(Qwen4Kernels, RouterBonusChangesChoiceWithoutChangingWeights) {
    constexpr std::size_t num_experts = 256;
    constexpr std::size_t top_k = 4;
    std::vector<float> logits(num_experts, -5.0f);
    logits[10] = 3.0f;
    logits[20] = 2.9f;
    logits[30] = 2.8f;
    logits[40] = 2.7f;
    logits[50] = 2.5f; // would be 5th without bonus, becomes 3rd with +0.5 bonus

    std::vector<float> bonus(num_experts, 0.0f);
    bonus[50] = 0.5f;

    auto* lb = upload(logits);
    auto* bb = upload(bonus);
    auto* eb = buffer(top_k * sizeof(std::uint32_t));
    auto* wb = buffer(top_k * sizeof(float));
    const Qwen4RouterParams p{.experts = num_experts, .top_k = top_k, .normalize = 1, .pad = 0};
    run([&](auto* encoder, auto* table) {
        metal::dispatch(
            encoder, table, pipeline("qwen4_router_bonus"),
            {lb->gpuAddress(), eb->gpuAddress(), wb->gpuAddress(), bb->gpuAddress(), param(p)}, 1,
            MACINFER_QWEN4_ROUTER_THREADS);
    });
    const auto picked = view<std::uint32_t>(eb).first(top_k);
    const auto weights = view<float>(wb).first(top_k);
    // Selection order by logit + bonus: 10 (3.0), 50 (3.0, tie -> 10 first), 20 (2.9), 30 (2.8).
    EXPECT_EQ(picked[0], 10u);
    EXPECT_EQ(picked[1], 50u);
    EXPECT_EQ(picked[2], 20u);
    EXPECT_EQ(picked[3], 30u);

    // Weights must come from unmodified softmax(logits), normalized over the chosen 4.
    const double e10 = std::exp(3.0 - 3.0);
    const double e50 = std::exp(2.5 - 3.0);
    const double e20 = std::exp(2.9 - 3.0);
    const double e30 = std::exp(2.8 - 3.0);
    const double sum = e10 + e50 + e20 + e30;
    EXPECT_NEAR(weights[0], static_cast<float>(e10 / sum), 1e-5f);
    EXPECT_NEAR(weights[1], static_cast<float>(e50 / sum), 1e-5f);
    EXPECT_NEAR(weights[2], static_cast<float>(e20 / sum), 1e-5f);
    EXPECT_NEAR(weights[3], static_cast<float>(e30 / sum), 1e-5f);
}

} // namespace
} // namespace macinfer
