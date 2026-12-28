// Tests for the Mistral 5 GPU runner (model/mistral5/gpu_runner.hpp) on the small 4-block model:
// token-by-token decode matches the CPU reference within 2e-4, reset() replays identically,
// out-of-range tokens fail, rolling + entry snapshots restore an earlier position, small expert
// caches stream from SSD with identical logits, and Flash logit-space router bias + GDP decay
// clamping match the CPU reference.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <vector>

#include "core/quant.hpp"
#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "kernels/mistral5_params.h"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/dispatch.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"
#include "model/mistral5/gpu_runner.hpp"
#include "model/mistral5/model.hpp"
#include "model/mistral5/weights.hpp"
#include "model/mistral5_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::mistral5 {
namespace {

namespace mtest = macinfer::mistral5::test;
namespace tsup = macinfer::test;

void make_folder(const std::filesystem::path& dir,
                 const nlohmann::json* override_params = nullptr) {
    const auto source = dir / "checkpoint";
    std::filesystem::create_directories(source);
    std::filesystem::copy_file(tsup::fixture("mistral5/small_model.safetensors"),
                               source / "model.safetensors");
    if (override_params != nullptr) {
        std::ofstream(dir / "params.json") << override_params->dump();
    } else {
        std::filesystem::copy_file(tsup::fixture("mistral5/small_params.json"),
                                   dir / "params.json");
    }
    auto checkpoint = Checkpoint::open(source);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    auto config = Mistral5Config::load(dir / "params.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto stats = experts::repack(*checkpoint, repack_spec(*config), dir / "macinfer");
    ASSERT_TRUE(stats) << stats.error().describe();
}

// open() checks the config before it needs the Metal kernels or the weights, so this test runs
// on every build.
TEST(Mistral5GpuOpen, RefusesConfigsBeyondTheKernelLimits) {
    const auto open_with = [](const auto& edit) {
        const tsup::TempDir dir;
        std::ifstream in(tsup::fixture("mistral5/small_params.json"));
        nlohmann::json params = nlohmann::json::parse(in);
        edit(params);
        std::ofstream(dir / "params.json") << params.dump();
        return GpuRunner::open(dir.path(), {});
    };

    // More than 8 residual streams exceeds MACINFER_MISTRAL5_MAX_STREAMS.
    auto streams =
        open_with([](nlohmann::json& p) { p["residual"]["wide_residual"]["num_residuals"] = 9; });
    ASSERT_FALSE(streams);
    EXPECT_EQ(streams.error().code, ErrorCode::Unsupported);

    // Conv kernel of 1 tap keeps no state rows.
    auto conv = open_with([](nlohmann::json& p) { p["gdp"]["conv_kernel_size"] = 1; });
    ASSERT_FALSE(conv);
    EXPECT_EQ(conv.error().code, ErrorCode::Unsupported);

    // Over 1024 experts exceeds MACINFER_MISTRAL5_MAX_EXPERTS.
    auto experts = open_with([](nlohmann::json& p) { p["moe"]["num_experts"] = 2048; });
    ASSERT_FALSE(experts);
    EXPECT_EQ(experts.error().code, ErrorCode::Unsupported);
}

class Mistral5Gpu : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(MACINFER_METALLIB_PATH)) {
            GTEST_SKIP() << "no " << MACINFER_METALLIB_PATH
                         << ": the build found no Metal compiler";
        }
        make_folder(dir_.path());
        if (HasFatalFailure()) {
            return;
        }
        auto runner = GpuRunner::open(dir_.path(), {.metallib = MACINFER_METALLIB_PATH});
        ASSERT_TRUE(runner) << runner.error().describe();
        runner_ = std::move(*runner);
    }

    tsup::TempDir dir_;
    std::unique_ptr<GpuRunner> runner_;
};

TEST_F(Mistral5Gpu, MatchesTheCpuReferenceTokenByToken) {
    const mtest::LoadedFixture small = mtest::load_fixture();
    Mistral5Config cpu_cfg = small.config;
    cpu_cfg.bf16_kv_cache = true;
    Model cpu(cpu_cfg, small.model_weights->weights(), small.block_ptrs());
    std::vector<std::int32_t> all_tokens = small.run_i32("prompt_ids");
    const auto decode_tokens = small.run_i32("decode_ids");
    all_tokens.insert(all_tokens.end(), decode_tokens.begin(), decode_tokens.end());

    float worst = 0.0f;
    for (std::size_t t = 0; t < all_tokens.size(); ++t) {
        auto expected = cpu.forward(std::span(all_tokens).subspan(t, 1));
        ASSERT_TRUE(expected) << expected.error().describe();
        auto logits = runner_->decode(all_tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        const float err = mtest::max_abs_diff(*logits, *expected);
        worst = std::max(worst, err);
        EXPECT_LT(err, 2e-4f) << "token " << t;
    }
    std::cout << "largest error of Mistral 5 GPU logits: " << worst << "\n";
    EXPECT_EQ(runner_->position(), static_cast<std::int64_t>(all_tokens.size()));
    const auto stats = runner_->store_stats();
    EXPECT_GT(stats.hits + stats.misses, 0U);
}

TEST_F(Mistral5Gpu, ResetStartsOverAndRejectsBadTokens) {
    const mtest::LoadedFixture small = mtest::load_fixture();
    const auto tokens = small.run_i32("prompt_ids");
    std::vector<std::vector<float>> first;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        first.emplace_back(logits->begin(), logits->end());
    }
    runner_->reset();
    EXPECT_EQ(runner_->position(), 0);
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        EXPECT_EQ(std::vector<float>(logits->begin(), logits->end()), first[t]) << "token " << t;
    }
    EXPECT_FALSE(runner_->decode(-1));
    EXPECT_FALSE(runner_->decode(runner_->config().vocab_size));
}

TEST_F(Mistral5Gpu, RollingAndEntryStateRestoreEarlierPosition) {
    const mtest::LoadedFixture small = mtest::load_fixture();
    std::vector<std::int32_t> tokens = small.run_i32("prompt_ids");
    const auto extra = small.run_i32("decode_ids");
    tokens.insert(tokens.end(), extra.begin(), extra.end());
    ASSERT_GE(tokens.size(), 10U);

    // Run 6 tokens (past index_topk=4 and conv_kernel=4), snapshot state.
    constexpr std::int64_t kSplit = 6;
    auto prefix = runner_->prompt(std::span(tokens).first(static_cast<std::size_t>(kSplit)));
    ASSERT_TRUE(prefix) << prefix.error().describe();
    const std::vector<std::byte> rolling = runner_->save_rolling();
    std::vector<std::byte> entries(static_cast<std::size_t>(runner_->entry_bytes(0, kSplit)));
    ASSERT_TRUE(runner_->save_entries(0, kSplit, entries));

    // Continue for 4 tokens and record reference logits.
    std::vector<std::vector<float>> expected;
    for (std::size_t t = static_cast<std::size_t>(kSplit); t < static_cast<std::size_t>(kSplit + 4);
         ++t) {
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        expected.emplace_back(logits->begin(), logits->end());
    }

    // Overwrite state with different tokens from position 0, then restore snapshot at kSplit.
    runner_->reset();
    for (std::size_t t = 0; t < 8; ++t) {
        ASSERT_TRUE(runner_->decode((tokens[t] + 7) % runner_->config().vocab_size));
    }
    ASSERT_TRUE(runner_->restore_entries(0, kSplit, entries));
    ASSERT_TRUE(runner_->restore_rolling(rolling, kSplit));
    EXPECT_EQ(runner_->position(), kSplit);

    for (std::size_t i = 0; i < 4; ++i) {
        auto logits = runner_->decode(tokens[static_cast<std::size_t>(kSplit) + i]);
        ASSERT_TRUE(logits) << logits.error().describe();
        EXPECT_EQ(std::vector<float>(logits->begin(), logits->end()), expected[i]) << "step " << i;
    }
}

TEST_F(Mistral5Gpu, SmallExpertCacheGivesTheSameLogits) {
    // 6 slots across 2 MoE blocks (16 total experts) forces eviction and SSD re-reads on every
    // token while producing bit-identical logits.
    auto index = experts::read_expert_index(dir_.path() / "macinfer" / "experts.json");
    ASSERT_TRUE(index);
    const std::uint64_t tiny_budget = 6 * index->slot_size();
    auto streaming = GpuRunner::open(dir_.path(), {
                                                      .cache_bytes = tiny_budget,
                                                      .metallib = MACINFER_METALLIB_PATH,
                                                  });
    ASSERT_TRUE(streaming) << streaming.error().describe();

    const mtest::LoadedFixture small = mtest::load_fixture();
    const auto tokens = small.run_i32("prompt_ids");
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        auto expected = runner_->decode(tokens[t]);
        ASSERT_TRUE(expected) << expected.error().describe();
        auto actual = (*streaming)->decode(tokens[t]);
        ASSERT_TRUE(actual) << actual.error().describe();
        EXPECT_EQ(std::vector<float>(actual->begin(), actual->end()),
                  std::vector<float>(expected->begin(), expected->end()))
            << "token " << t;
    }
    EXPECT_GT((*streaming)->store_stats().evictions, 0U);
}

TEST_F(Mistral5Gpu, FlashLogitBiasAndDecayLowerBoundMatchCpu) {
    const tsup::TempDir flash_dir;
    std::ifstream in(tsup::fixture("mistral5/small_params.json"));
    nlohmann::json params = nlohmann::json::parse(in);
    params["moe"]["router_bias_space"] = "logit";
    params["gdp"]["decay_lower_bound"] = -1.5;
    make_folder(flash_dir.path(), &params);

    auto flash_runner = GpuRunner::open(flash_dir.path(), {.metallib = MACINFER_METALLIB_PATH});
    ASSERT_TRUE(flash_runner) << flash_runner.error().describe();

    // Load CPU model with the exact same Flash-style config and bfloat16 KV/indexer caches.
    const mtest::LoadedFixture small = mtest::load_fixture();
    Mistral5Config flash_cfg = small.config;
    flash_cfg.router_bias_space = RouterBiasSpace::Logit;
    flash_cfg.gdp_decay_lower_bound = -1.5f;
    flash_cfg.bf16_kv_cache = true;
    Model cpu(flash_cfg, small.model_weights->weights(), small.block_ptrs());

    const auto tokens = small.run_i32("prompt_ids");
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        auto expected = cpu.forward(std::span(tokens).subspan(t, 1));
        ASSERT_TRUE(expected) << expected.error().describe();
        auto logits = (*flash_runner)->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        EXPECT_LT(mtest::max_abs_diff(*logits, *expected), 2e-4f) << "flash token " << t;
    }
}

TEST_F(Mistral5Gpu, BatchedPromptPassMatchesTokenByTokenAndContinuesDecoding) {
    const mtest::LoadedFixture small = mtest::load_fixture();
    std::vector<std::int32_t> all = small.run_i32("prompt_ids");
    const auto extra = small.run_i32("decode_ids");
    all.insert(all.end(), extra.begin(), extra.end());
    ASSERT_GE(all.size(), 10U);

    // Reference token-by-token run across 8 prompt tokens (crossing index_topk=4) + 2 decode steps.
    constexpr std::size_t kPromptLen = 8;
    std::vector<float> ref_prompt_logits;
    for (std::size_t t = 0; t < kPromptLen; ++t) {
        auto out = runner_->decode(all[t]);
        ASSERT_TRUE(out) << out.error().describe();
        if (t + 1 == kPromptLen) {
            ref_prompt_logits.assign(out->begin(), out->end());
        }
    }
    auto ref_next0 = runner_->decode(all[kPromptLen]);
    ASSERT_TRUE(ref_next0) << ref_next0.error().describe();
    const std::vector<float> ref_decode0(ref_next0->begin(), ref_next0->end());
    auto ref_next1 = runner_->decode(all[kPromptLen + 1]);
    ASSERT_TRUE(ref_next1) << ref_next1.error().describe();
    const std::vector<float> ref_decode1(ref_next1->begin(), ref_next1->end());

    // Compare both single-chunk (512) and multi-chunk (3) batched prompt passes, plus tiny 6-slot
    // expert cache sub-batching.
    auto index = experts::read_expert_index(dir_.path() / "macinfer" / "experts.json");
    ASSERT_TRUE(index);
    const std::array<GpuRunnerOptions, 3> cases{{
        {.metallib = MACINFER_METALLIB_PATH, .prompt_pass_tokens = 512},
        {.metallib = MACINFER_METALLIB_PATH, .prompt_pass_tokens = 3},
        {.cache_bytes = 6 * index->slot_size(),
         .metallib = MACINFER_METALLIB_PATH,
         .prompt_pass_tokens = 5},
    }};

    for (std::size_t c = 0; c < cases.size(); ++c) {
        auto batched = GpuRunner::open(dir_.path(), cases[c]);
        ASSERT_TRUE(batched) << batched.error().describe();
        auto p_out = (*batched)->prompt(std::span(all).first(kPromptLen));
        ASSERT_TRUE(p_out) << p_out.error().describe();
        EXPECT_LT(mtest::max_abs_diff(*p_out, ref_prompt_logits), 5e-3f) << "case " << c;

        auto d0 = (*batched)->decode(all[kPromptLen]);
        ASSERT_TRUE(d0) << d0.error().describe();
        EXPECT_LT(mtest::max_abs_diff(*d0, ref_decode0), 5e-3f) << "case " << c << " decode 0";

        auto d1 = (*batched)->decode(all[kPromptLen + 1]);
        ASSERT_TRUE(d1) << d1.error().describe();
        EXPECT_LT(mtest::max_abs_diff(*d1, ref_decode1), 5e-3f) << "case " << c << " decode 1";
    }
}

TEST_F(Mistral5Gpu, PromptValidatesAllTokensBeforeMutatingState) {
    const mtest::LoadedFixture small = mtest::load_fixture();
    const auto tokens = small.run_i32("prompt_ids");
    ASSERT_GE(tokens.size(), 3U);

    // Seed one valid token and snapshot state.
    auto first = runner_->decode(tokens[0]);
    ASSERT_TRUE(first) << first.error().describe();
    const std::vector<std::byte> rolling_before = runner_->save_rolling();
    std::vector<std::byte> entries_before(static_cast<std::size_t>(runner_->entry_bytes(0, 1)));
    ASSERT_TRUE(runner_->save_entries(0, 1, entries_before));

    // Second token in batch is invalid: position and rolling/entry state must stay untouched.
    const std::array<std::int32_t, 3> bad_batch{tokens[1], runner_->config().vocab_size, tokens[2]};
    auto bad = runner_->prompt(bad_batch);
    ASSERT_FALSE(bad);
    EXPECT_EQ(bad.error().code, ErrorCode::InvalidArgument);
    EXPECT_EQ(runner_->position(), 1);
    EXPECT_EQ(runner_->save_rolling(), rolling_before);

    // Batch exceeding max_context is also rejected up front without advancing position.
    std::vector<std::int32_t> too_long(static_cast<std::size_t>(runner_->max_context()), tokens[1]);
    auto overflow = runner_->prompt(too_long);
    ASSERT_FALSE(overflow);
    EXPECT_EQ(overflow.error().code, ErrorCode::InvalidArgument);
    EXPECT_EQ(runner_->position(), 1);

    // Subsequent valid decode matches a clean run from position 0.
    auto after_bad = runner_->decode(tokens[1]);
    ASSERT_TRUE(after_bad) << after_bad.error().describe();
    const std::vector<float> got(after_bad->begin(), after_bad->end());

    runner_->reset();
    ASSERT_TRUE(runner_->decode(tokens[0]));
    auto clean = runner_->decode(tokens[1]);
    ASSERT_TRUE(clean) << clean.error().describe();
    EXPECT_EQ(got, std::vector<float>(clean->begin(), clean->end()));
}

TEST_F(Mistral5Gpu, CacheBonusPrefersResidentExpertsInPool) {
    auto index = experts::read_expert_index(dir_.path() / "macinfer" / "experts.json");
    ASSERT_TRUE(index);
    // 8 slots across 2 MoE blocks (16 total experts) holds half the model's experts.
    const std::uint64_t half_budget = 8 * index->slot_size();
    auto exact = GpuRunner::open(dir_.path(), {
                                                  .cache_bytes = half_budget,
                                                  .metallib = MACINFER_METALLIB_PATH,
                                                  .prefetch = false,
                                                  .cache_bonus = 0.0f,
                                              });
    ASSERT_TRUE(exact) << exact.error().describe();
    auto biased = GpuRunner::open(dir_.path(), {
                                                   .cache_bytes = half_budget,
                                                   .metallib = MACINFER_METALLIB_PATH,
                                                   .prefetch = false,
                                                   .cache_bonus = 2.0f,
                                               });
    ASSERT_TRUE(biased) << biased.error().describe();

    const mtest::LoadedFixture small = mtest::load_fixture();
    std::vector<std::int32_t> all = small.run_i32("prompt_ids");
    const auto extra = small.run_i32("decode_ids");
    all.insert(all.end(), extra.begin(), extra.end());
    for (const std::int32_t tok : all) {
        ASSERT_TRUE((*exact)->decode(tok));
        ASSERT_TRUE((*biased)->decode(tok));
    }
    EXPECT_GT((*biased)->store_stats().hits, (*exact)->store_stats().hits);
}

TEST_F(Mistral5Gpu, LongSparsePromptPassMatchesTokenByToken) {
    const mtest::LoadedFixture small = mtest::load_fixture();
    const auto base = small.run_i32("prompt_ids");
    ASSERT_FALSE(base.empty());

    // Build a 16-token prompt (> 2 * index_topk = 8) so both dense and multi-chunk sparse
    // indexer/top-k/attention passes run.
    std::vector<std::int32_t> long_prompt;
    long_prompt.reserve(16);
    for (std::size_t i = 0; i < 16; ++i) {
        long_prompt.push_back(base[i % base.size()]);
    }

    auto ref_runner = GpuRunner::open(dir_.path(), {
                                                       .metallib = MACINFER_METALLIB_PATH,
                                                       .prompt_pass_tokens = 1,
                                                   });
    ASSERT_TRUE(ref_runner) << ref_runner.error().describe();
    auto ref_out = (*ref_runner)->prompt(long_prompt);
    ASSERT_TRUE(ref_out) << ref_out.error().describe();
    const std::vector<float> ref_logits(ref_out->begin(), ref_out->end());

    auto batched_runner = GpuRunner::open(dir_.path(), {
                                                           .metallib = MACINFER_METALLIB_PATH,
                                                           .prompt_pass_tokens = 8,
                                                       });
    ASSERT_TRUE(batched_runner) << batched_runner.error().describe();
    auto batched_out = (*batched_runner)->prompt(long_prompt);
    ASSERT_TRUE(batched_out) << batched_out.error().describe();
    EXPECT_LT(mtest::max_abs_diff(*batched_out, ref_logits), 1e-2f);
}

TEST(Mistral5SplitMqaKernel, MatchesReferenceAcrossChunksAndPickedIndices) {
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device) << device.error().describe();
    auto pipelines = metal::PipelineCache::load_metallib(*device, MACINFER_METALLIB_PATH);
    ASSERT_TRUE(pipelines) << pipelines.error().describe();
    auto queue = metal::CommandQueue::create(*device, "split_mqa");
    ASSERT_TRUE(queue) << queue.error().describe();
    auto residency = metal::ResidencySet::create(*device, "split_mqa");
    ASSERT_TRUE(residency) << residency.error().describe();
    auto table = metal::new_argument_table(*device);
    ASSERT_TRUE(table) << table.error().describe();
    auto params = metal::ParamArena::create(*device, 4096, "split_mqa");
    ASSERT_TRUE(params) << params.error().describe();
    residency->add(params->buffer());

    auto p_ref = pipelines->get("mistral5_sparse_mqa_attention");
    auto p_split = pipelines->get("mistral5_sparse_mqa_split");
    auto p_merge = pipelines->get("mistral5_sparse_mqa_merge");
    ASSERT_TRUE(p_ref && p_split && p_merge);

    constexpr std::uint32_t kHeads = 16;
    constexpr std::uint32_t kDim = MACINFER_MISTRAL5_SPLIT_DIM;
    constexpr std::uint32_t kTotalPos = 400;
    constexpr std::uint32_t kCount = 300;
    constexpr std::uint32_t kChunk = MACINFER_MISTRAL5_SPLIT_CHUNK;
    constexpr std::uint32_t kChunks = (kCount + kChunk - 1) / kChunk;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));

    auto q_buf = device->new_shared_buffer(kHeads * kDim * sizeof(float), "q");
    auto k_buf = device->new_shared_buffer(kTotalPos * kDim * sizeof(std::uint16_t), "k");
    auto v_buf = device->new_shared_buffer(kTotalPos * kDim * sizeof(std::uint16_t), "v");
    auto pick_buf = device->new_shared_buffer(kCount * sizeof(std::int32_t), "picked");
    auto partials_buf = device->new_shared_buffer(
        kHeads * kChunks * MACINFER_MISTRAL5_SPLIT_STRIDE * sizeof(float), "partials");
    auto ref_out = device->new_shared_buffer(kHeads * kDim * sizeof(float), "ref_out");
    auto split_out = device->new_shared_buffer(kHeads * kDim * sizeof(float), "split_out");
    ASSERT_TRUE(q_buf && k_buf && v_buf && pick_buf && partials_buf && ref_out && split_out);
    for (MTL::Buffer* b : {q_buf->get(), k_buf->get(), v_buf->get(), pick_buf->get(),
                           partials_buf->get(), ref_out->get(), split_out->get()}) {
        residency->add(b);
    }
    residency->commit();
    queue->add_residency_set(*residency);

    auto* q_ptr = static_cast<float*>((*q_buf)->contents());
    for (std::size_t i = 0; i < kHeads * kDim; ++i) {
        q_ptr[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.5f;
    }
    auto to_bf16 = [](float v) {
        return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16);
    };
    auto* k_ptr = static_cast<std::uint16_t*>((*k_buf)->contents());
    auto* v_ptr = static_cast<std::uint16_t*>((*v_buf)->contents());
    for (std::size_t i = 0; i < kTotalPos * kDim; ++i) {
        k_ptr[i] = to_bf16(std::cos(static_cast<float>(i) * 0.017f) * 0.4f);
        v_ptr[i] = to_bf16(std::sin(static_cast<float>(i) * 0.029f) * 0.6f);
    }
    auto* pick_ptr = static_cast<std::int32_t*>((*pick_buf)->contents());
    for (std::uint32_t i = 0; i < kCount; ++i) {
        pick_ptr[i] = static_cast<std::int32_t>((i * 4) / 3);
    }

    for (const std::uint32_t use_picked : {0u, 1u}) {
        params->reset();
        auto list = queue->begin("split_mqa_test");
        ASSERT_TRUE(list) << list.error().describe();
        auto* enc = list->compute();

        const kernels::Mistral5AttnParams ap{
            .heads = kHeads,
            .head_dim = kDim,
            .count = kCount,
            .scale = scale,
            .use_picked = use_picked,
            .pad = 0,
        };
        metal::dispatch(enc, table->get(), *p_ref,
                        {(*q_buf)->gpuAddress(), (*k_buf)->gpuAddress(), (*v_buf)->gpuAddress(),
                         (*pick_buf)->gpuAddress(), (*ref_out)->gpuAddress(), *params->push(ap)},
                        kHeads, 256);
        metal::barrier(enc);

        const kernels::Mistral5AttnSplitParams sp{
            .heads = kHeads,
            .count = kCount,
            .chunks = kChunks,
            .chunk = kChunk,
            .scale = scale,
            .use_picked = use_picked,
        };
        metal::dispatch(
            enc, table->get(), *p_split,
            {(*q_buf)->gpuAddress(), (*k_buf)->gpuAddress(), (*v_buf)->gpuAddress(),
             (*pick_buf)->gpuAddress(), (*partials_buf)->gpuAddress(), *params->push(sp)},
            MTL::Size::Make(kHeads / MACINFER_MISTRAL5_SPLIT_HEAD_GROUP, kChunks, 1), 256);
        metal::barrier(enc);

        const kernels::Mistral5AttnMergeParams mp{
            .heads = kHeads,
            .chunks = kChunks,
        };
        metal::dispatch(
            enc, table->get(), *p_merge,
            {(*partials_buf)->gpuAddress(), (*split_out)->gpuAddress(), *params->push(mp)}, kHeads,
            32);

        const std::uint64_t val = queue->submit(*list);
        ASSERT_TRUE(queue->wait(val, std::chrono::seconds{5}));

        const std::span<const float> ref_span(static_cast<const float*>((*ref_out)->contents()),
                                              kHeads * kDim);
        const std::span<const float> split_span(static_cast<const float*>((*split_out)->contents()),
                                                kHeads * kDim);
        EXPECT_LT(mtest::max_abs_diff(split_span, ref_span), 1e-5f) << "use_picked=" << use_picked;
    }
}

} // namespace
} // namespace macinfer::mistral5
