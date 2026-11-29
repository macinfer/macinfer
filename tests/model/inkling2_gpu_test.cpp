// Tests for the Inkling-2-Mini GPU runner (milestone 10) on the small model of
// tools/fixtures/make_inkling2_fixtures.py, from its repack: a 20-token prompt, then 5
// decode steps, one token per pass. The GPU must match the CPU reference (model.hpp) with
// the GPU's bfloat16 KV cache (ADR-080). A cache that holds only a few experts must give the
// same bits as the defaults. So must a cache that gives blocks back to macOS while it
// decodes or reads a prompt pass, the encoding without the gate, and two stores of experts
// instead of one. A
// restored copy of the state must give the same bits as a straight run.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <vector>

#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "generate/prefix_state.hpp"
#include "generate/state_slots.hpp"
#include "metal/device.hpp"
#include "model/inkling2/gpu_runner.hpp"
#include "model/inkling2/model.hpp"
#include "model/inkling2/weights.hpp"
#include "model/inkling2_fixture.hpp"
#include "model/inkling2_small_model.hpp"
#include "test_support.hpp"

namespace macinfer::inkling2 {
namespace {

constexpr std::size_t kPrompt = 20;

// The GPU sums in other orders than the CPU, and its norms sum in float32 where the CPU
// sums in double. Over the 16 layer runs of the small model that noise grows, as it does in
// the reference itself (inkling2_model_test.cpp: 1.15e-4 in the logits).
constexpr float kTolerance = 1.5e-4f;
// The GPU keeps its KV caches in bfloat16 (ADR-080), and the CPU reference that it must match
// rounds its cache in the same way. A key that the GPU and the CPU compute 1e-7 apart can
// still round to two neighboring bfloat16 values, 2^-8 apart. The small model has random
// weights, and its routers sit near ties, so such a step can change an expert choice. Measured
// on 2026-11-29 on the M5 Pro: 8.4e-3 in decode and 3.0e-3 in a float pass. The rounding
// alone moves the CPU reference by 0.87 on this model, so the GPU is about 100 times closer.
constexpr float kBf16CacheTolerance = 2e-2f;

// The CPU reference of the small model with the GPU's cache format.
Inkling2Config bf16_cache(Inkling2Config config) {
    config.bf16_kv_cache = true;
    return config;
}

class Inkling2Gpu : public ::testing::Test {
protected:
    void SetUp() override {
        std::filesystem::copy_file(test::fixture("inkling2/small_model.safetensors"),
                                   model_ / "model.safetensors");
        auto checkpoint = Checkpoint::open(model_.path());
        ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
        auto stats = experts::repack(*checkpoint, repack_spec(config_), repack_.path());
        ASSERT_TRUE(stats) << stats.error().describe();
        tokens_ = test::Inkling2Fixture("small_run").ints("tokens");
    }

    // The logits of every token, one token per pass.
    std::vector<float> run_gpu(const GpuRunnerOptions& options) {
        auto runner = GpuRunner::create(config_, repack_.path(), options);
        if (!runner) {
            ADD_FAILURE() << runner.error().describe();
            return {};
        }
        const auto vocab = static_cast<std::size_t>(config_.unpadded_vocab_size);
        std::vector<float> logits(tokens_.size() * vocab);
        for (std::size_t t = 0; t < tokens_.size(); ++t) {
            auto done = (*runner)->forward(tokens_[t], std::span(logits).subspan(t * vocab, vocab));
            if (!done) {
                ADD_FAILURE() << "token " << t << ": " << done.error().describe();
                return {};
            }
        }
        EXPECT_EQ((*runner)->position(), static_cast<std::int64_t>(tokens_.size()));
        return logits;
    }

    static GpuRunnerOptions small_options() {
        GpuRunnerOptions options;
        options.max_context = 64;
        options.expert_cache_bytes = std::uint64_t{4} << 20; // every expert of the small model
        options.warm_up = false;
        return options;
    }

    test::TempDir model_;
    test::TempDir repack_;
    Inkling2Config config_ = test::small_inkling2_config();
    std::vector<std::int32_t> tokens_;
};

TEST_F(Inkling2Gpu, MatchesTheCpuReferenceAndTransformers) {
    const auto gpu = run_gpu(small_options());
    ASSERT_FALSE(gpu.empty());
    const auto vocab = static_cast<std::size_t>(config_.unpadded_vocab_size);

    // The CPU reference on the same tokens: the prompt in one pass, then one pass per token.
    test::SmallInkling2 small;
    std::vector<const LayerWeights*> layers;
    for (const auto& store : small.layers) {
        layers.push_back(&store.weights());
    }
    const Inkling2Config cpu_config = bf16_cache(small.config);
    Model model(cpu_config, small.model->weights(), layers);
    std::vector<float> cpu;
    for (std::size_t first = 0; first < tokens_.size();) {
        const std::size_t count = first == 0 ? kPrompt : 1;
        const auto pass = model.forward(std::span(tokens_).subspan(first, count));
        cpu.insert(cpu.end(), pass.begin(), pass.end());
        first += count;
    }
    ASSERT_EQ(cpu.size(), gpu.size());
    const float cpu_error = test::max_row_error(gpu, cpu, vocab);
    std::cout << std::format("GPU against the CPU reference: largest row error {:.2e}\n",
                             cpu_error);
    EXPECT_LE(cpu_error, kBf16CacheTolerance);

    // transformers ran the small model in float32, so its cache kept float32. The CPU reference
    // with a float32 cache matches it (inkling2_model_test.cpp). The GPU must be much closer to
    // the bfloat16 reference than the format moves the reference, so it rounds the same values.
    Model f32_model(small.config, small.model->weights(), layers);
    std::vector<float> f32;
    for (std::size_t first = 0; first < tokens_.size();) {
        const std::size_t count = first == 0 ? kPrompt : 1;
        const auto pass = f32_model.forward(std::span(tokens_).subspan(first, count));
        f32.insert(f32.end(), pass.begin(), pass.end());
        first += count;
    }
    const float format_error = test::max_row_error(cpu, f32, vocab);
    std::cout << std::format(
        "bfloat16 against float32 cache on the CPU: largest row error {:.2e}\n", format_error);
    EXPECT_LE(10.0f * cpu_error, format_error);

    // The float32 CPU reference against the reference values of transformers.
    const test::Inkling2Fixture run("small_run");
    std::vector<float> reference;
    for (int step = 0; step <= 5; ++step) {
        const auto logits = run.floats(std::format("s{}.logits", step));
        reference.insert(reference.end(), logits.begin(), logits.end());
    }
    ASSERT_EQ(reference.size(), f32.size());
    EXPECT_LE(test::max_row_error(f32, reference, vocab), kTolerance);
}

// A cache of 8 slots, the fewest that the cache policy takes for 8 layers, holds at most 8
// of the 64 experts. So most experts load again and land in other slots. An expert's bytes
// do not depend on its slot, so the logits are the same.
TEST_F(Inkling2Gpu, ASmallCacheAndNoGateGiveTheSameBits) {
    const auto expected = run_gpu(small_options());
    ASSERT_FALSE(expected.empty());
    auto small_cache = small_options();
    small_cache.expert_cache_bytes = 8 * 32 * 1024; // eight slots of the MXFP8 record size
    EXPECT_EQ(run_gpu(small_cache), expected) << "a cache of 8 slots";
    auto no_gate = small_options();
    no_gate.encode_ahead = false;
    EXPECT_EQ(run_gpu(no_gate), expected) << "encoding after each hand-off";
}

// In the small model, layers 0 to 5 have NVFP4 records of 16 KiB. Layers 6 and 7 have MXFP8
// records of 32 KiB (ADR-076). With two stores, each gets slots of its own record size. A budget of
// 20 slots of 32 KiB then holds 24 + 8 slots instead of 20: half of each format's experts. An
// expert's bytes do not depend on its store, so the logits are the same bits as with one store.
TEST_F(Inkling2Gpu, TwoSlotSizesHoldMoreExpertsAndGiveTheSameBits) {
    auto one = small_options();
    one.expert_cache_bytes = 20 * 32 * 1024;
    one.two_slot_sizes = false;
    auto two = one;
    two.two_slot_sizes = true;
    {
        auto runner = GpuRunner::create(config_, repack_.path(), one);
        ASSERT_TRUE(runner) << runner.error().describe();
        ASSERT_EQ((*runner)->store_count(), 1U);
        EXPECT_EQ((*runner)->expert_slots(), 20U);
    }
    {
        auto runner = GpuRunner::create(config_, repack_.path(), two);
        ASSERT_TRUE(runner) << runner.error().describe();
        ASSERT_EQ((*runner)->store_count(), 2U);
        EXPECT_EQ((*runner)->store(0).pool().slot_size(), 16U * 1024);
        EXPECT_EQ((*runner)->store(0).pool().num_slots(), 24U);
        EXPECT_EQ((*runner)->store(0).index().layers.size(), 6U);
        EXPECT_EQ((*runner)->store(1).pool().slot_size(), 32U * 1024);
        EXPECT_EQ((*runner)->store(1).pool().num_slots(), 8U);
        EXPECT_EQ((*runner)->store(1).index().layers.size(), 2U);
        EXPECT_EQ((*runner)->expert_slots(), 32U);
        EXPECT_EQ((*runner)->expert_cache_bytes(), std::uint64_t{20} * 32 * 1024);
    }
    const auto expected = run_gpu(one);
    ASSERT_FALSE(expected.empty());
    EXPECT_EQ(run_gpu(two), expected);
}

// The automatic expert cache leaves free the RAM that the caller keeps next to the model:
// copies of the rolling state and other bytes (GpuRunnerOptions, ADR-077). Here the caller
// keeps so much that 20 slots stay, and a caller that keeps the whole working set gets an
// error. A store takes its whole budget. So the test never asks for the full automatic cache
// of this small model, which takes gigabytes of slots.
TEST_F(Inkling2Gpu, AutomaticCacheLeavesTheCallersRam) {
    auto options = small_options();
    options.two_slot_sizes = false;
    auto sized = GpuRunner::create(config_, repack_.path(), options);
    ASSERT_TRUE(sized) << sized.error().describe();
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device) << device.error().describe();
    const std::uint64_t set = device->info().recommended_max_working_set;
    const std::uint64_t used =
        (*sized)->fixed_bytes() + (*sized)->state_bytes() + kWorkingSetMargin;
    const std::uint64_t slot = 32 * 1024; // the MXFP8 record size of the small model
    const std::uint64_t rolling = (*sized)->rolling_bytes();
    ASSERT_GT(set, used + 2 * rolling + 20 * slot);

    options.expert_cache_bytes = 0;
    options.rolling_copies = 2;
    options.host_bytes = set - used - 2 * rolling - 20 * slot;
    auto left = GpuRunner::create(config_, repack_.path(), options);
    ASSERT_TRUE(left) << left.error().describe();
    EXPECT_EQ((*left)->expert_slots(), 20U);
    EXPECT_EQ((*left)->expert_cache_bytes(), 20 * slot);

    options.host_bytes = set;
    auto none = GpuRunner::create(config_, repack_.path(), options);
    ASSERT_FALSE(none);
    EXPECT_EQ(none.error().code, ErrorCode::OutOfMemory);
}

// A budget too small to give each store two steps' experts and the guesses (6 slots here)
// opens one store. So does a repack in a read-only folder without the indexes of the formats.
TEST_F(Inkling2Gpu, OneStoreWhenTwoDoNotFit) {
    // First the read-only folder: no runner wrote the indexes into this repack yet.
    using std::filesystem::perm_options;
    using std::filesystem::perms;
    std::filesystem::permissions(repack_.path(), perms::owner_write, perm_options::remove);
    auto read_only = GpuRunner::create(config_, repack_.path(), small_options());
    std::filesystem::permissions(repack_.path(), perms::owner_write, perm_options::add);
    ASSERT_TRUE(read_only) << read_only.error().describe();
    EXPECT_EQ((*read_only)->store_count(), 1U);
    EXPECT_FALSE(std::filesystem::exists(repack_ / "nvfp4"));

    auto small = small_options();
    small.expert_cache_bytes = 12 * 32 * 1024; // the MXFP8 part holds 4 slots
    auto runner = GpuRunner::create(config_, repack_.path(), small);
    ASSERT_TRUE(runner) << runner.error().describe();
    EXPECT_EQ((*runner)->store_count(), 1U);
    EXPECT_EQ((*runner)->expert_slots(), 12U);
}

// With two stores, the store whose slots hold the larger share of its experts gives a block
// back first. RAM counts as short at every token, so both stores shrink to their last two
// blocks. The logits stay the same bits as with fixed stores.
TEST_F(Inkling2Gpu, BothStoresShrink) {
    auto fixed = small_options();
    fixed.expert_cache_bytes = 64 * 32 * 1024;
    fixed.cache_block_bytes = 4 * 32 * 1024;
    fixed.shrink_cache = false;
    fixed.prompt_pass_tokens = 1;
    const auto expected = run_gpu(fixed);
    ASSERT_FALSE(expected.empty());

    auto shrinking = fixed;
    shrinking.shrink_cache = true;
    shrinking.memory_watch = {
        .window = 1, .launch_share = -1.0, .min_swapin_bytes = 0, .settle = 0};
    auto runner = GpuRunner::create(config_, repack_.path(), shrinking);
    ASSERT_TRUE(runner) << runner.error().describe();
    ASSERT_EQ((*runner)->store_count(), 2U);
    const auto vocab = static_cast<std::size_t>(config_.unpadded_vocab_size);
    std::vector<float> logits(tokens_.size() * vocab);
    for (std::size_t t = 0; t < tokens_.size(); ++t) {
        auto done = (*runner)->forward(tokens_[t], std::span(logits).subspan(t * vocab, vocab));
        ASSERT_TRUE(done) << "token " << t << ": " << done.error().describe();
    }
    EXPECT_EQ(logits, expected);
    std::uint64_t freed = 0;
    for (const CacheShrink& shrink : (*runner)->take_cache_shrinks()) {
        freed += shrink.bytes;
    }
    for (std::size_t i = 0; i < 2; ++i) {
        const auto& pool = (*runner)->store(i).pool();
        EXPECT_GT((*runner)->store(i).stats().shrinks, 0U) << "store " << i;
        // Two blocks stay, and less than a third.
        EXPECT_GE(pool.live_slots(), 2 * pool.slots_per_buffer()) << "store " << i;
        EXPECT_LT(pool.live_slots(), 3 * pool.slots_per_buffer()) << "store " << i;
    }
    EXPECT_EQ((*runner)->expert_cache_bytes() + freed, (*runner)->expert_slot_bytes());
}

// The test makes RAM count as short at every token, so the cache gives a block back to macOS
// after each one. The cache of 64 slots is 8 blocks of 8 slots. It keeps 2 blocks, so it shrinks 6
// times. The experts of the blocks that went back load again into other slots, so the logits are
// the same as with a fixed cache.
TEST_F(Inkling2Gpu, ShrinkingTheCacheKeepsEveryToken) {
    auto fixed = small_options();
    fixed.expert_cache_bytes = 64 * 32 * 1024;
    fixed.two_slot_sizes = false; // BothStoresShrink tests two stores
    fixed.cache_block_bytes = 8 * 32 * 1024;
    fixed.shrink_cache = false;
    // No prompt passes. With them, a block holds the buffers of a whole pass.
    fixed.prompt_pass_tokens = 1;
    const auto expected = run_gpu(fixed);
    ASSERT_FALSE(expected.empty());

    auto shrinking = fixed;
    shrinking.shrink_cache = true;
    // Every window of one token counts as short of RAM.
    shrinking.memory_watch = {
        .window = 1, .launch_share = -1.0, .min_swapin_bytes = 0, .settle = 0};
    auto runner = GpuRunner::create(config_, repack_.path(), shrinking);
    ASSERT_TRUE(runner) << runner.error().describe();
    EXPECT_EQ((*runner)->expert_cache_bytes(), std::uint64_t{64} * 32 * 1024);
    const auto vocab = static_cast<std::size_t>(config_.unpadded_vocab_size);
    std::vector<float> logits(tokens_.size() * vocab);
    for (std::size_t t = 0; t < tokens_.size(); ++t) {
        auto done = (*runner)->forward(tokens_[t], std::span(logits).subspan(t * vocab, vocab));
        ASSERT_TRUE(done) << "token " << t << ": " << done.error().describe();
    }
    const auto shrinks = (*runner)->take_cache_shrinks();
    ASSERT_EQ(shrinks.size(), 6U);
    EXPECT_EQ(shrinks.front().bytes, std::uint64_t{8} * 32 * 1024);
    EXPECT_EQ(shrinks.front().position, 1);
    EXPECT_EQ(shrinks.back().cache_bytes, std::uint64_t{16} * 32 * 1024);
    EXPECT_EQ((*runner)->expert_cache_bytes(), std::uint64_t{16} * 32 * 1024);
    EXPECT_TRUE((*runner)->take_cache_shrinks().empty()) << "taken once";
    EXPECT_EQ(logits, expected);
}

// Prefetch reads guessed experts early, but the real router always picks the experts. So
// the logits are the same bits with and without it. A cache of 16 slots holds a quarter of
// the experts, so guesses land, miss and get evicted.
TEST_F(Inkling2Gpu, PrefetchGivesTheSameBits) {
    auto without = small_options();
    without.expert_cache_bytes = 16 * 32 * 1024;
    without.prefetch = false;
    const auto expected = run_gpu(without);
    ASSERT_FALSE(expected.empty());

    auto with = without;
    with.prefetch = true;
    with.prefetch_guesses = 2;
    auto runner = GpuRunner::create(config_, repack_.path(), with);
    ASSERT_TRUE(runner) << runner.error().describe();
    const auto vocab = static_cast<std::size_t>(config_.unpadded_vocab_size);
    std::vector<float> logits(tokens_.size() * vocab);
    for (std::size_t t = 0; t < tokens_.size(); ++t) {
        auto done = (*runner)->forward(tokens_[t], std::span(logits).subspan(t * vocab, vocab));
        ASSERT_TRUE(done) << "token " << t << ": " << done.error().describe();
    }
    EXPECT_EQ(logits, expected);
    const auto stats = (*runner)->prefetch_stats();
    ASSERT_TRUE(stats);
    // 25 tokens, 15 of their 16 runs have a guess of 2 experts.
    EXPECT_EQ(stats->guesses, 25U * 15 * 2);
    EXPECT_GT(stats->correct, 0U);
    EXPECT_GT((*runner)->expert_stats().prefetches, 0U);
    std::cout << std::format("recall of the guesses: {:.0f}%\n", 100.0 * stats->recall());
}

// The steps of a run of prompt passes: 20 tokens in one pass, 5 decode steps, then 25 more
// tokens in a second pass. The second pass reads the first pass's keys from the cache, and
// its window layers wrap their ring of 6 rows. The tokens are the fixture's tokens twice.
class Inkling2Prompt : public Inkling2Gpu {
protected:
    static constexpr std::array<std::size_t, 7> kSteps{20, 1, 1, 1, 1, 1, 25};

    std::vector<std::int32_t> sequence() const {
        std::vector<std::int32_t> all(tokens_);
        all.insert(all.end(), tokens_.begin(), tokens_.end());
        return all;
    }

    // The logits of each step's last token: [steps][vocab].
    std::vector<float> cpu_steps() const {
        test::SmallInkling2 small;
        std::vector<const LayerWeights*> layers;
        for (const auto& store : small.layers) {
            layers.push_back(&store.weights());
        }
        const Inkling2Config cpu_config = bf16_cache(small.config);
        Model model(cpu_config, small.model->weights(), layers);
        const auto all = sequence();
        const auto vocab = static_cast<std::size_t>(config_.unpadded_vocab_size);
        std::vector<float> out;
        std::size_t first = 0;
        for (const std::size_t count : kSteps) {
            const auto logits = model.forward(std::span(all).subspan(first, count));
            out.insert(out.end(), logits.end() - static_cast<std::ptrdiff_t>(vocab), logits.end());
            first += count;
        }
        return out;
    }

    // inspect, if given, looks at the runner after the steps.
    std::vector<float> gpu_steps(const GpuRunnerOptions& options, PromptProfile* profile = nullptr,
                                 const std::function<void(GpuRunner&)>& inspect = {}) {
        auto runner = GpuRunner::create(config_, repack_.path(), options);
        if (!runner) {
            ADD_FAILURE() << runner.error().describe();
            return {};
        }
        const auto all = sequence();
        const auto vocab = static_cast<std::size_t>(config_.unpadded_vocab_size);
        std::vector<float> out(kSteps.size() * vocab);
        std::size_t first = 0;
        for (std::size_t s = 0; s < kSteps.size(); ++s) {
            auto done = (*runner)->prompt(std::span(all).subspan(first, kSteps[s]),
                                          std::span(out).subspan(s * vocab, vocab));
            if (!done) {
                ADD_FAILURE() << "step " << s << ": " << done.error().describe();
                return {};
            }
            first += kSteps[s];
        }
        if (profile != nullptr) {
            *profile = (*runner)->prompt_profile();
        }
        if (inspect) {
            inspect(**runner);
        }
        return out;
    }
};

// With float inputs for every product, a pass computes the values of decode: it must match
// the CPU reference with the bfloat16 cache as closely as decode does, before and after the
// decode steps.
TEST_F(Inkling2Prompt, FloatPassesMatchTheCpuReference) {
    auto options = small_options();
    options.prompt_float_inputs = true;
    PromptProfile profile;
    const auto gpu = gpu_steps(options, &profile);
    ASSERT_FALSE(gpu.empty());
    EXPECT_EQ(profile.passes, 2U);
    EXPECT_EQ(profile.tokens, 45U);
    const auto cpu = cpu_steps();
    const auto vocab = static_cast<std::size_t>(config_.unpadded_vocab_size);
    for (std::size_t s = 0; s < kSteps.size(); ++s) {
        const auto g = std::span(gpu).subspan(s * vocab, vocab);
        const auto c = std::span(cpu).subspan(s * vocab, vocab);
        const float error = test::max_row_error(g, c, vocab);
        std::cout << std::format("step {} ({} tokens): largest row error {:.2e}\n", s, kSteps[s],
                                 error);
        EXPECT_LE(error, kBf16CacheTolerance) << "step " << s;
    }
}

// The default passes take half inputs for the large products. In this small model of random
// weights, that tips routers at near ties, so the logits can differ much from the reference
// (ADR-074). The passes must still run, and every logit must be finite.
TEST_F(Inkling2Prompt, HalfPassesRun) {
    PromptProfile profile;
    const auto gpu = gpu_steps(small_options(), &profile);
    ASSERT_FALSE(gpu.empty());
    EXPECT_EQ(profile.passes, 2U);
    EXPECT_TRUE(std::ranges::all_of(gpu, [](float v) { return std::isfinite(v); }));
    const auto cpu = cpu_steps();
    std::cout << std::format(
        "half inputs: largest row error {:.2e}\n",
        test::max_row_error(gpu, cpu, static_cast<std::size_t>(config_.unpadded_vocab_size)));
}

// A cache of 24 slots and the smallest experts' scratch split each hand-off into chunks,
// and half of the cache still holds a pass's buffers. The chunks add in expert order, so the logits
// are the same bits as with one chunk, with half inputs and with float inputs.
TEST_F(Inkling2Prompt, ChunksGiveTheSameBits) {
    for (const bool floats : {false, true}) {
        auto one = small_options();
        one.prompt_float_inputs = floats;
        const auto expected = gpu_steps(one);
        ASSERT_FALSE(expected.empty());
        auto many = one;
        many.expert_cache_bytes = 24 * 32 * 1024;
        many.two_slot_sizes = false; // half of the one store holds a pass's buffers
        many.prompt_expert_rows = 4;
        PromptProfile profile;
        const auto got = gpu_steps(many, &profile);
        EXPECT_EQ(profile.tokens, 45U) << "every pass fits half of the cache";
        EXPECT_EQ(got, expected) << "float inputs " << floats;
    }
}

// A pass borrows its buffers from the NVFP4 store, and the hand-offs chunk each layer's experts
// by the free slots of that layer's store (ADR-076). Chunks add in expert order, so two stores
// give the same bits as one, with half inputs and with float inputs.
TEST_F(Inkling2Prompt, TwoSlotSizesGiveTheSameBits) {
    for (const bool floats : {false, true}) {
        auto one = small_options();
        one.expert_cache_bytes = 48 * 32 * 1024;
        one.prompt_float_inputs = floats;
        one.two_slot_sizes = false;
        const auto expected = gpu_steps(one);
        ASSERT_FALSE(expected.empty());
        auto two = one;
        two.two_slot_sizes = true;
        PromptProfile profile;
        const auto got = gpu_steps(two, &profile);
        EXPECT_EQ(profile.tokens, 45U) << "every pass fits half of the NVFP4 store";
        EXPECT_EQ(got, expected) << "float inputs " << floats;
    }
}

// RAM counts as short after every layer run, so the cache gives blocks back to macOS in the
// middle of the first prompt pass (ADR-078). The cache of 64 slots is 8 blocks of 8 slots, and
// a pass of up to 8 tokens borrows its buffers from one block. During a pass, the cache keeps
// its 2 blocks of experts and the lent slots, so it shrinks to 3 blocks in the passes and to 2
// blocks in the decode steps. The passes do not get shorter, and the chunks add in expert
// order. So the logits are the same bits as with a fixed cache.
TEST_F(Inkling2Prompt, ShrinkingDuringAPassKeepsEveryToken) {
    constexpr std::uint64_t kSlot = 32 * 1024;
    auto fixed = small_options();
    fixed.expert_cache_bytes = 64 * kSlot;
    fixed.two_slot_sizes = false; // BothStoresShrink tests two stores
    fixed.cache_block_bytes = 8 * kSlot;
    fixed.shrink_cache = false;
    fixed.prompt_pass_tokens = 8;
    PromptProfile fixed_profile;
    const auto expected = gpu_steps(fixed, &fixed_profile);
    ASSERT_FALSE(expected.empty());
    // 20 tokens in passes of 8, 8 and 4, then 25 tokens in passes of 8, 8 and 8, and one
    // token alone.
    EXPECT_EQ(fixed_profile.passes, 6U);
    EXPECT_EQ(fixed_profile.tokens, 44U);

    auto shrinking = fixed;
    shrinking.shrink_cache = true;
    // Every window of one token or layer run counts as short of RAM.
    shrinking.memory_watch = {
        .window = 1, .launch_share = -1.0, .min_swapin_bytes = 0, .settle = 0};
    PromptProfile profile;
    std::vector<CacheShrink> shrinks;
    const auto got = gpu_steps(shrinking, &profile,
                               [&](GpuRunner& runner) { shrinks = runner.take_cache_shrinks(); });
    ASSERT_FALSE(got.empty());
    EXPECT_EQ(profile.passes, fixed_profile.passes);
    EXPECT_EQ(profile.tokens, fixed_profile.tokens);
    ASSERT_EQ(shrinks.size(), 6U);
    EXPECT_TRUE(shrinks.front().prompt);
    EXPECT_EQ(shrinks.front().position, 0) << "in the first pass";
    EXPECT_EQ(shrinks.front().bytes, 8 * kSlot);
    const auto in_passes = std::ranges::count_if(shrinks, &CacheShrink::prompt);
    EXPECT_EQ(in_passes, 5);
    EXPECT_EQ(shrinks[4].cache_bytes, 24 * kSlot) << "2 blocks of experts and the loan's block";
    EXPECT_FALSE(shrinks.back().prompt);
    EXPECT_EQ(shrinks.back().position, 21) << "after the first decode step";
    EXPECT_EQ(shrinks.back().cache_bytes, 16 * kSlot);
    EXPECT_GE(profile.launch_seconds, 0.0);
    EXPECT_EQ(got, expected);
}

// The same with two stores (ADR-076). A pass borrows from store 0, and both stores give blocks
// back in the middle of the first pass. The logits keep their bits.
TEST_F(Inkling2Prompt, BothStoresShrinkDuringAPass) {
    auto fixed = small_options();
    fixed.expert_cache_bytes = 64 * 32 * 1024;
    fixed.cache_block_bytes = 4 * 32 * 1024;
    fixed.shrink_cache = false;
    fixed.prompt_pass_tokens = 8;
    PromptProfile fixed_profile;
    const auto expected = gpu_steps(fixed, &fixed_profile);
    ASSERT_FALSE(expected.empty());

    auto shrinking = fixed;
    shrinking.shrink_cache = true;
    shrinking.memory_watch = {
        .window = 1, .launch_share = -1.0, .min_swapin_bytes = 0, .settle = 0};
    PromptProfile profile;
    std::size_t stores = 0;
    std::array<std::uint64_t, 2> store_shrinks{};
    std::vector<CacheShrink> shrinks;
    const auto got = gpu_steps(shrinking, &profile, [&](GpuRunner& runner) {
        stores = runner.store_count();
        for (std::size_t i = 0; i < std::min<std::size_t>(stores, 2); ++i) {
            store_shrinks[i] = runner.store(i).stats().shrinks;
        }
        shrinks = runner.take_cache_shrinks();
    });
    ASSERT_FALSE(got.empty());
    ASSERT_EQ(stores, 2U);
    EXPECT_EQ(profile.passes, fixed_profile.passes);
    EXPECT_EQ(profile.tokens, fixed_profile.tokens);
    EXPECT_GT(store_shrinks[0], 0U);
    EXPECT_GT(store_shrinks[1], 0U);
    ASSERT_FALSE(shrinks.empty());
    EXPECT_TRUE(shrinks.front().prompt);
    EXPECT_EQ(shrinks.front().position, 0) << "in the first pass";
    EXPECT_EQ(got, expected);
}

// A prompt of 8 tokens, a reset, and the same prompt again give the same logits: token by
// token, and in a prompt pass.
TEST_F(Inkling2Gpu, ResetStartsANewSequence) {
    for (const int pass_tokens : {1, 2048}) {
        auto options = small_options();
        options.prompt_pass_tokens = pass_tokens;
        auto runner = GpuRunner::create(config_, repack_.path(), options);
        ASSERT_TRUE(runner) << runner.error().describe();
        const auto vocab = static_cast<std::size_t>(config_.unpadded_vocab_size);
        std::vector<float> first(vocab);
        std::vector<float> again(vocab);
        ASSERT_TRUE((*runner)->prompt(std::span(tokens_).first(8), first));
        (*runner)->reset();
        EXPECT_EQ((*runner)->position(), 0);
        ASSERT_TRUE((*runner)->prompt(std::span(tokens_).first(8), again));
        EXPECT_EQ(again, first) << "passes of " << pass_tokens;
        EXPECT_EQ((*runner)->profile().tokens, pass_tokens == 1 ? 16U : 0U);
        EXPECT_EQ((*runner)->prompt_profile().tokens, pass_tokens == 1 ? 0U : 16U);
    }
}

std::vector<std::int32_t> random_ids(std::size_t count, unsigned seed, std::int32_t vocab) {
    std::mt19937 random(seed);
    std::uniform_int_distribution<std::int32_t> id(0, vocab - 1);
    std::vector<std::int32_t> ids(count);
    for (auto& value : ids) {
        value = id(random);
    }
    return ids;
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
    return std::ranges::equal(std::as_bytes(a), std::as_bytes(b));
}

// The rolling state brings a runner back to a position (gpu_runner.hpp). Runner A reads
// T[0:c], then T[c:c + tail], then decodes 4 tokens. Runner B does the same with a detour. It
// reads T[0:c] and saves its rolling state. It reads 24 other tokens and restores the state.
// It fills every global row from c on with NaN. Then it reads T[c:c + tail] and decodes the
// same 4 tokens. The 24 tokens wrap the window ring of 6 rows four times, and they change
// every convolution state. So the test finds any part of the state that the copy misses. B
// must give A's bits: every logit and the entries.
//
// The positions c cover the start, the ring's end and the middle of the ring. The tails cover
// a piece that goes token by token and a pass. The heads of the small model have 16 values, so
// its passes use inkling2_attention_pass, which reads no row after the position. So a NaN
// there shows a read that must not happen. The tiled attention of the real model reads such
// rows with a weight of 0. So the real-weight test fills them with finite values
// (inkling2_real_gpu_test.cpp).
TEST_F(Inkling2Gpu, RestoredStateGivesTheSameBits) {
    const auto options = small_options();
    auto a = GpuRunner::create(config_, repack_.path(), options);
    auto b = GpuRunner::create(config_, repack_.path(), options);
    ASSERT_TRUE(a && b);
    const auto vocab = static_cast<std::int32_t>(config_.unpadded_vocab_size);
    const auto t = random_ids(48, 7, vocab);
    const auto other = random_ids(24, 8, vocab);
    std::vector<float> logits_a(static_cast<std::size_t>(vocab));
    std::vector<float> logits_b(logits_a.size());
    const std::vector<float> nan_floats((*b)->entry_bytes(0, 64) / 4,
                                        std::numeric_limits<float>::quiet_NaN());
    const auto nan = std::as_bytes(std::span(nan_floats));
    int cases = 0;
    for (const std::int64_t c : {1, 4, 5, 6, 7, 11, 12, 13, 31}) {
        for (const std::int64_t tail : {1, 3, 9}) {
            SCOPED_TRACE(std::format("c {}, tail {}", c, tail));
            const auto head = std::span(t).first(static_cast<std::size_t>(c));
            const auto rest =
                std::span(t).subspan(static_cast<std::size_t>(c), static_cast<std::size_t>(tail));
            // The rest and 4 decode steps: the logits of each, one after the other.
            const auto finish = [&](GpuRunner& runner, std::vector<float>& out) {
                ASSERT_TRUE(runner.prompt(rest, logits_a));
                out.assign(logits_a.begin(), logits_a.end());
                for (std::size_t i = 0; i < 4; ++i) {
                    ASSERT_TRUE(runner.forward(other[i], logits_a));
                    out.insert(out.end(), logits_a.begin(), logits_a.end());
                }
            };
            (*a)->reset();
            (*b)->reset();
            std::vector<float> computed_a;
            ASSERT_TRUE((*a)->prompt(head, logits_a));
            finish(**a, computed_a);

            std::vector<float> computed_b;
            ASSERT_TRUE((*b)->prompt(head, logits_b));
            const auto saved = (*b)->save_rolling();
            EXPECT_EQ(saved.size(), (*b)->rolling_bytes());
            ASSERT_TRUE((*b)->prompt(other, logits_b));
            ASSERT_TRUE((*b)->restore_rolling(saved, c));
            ASSERT_TRUE((*b)->restore_entries(c, 64, nan.first((*b)->entry_bytes(c, 64))));
            finish(**b, computed_b);

            const auto end = c + tail + 4;
            EXPECT_EQ((*b)->position(), end);
            EXPECT_TRUE(same_bits(computed_a, computed_b)) << "logits";
            std::vector<std::byte> entries_a((*a)->entry_bytes(0, end));
            std::vector<std::byte> entries_b(entries_a.size());
            ASSERT_TRUE((*a)->save_entries(0, end, entries_a));
            ASSERT_TRUE((*b)->save_entries(0, end, entries_b));
            EXPECT_EQ(entries_a, entries_b) << "entries";
            ++cases;
        }
    }
    EXPECT_EQ(cases, 27);
}

// The sizes of the copies, and saved entries go back in place: a copy of [from, to),
// overwritten, then restored, gives the same bytes. A range outside the context or of the
// wrong size is an error.
TEST_F(Inkling2Gpu, EntriesGoBackInPlace) {
    auto runner = GpuRunner::create(config_, repack_.path(), small_options());
    ASSERT_TRUE(runner) << runner.error().describe();
    // The small model runs layers 0 and 1, layers 2 to 5 three times, then layers 6 and 7: 16
    // runs. Layers 1, 3 and 7 are global: 5 global runs. A row holds 2 heads of 16 values,
    // bfloat16 in the caches (ADR-080) and float32 in the convolution states.
    const std::uint64_t row = 2 * 16 * 2;
    const std::uint64_t states = 3 * (2 * 2 * 16 * 4 + 2 * 64 * 4); // the 4 convolution states
    EXPECT_EQ((*runner)->entry_bytes(9, 36), 27 * 5 * 2 * row);
    EXPECT_EQ((*runner)->rolling_bytes(), 11 * 6 * 2 * row + 16 * states);

    std::vector<float> logits(static_cast<std::size_t>(config_.unpadded_vocab_size));
    ASSERT_TRUE((*runner)->prompt(tokens_, logits));
    std::vector<std::byte> saved((*runner)->entry_bytes(9, 36));
    ASSERT_TRUE((*runner)->save_entries(9, 36, saved));
    const std::vector<std::byte> zeros(saved.size());
    ASSERT_TRUE((*runner)->restore_entries(9, 36, zeros));
    ASSERT_TRUE((*runner)->restore_entries(9, 36, saved));
    std::vector<std::byte> again(saved.size());
    ASSERT_TRUE((*runner)->save_entries(9, 36, again));
    EXPECT_EQ(again, saved);
    EXPECT_NE(again, zeros);
    EXPECT_FALSE((*runner)->save_entries(9, 65, again)) << "past the context";
    EXPECT_FALSE((*runner)->save_entries(36, 9, again)) << "the wrong order";
    EXPECT_FALSE((*runner)->restore_entries(9, 36, std::span(zeros).first(4))) << "the wrong size";
    EXPECT_FALSE((*runner)->restore_rolling(std::span(zeros).first(4), 3)) << "the wrong size";
    EXPECT_FALSE((*runner)->restore_rolling((*runner)->save_rolling(), 65)) << "past the context";
}

// generate::PrefixState sets a conversation aside while another one runs, and brings it back
// (generate/prefix_state.hpp): from RAM, or from a slot on the SSD. That relies on two facts
// about the runner: a read writes only the rows of its own positions, and a restore of the
// rolling state writes none. Runner B serves four requests through one PrefixState. The first
// is a main conversation, and the second is another one that writes over its start. Then come
// the main one's next turn and the other one's next turn. The other conversation has 5, 13 or
// 30 tokens: shorter than the ring, shorter than the main one, or longer. Runner A serves each
// conversation alone, in the same calls. Every logit must have A's bits, for chunks of 1, 8
// or 2048 positions. In the slot mode, a conversation that leaves the model goes to the SSD.
// Also, the server restarts after the first two requests: the test makes a new PrefixState
// and fills all of runner B's global rows with NaN.
TEST_F(Inkling2Gpu, ConversationsThatComeBackGiveTheSameBits) {
    const auto options = small_options();
    auto a = GpuRunner::create(config_, repack_.path(), options);
    auto b = GpuRunner::create(config_, repack_.path(), options);
    ASSERT_TRUE(a && b);
    const auto vocab = static_cast<std::int32_t>(config_.unpadded_vocab_size);
    std::vector<float> logits_a(static_cast<std::size_t>(vocab));
    std::vector<float> logits_b(logits_a.size());

    struct Conversation {
        std::vector<std::int32_t> prompt, answer, next, next_answer;
    };
    // Runner A: the prompt, the answer token by token, the next message, its answer.
    const auto alone = [&](const Conversation& c, std::vector<float>& out) {
        (*a)->reset();
        ASSERT_TRUE((*a)->prompt(c.prompt, logits_a));
        out.assign(logits_a.begin(), logits_a.end());
        for (const std::int32_t id : c.answer) {
            ASSERT_TRUE((*a)->forward(id, logits_a));
            out.insert(out.end(), logits_a.begin(), logits_a.end());
        }
        ASSERT_TRUE((*a)->prompt(c.next, logits_a));
        out.insert(out.end(), logits_a.begin(), logits_a.end());
        for (const std::int32_t id : c.next_answer) {
            ASSERT_TRUE((*a)->forward(id, logits_a));
            out.insert(out.end(), logits_a.begin(), logits_a.end());
        }
    };

    generate::ModelState state{
        .read = [&](std::span<const std::int32_t> tokens) -> Result<std::span<const float>> {
            if (auto status = (*b)->prompt(tokens, logits_b); !status) {
                return forward_error(status);
            }
            return std::span<const float>(logits_b);
        },
        .position = [&] { return (*b)->position(); },
        .save_rolling = [&] { return (*b)->save_rolling(); },
        .restore_rolling =
            [&](std::span<const std::byte> bytes, std::int64_t position) {
                return (*b)->restore_rolling(bytes, position);
            },
        .entry_bytes = [&](std::int64_t from,
                           std::int64_t to) { return (*b)->entry_bytes(from, to); },
        .save_entries = [&](std::int64_t from, std::int64_t to,
                            std::span<std::byte> out) { return (*b)->save_entries(from, to, out); },
        .restore_entries =
            [&](std::int64_t from, std::int64_t to, std::span<const std::byte> in) {
                return (*b)->restore_entries(from, to, in);
            },
    };
    const generate::ModelStep decode =
        [&](std::span<const std::int32_t> tokens) -> Result<std::span<const float>> {
        if (auto status = (*b)->forward(tokens[0], logits_b); !status) {
            return forward_error(status);
        }
        return std::span<const float>(logits_b);
    };

    const Conversation main{random_ids(21, 11, vocab), random_ids(3, 12, vocab),
                            random_ids(6, 13, vocab), random_ids(3, 14, vocab)};
    std::vector<float> main_alone;
    alone(main, main_alone);
    const std::vector<float> nan_floats((*b)->entry_bytes(0, 64) / 4,
                                        std::numeric_limits<float>::quiet_NaN());
    int cases = 0;
    for (const bool ssd : {false, true}) {
        for (const std::size_t other_size : {5U, 13U, 30U}) {
            const Conversation other{random_ids(other_size, 15, vocab), random_ids(2, 16, vocab),
                                     random_ids(4, 17, vocab), random_ids(3, 18, vocab)};
            std::vector<float> other_alone;
            alone(other, other_alone);
            for (const std::size_t chunk : {1U, 8U, 2048U}) {
                SCOPED_TRACE(std::format("{}, other {} tokens, chunks of {}", ssd ? "SSD" : "RAM",
                                         other_size, chunk));
                (*b)->reset();
                test::TempDir folder;
                std::optional<generate::StateSlots> slots;
                const auto open_prefix = [&] {
                    if (ssd) {
                        slots.emplace(*generate::StateSlots::open(
                            {.folder = folder.path(), .max_bytes = std::uint64_t{1} << 30}));
                    }
                    // In the slot mode, no RAM: a conversation that leaves the model goes to the
                    // SSD.
                    return std::make_unique<generate::PrefixState>(
                        decode, state, [&] { (*b)->reset(); },
                        generate::PrefixState::Options{.max_checkpoints = 4,
                                                       .read_chunk = 2048,
                                                       .max_park_bytes =
                                                           ssd ? 0 : std::uint64_t{1} << 30,
                                                       .chunk = chunk,
                                                       .slots = ssd ? &*slots : nullptr});
                };
                auto prefix = open_prefix();
                // One request of a conversation: start, the rest of the prompt, the answer.
                const auto request = [&](std::span<const std::int32_t> prompt,
                                         std::span<const std::int32_t> answer,
                                         std::vector<float>& out) {
                    auto start = prefix->start(prompt);
                    EXPECT_TRUE(start);
                    auto read = prefix->read_prompt(prompt, 0, {});
                    EXPECT_TRUE(read && !read->empty());
                    out.insert(out.end(), read->begin(), read->end());
                    for (const std::int32_t id : answer) {
                        auto logits = prefix->decode(id);
                        EXPECT_TRUE(logits);
                        out.insert(out.end(), logits->begin(), logits->end());
                    }
                    return *start;
                };
                const auto next = [](const Conversation& c) {
                    std::vector<std::int32_t> out = c.prompt;
                    out.insert(out.end(), c.answer.begin(), c.answer.end());
                    out.insert(out.end(), c.next.begin(), c.next.end());
                    return out;
                };
                std::vector<float> main_b;
                std::vector<float> other_b;
                (void)request(main.prompt, main.answer, main_b);
                EXPECT_EQ(request(other.prompt, other.answer, other_b).parked, !ssd);
                if (ssd) {
                    prefix->save_all();
                    prefix.reset();
                    (*b)->reset();
                    ASSERT_TRUE((*b)->restore_entries(0, 64, std::as_bytes(std::span(nan_floats))));
                    prefix = open_prefix();
                }
                const auto back = request(next(main), main.next_answer, main_b);
                EXPECT_EQ(ssd ? back.loaded : back.swapped, true);
                EXPECT_EQ(back.reused, main.prompt.size() + main.answer.size());
                const auto other_back = request(next(other), other.next_answer, other_b);
                EXPECT_EQ(ssd ? other_back.loaded : other_back.swapped, true);
                EXPECT_TRUE(prefix->take_slot_error().empty());
                EXPECT_TRUE(same_bits(main_b, main_alone)) << "the main conversation";
                EXPECT_TRUE(same_bits(other_b, other_alone)) << "the other conversation";
                ++cases;
            }
        }
    }
    EXPECT_EQ(cases, 18);
}

} // namespace
} // namespace macinfer::inkling2
