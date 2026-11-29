// The whole DeepSeek-V4-Flash model on the GPU with streamed experts (milestone 9), against
// DeepSeek's reference code: the 304 tokens of the whole-model fixture (ADR-045), decoded
// one by one. At positions 300 to 303 the logits must meet the limits of ADR-045: a cosine
// similarity of at least 1 - 5e-2 with the reference, and the same top token unless the
// reference rates the two within 1.0. The test also prints the speed, the cache's hits and
// misses, and how close the streams stay to the reference after each layer.
//
// It needs the repack in models/deepseek-v4-flash-0731/macinfer (macinfer-repack) and
// tests/data/deepseek-v4-flash/model.safetensors; without them it is skipped. A debug build
// skips it too. The expert cache is 4 GB, so that the wired memory stays far below the
// working set while the test runs next to other programs. Two more tests check that giving
// blocks of the expert cache back to macOS (ADR-056) changes no generated token, and that
// cache-aware routing (ADR-057) misses less and keeps the top token.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/safetensors.hpp"
#include "model/deepseek_v4/gpu_runner.hpp"
#include "model/deepseek_v4_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::deepseek_v4 {
namespace {

constexpr std::size_t kFirstChecked = 300;
constexpr double kLogitsCosine = 1.0 - 5e-2; // ADR-045
constexpr float kNearTie = 1.0f;

template <class T> std::vector<T> read(const SafetensorsFile& file, const std::string& name) {
    const TensorInfo* info = file.find(name);
    if (info == nullptr) {
        throw std::runtime_error("the fixture has no tensor " + name);
    }
    auto bytes = file.read_all(*info);
    if (!bytes) {
        throw std::runtime_error(bytes.error().describe());
    }
    std::vector<T> values(bytes->size() / sizeof(T));
    std::memcpy(values.data(), bytes->data(), bytes->size());
    return values;
}

double cosine(std::span<const float> a, std::span<const float> b) {
    double dot = 0;
    double aa = 0;
    double bb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
    }
    return dot / std::sqrt(aa * bb);
}

std::size_t argmax(std::span<const float> values) {
    return static_cast<std::size_t>(std::max_element(values.begin(), values.end()) -
                                    values.begin());
}

// The logits of position t (300 to 303) against the reference with the limits of ADR-045,
// and how close the streams of every sixth layer stay.
void check_position(std::size_t t, std::span<const float> logits, const GpuRunner& runner,
                    std::span<const float> expected_logits, std::span<const float> expected_streams,
                    const DeepseekV4Config& config) {
    const auto vocab = static_cast<std::size_t>(config.vocab_size);
    const auto layers = static_cast<std::size_t>(config.num_layers);
    const std::size_t stream = static_cast<std::size_t>(config.hc_mult * config.hidden_size);
    const std::size_t pass = t - kFirstChecked;
    const auto expected = expected_logits.subspan(pass * vocab, vocab);
    const double c = cosine(logits, expected);
    const std::size_t top = argmax(expected);
    const float gap = expected[top] - expected[argmax(logits)];
    std::string depth;
    for (std::size_t layer = 0; layer < layers; layer += 6) {
        const double s = cosine(runner.layer_streams().subspan(layer * stream, stream),
                                expected_streams.subspan((pass * layers + layer) * stream, stream));
        depth += std::format(" {}:{:.1e}", layer, 1.0 - s);
    }
    std::cout << std::format("  position {}: logits cosine 1 - {:.1e}, top {} / {} (reference "
                             "gap {:.3f})\n    streams 1 - cosine after layer:{}\n",
                             t, 1.0 - c, argmax(logits), top, gap, depth);
    EXPECT_GE(c, kLogitsCosine) << "position " << t;
    EXPECT_LE(gap, kNearTie) << "position " << t;
}

TEST(DeepseekV4RealGpu, DecodeMatchesTheReference) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build";
#endif
    const auto dir = test::model_dir("deepseek-v4-flash-0731");
    const auto fixture_path = test::test_data("deepseek-v4-flash/model.safetensors");
    if (!std::filesystem::exists(dir / "macinfer" / "experts.json") ||
        !std::filesystem::exists(fixture_path) ||
        !std::filesystem::exists(MACINFER_METALLIB_PATH)) {
        GTEST_SKIP() << "needs the repack in " << dir / "macinfer" << ", " << fixture_path
                     << " and engine.metallib";
    }
    if (test::is_lfs_pointer(fixture_path)) {
        GTEST_SKIP() << fixture_path << " is a Git LFS pointer. Run git lfs pull";
    }
    auto config = DeepseekV4Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto fixture = SafetensorsFile::open(fixture_path);
    ASSERT_TRUE(fixture) << fixture.error().describe();
    const auto ids = read<std::int32_t>(*fixture, "ids");
    const auto expected_logits = read<float>(*fixture, "logits");
    const auto expected_streams = read<float>(*fixture, "streams");

    GpuRunnerOptions options;
    options.max_context = 512;
    options.expert_cache_bytes = std::uint64_t{4} << 30;
    options.keep_layer_streams = true;
    const auto load_start = std::chrono::steady_clock::now();
    auto runner = GpuRunner::create(*config, dir / "macinfer", options);
    ASSERT_TRUE(runner) << runner.error().describe();
    const auto run_start = std::chrono::steady_clock::now();
    std::cout << std::format("  fixed weights {:.2f} GB, caches and buffers {:.2f} GB, {} expert "
                             "slots, load {:.1f} s\n",
                             static_cast<double>((*runner)->fixed_bytes()) / 1e9,
                             static_cast<double>((*runner)->state_bytes()) / 1e9,
                             (*runner)->store().pool().num_slots(),
                             std::chrono::duration<double>(run_start - load_start).count());

    const auto vocab = static_cast<std::size_t>(config->vocab_size);
    std::vector<float> logits(vocab);
    std::chrono::steady_clock::time_point last_start{};
    for (std::size_t t = 0; t < ids.size(); ++t) {
        if (t + 64 == ids.size()) {
            last_start = std::chrono::steady_clock::now();
        }
        const auto status = (*runner)->forward(ids[t], logits);
        ASSERT_TRUE(status) << "token " << t << ": " << status.error().describe();
        if (t >= kFirstChecked) {
            check_position(t, logits, **runner, expected_logits, expected_streams, *config);
        }
    }
    const auto end = std::chrono::steady_clock::now();
    const auto stats = (*runner)->store().stats();
    const double last = std::chrono::duration<double>(end - last_start).count();
    std::cout << std::format(
        "  {} tokens in {:.1f} s; the last 64 at {:.2f} tokens/s\n  experts: {} hits, {} misses "
        "({:.1f}% misses), {:.1f} GB read, {:.1f} s waiting\n",
        ids.size(), std::chrono::duration<double>(end - run_start).count(), 64.0 / last, stats.hits,
        stats.misses,
        100.0 * static_cast<double>(stats.misses) / static_cast<double>(stats.hits + stats.misses),
        static_cast<double>(stats.reader.bytes) / 1e9, stats.wait_seconds);
}

// The same fixture through a prompt pass (ADR-053): the first 301 tokens in one pass, as
// DeepSeek's reference reads them, then positions 301 to 303 one by one. The pass ends at
// position 300 and must meet the same limits, and the decode after it reads the window, the
// compressors and the cache that the pass left.
TEST(DeepseekV4RealGpu, PromptPassMatchesTheReference) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build";
#endif
    const auto dir = test::model_dir("deepseek-v4-flash-0731");
    const auto fixture_path = test::test_data("deepseek-v4-flash/model.safetensors");
    if (!std::filesystem::exists(dir / "macinfer" / "experts.json") ||
        !std::filesystem::exists(fixture_path) ||
        !std::filesystem::exists(MACINFER_METALLIB_PATH)) {
        GTEST_SKIP() << "needs the repack in " << dir / "macinfer" << ", " << fixture_path
                     << " and engine.metallib";
    }
    if (test::is_lfs_pointer(fixture_path)) {
        GTEST_SKIP() << fixture_path << " is a Git LFS pointer. Run git lfs pull";
    }
    auto config = DeepseekV4Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto fixture = SafetensorsFile::open(fixture_path);
    ASSERT_TRUE(fixture) << fixture.error().describe();
    const auto ids = read<std::int32_t>(*fixture, "ids");
    const auto expected_logits = read<float>(*fixture, "logits");
    const auto expected_streams = read<float>(*fixture, "streams");
    ASSERT_GT(ids.size(), kFirstChecked + 1);

    GpuRunnerOptions options;
    options.max_context = 512;
    options.expert_cache_bytes = std::uint64_t{4} << 30;
    options.keep_layer_streams = true;
    options.prompt_pass_tokens = 512;
    auto runner = GpuRunner::create(*config, dir / "macinfer", options);
    ASSERT_TRUE(runner) << runner.error().describe();
    std::vector<float> logits(static_cast<std::size_t>(config->vocab_size));
    const auto pass_start = std::chrono::steady_clock::now();
    const auto prompt = std::span(ids).first(kFirstChecked + 1);
    const auto status = (*runner)->prompt(prompt, logits);
    ASSERT_TRUE(status) << status.error().describe();
    const double pass_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - pass_start).count();
    const auto stats = (*runner)->store().stats();
    std::cout << std::format("  a pass of {} tokens in {:.1f} s: {:.1f} GB read, {} misses\n",
                             prompt.size(), pass_s, static_cast<double>(stats.reader.bytes) / 1e9,
                             stats.misses);
    check_position(kFirstChecked, logits, **runner, expected_logits, expected_streams, *config);
    for (std::size_t t = kFirstChecked + 1; t < ids.size(); ++t) {
        const auto stepped = (*runner)->forward(ids[t], logits);
        ASSERT_TRUE(stepped) << "token " << t << ": " << stepped.error().describe();
        check_position(t, logits, **runner, expected_logits, expected_streams, *config);
    }
}

// The exact check of each layer kind (ADR-044) on the GPU: the experts of layers 0, 2, 3
// and 4 alone, on the reference's own input at the 37 kept positions of the real-layer
// fixture. Float32 noise cannot grow here: only the sum orders of the GPU differ. Measured
// on the M5 Pro: lowest cosine 1 - 1.6e-8 to 1 - 3.4e-7, largest row error 6.3e-5 to
// 2.5e-4, where the GPU's sums tip an FP8 rounding of the activations to the neighbor
// value. The routing weight applied after w2 instead of before gives 1 - 3.5e-4.
TEST(DeepseekV4RealGpu, ExpertsMatchOnTheReferenceInput) {
#ifndef NDEBUG
    GTEST_SKIP() << "loading the model takes too long in a debug build; run the release build";
#endif
    const auto dir = test::model_dir("deepseek-v4-flash-0731");
    const auto fixture_path = test::test_data("deepseek-v4-flash/layers.safetensors");
    if (!std::filesystem::exists(dir / "macinfer" / "experts.json") ||
        !std::filesystem::exists(fixture_path) ||
        !std::filesystem::exists(MACINFER_METALLIB_PATH)) {
        GTEST_SKIP() << "needs the repack in " << dir / "macinfer" << ", " << fixture_path
                     << " and engine.metallib";
    }
    if (test::is_lfs_pointer(fixture_path)) {
        GTEST_SKIP() << fixture_path << " is a Git LFS pointer. Run git lfs pull";
    }
    auto config = DeepseekV4Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto fixture = SafetensorsFile::open(fixture_path);
    ASSERT_TRUE(fixture) << fixture.error().describe();
    GpuRunnerOptions options;
    options.max_context = 64;
    options.expert_cache_bytes = std::uint64_t{4} << 30;
    auto runner = GpuRunner::create(*config, dir / "macinfer", options);
    ASSERT_TRUE(runner) << runner.error().describe();

    const auto ids = read<std::int32_t>(*fixture, "ids");
    const auto positions = read<std::int32_t>(*fixture, "positions");
    const auto hidden = static_cast<std::size_t>(config->hidden_size);
    for (const int layer : {0, 2, 3, 4}) {
        const std::string key = std::format("layer{}.", layer);
        const auto ffn_in = read<float>(*fixture, key + "ffn_in");
        const auto expected = read<float>(*fixture, key + "ffn_out");
        std::vector<float> out(hidden);
        double lowest = 1.0;
        float worst = 0.0f;
        for (std::size_t i = 0; i < positions.size(); ++i) {
            const auto status =
                (*runner)->run_experts(layer, std::span(ffn_in).subspan(i * hidden, hidden),
                                       ids[static_cast<std::size_t>(positions[i])], out);
            ASSERT_TRUE(status) << status.error().describe();
            const auto reference = std::span(expected).subspan(i * hidden, hidden);
            lowest = std::min(lowest, cosine(out, reference));
            worst = std::max(worst, test::max_row_error(out, reference, hidden));
        }
        std::cout << std::format("  layer {} experts on the reference's input: lowest cosine "
                                 "1 - {:.1e}, largest row error {:.1e}\n",
                                 layer, 1.0 - lowest, worst);
        EXPECT_GE(lowest, 1.0 - 1e-6) << "layer " << layer;
        EXPECT_LE(worst, 1e-3f) << "layer " << layer;
    }
}

// Giving blocks of the expert cache back to macOS (ADR-056) must not change a single token:
// the experts' bytes are the same in any slot. The same greedy run goes twice, once with a
// fixed cache, and once with a memory watch that asks for a smaller cache every four tokens,
// until only the last two blocks are left. Between the decode steps a prompt pass borrows its
// buffers from the smaller cache.
TEST(DeepseekV4RealGpu, ShrinkingTheCacheKeepsEveryToken) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build";
#endif
    const auto dir = test::model_dir("deepseek-v4-flash-0731");
    const auto fixture_path = test::test_data("deepseek-v4-flash/model.safetensors");
    if (!std::filesystem::exists(dir / "macinfer" / "experts.json") ||
        !std::filesystem::exists(fixture_path) ||
        !std::filesystem::exists(MACINFER_METALLIB_PATH)) {
        GTEST_SKIP() << "needs the repack in " << dir / "macinfer" << ", " << fixture_path
                     << " and engine.metallib";
    }
    if (test::is_lfs_pointer(fixture_path)) {
        GTEST_SKIP() << fixture_path << " is a Git LFS pointer. Run git lfs pull";
    }
    auto config = DeepseekV4Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto fixture = SafetensorsFile::open(fixture_path);
    ASSERT_TRUE(fixture) << fixture.error().describe();
    const auto ids = read<std::int32_t>(*fixture, "ids");
    ASSERT_GE(ids.size(), 96U);

    struct Run {
        std::vector<std::size_t> tokens;
        std::vector<CacheShrink> shrinks;
        std::uint64_t start_bytes = 0;
        std::uint64_t end_bytes = 0;
    };
    const auto run = [&](bool shrink) -> Run {
        GpuRunnerOptions options;
        options.max_context = 256;
        options.expert_cache_bytes = std::uint64_t{3} << 30;
        options.cache_block_bytes = std::uint64_t{512} << 20;
        options.prompt_pass_tokens = 64;
        options.shrink_cache = shrink;
        // Every window counts as short of RAM.
        options.memory_watch = {
            .window = 4, .launch_share = -1.0, .min_swapin_bytes = 0, .settle = 0};
        auto runner = GpuRunner::create(*config, dir / "macinfer", options);
        if (!runner) {
            ADD_FAILURE() << runner.error().describe();
            return {};
        }
        Run result;
        result.start_bytes = (*runner)->expert_cache_bytes();
        std::vector<float> logits(static_cast<std::size_t>(config->vocab_size));
        const auto decode = [&](int steps) {
            for (int i = 0; i < steps; ++i) {
                const std::size_t token = argmax(logits);
                result.tokens.push_back(token);
                const auto stepped = (*runner)->forward(static_cast<std::int32_t>(token), logits);
                if (!stepped) {
                    ADD_FAILURE() << stepped.error().describe();
                    return;
                }
            }
        };
        if (auto status = (*runner)->prompt(std::span(ids).first(64), logits); !status) {
            ADD_FAILURE() << status.error().describe();
            return result;
        }
        decode(24);
        // A pass of 32 tokens on the smaller cache, then a few more steps.
        if (auto status = (*runner)->prompt(std::span(ids).subspan(64, 32), logits); !status) {
            ADD_FAILURE() << status.error().describe();
            return result;
        }
        decode(8);
        result.shrinks = (*runner)->take_cache_shrinks();
        result.end_bytes = (*runner)->expert_cache_bytes();
        return result;
    };

    const Run fixed = run(false);
    const Run shrinking = run(true);
    std::cout << std::format("  cache {:.2f} GB, after {} shrinks {:.2f} GB\n",
                             static_cast<double>(shrinking.start_bytes) / 1e9,
                             shrinking.shrinks.size(),
                             static_cast<double>(shrinking.end_bytes) / 1e9);
    EXPECT_TRUE(fixed.shrinks.empty());
    EXPECT_EQ(fixed.end_bytes, fixed.start_bytes);
    EXPECT_GE(shrinking.shrinks.size(), 3U);
    EXPECT_LT(shrinking.end_bytes, std::uint64_t{1100} << 20) << "two blocks of 512 MB are left";
    ASSERT_EQ(fixed.tokens.size(), 32U);
    EXPECT_EQ(shrinking.tokens, fixed.tokens);
}

// Cache-aware routing (ADR-057): with a bonus for experts in the cache, decode misses far
// less often, and the next-token predictions stay close to the exact router's. Two fresh
// runners read the same prompt in a pass, where the router stays exact, then 64 tokens of
// the fixture one by one. On the M5 Pro a bonus of 0.32 kept the top token at 98.8% of 400
// positions of a coding answer and 92.8% of a prose answer, and here at 59 of 64 positions
// with 63% fewer misses.
TEST(DeepseekV4RealGpu, CacheBonusMissesLessAndKeepsTheTopToken) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build";
#endif
    const auto dir = test::model_dir("deepseek-v4-flash-0731");
    const auto fixture_path = test::test_data("deepseek-v4-flash/model.safetensors");
    if (!std::filesystem::exists(dir / "macinfer" / "experts.json") ||
        !std::filesystem::exists(fixture_path) ||
        !std::filesystem::exists(MACINFER_METALLIB_PATH)) {
        GTEST_SKIP() << "needs the repack in " << dir / "macinfer" << ", " << fixture_path
                     << " and engine.metallib";
    }
    if (test::is_lfs_pointer(fixture_path)) {
        GTEST_SKIP() << fixture_path << " is a Git LFS pointer. Run git lfs pull";
    }
    auto config = DeepseekV4Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto fixture = SafetensorsFile::open(fixture_path);
    ASSERT_TRUE(fixture) << fixture.error().describe();
    const auto ids = read<std::int32_t>(*fixture, "ids");
    ASSERT_GE(ids.size(), 128U);

    struct Run {
        std::vector<float> prompt_logits;
        std::vector<std::size_t> top;
        std::uint64_t misses = 0;
    };
    const auto run = [&](float bonus) -> Run {
        GpuRunnerOptions options;
        options.max_context = 256;
        options.expert_cache_bytes = std::uint64_t{3} << 30;
        options.prompt_pass_tokens = 64;
        options.shrink_cache = false;
        options.cache_bonus = bonus;
        auto runner = GpuRunner::create(*config, dir / "macinfer", options);
        if (!runner) {
            ADD_FAILURE() << runner.error().describe();
            return {};
        }
        Run result;
        std::vector<float> logits(static_cast<std::size_t>(config->vocab_size));
        if (auto status = (*runner)->prompt(std::span(ids).first(64), logits); !status) {
            ADD_FAILURE() << status.error().describe();
            return result;
        }
        result.prompt_logits = logits;
        const auto before = (*runner)->store().stats().misses;
        for (std::size_t t = 64; t < 128; ++t) {
            if (auto status = (*runner)->forward(ids[t], logits); !status) {
                ADD_FAILURE() << status.error().describe();
                return result;
            }
            result.top.push_back(argmax(logits));
        }
        result.misses = (*runner)->store().stats().misses - before;
        return result;
    };

    const Run exact = run(0.0f);
    const Run bonus = run(0.32f);
    ASSERT_EQ(exact.top.size(), 64U);
    ASSERT_EQ(bonus.top.size(), 64U);
    EXPECT_EQ(bonus.prompt_logits, exact.prompt_logits) << "a prompt pass keeps the exact router";
    std::size_t agree = 0;
    for (std::size_t i = 0; i < exact.top.size(); ++i) {
        agree += exact.top[i] == bonus.top[i] ? 1 : 0;
    }
    std::cout << std::format("  misses {} exact, {} with the bonus; top token agrees at {} of 64\n",
                             exact.misses, bonus.misses, agree);
    EXPECT_LT(bonus.misses * 10, exact.misses * 8) << "at least 20% fewer misses";
    // Measured on the M5 Pro: 59 of 64. The limit leaves room for another Mac's cache.
    EXPECT_GE(agree, 55U) << "the top token agrees at 86% of the positions or more";
}

// The rolling state brings the real model back to a position (gpu_runner.hpp), as the small
// model's RestoredStateGivesTheSameBits shows. One runner reads the fixture's ids[0:70] and
// ids[70:110], then decodes ids[110:118]. Then it starts over: ids[0:70], a copy of the
// rolling state, 160 other tokens (they wrap the window of 128 and pass the end of an HCA
// block at 128), the copy back, NaN in every entry from position 70 on, ids[70:110] and the
// same 8 decode steps. Both runs give the same bits: every logit and the entries. The expert
// cache holds other experts the second time, and the exact router of a prompt makes that not
// matter. The cache also lends a pass fewer slots, so the second run can read its prompt in
// other pieces. The open block's rows that no token wrote yet can then hold other old values,
// which no step reads (compressor_pass_state in v4_prompt.h), so the test compares what the
// model computes, not those bytes.
TEST(DeepseekV4RealGpu, RestoredStateGivesTheSameBits) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build";
#endif
    const auto dir = test::model_dir("deepseek-v4-flash-0731");
    const auto fixture_path = test::test_data("deepseek-v4-flash/model.safetensors");
    if (!std::filesystem::exists(dir / "macinfer" / "experts.json") ||
        !std::filesystem::exists(fixture_path) ||
        !std::filesystem::exists(MACINFER_METALLIB_PATH)) {
        GTEST_SKIP() << "needs the repack in " << dir / "macinfer" << ", " << fixture_path
                     << " and engine.metallib";
    }
    if (test::is_lfs_pointer(fixture_path)) {
        GTEST_SKIP() << fixture_path << " is a Git LFS pointer. Run git lfs pull";
    }
    auto config = DeepseekV4Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto fixture = SafetensorsFile::open(fixture_path);
    ASSERT_TRUE(fixture) << fixture.error().describe();
    const auto ids = read<std::int32_t>(*fixture, "ids");
    ASSERT_GE(ids.size(), 110U);
    // Other tokens: the fixture's ids in another order.
    std::vector<std::int32_t> other;
    for (std::size_t i = 0; i < 160; ++i) {
        other.push_back(ids[(i * 37 + 11) % 110]);
    }

    GpuRunnerOptions options;
    options.max_context = 512;
    options.expert_cache_bytes = std::uint64_t{3} << 30;
    options.shrink_cache = false;
    auto runner = GpuRunner::create(*config, dir / "macinfer", options);
    ASSERT_TRUE(runner) << runner.error().describe();
    GpuRunner& r = **runner;
    const auto head = std::span(ids).first(70);
    const auto rest = std::span(ids).subspan(70, 40);

    const auto decode = std::span(ids).subspan(110, 8);
    // Reads the rest and the decode steps: the logits of each, one after the other.
    const auto finish = [&](std::vector<float>& out) {
        std::vector<float> logits(static_cast<std::size_t>(config->vocab_size));
        ASSERT_TRUE(r.prompt(rest, logits));
        out.insert(out.end(), logits.begin(), logits.end());
        for (const std::int32_t id : decode) {
            ASSERT_TRUE(r.forward(id, logits));
            out.insert(out.end(), logits.begin(), logits.end());
        }
    };

    std::vector<float> logits(static_cast<std::size_t>(config->vocab_size));
    std::vector<float> expected;
    ASSERT_TRUE(r.prompt(head, logits));
    finish(expected);
    std::vector<std::byte> expected_entries(r.entry_bytes(0, 118));
    ASSERT_TRUE(r.save_entries(0, 118, expected_entries));

    r.reset();
    ASSERT_TRUE(r.prompt(head, logits));
    const auto saved = r.save_rolling();
    ASSERT_TRUE(r.prompt(other, logits));
    ASSERT_TRUE(r.restore_rolling(saved, 70));
    const std::vector<float> nan(r.entry_bytes(70, 512) / 4,
                                 std::numeric_limits<float>::quiet_NaN());
    ASSERT_TRUE(r.restore_entries(70, 512, std::as_bytes(std::span(nan))));
    std::vector<float> restored;
    finish(restored);

    std::cout << std::format("  rolling state {:.1f} MiB, entries of 118 positions {:.2f} MiB\n",
                             static_cast<double>(saved.size()) / (1 << 20),
                             static_cast<double>(expected_entries.size()) / (1 << 20));
    EXPECT_EQ(r.position(), 118);
    ASSERT_EQ(restored.size(), expected.size());
    EXPECT_TRUE(
        std::ranges::equal(std::as_bytes(std::span(restored)), std::as_bytes(std::span(expected))))
        << "logits of the prompt's end and of 8 decode steps";
    std::vector<std::byte> entries(expected_entries.size());
    ASSERT_TRUE(r.save_entries(0, 118, entries));
    EXPECT_EQ(entries, expected_entries) << "entries";
}

} // namespace
} // namespace macinfer::deepseek_v4
