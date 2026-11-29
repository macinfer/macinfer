// The greedy gate on the real gpt-oss-20b weights (design doc: Correctness and testing,
// "Greedy generation"; milestone 3; ADR-033). The golden tokens come from the CPU runner
// (tools/golden). On each prompt, the GPU runner must write the first new tokens of the
// golden run, or split from it only at a near tie (generate/greedy_gate.hpp). Three paths
// of the GPU runner run the gate:
//   - one token per pass with every expert in RAM: the decode path of milestone 3
//   - prompt passes on TensorOps with every expert in RAM: the default path (ADR-031)
//   - prompt passes with a 2 GB expert cache. Streaming only moves bytes, so its steps must
//     be the steps with every expert in RAM, bit for bit (ADR-024).
// The prompt passes use a wider near-tie limit, because their half inputs tip router near
// ties in some prompt tokens (ADR-039).
//
// The test needs the repacked weights in models/gpt-oss-20b, engine.metallib and the golden
// file. Without them it is skipped. A debug build checks 3 prompts and 16 tokens, the
// release build all prompts and 64 tokens.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <vector>

#include "generate/generation_config.hpp"
#include "generate/greedy_gate.hpp"
#include "metal/device.hpp"
#include "metal/foundation.hpp"
#include "model/gpt_oss/gpu_runner.hpp"
#include "test_support.hpp"

namespace macinfer::gpt_oss {
namespace {

using generate::GreedyCase;

#ifdef NDEBUG
constexpr std::size_t kPrompts = 10;
constexpr std::size_t kTokens = 64;
#else
constexpr std::size_t kPrompts = 3;
constexpr std::size_t kTokens = 16;
#endif

// Everything that the gate reads, or the reason to skip.
struct Inputs {
    std::filesystem::path model;
    tokenizer::BpeTokenizer tokenizer;
    std::vector<std::int32_t> stop_tokens;
    std::vector<GreedyCase> golden;
};

std::optional<Inputs> load_inputs(std::string& skip) {
    const auto model = test::model_dir("gpt-oss-20b");
    const auto golden_path = test::test_data("gpt-oss-20b/greedy_golden.jsonl");
    if (!std::filesystem::exists(MACINFER_METALLIB_PATH)) {
        skip = std::string("no ") + MACINFER_METALLIB_PATH + ": the build found no Metal compiler";
        return std::nullopt;
    }
    if (!std::filesystem::exists(model / "macinfer" / "experts.json")) {
        skip = "needs the repacked weights in " + (model / "macinfer").string();
        return std::nullopt;
    }
    if (!std::filesystem::exists(golden_path)) {
        skip = "no " + golden_path.string() + ": run macinfer-golden (tests/README.md)";
        return std::nullopt;
    }
    auto tokenizer = tokenizer::BpeTokenizer::load(model / "tokenizer.json");
    auto config = generate::load_generation_config(model / "generation_config.json");
    auto golden = generate::read_greedy_cases(golden_path);
    if (!tokenizer || !config || !golden) {
        skip = "cannot read the tokenizer, the generation config or the golden file";
        return std::nullopt;
    }
    golden->resize(std::min(golden->size(), kPrompts));
    return Inputs{model, std::move(*tokenizer), config->stop_tokens, std::move(*golden)};
}

// The greedy run of each golden prompt on one runner, each from an empty KV cache.
std::vector<GreedyCase> run_prompts(GpuRunner& runner, const Inputs& in) {
    const generate::ModelStep step = [&runner](std::span<const std::int32_t> tokens) {
        return runner.step(tokens);
    };
    std::vector<GreedyCase> runs;
    for (const GreedyCase& golden : in.golden) {
        runner.reset();
        auto run = generate::record_greedy(in.tokenizer, step, golden, static_cast<int>(kTokens),
                                           in.stop_tokens);
        EXPECT_TRUE(run) << run.error().describe();
        runs.push_back(run ? std::move(*run) : GreedyCase{.name = golden.name});
    }
    return runs;
}

// Compares each run with its golden run, and prints one line for the path.
void expect_golden(const char* path, const Inputs& in, const std::vector<GreedyCase>& runs,
                   float near_tie = generate::kNearTieGap) {
    std::size_t compared = 0;
    std::size_t matched = 0;
    int splits = 0;
    // The smallest golden gap, and the run's own gap at that step. Where the tokens agree,
    // the difference of the two gaps shows how far the run's logits drift from the CPU's.
    float closest = std::numeric_limits<float>::infinity();
    float closest_run = 0;
    float drift = 0;
    for (std::size_t i = 0; i < in.golden.size(); ++i) {
        const GreedyCase& golden = in.golden[i];
        // The tokenizer and the chat format must still give the golden prompt.
        EXPECT_EQ(runs[i].prompt_ids, golden.prompt_ids) << golden.name;
        const auto verdict = generate::compare_greedy(golden, runs[i].steps, kTokens, near_tie);
        EXPECT_TRUE(verdict.pass) << path << ", " << golden.name << ": " << verdict.message;
        compared += verdict.compared;
        matched += verdict.matched;
        if (verdict.split) {
            ++splits;
            std::cout << path << ", " << golden.name << " splits at " << verdict.message << "\n";
        }
        for (std::size_t t = 0; t < verdict.matched; ++t) {
            const auto& want = golden.steps[t];
            const auto& got = runs[i].steps[t];
            if (want.gap < closest) {
                closest = want.gap;
                closest_run = got.gap;
            }
            if (got.runner_up == want.runner_up) {
                drift = std::max(drift, std::abs(got.gap - want.gap));
            }
        }
    }
    std::cout << path << ": " << in.golden.size() << " prompts, " << matched << " of " << compared
              << " tokens the same as the golden run, " << splits
              << " splits at a near tie. The smallest golden gap was " << closest
              << ", and the run's gap there " << closest_run << ". The gaps differ by at most "
              << drift << "\n";
}

Result<std::unique_ptr<GpuRunner>> open(const metal::Device& device, const Inputs& in,
                                        std::int64_t prefill_chunk, std::uint64_t cache = 0) {
    return GpuRunner::open(
        device, in.model,
        {.max_context = 1024, .expert_cache_bytes = cache, .prefill_chunk = prefill_chunk});
}

TEST(GptOssGreedy, OneTokenPassesWriteTheGoldenTokens) {
    std::string skip;
    const auto in = load_inputs(skip);
    if (!in) {
        GTEST_SKIP() << skip;
    }
    const metal::ScopedPool pool;
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device);
    auto runner = open(*device, *in, 1);
    ASSERT_TRUE(runner) << runner.error().describe();
    if (!(*runner)->resident()) {
        GTEST_SKIP() << "the GPU working set of this Mac cannot hold every expert";
    }
    expect_golden("one token per pass", *in, run_prompts(**runner, *in));
}

TEST(GptOssGreedy, PromptPassesWriteTheGoldenTokens) {
    std::string skip;
    const auto in = load_inputs(skip);
    if (!in) {
        GTEST_SKIP() << skip;
    }
    const metal::ScopedPool pool;
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device);
    auto runner = open(*device, *in, 512);
    ASSERT_TRUE(runner) << runner.error().describe();
    if (!(*runner)->resident()) {
        GTEST_SKIP() << "the GPU working set of this Mac cannot hold every expert";
    }
    if ((*runner)->prefill_chunk() == 1) {
        GTEST_SKIP() << "this GPU reads a prompt token by token (no Metal 4 tensors)";
    }
    expect_golden("prompt passes", *in, run_prompts(**runner, *in),
                  generate::kPromptPassNearTieGap);
}

TEST(GptOssGreedy, A2GbCacheWritesTheStepsOfEveryExpertInRam) {
    std::string skip;
    const auto in = load_inputs(skip);
    if (!in) {
        GTEST_SKIP() << skip;
    }
    const metal::ScopedPool pool;
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device);
    std::vector<GreedyCase> resident_runs;
    {
        auto resident = open(*device, *in, 512);
        ASSERT_TRUE(resident) << resident.error().describe();
        if (!(*resident)->resident()) {
            GTEST_SKIP() << "the GPU working set of this Mac cannot hold every expert";
        }
        resident_runs = run_prompts(**resident, *in);
    }
    auto streaming = open(*device, *in, 512, std::uint64_t{2} << 30U);
    ASSERT_TRUE(streaming) << streaming.error().describe();
    EXPECT_FALSE((*streaming)->resident());
    const auto runs = run_prompts(**streaming, *in);
    expect_golden("prompt passes, 2 GB cache", *in, runs, generate::kPromptPassNearTieGap);
    for (std::size_t i = 0; i < runs.size(); ++i) {
        ASSERT_EQ(runs[i].steps.size(), resident_runs[i].steps.size()) << runs[i].name;
        for (std::size_t t = 0; t < runs[i].steps.size(); ++t) {
            const auto& a = runs[i].steps[t];
            const auto& b = resident_runs[i].steps[t];
            EXPECT_TRUE(a.token == b.token && a.runner_up == b.runner_up && a.gap == b.gap)
                << runs[i].name << ", token " << t << ": the 2 GB cache gives another step";
        }
    }
    EXPECT_GT((*streaming)->expert_stats().misses, 0u);
}

} // namespace
} // namespace macinfer::gpt_oss
