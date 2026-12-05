// The Qwen 4 GPU runner on the real Qwen4-35B-A3B repack: the next token of three short
// prompts, as Qwen4RealModel checks them on the CPU, then 64 greedy tokens, with the decode
// speed and the expert cache's hit rate in the test output.
//
// It needs the repack in models/qwen4-35b-a3b-fp8/macinfer, and it runs in the release build
// only. The expert cache is 10 GB, so that the test fits next to other programs on a 24 GB Mac.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <vector>

#include "model/qwen4/gpu_runner.hpp"
#include "model/qwen4/weights.hpp"
#include "test_support.hpp"

namespace macinfer::qwen4 {
namespace {

std::int32_t argmax(std::span<const float> logits) {
    return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                     logits.begin());
}

TEST(Qwen4RealGpu, PredictsTheObviousNextTokenAndDecodes) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build: "
                    "ctest --preset release -R Qwen4RealGpu";
#endif
    const auto dir = test::model_dir("qwen4-35b-a3b-fp8");
    if (!experts::is_repacked(dir / "macinfer") ||
        !std::filesystem::exists(dir / "macinfer" / kNgramFile)) {
        GTEST_SKIP() << "needs the repack in " << dir / "macinfer";
    }
    auto runner = GpuRunner::open(dir, {.cache_bytes = std::uint64_t{10} << 30,
                                        .max_context = 4096,
                                        .metallib = MACINFER_METALLIB_PATH});
    ASSERT_TRUE(runner) << runner.error().describe();
    GpuRunner& r = **runner;
    std::cout << "fixed " << static_cast<double>(r.fixed_bytes()) / 1e9 << " GB, expert cache "
              << static_cast<double>(r.cache_bytes()) / 1e9 << " GB\n";

    // The token ids come from the release's tokenizer-compat/tokenizer.json.
    const struct {
        std::vector<std::int32_t> prompt;
        std::int32_t next;
    } cases[] = {
        {{760, 6511, 314, 9338, 369}, 11751},                                    // France, Paris
        {{760, 6511, 314, 14898, 369}, 21047},                                   // Italy, Rome
        {{16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11, 220}, 21}, // 1, ..., 5, 6
    };
    for (const auto& c : cases) {
        r.reset();
        std::span<const float> logits;
        for (const std::int32_t token : c.prompt) {
            auto step = r.decode(token);
            ASSERT_TRUE(step) << step.error().describe();
            logits = *step;
        }
        EXPECT_EQ(argmax(logits), c.next) << "prompt of " << c.prompt.size() << " tokens";
    }

    // Greedy decode after the first prompt. The first 8 tokens warm the cache up.
    r.reset();
    std::int32_t token = 0;
    for (const std::int32_t t : cases[0].prompt) {
        auto step = r.decode(t);
        ASSERT_TRUE(step) << step.error().describe();
        token = argmax(*step);
    }
    constexpr int kWarm = 8;
    constexpr int kTimed = 56;
    const auto before = r.store_stats();
    std::chrono::steady_clock::time_point start;
    std::vector<std::int32_t> generated;
    for (int i = 0; i < kWarm + kTimed; ++i) {
        if (i == kWarm) {
            start = std::chrono::steady_clock::now();
        }
        generated.push_back(token);
        auto step = r.decode(token);
        ASSERT_TRUE(step) << step.error().describe();
        token = argmax(*step);
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    const auto after = r.store_stats();
    const auto hits = after.hits - before.hits;
    const auto misses = after.misses - before.misses;
    std::cout << "decode: " << kTimed / elapsed.count() << " tokens/s over " << kTimed
              << " tokens; expert hit rate "
              << 100.0 * static_cast<double>(hits) / static_cast<double>(hits + misses) << "%\n";
    std::cout << "tokens:";
    for (const std::int32_t t : generated) {
        std::cout << ' ' << t;
    }
    std::cout << "\n";
}

} // namespace
} // namespace macinfer::qwen4
