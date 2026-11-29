// The streaming gate of milestone 5 (design doc: Correctness and testing, "Streaming"). On
// the real gpt-oss-20b weights, the GPU runner with a small expert cache must give the same
// logits as with every expert in RAM, bit for bit. Streaming only moves bytes. So any
// difference means a stale slot or an eviction race. The small caches prefetch, as by
// default (ADR-026): a guess must never take a slot that a command buffer still reads.
//
// The test needs the repacked weights in models/gpt-oss-20b and engine.metallib. Without
// them it is skipped. A debug build checks 16 tokens, the release build 64.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <vector>

#include "metal/foundation.hpp"
#include "model/gpt_oss/gpu_runner.hpp"
#include "test_support.hpp"

namespace macinfer::gpt_oss {
namespace {

#ifdef NDEBUG
constexpr std::size_t kTokens = 64;
#else
constexpr std::size_t kTokens = 16;
#endif

TEST(GpuStreaming, SmallCachesGiveTheResidentLogitsBitForBit) {
    const auto model = test::model_dir("gpt-oss-20b");
    if (!std::filesystem::exists(MACINFER_METALLIB_PATH)) {
        GTEST_SKIP() << "no " << MACINFER_METALLIB_PATH << ": the build found no Metal compiler";
    }
    if (!std::filesystem::exists(model / "macinfer" / "experts.json")) {
        GTEST_SKIP() << "needs the repacked weights in " << model / "macinfer";
    }
    const metal::ScopedPool pool;
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device);

    // The reference: every expert in RAM. Greedy decoding from one token gives the tokens,
    // and the small caches below read the same tokens.
    std::vector<std::int32_t> tokens = {1000};
    std::vector<std::vector<float>> reference;
    std::uint64_t slot_bytes = 0;
    std::uint64_t layers = 0;
    {
        auto resident = GpuRunner::open(*device, model, {.max_context = 256});
        ASSERT_TRUE(resident) << resident.error().describe();
        if (!(*resident)->resident()) {
            GTEST_SKIP() << "the GPU working set of this Mac cannot hold every expert";
        }
        const auto& c = (*resident)->config();
        layers = static_cast<std::uint64_t>(c.num_layers);
        slot_bytes = (*resident)->expert_total_bytes() /
                     static_cast<std::uint64_t>(c.num_layers * c.num_experts);
        for (std::size_t t = 0; t < kTokens; ++t) {
            auto logits = (*resident)->step(std::span(&tokens[t], 1));
            ASSERT_TRUE(logits) << logits.error().describe();
            reference.emplace_back(logits->begin(), logits->end());
            tokens.push_back(
                static_cast<std::int32_t>(std::ranges::max_element(*logits) - logits->begin()));
        }
    }

    // 2 GB, the budget of milestone 5, and one slot per layer, the least that the store
    // allows and the design doc's lower end. Most steps of the second run evict.
    for (const std::uint64_t cache : {std::uint64_t{2} << 30, layers * slot_bytes}) {
        auto streaming =
            GpuRunner::open(*device, model, {.max_context = 256, .expert_cache_bytes = cache});
        ASSERT_TRUE(streaming) << streaming.error().describe();
        EXPECT_FALSE((*streaming)->resident());
        for (std::size_t t = 0; t < kTokens; ++t) {
            auto logits = (*streaming)->step(std::span(&tokens[t], 1));
            ASSERT_TRUE(logits) << logits.error().describe();
            EXPECT_TRUE(std::ranges::equal(*logits, reference[t]))
                << cache << " bytes of cache, token " << t;
        }
        const auto stats = (*streaming)->expert_stats();
        EXPECT_GT(stats.misses, 0u);
        EXPECT_GT(stats.evictions, 0u);
        EXPECT_GT((*streaming)->prefetch_guesses(), 0);
        EXPECT_GT(stats.prefetches, 0u);
        std::cout << static_cast<double>((*streaming)->expert_cache_bytes()) / 1e9
                  << " GB of cache, " << kTokens << " tokens: " << stats.misses << " misses, "
                  << stats.evictions << " evictions, " << stats.prefetches << " guesses read ("
                  << stats.prefetch_hits << " used), the same logits as with every expert in "
                  << "RAM\n";
    }
}

} // namespace
} // namespace macinfer::gpt_oss
