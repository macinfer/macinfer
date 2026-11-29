// Tests for the RAM read calibration: the calibrate_read kernel from engine.metallib and its
// host side, metal/calibrate. The kernel's sum must equal the CPU's sum for every grid
// size, also when the data does not divide evenly among the threads.
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>

#include "metal/calibrate.hpp"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/foundation.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"

namespace macinfer::metal {
namespace {

TEST(Calibrate, WrappingWordSumWrapsAt32Bits) {
    const std::uint32_t words[] = {0xFFFF'FFFFu, 2u, 0x8000'0000u, 0x8000'0000u};
    EXPECT_EQ(wrapping_word_sum(words, sizeof words), 1u);
    EXPECT_EQ(wrapping_word_sum(words, 0), 0u);
}

TEST(Calibrate, KernelSumMatchesTheCpuForEveryGrid) {
    if (!std::filesystem::exists(MACINFER_METALLIB_PATH)) {
        GTEST_SKIP() << "no " << MACINFER_METALLIB_PATH << ": the build found no Metal compiler";
    }
    const ScopedPool pool;
    auto device = Device::create_default();
    ASSERT_TRUE(device) << device.error().describe();
    auto pipelines = PipelineCache::load_metallib(*device, MACINFER_METALLIB_PATH);
    ASSERT_TRUE(pipelines) << pipelines.error().describe();
    auto queue = CommandQueue::create(*device, "calibrate test");
    ASSERT_TRUE(queue) << queue.error().describe();
    auto calibrator = ReadCalibrator::create(*device, *pipelines, *queue, 64);
    ASSERT_TRUE(calibrator) << calibrator.error().describe();

    // 1 MiB plus 3 words of 16 bytes, so that no grid divides the data evenly.
    constexpr std::size_t kBytes = (std::size_t{1} << 20) + 48;
    auto data = device->new_shared_buffer(kBytes, "calibrate data");
    ASSERT_TRUE(data) << data.error().describe();
    auto* words = static_cast<std::uint32_t*>((*data)->contents());
    for (std::uint32_t i = 0; i < kBytes / 4; ++i) {
        words[i] = i * 2'654'435'761u; // a multiplicative hash: every word differs
    }
    auto residency = ResidencySet::create(*device, "calibrate data", 1);
    ASSERT_TRUE(residency);
    residency->add(data->get());
    residency->commit();
    queue->add_residency_set(*residency);

    const std::uint32_t expected = wrapping_word_sum(words, kBytes);
    for (const std::uint32_t groups : {1u, 7u, 64u}) {
        auto run = calibrator->run(*queue, *data->get(), kBytes, groups);
        ASSERT_TRUE(run) << run.error().describe();
        EXPECT_EQ(run->sum, expected) << groups << " threadgroups";
        EXPECT_GT(run->gpu_seconds, 0.0);
    }
    // A shorter read sums only its own part.
    auto half = calibrator->run(*queue, *data->get(), kBytes / 2 - 8, 7);
    ASSERT_TRUE(half) << half.error().describe();
    EXPECT_EQ(half->sum, wrapping_word_sum(words, kBytes / 2 - 8));

    EXPECT_FALSE(calibrator->run(*queue, *data->get(), 20, 1)) << "not a multiple of 16 bytes";
    EXPECT_FALSE(calibrator->run(*queue, *data->get(), kBytes + 16, 1)) << "past the buffer";
    EXPECT_FALSE(calibrator->run(*queue, *data->get(), kBytes, 0)) << "no threadgroup";
    EXPECT_FALSE(calibrator->run(*queue, *data->get(), kBytes, 65)) << "more than the maximum";
}

} // namespace
} // namespace macinfer::metal
