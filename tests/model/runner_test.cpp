// Tests for the runner entry point: the list of what a run still needs, from an empty
// folder up to a ready model folder.
#include <gtest/gtest.h>

#include <fstream>

#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "model/gpt_oss/config.hpp"
#include "model/gpt_oss/runner.hpp"
#include "model/synthetic_gpt_oss.hpp"
#include "test_support.hpp"

namespace macinfer::gpt_oss {
namespace {

TEST(Runner, AnEmptyFolderMissesEverything) {
    const test::TempDir dir;
    const RunnerOptions options{.metallib = dir / "engine.metallib"};
    const auto missing = missing_for_run(dir.path(), options);
    ASSERT_EQ(missing.size(), 5u);
    EXPECT_NE(missing[0].find("config.json"), std::string::npos);
    EXPECT_NE(missing[1].find("tokenizer.json"), std::string::npos);
    EXPECT_NE(missing[2].find("generation_config.json"), std::string::npos);
    EXPECT_NE(missing[3].find("macinfer-repack"), std::string::npos);
    EXPECT_NE(missing[4].find("engine.metallib"), std::string::npos);

    auto runner = open_runner(dir.path(), options);
    ASSERT_FALSE(runner);
    EXPECT_EQ(runner.error().code, ErrorCode::NotFound);
    EXPECT_NE(runner.error().message.find("Missing:\n  - "), std::string::npos);
}

TEST(Runner, AReadyFolderMissesNothing) {
    const test::TempDir dir;
    test::write_synthetic_gpt_oss(dir.path());
    std::ofstream(dir / "tokenizer.json") << "{}";
    std::ofstream(dir / "generation_config.json") << R"({"eos_token_id": 1})";
    std::ofstream(dir / "engine.metallib") << "stand-in";
    auto config = GptOssConfig::load(dir / "config.json");
    auto checkpoint = Checkpoint::open(dir.path());
    ASSERT_TRUE(config && checkpoint);
    ASSERT_TRUE(experts::repack(*checkpoint, repack_spec(*config), dir / "macinfer"));

    const RunnerOptions options{.metallib = dir / "engine.metallib"};
    const auto missing = missing_for_run(dir.path(), options);
    EXPECT_TRUE(missing.empty()) << missing.front();
    // The GPU runner opens the model, then refuses its shape: the synthetic model's heads of
    // 16 values are below the 32 lanes of the attention kernel.
    auto runner = open_runner(dir.path(), options);
    ASSERT_FALSE(runner);
    EXPECT_EQ(runner.error().code, ErrorCode::Unsupported);
    EXPECT_NE(runner.error().message.find("head_dim"), std::string::npos)
        << runner.error().describe();

    // The CPU runner needs no kernels, so the same folder is ready for it.
    const RunnerOptions cpu{.metallib = dir / "missing.metallib", .cpu = true};
    EXPECT_TRUE(missing_for_run(dir.path(), cpu).empty());
}

TEST(Runner, TheCpuListOmitsTheKernels) {
    const test::TempDir dir;
    const RunnerOptions options{.metallib = dir / "engine.metallib", .cpu = true};
    const auto missing = missing_for_run(dir.path(), options);
    ASSERT_EQ(missing.size(), 4u) << "config, tokenizer, generation config, repacked weights";
    auto runner = open_runner(dir.path(), options);
    ASSERT_FALSE(runner);
    EXPECT_EQ(runner.error().message.find("--cpu"), std::string::npos) << "already on the CPU";
}

} // namespace
} // namespace macinfer::gpt_oss
