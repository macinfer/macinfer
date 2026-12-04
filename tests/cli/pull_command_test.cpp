// Tests for `macinfer pull` (src/cli/main.cpp, cmd_pull). They run the macinfer program against
// the fake Hub of tests/hub/fake_hub.hpp, with a small synthetic gpt-oss checkpoint, and the
// real macinfer-repack program for the repack step.
#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include "cli/run_macinfer.hpp"
#include "core/file_io.hpp"
#include "experts/repack.hpp"
#include "hub/fake_hub.hpp"
#include "model/synthetic_gpt_oss.hpp"
#include "test_support.hpp"

namespace macinfer::test {
namespace {

namespace fs = std::filesystem;

// The fake Hub serves the files of a synthetic gpt-oss folder as the repo acme/tiny-model.
void serve_synthetic_gpt_oss(FakeHub& hub, const fs::path& source) {
    write_synthetic_gpt_oss(source);
    for (const auto& item : fs::directory_iterator(source)) {
        auto bytes = read_text_file(item.path());
        ASSERT_TRUE(bytes) << item.path();
        const std::string name = item.path().filename().string();
        hub.add_file(name, *bytes, name.ends_with(".safetensors"));
    }
}

std::vector<std::string> pull_env(const FakeHub& hub) {
    return {"HF_ENDPOINT=" + hub.endpoint(),
            std::string("MACINFER_REPACK=") + MACINFER_REPACK_PATH};
}

TEST(PullCommand, DownloadsAndRepacksAModel) {
    FakeHub hub;
    TempDir source;
    serve_synthetic_gpt_oss(hub, source.path());
    TempDir models;
    const auto run =
        run_macinfer({"pull", FakeHub::kRepo, "--dir", models.path().string()}, pull_env(hub));
    ASSERT_EQ(run.exit_code, 0) << run.out << run.err;
    const fs::path folder = models / "tiny-model";
    EXPECT_TRUE(experts::is_repacked(folder / "macinfer")) << run.out;
    EXPECT_NE(run.out.find("verify passed"), std::string::npos) << run.out;
    EXPECT_NE(run.out.find("run: macinfer generate " + folder.string()), std::string::npos)
        << run.out;

    // The second pull finds every file and the repack, and does nothing.
    const auto again =
        run_macinfer({"pull", FakeHub::kRepo, "--dir", models.path().string()}, pull_env(hub));
    ASSERT_EQ(again.exit_code, 0) << again.out << again.err;
    EXPECT_NE(again.out.find("every file is there"), std::string::npos) << again.out;
    EXPECT_NE(again.out.find("is up to date"), std::string::npos) << again.out;
    EXPECT_EQ(again.out.find("verify passed"), std::string::npos) << again.out;
}

TEST(PullCommand, LeavesTheRepackForLaterWithNoRepack) {
    FakeHub hub;
    TempDir source;
    serve_synthetic_gpt_oss(hub, source.path());
    TempDir models;
    const auto run = run_macinfer(
        {"pull", FakeHub::kRepo, "--dir", models.path().string(), "--no-repack"}, pull_env(hub));
    ASSERT_EQ(run.exit_code, 0) << run.out << run.err;
    EXPECT_FALSE(experts::is_repacked(models / "tiny-model" / "macinfer"));
    EXPECT_NE(run.out.find("repack later with: macinfer-repack"), std::string::npos) << run.out;
}

TEST(PullCommand, SaysThatAnOldRepackIsDueAfterNewWeights) {
    FakeHub hub;
    TempDir source;
    serve_synthetic_gpt_oss(hub, source.path());
    TempDir models;
    const std::vector<std::string> args = {"pull", FakeHub::kRepo, "--dir", models.path().string()};
    ASSERT_EQ(run_macinfer(args, pull_env(hub)).exit_code, 0);
    // The repo now lists other bytes for a shard, so the pull downloads it again.
    const fs::path shard = source / "model-00000-of-00002.safetensors";
    auto bytes = read_text_file(shard);
    ASSERT_TRUE(bytes) << shard;
    bytes->back() = static_cast<char>(bytes->back() ^ 1);
    hub.add_file(shard.filename().string(), *bytes, true);
    auto no_repack = args;
    no_repack.emplace_back("--no-repack");
    const auto run = run_macinfer(no_repack, pull_env(hub));
    ASSERT_EQ(run.exit_code, 0) << run.out << run.err;
    EXPECT_NE(run.out.find("repack later with"), std::string::npos) << run.out;
    EXPECT_EQ(run.out.find("is up to date"), std::string::npos) << run.out;

    // The next pull downloads nothing, but the repack is older than the weights, so it repacks.
    const auto later = run_macinfer(args, pull_env(hub));
    ASSERT_EQ(later.exit_code, 0) << later.out << later.err;
    EXPECT_NE(later.out.find("every file is there"), std::string::npos) << later.out;
    EXPECT_NE(later.out.find("verify passed"), std::string::npos) << later.out;
    EXPECT_EQ(later.out.find("is up to date"), std::string::npos) << later.out;
}

TEST(PullCommand, AFailedRepackLeavesTheFolderNotRepacked) {
    FakeHub hub;
    TempDir source;
    serve_synthetic_gpt_oss(hub, source.path());
    TempDir models;
    const std::vector<std::string> args = {"pull", FakeHub::kRepo, "--dir", models.path().string()};
    ASSERT_EQ(run_macinfer(args, pull_env(hub)).exit_code, 0);
    const fs::path repack = models / "tiny-model" / "macinfer";
    ASSERT_TRUE(experts::is_repacked(repack));
    // New weights, and a repack program that fails.
    const fs::path shard = source / "model-00000-of-00002.safetensors";
    auto bytes = read_text_file(shard);
    ASSERT_TRUE(bytes) << shard;
    bytes->back() = static_cast<char>(bytes->back() ^ 1);
    hub.add_file(shard.filename().string(), *bytes, true);
    const auto failed =
        run_macinfer(args, {"HF_ENDPOINT=" + hub.endpoint(), "MACINFER_REPACK=/usr/bin/false"});
    EXPECT_EQ(failed.exit_code, 1) << failed.out << failed.err;
    EXPECT_NE(failed.err.find("macinfer-repack failed"), std::string::npos) << failed.err;
    EXPECT_FALSE(experts::is_repacked(repack));
    // The next pull with the real program repacks.
    const auto again = run_macinfer(args, pull_env(hub));
    ASSERT_EQ(again.exit_code, 0) << again.out << again.err;
    EXPECT_NE(again.out.find("verify passed"), std::string::npos) << again.out;
    EXPECT_TRUE(experts::is_repacked(repack));
}

TEST(PullCommand, UsesTheModelsFolderOfTheEnvironment) {
    FakeHub hub;
    TempDir source;
    serve_synthetic_gpt_oss(hub, source.path());
    TempDir models;
    auto env = pull_env(hub);
    env.push_back("MACINFER_MODELS_DIR=" + models.path().string());
    const auto run = run_macinfer({"pull", FakeHub::kRepo, "--no-repack"}, env);
    ASSERT_EQ(run.exit_code, 0) << run.out << run.err;
    EXPECT_TRUE(fs::exists(models / "tiny-model" / "config.json"));
}

TEST(PullCommand, FailsForAModelThatMacInferDoesNotRun) {
    FakeHub hub;
    hub.set_config("llama");
    TempDir models;
    const auto run =
        run_macinfer({"pull", FakeHub::kRepo, "--dir", models.path().string()}, pull_env(hub));
    EXPECT_EQ(run.exit_code, 1);
    EXPECT_NE(run.err.find("model_type \"llama\""), std::string::npos) << run.err;
}

TEST(PullCommand, ListsTheCatalogWithoutAModel) {
    const auto run = run_macinfer({"pull"});
    ASSERT_EQ(run.exit_code, 0) << run.err;
    EXPECT_NE(run.out.find("inkling-2-mini"), std::string::npos) << run.out;
    EXPECT_NE(run.out.find("deepseek-ai/DeepSeek-V4-Flash-0731"), std::string::npos) << run.out;
    EXPECT_EQ(run_macinfer({"pull", "a/b", "--bogus"}).exit_code, 2);
    EXPECT_EQ(run_macinfer({"pull", "a/b", "c/d"}).exit_code, 2);
    EXPECT_EQ(run_macinfer({"pull", "a/b", "--jobs", "0"}).exit_code, 2);
}

} // namespace
} // namespace macinfer::test
