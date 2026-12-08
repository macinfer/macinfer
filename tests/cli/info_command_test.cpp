// Tests for `macinfer info` (src/cli/main.cpp, cmd_info). info describes a model folder of every
// family, and it gives the same state and the same advice as `macinfer models`
// (hub/model_store.hpp, ADR-088).
#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <string>

#include "cli/run_macinfer.hpp"
#include "model/synthetic_gpt_oss.hpp"
#include "server/model_folders.hpp"
#include "test_support.hpp"

namespace macinfer::test {
namespace {

namespace fs = std::filesystem;

// Writes the two files of a complete repack (experts::is_repacked()), newer than the weights.
void write_repack(const fs::path& dir) {
    fs::create_directories(dir / "macinfer");
    ASSERT_TRUE(experts::write_expert_index(dir / "macinfer" / "experts.json", {}));
    write_file(dir / "macinfer" / "fixed.safetensors", "");
    const auto now = fs::file_time_type::clock::now();
    for (const char* name : {"config.json", "model.safetensors.index.json"}) {
        fs::last_write_time(dir / name, now - std::chrono::hours(2));
    }
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() == ".safetensors") {
            fs::last_write_time(entry.path(), now - std::chrono::hours(2));
        }
    }
    fs::last_write_time(dir / "macinfer" / "experts.json", now - std::chrono::hours(1));
}

std::string info(const fs::path& dir) {
    const auto run = run_macinfer({"info", dir.string(), "--bandwidth", "100"});
    EXPECT_EQ(run.exit_code, 0) << run.err;
    return run.out;
}

TEST(InfoCommand, ShowsTheStateOfTheFolderAndTheCommandItNeeds) {
    TempDir root;
    const fs::path dir = root / "gpt-oss-20b";
    write_synthetic_gpt_oss(dir);

    auto out = info(dir);
    EXPECT_NE(out.find("family:    gpt-oss (runs with generate and bench)\n"), std::string::npos)
        << out;
    EXPECT_NE(out.find("decode bytes per token"), std::string::npos) << out;
    EXPECT_NE(out.find("repacked:  no"), std::string::npos) << out;
    EXPECT_NE(out.find("state:     not repacked; run macinfer-repack " + dir.string()),
              std::string::npos)
        << out;

    write_repack(dir);
    out = info(dir);
    EXPECT_NE(out.find("repacked:  " + (dir / "macinfer").string()), std::string::npos) << out;
    EXPECT_NE(out.find("state:     ready\n"), std::string::npos) << out;
    EXPECT_EQ(out.find("run macinfer-repack"), std::string::npos) << out;

    // New weights after the repack: the repack is still there, but it is due again.
    fs::last_write_time(dir / "config.json", fs::file_time_type::clock::now());
    out = info(dir);
    EXPECT_NE(out.find("repacked:  " + (dir / "macinfer").string()), std::string::npos) << out;
    EXPECT_NE(out.find("state:     repack due; run macinfer-repack " + dir.string()),
              std::string::npos)
        << out;

    // A stopped download needs the pull, not a repack of half a checkpoint.
    write_file(dir / "model-00002.safetensors.part", "half");
    out = info(dir);
    EXPECT_NE(out.find("state:     download stopped; run the same macinfer pull again"),
              std::string::npos)
        << out;
}

TEST(InfoCommand, QuotesAFolderWithASpace) {
    TempDir root;
    const fs::path dir = root / "my models" / "gpt-oss-20b";
    write_synthetic_gpt_oss(dir);
    const auto out = info(dir);
    EXPECT_NE(out.find("run macinfer-repack '" + dir.string() + "'"), std::string::npos) << out;
}

// A folder of each family that `chat` and `serve` run, first before and then after its repack.
// These folders hold no weights, so info prints no byte budget for them.
TEST(InfoCommand, DescribesAFolderOfEveryFamily) {
    struct Case {
        const char* model_type;
        const char* id;
    };
    for (const Case& family :
         {Case{"deepseek_v4", "deepseek-v4"}, Case{"inkling2_loop", "inkling-2-mini"},
          Case{"qwen4_moe", "qwen4"}, Case{"glm5_next", "glm5-next"}}) {
        TempDir root;
        const fs::path dir = root / family.id;
        write_model_folder(dir, family.model_type, false);
        auto out = info(dir);
        EXPECT_NE(out.find("folder:    " + dir.string() + "\n"), std::string::npos) << out;
        EXPECT_NE(out.find(std::string("family:    ") + family.id +
                           " (runs with chat, serve, generate and bench)\n"),
                  std::string::npos)
            << out;
        EXPECT_NE(out.find("size:      "), std::string::npos) << out;
        EXPECT_EQ(out.find("decode bytes per token"), std::string::npos) << out;
        EXPECT_NE(out.find("repacked:  no\n"), std::string::npos) << out;
        EXPECT_NE(out.find("source:    unknown; macinfer pull did not download this folder\n"),
                  std::string::npos)
            << out;
        EXPECT_NE(out.find("state:     not repacked; run macinfer-repack " + dir.string()),
                  std::string::npos)
            << out;

        write_model_folder(dir, family.model_type, true);
        const auto now = fs::file_time_type::clock::now();
        fs::last_write_time(dir / "config.json", now - std::chrono::hours(2));
        fs::last_write_time(dir / "macinfer" / "experts.json", now - std::chrono::hours(1));
        write_file(dir / ".macinfer-pull.json",
                   R"({"repo": "owner/model", "commit": "0123456789abcdef", "files": {}})");
        out = info(dir);
        EXPECT_NE(out.find("source:    owner/model@0123456\n"), std::string::npos) << out;
        EXPECT_NE(out.find("repacked:  " + (dir / "macinfer").string() + " ("), std::string::npos)
            << out;
        EXPECT_NE(out.find("state:     ready\n"), std::string::npos) << out;
    }
}

TEST(InfoCommand, NamesAFamilyThatMacInferDoesNotRun) {
    TempDir root;
    write_model_folder(root / "llama", "llama", false);
    const auto out = info(root / "llama");
    EXPECT_NE(out.find("family:    unknown; MacInfer does not run this model\n"), std::string::npos)
        << out;
}

TEST(InfoCommand, RefusesAFolderWithoutConfig) {
    TempDir root;
    const auto run = run_macinfer({"info", root.path().string()});
    EXPECT_EQ(run.exit_code, 1);
    EXPECT_NE(run.err.find("has no config.json"), std::string::npos) << run.err;
}

TEST(InfoCommand, RefusesAnUnknownOptionAndASecondFolder) {
    TempDir root;
    write_model_folder(root / "qwen4", "qwen4_moe", false);
    const auto dir = (root / "qwen4").string();
    EXPECT_EQ(run_macinfer({"info", dir, "--bogus"}).exit_code, 2);
    EXPECT_EQ(run_macinfer({"info", dir, dir}).exit_code, 2);
    EXPECT_EQ(run_macinfer({"info", dir, "--bandwidth"}).exit_code, 2);
}

} // namespace
} // namespace macinfer::test
