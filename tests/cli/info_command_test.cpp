// Tests for the repack lines of `macinfer info` (src/cli/main.cpp, cmd_info). info gives the
// same state and the same advice as `macinfer models` (hub/model_store.hpp, ADR-088).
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

} // namespace
} // namespace macinfer::test
