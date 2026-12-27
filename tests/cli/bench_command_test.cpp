// Tests for `macinfer bench` (src/cli/main.cpp, cmd_bench) that need no model weights: the
// errors for wrong arguments and for a folder without a model. The runs on real weights are in
// ADR-086.
#include <gtest/gtest.h>

#include <string>

#include "cli/run_macinfer.hpp"
#include "server/model_folders.hpp"
#include "test_support.hpp"

namespace macinfer::test {
namespace {

TEST(BenchCommand, NeedsAModelFolder) {
    const auto run = run_macinfer({"bench"});
    EXPECT_EQ(run.exit_code, 2);
    EXPECT_NE(run.err.find("macinfer bench <model_dir>"), std::string::npos) << run.err;
}

TEST(BenchCommand, RefusesAFolderWithoutAModel) {
    TempDir empty;
    const auto run = run_macinfer({"bench", empty.path().string()});
    EXPECT_EQ(run.exit_code, 1);
    EXPECT_NE(run.err.find("config.json"), std::string::npos) << run.err;
}

TEST(BenchCommand, RefusesAPromptAndUnknownOptions) {
    TempDir root;
    write_model_folder(root / "gpt-oss-20b", "gpt_oss", false);
    const std::string folder = (root / "gpt-oss-20b").string();

    auto run = run_macinfer({"bench", folder, "Explain hash tables."});
    EXPECT_EQ(run.exit_code, 2);
    EXPECT_NE(run.err.find("its prompt is fixed"), std::string::npos) << run.err;

    run = run_macinfer({"bench", folder, "--max-tokens", "10"});
    EXPECT_EQ(run.exit_code, 2);
    EXPECT_NE(run.err.find("unknown option --max-tokens"), std::string::npos) << run.err;

    run = run_macinfer({"bench", folder, "--cache-gb"});
    EXPECT_EQ(run.exit_code, 2);
    EXPECT_NE(run.err.find("--cache-gb needs a value"), std::string::npos) << run.err;
}

// strtod() reads "inf" and "1e999" as infinity, and an infinite cache size turned into an
// integer is undefined. The flags of every command share this check (number_flag).
TEST(BenchCommand, RefusesNumbersThatAreNotFinite) {
    TempDir root;
    write_model_folder(root / "gpt-oss-20b", "gpt_oss", false);
    for (const char* value : {"inf", "nan", "1e999"}) {
        const auto run =
            run_macinfer({"bench", (root / "gpt-oss-20b").string(), "--cache-gb", value});
        EXPECT_EQ(run.exit_code, 2) << value;
        EXPECT_NE(run.err.find("--cache-gb needs a number"), std::string::npos) << run.err;
    }
}

TEST(BenchCommand, CacheBonusRefusesUnsupportedFamily) {
    TempDir root;
    write_model_folder(root / "gpt-oss-20b", "gpt_oss", false);
    const auto run =
        run_macinfer({"bench", (root / "gpt-oss-20b").string(), "--cache-bonus", "0.32"});
    EXPECT_EQ(run.exit_code, 2);
    EXPECT_NE(run.err.find("--cache-bonus is for DeepSeek-V4 and Mistral 5 only"),
              std::string::npos)
        << run.err;
}

} // namespace
} // namespace macinfer::test
