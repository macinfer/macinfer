// Tests for `macinfer rm` (src/cli/main.cpp, cmd_rm; ADR-088). They run the macinfer program as
// a person or an app runs it: with a terminal that answers the question, or with --yes.
#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include "cli/run_macinfer.hpp"
#include "server/model_folders.hpp"
#include "test_support.hpp"

namespace macinfer::test {
namespace {

namespace fs = std::filesystem;

// A models folder with one model folder, "gpt-oss-20b", of 1,000 bytes of weights.
void write_models(const TempDir& root) {
    write_model_folder(root / "gpt-oss-20b", "gpt_oss", false);
    write_file(root / "gpt-oss-20b" / "model.safetensors", std::string(1000, 'w'));
}

TEST(RmCommand, NeedsOneModel) {
    TempDir root;
    for (const auto& args :
         {std::vector<std::string>{"rm"},
          std::vector<std::string>{"rm", "a", "b", "--dir", root.path().string()}}) {
        const auto run = run_macinfer(args);
        EXPECT_EQ(run.exit_code, 2);
        EXPECT_NE(run.err.find("macinfer rm <model>"), std::string::npos) << run.err;
    }
    EXPECT_EQ(run_macinfer({"rm", "gpt-oss-20b", "--bogus"}).exit_code, 2);
}

TEST(RmCommand, NeedsYesWhenNobodyCanAnswer) {
    TempDir root;
    write_models(root);
    const auto run = run_macinfer({"rm", "gpt-oss-20b", "--dir", root.path().string()});
    EXPECT_EQ(run.exit_code, 2);
    EXPECT_NE(run.err.find("--yes"), std::string::npos) << run.err;
    EXPECT_TRUE(fs::exists(root / "gpt-oss-20b" / "model.safetensors"));
}

TEST(RmCommand, DeletesWithYes) {
    TempDir root;
    write_models(root);
    const auto run = run_macinfer({"rm", "gpt-oss-20b", "--dir", root.path().string(), "--yes"});
    ASSERT_EQ(run.exit_code, 0) << run.err;
    EXPECT_NE(run.out.find("deleted " + (root / "gpt-oss-20b").string() + " (1.0 KB)"),
              std::string::npos)
        << run.out;
    EXPECT_FALSE(fs::exists(root / "gpt-oss-20b"));
}

TEST(RmCommand, AsksInATerminal) {
    TempDir root;
    write_models(root);
    // Enter alone, or any other answer than y or yes, keeps the folder.
    for (const char* typed : {"\n", "n\n", "nope\n"}) {
        const auto kept =
            run_macinfer_in_terminal({"rm", "gpt-oss-20b", "--dir", root.path().string()}, typed);
        EXPECT_EQ(kept.exit_code, 1) << kept.err;
        EXPECT_NE(kept.out.find("[y/N]"), std::string::npos) << kept.out;
        EXPECT_NE(kept.out.find("nothing deleted"), std::string::npos) << kept.out;
        EXPECT_TRUE(fs::exists(root / "gpt-oss-20b" / "model.safetensors")) << typed;
    }
    const auto deleted =
        run_macinfer_in_terminal({"rm", "gpt-oss-20b", "--dir", root.path().string()}, "Yes\n");
    ASSERT_EQ(deleted.exit_code, 0) << deleted.err;
    EXPECT_NE(deleted.out.find("delete " + (root / "gpt-oss-20b").string() + " (1.0 KB)?"),
              std::string::npos)
        << deleted.out;
    EXPECT_FALSE(fs::exists(root / "gpt-oss-20b"));
}

TEST(RmCommand, TakesARepoIdAndTheFolderOfTheEnvironment) {
    TempDir root;
    write_models(root);
    const auto run = run_macinfer({"rm", "openai/gpt-oss-20b", "--yes"},
                                  {"MACINFER_MODELS_DIR=" + root.path().string()});
    ASSERT_EQ(run.exit_code, 0) << run.err;
    EXPECT_FALSE(fs::exists(root / "gpt-oss-20b"));
}

TEST(RmCommand, UsesTheFolderOfPullWithoutDir) {
    TempDir home;
    const fs::path models = home / ".macinfer" / "models";
    write_model_folder(models / "inkling-2-mini", "inkling2", false);
    const auto run =
        run_macinfer({"rm", "inkling-2-mini", "--yes"}, {"HOME=" + home.path().string()});
    ASSERT_EQ(run.exit_code, 0) << run.err;
    EXPECT_FALSE(fs::exists(models / "inkling-2-mini"));
}

TEST(RmCommand, RefusesAFolderThatIsNotAModelFolder) {
    TempDir root;
    fs::create_directories(root / "photos");
    write_file(root / "photos" / "cat.jpg", "x");
    const auto run = run_macinfer({"rm", "photos", "--dir", root.path().string(), "--yes"});
    EXPECT_EQ(run.exit_code, 1);
    EXPECT_NE(run.err.find("is not a model folder"), std::string::npos) << run.err;
    EXPECT_TRUE(fs::exists(root / "photos" / "cat.jpg"));

    const auto missing =
        run_macinfer({"rm", "gpt-oss-20b", "--dir", root.path().string(), "--yes"});
    EXPECT_EQ(missing.exit_code, 1);
    EXPECT_NE(missing.err.find("has no model folder"), std::string::npos) << missing.err;
}

TEST(RmCommand, RefusesAPathAHiddenNameAndARevision) {
    TempDir root;
    write_models(root);
    const std::string folder = (root / "gpt-oss-20b").string();
    for (const std::string& text : {folder, std::string(".."), std::string(".gpt-oss-20b"),
                                    std::string("openai/gpt-oss-20b@main")}) {
        const auto run = run_macinfer({"rm", text, "--dir", root.path().string(), "--yes"});
        EXPECT_EQ(run.exit_code, 2) << text;
        EXPECT_FALSE(run.err.empty()) << text;
    }
    EXPECT_TRUE(fs::exists(root / "gpt-oss-20b" / "model.safetensors"));
    const auto path = run_macinfer({"rm", folder, "--dir", root.path().string(), "--yes"});
    EXPECT_NE(path.err.find("is a path"), std::string::npos) << path.err;
}

TEST(RmCommand, DeletesOnlyTheLinkOfALinkedFolder) {
    TempDir models;
    TempDir elsewhere;
    write_models(elsewhere);
    fs::create_directory_symlink(elsewhere / "gpt-oss-20b", models / "gpt-oss-20b");
    const auto run = run_macinfer({"rm", "gpt-oss-20b", "--dir", models.path().string(), "--yes"});
    ASSERT_EQ(run.exit_code, 0) << run.err;
    EXPECT_NE(run.out.find("the link"), std::string::npos) << run.out;
    EXPECT_FALSE(fs::exists(fs::symlink_status(models / "gpt-oss-20b")));
    EXPECT_TRUE(fs::exists(elsewhere / "gpt-oss-20b" / "model.safetensors"));
}

} // namespace
} // namespace macinfer::test
