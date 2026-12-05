// Tests for `macinfer models` (src/cli/main.cpp, cmd_models). They run the macinfer program as
// an app runs it, and read its output as an app reads it.
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>

#include "cli/run_macinfer.hpp"
#include "server/catalog.hpp"
#include "server/model_folders.hpp"
#include "test_support.hpp"

namespace macinfer::test {
namespace {

// Two model folders: DeepSeek-V4, repacked, and gpt-oss, which serve does not run.
void write_models(const TempDir& root) {
    write_model_folder(root / "deepseek-v4-flash", "deepseek_v4", true);
    write_model_folder(root / "gpt-oss-20b", "gpt_oss", false);
}

TEST(ModelsCommand, JsonListsTheFoldersOfDir) {
    TempDir root;
    write_models(root);
    const auto run = run_macinfer({"models", "--dir", root.path().string(), "--json"});
    ASSERT_EQ(run.exit_code, 0) << run.err;
    const auto json = nlohmann::ordered_json::parse(run.out);
    EXPECT_TRUE(json["server_version"].is_string());
    EXPECT_EQ(json["supported_families"], server::supported_families_json());
    ASSERT_EQ(json["models"].size(), 2u);
    const auto& deepseek = json["models"][0];
    EXPECT_EQ(deepseek["id"], "deepseek-v4-flash");
    EXPECT_EQ(deepseek["path"], (root / "deepseek-v4-flash").string());
    EXPECT_EQ(deepseek["family"], "deepseek-v4");
    EXPECT_EQ(deepseek["serve"], true);
    EXPECT_EQ(deepseek["repacked"], true);
    EXPECT_EQ(deepseek["default_effort"], "low");
    EXPECT_EQ(deepseek["default_context"], 65536);
    EXPECT_EQ(deepseek["default_thinking"], false);
    EXPECT_TRUE(deepseek["max_context"].is_null()) << "its config has only a model_type";
    EXPECT_EQ(deepseek["state"], "ready");
    EXPECT_TRUE(deepseek["bytes"].is_number_unsigned());
    EXPECT_TRUE(deepseek["repo"].is_null());
    const auto& gpt = json["models"][1];
    EXPECT_EQ(gpt["family"], "gpt-oss");
    EXPECT_EQ(gpt["serve"], false);
    EXPECT_EQ(gpt["repacked"], false);
    EXPECT_EQ(gpt["state"], "not_repacked");
    EXPECT_FALSE(gpt.contains("efforts"));
}

TEST(ModelsCommand, ShowsTheSourceOfPullAndAStoppedDownload) {
    TempDir root;
    write_model_folder(root / "gpt-oss-20b", "gpt_oss", true);
    write_file(root / "gpt-oss-20b" / ".macinfer-pull.json",
               R"({"repo": "openai/gpt-oss-20b", "commit": "6cee5e81ee83917806bb", "files": {}})");
    write_file(root / "gpt-oss-20b" / "model.safetensors.part", std::string(2'500'000, 'w'));

    const auto json = run_macinfer({"models", "--dir", root.path().string(), "--json"});
    ASSERT_EQ(json.exit_code, 0) << json.err;
    const auto model = nlohmann::json::parse(json.out)["models"][0];
    EXPECT_EQ(model["state"], "download_stopped");
    EXPECT_EQ(model["repo"], "openai/gpt-oss-20b");
    EXPECT_EQ(model["commit"], "6cee5e81ee83917806bb");
    EXPECT_GE(model["bytes"].get<std::uint64_t>(), 2'500'000u);

    const auto table = run_macinfer({"models", "--dir", root.path().string()});
    ASSERT_EQ(table.exit_code, 0) << table.err;
    for (const char* text :
         {"download stopped", "2.5 MB", "openai/gpt-oss-20b@6cee5e8", "in 1 folder",
          "macinfer rm <id>", "gpt-oss-20b: run the same macinfer pull again"}) {
        EXPECT_NE(table.out.find(text), std::string::npos) << text << " in:\n" << table.out;
    }
}

TEST(ModelsCommand, TheEnvironmentNamesTheFolderWithoutDir) {
    TempDir root;
    write_models(root);
    const auto run =
        run_macinfer({"models", "--json"}, {"MACINFER_MODELS_DIR=" + root.path().string()});
    ASSERT_EQ(run.exit_code, 0) << run.err;
    EXPECT_EQ(nlohmann::json::parse(run.out)["models"].size(), 2u);

    // --dir wins over the environment.
    TempDir empty;
    const auto chosen = run_macinfer({"models", "--dir", empty.path().string(), "--json"},
                                     {"MACINFER_MODELS_DIR=" + root.path().string()});
    ASSERT_EQ(chosen.exit_code, 0) << chosen.err;
    EXPECT_TRUE(nlohmann::json::parse(chosen.out)["models"].empty());
}

TEST(ModelsCommand, WithoutAFolderListsOnlyTheFamilies) {
    const auto run = run_macinfer({"models", "--json"});
    ASSERT_EQ(run.exit_code, 0) << run.err;
    const auto json = nlohmann::ordered_json::parse(run.out);
    EXPECT_EQ(json["supported_families"], server::supported_families_json());
    EXPECT_EQ(json["models"], nlohmann::ordered_json::array());
}

TEST(ModelsCommand, ListsTheFolderOfPullWithoutDir) {
    // `macinfer pull` fills ~/.macinfer/models when no folder is named, and models lists it.
    TempDir home;
    write_model_folder(home / ".macinfer" / "models" / "gpt-oss-20b", "gpt_oss", false);
    const auto run = run_macinfer({"models", "--json"}, {"HOME=" + home.path().string()});
    ASSERT_EQ(run.exit_code, 0) << run.err;
    const auto models = nlohmann::json::parse(run.out)["models"];
    ASSERT_EQ(models.size(), 1u) << run.out;
    EXPECT_EQ(models[0]["id"], "gpt-oss-20b");
}

TEST(ModelsCommand, PrintsATableWithoutJson) {
    TempDir root;
    write_models(root);
    const auto run = run_macinfer({"models", "--dir", root.path().string()});
    ASSERT_EQ(run.exit_code, 0) << run.err;
    for (const char* text :
         {"deepseek-v4", "inkling-2-mini", "low, high, max", "65536", "deepseek-v4-flash",
          "gpt-oss-20b", "state", "ready", "not repacked", "size", "source", "thinks by default",
          "max context", "in 2 folders"}) {
        EXPECT_NE(run.out.find(text), std::string::npos) << text << " in:\n" << run.out;
    }
    EXPECT_EQ(run.out.find('{'), std::string::npos) << "no JSON in the table";
    // The folder that needs a repack gets the command for that folder.
    EXPECT_NE(run.out.find("gpt-oss-20b: run macinfer-repack " + (root / "gpt-oss-20b").string()),
              std::string::npos)
        << run.out;
    EXPECT_EQ(run.out.find("deepseek-v4-flash: run"), std::string::npos) << "it is ready";
}

TEST(ModelsCommand, BadArgumentsFail) {
    EXPECT_EQ(run_macinfer({"models", "--bogus"}).exit_code, 2);
    EXPECT_EQ(run_macinfer({"models", "some-folder"}).exit_code, 2);
    EXPECT_EQ(run_macinfer({"models", "--dir"}).exit_code, 2);
    TempDir root;
    const auto missing = run_macinfer({"models", "--dir", (root / "missing").string(), "--json"});
    EXPECT_EQ(missing.exit_code, 1);
    EXPECT_NE(missing.err.find("is not a folder"), std::string::npos) << missing.err;
    EXPECT_TRUE(missing.out.empty()) << "no half JSON on stdout";
}

} // namespace
} // namespace macinfer::test
