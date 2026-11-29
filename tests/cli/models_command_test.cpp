// Tests for `macinfer models` (src/cli/main.cpp, cmd_models). They run the macinfer program as
// an app runs it, and read its output as an app reads it.
#include <gtest/gtest.h>

#include <array>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <spawn.h>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "server/catalog.hpp"
#include "server/model_folders.hpp"
#include "test_support.hpp"

extern char** environ;

namespace macinfer::test {
namespace {

struct ProgramRun {
    int exit_code = -1;
    std::string out;
    std::string err;
};

// Reads a pipe to its end.
std::string read_all(int fd) {
    std::string text;
    std::array<char, 4096> buffer{};
    for (ssize_t got; (got = ::read(fd, buffer.data(), buffer.size())) > 0;) {
        text.append(buffer.data(), static_cast<std::size_t>(got));
    }
    ::close(fd);
    return text;
}

// Runs `macinfer <args>` to its end. The environment is the test's without MACINFER_MODELS_DIR,
// plus `env` ("NAME=value" entries). The outputs are small, so reading stdout first and then
// stderr cannot fill a pipe.
ProgramRun run_macinfer(const std::vector<std::string>& args,
                        const std::vector<std::string>& env = {}) {
    std::vector<std::string> environment;
    for (char** entry = environ; *entry != nullptr; ++entry) {
        if (!std::string_view(*entry).starts_with("MACINFER_MODELS_DIR=")) {
            environment.emplace_back(*entry);
        }
    }
    environment.insert(environment.end(), env.begin(), env.end());
    std::vector<std::string> words = {MACINFER_CLI_PATH};
    words.insert(words.end(), args.begin(), args.end());
    const auto pointers = [](std::vector<std::string>& texts) {
        std::vector<char*> out;
        out.reserve(texts.size() + 1);
        for (auto& text : texts) {
            out.push_back(text.data());
        }
        out.push_back(nullptr);
        return out;
    };
    auto argv = pointers(words);
    auto envp = pointers(environment);

    ProgramRun run;
    std::array<int, 2> out{};
    std::array<int, 2> err{};
    if (::pipe(out.data()) != 0 || ::pipe(err.data()) != 0) {
        ADD_FAILURE() << "pipe: " << std::strerror(errno);
        return run;
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, out[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, err[1], STDERR_FILENO);
    for (const int fd : {out[0], out[1], err[0], err[1]}) {
        posix_spawn_file_actions_addclose(&actions, fd);
    }
    pid_t pid = -1;
    const int spawned = ::posix_spawn(&pid, argv[0], &actions, nullptr, argv.data(), envp.data());
    posix_spawn_file_actions_destroy(&actions);
    ::close(out[1]);
    ::close(err[1]);
    run.out = read_all(out[0]);
    run.err = read_all(err[0]);
    if (spawned != 0) {
        ADD_FAILURE() << "cannot start " << words[0] << ": " << std::strerror(spawned);
        return run;
    }
    int status = 0;
    if (::waitpid(pid, &status, 0) == pid && WIFEXITED(status)) {
        run.exit_code = WEXITSTATUS(status);
    }
    return run;
}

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
    const auto& gpt = json["models"][1];
    EXPECT_EQ(gpt["family"], "gpt-oss");
    EXPECT_EQ(gpt["serve"], false);
    EXPECT_EQ(gpt["repacked"], false);
    EXPECT_FALSE(gpt.contains("efforts"));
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

TEST(ModelsCommand, PrintsATableWithoutJson) {
    TempDir root;
    write_models(root);
    const auto run = run_macinfer({"models", "--dir", root.path().string()});
    ASSERT_EQ(run.exit_code, 0) << run.err;
    for (const char* text :
         {"deepseek-v4", "inkling-2-mini", "low, high, max", "65536", "deepseek-v4-flash",
          "gpt-oss-20b", "repacked", "thinks by default", "max context"}) {
        EXPECT_NE(run.out.find(text), std::string::npos) << text << " in:\n" << run.out;
    }
    EXPECT_EQ(run.out.find('{'), std::string::npos) << "no JSON in the table";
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
