// Tests for the interactive CLI prompter, model resolution, hardware-aware pull menu,
// installed-model menus, thinking-mode prompt, and coding-agent setup snippets
// (src/cli/prompt.hpp and src/cli/interactive.hpp).
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "cli/interactive.hpp"
#include "cli/prompt.hpp"
#include "cli/run_macinfer.hpp"
#include "core/file_io.hpp"
#include "test_support.hpp"

namespace macinfer::test {
namespace {

namespace fs = std::filesystem;

using cli::Choice;
using cli::CodingAgent;
using cli::Prompter;

TEST(CliPrompter, SelectPicksDefaultNumberAndHandlesInvalidOrDisabled) {
    const std::vector<Choice> choices = {
        {"alpha", "disabled item", true},
        {"beta", "first usable", false},
        {"gamma", "second usable", false},
    };
    {
        std::istringstream in("\n");
        std::ostringstream out;
        Prompter p(in, out);
        // Default 0 is disabled, so select moves to index 1.
        EXPECT_EQ(p.select("Pick one:", choices, 0), 1U);
    }
    {
        std::istringstream in("1\nbogus\n9\n3\n");
        std::ostringstream out;
        Prompter p(in, out);
        EXPECT_EQ(p.select("Pick one:", choices, 1), 2U);
        EXPECT_NE(out.str().find("unavailable"), std::string::npos);
    }
    {
        std::istringstream in("q\n");
        std::ostringstream out;
        Prompter p(in, out);
        EXPECT_EQ(p.select("Pick one:", choices, 1), std::nullopt);
    }
}

TEST(CliPrompter, ConfirmAndInputHonorDefaultsAndCancel) {
    {
        std::istringstream in("\n");
        std::ostringstream out;
        Prompter p(in, out);
        EXPECT_EQ(p.confirm("Continue?", true), true);
    }
    {
        std::istringstream in("maybe\nno\n");
        std::ostringstream out;
        Prompter p(in, out);
        EXPECT_EQ(p.confirm("Continue?", true), false);
    }
    {
        std::istringstream in("  \n");
        std::ostringstream out;
        Prompter p(in, out);
        EXPECT_EQ(p.input("Port", "8741"), "8741");
    }
    {
        std::istringstream in("  owner/repo@main  \n");
        std::ostringstream out;
        Prompter p(in, out);
        EXPECT_EQ(p.input("Repo"), "owner/repo@main");
    }
    {
        std::istringstream in("");
        std::ostringstream out;
        Prompter p(in, out);
        EXPECT_EQ(p.input("Repo"), std::nullopt);
    }
}

TEST(CliInteractive, ResolvesShortModelNamesAndRepoIds) {
    TempDir models;
    const fs::path qwen = models / "qwen4-35b-a3b-fp8";
    const fs::path direct = models / "direct-folder";
    fs::create_directories(qwen);
    fs::create_directories(direct);

    EXPECT_EQ(cli::resolve_model_arg(direct.string(), models.path()), direct);
    EXPECT_EQ(cli::resolve_model_arg("qwen4-35b-a3b-fp8", models.path()), qwen);
    EXPECT_EQ(cli::resolve_model_arg("Qwen/Qwen4-35B-A3B-FP8", models.path()), qwen);
    // Missing name stays untouched so callers still report the original argument.
    EXPECT_EQ(cli::resolve_model_arg("missing-model", models.path()), fs::path("missing-model"));
    // Absolute paths never fall back into models_dir.
    EXPECT_EQ(cli::resolve_model_arg("/nonexistent/qwen4-35b-a3b-fp8", models.path()),
              fs::path("/nonexistent/qwen4-35b-a3b-fp8"));
}

TEST(CliInteractive, PullMenuAnnotatesHardwareFitDiskSpaceAndInstalledState) {
    const auto catalog = hub::catalog_models();
    std::vector<server::ModelFolder> installed;
    server::ModelFolder qwen_local;
    qwen_local.id = "qwen4-35b-a3b-fp8";
    qwen_local.family = ModelFamily::Qwen4;
    qwen_local.disk.bytes = 118'000'000'000ULL;
    qwen_local.disk.state = hub::FolderState::Ready;
    installed.push_back(qwen_local);

    constexpr std::uint64_t k24GB = std::uint64_t{24} * 1024 * 1024 * 1024;
    constexpr std::uint64_t k80GBFree = 80'000'000'000ULL;
    const cli::PullMenu menu = cli::build_pull_menu(catalog, installed, k24GB, k80GBFree);

    ASSERT_EQ(menu.choices.size(), catalog.size() + 1U);
    EXPECT_EQ(menu.choices.back().label, "Custom Hugging Face repo...");

    bool saw_installed_qwen = false;
    bool saw_glm_ram_warning = false;
    bool saw_m5_flash_ram_warning = false;
    bool saw_m5_nano_ram_warning = false;
    bool saw_deepseek_ssd_warning = false;
    for (const auto& c : menu.choices) {
        if (c.label == "qwen4-35b-a3b-fp8") {
            saw_installed_qwen = c.detail.find("installed") != std::string::npos;
        }
        if (c.label == "glm-5.3-flash") {
            saw_glm_ram_warning = c.detail.find("128 GB+ RAM") != std::string::npos;
        }
        if (c.label == "mistral-5-flash") {
            saw_m5_flash_ram_warning = c.detail.find("64 GB+ RAM") != std::string::npos;
        }
        if (c.label == "mistral-5-nano") {
            saw_m5_nano_ram_warning = c.detail.find("GB+ RAM") != std::string::npos;
        }
        if (c.label == "deepseek-v4-flash-0731") {
            saw_deepseek_ssd_warning = c.detail.find("free SSD") != std::string::npos;
        }
    }
    EXPECT_TRUE(saw_installed_qwen);
    EXPECT_TRUE(saw_glm_ram_warning);
    EXPECT_TRUE(saw_m5_flash_ram_warning);
    EXPECT_FALSE(saw_m5_nano_ram_warning);
    EXPECT_TRUE(saw_deepseek_ssd_warning);
    // Default should pick a model that fits 24 GB RAM and 80 GB free SSD and is not installed.
    EXPECT_LT(menu.default_index, catalog.size());
    EXPECT_NE(menu.choices[menu.default_index].label, "qwen4-35b-a3b-fp8");
}

TEST(CliInteractive, InstalledMenuDisablesGptOssAndAddsUnloadedOptionForServe) {
    server::ModelFolder gpt;
    gpt.id = "gpt-oss-20b";
    gpt.family = ModelFamily::GptOss;
    gpt.disk.state = hub::FolderState::Ready;
    gpt.disk.bytes = 14'000'000'000ULL;

    server::ModelFolder gemma;
    gemma.id = "gemma-4-26b-a4b-it";
    gemma.family = ModelFamily::Gemma4;
    gemma.disk.state = hub::FolderState::Ready;
    gemma.disk.bytes = 102'000'000'000ULL;

    const std::vector<server::ModelFolder> folders = {gpt, gemma};
    const auto chat_menu = cli::build_installed_menu(folders, false);
    ASSERT_EQ(chat_menu.choices.size(), 2U);
    EXPECT_TRUE(chat_menu.choices[0].disabled);
    EXPECT_NE(chat_menu.choices[0].detail.find("generate only"), std::string::npos);
    EXPECT_FALSE(chat_menu.choices[1].disabled);
    EXPECT_EQ(chat_menu.default_index, 1U);
    EXPECT_TRUE(chat_menu.has_usable_model);

    const auto serve_menu = cli::build_installed_menu(folders, true);
    ASSERT_EQ(serve_menu.choices.size(), 3U);
    EXPECT_EQ(serve_menu.choices[2].label, "Start unloaded");
    EXPECT_EQ(serve_menu.default_index, 1U);
}

TEST(CliInteractive, PromptChatEffortReturnsDefaultOrFlagValue) {
    {
        std::istringstream in("\n");
        std::ostringstream out;
        Prompter p(in, out);
        EXPECT_EQ(cli::prompt_chat_effort(p, ModelFamily::Qwen4), "");
    }
    {
        std::istringstream in("2\n");
        std::ostringstream out;
        Prompter p(in, out);
        EXPECT_EQ(cli::prompt_chat_effort(p, ModelFamily::Qwen4), "off");
    }
    {
        std::istringstream in("2\n");
        std::ostringstream out;
        Prompter p(in, out);
        EXPECT_EQ(cli::prompt_chat_effort(p, ModelFamily::Gemma4), "high");
    }
}

TEST(CliInteractive, CodingAgentSnippetsUseModelIdPortAndContext) {
    const std::string claude =
        cli::format_agent_setup(CodingAgent::ClaudeCode, "qwen4-35b-a3b-fp8", 8741, 32768);
    EXPECT_NE(claude.find("http://127.0.0.1:8741"), std::string::npos);
    EXPECT_NE(claude.find("ANTHROPIC_MODEL=qwen4-35b-a3b-fp8"), std::string::npos);

    const std::string codex =
        cli::format_agent_setup(CodingAgent::Codex, "gemma-4-26b-a4b-it", 8742, 32768);
    EXPECT_NE(codex.find("http://127.0.0.1:8742/v1"), std::string::npos);
    EXPECT_NE(codex.find("model_context_window = 32768"), std::string::npos);
    EXPECT_NE(codex.find("model = \"gemma-4-26b-a4b-it\""), std::string::npos);

    for (const CodingAgent agent :
         {CodingAgent::OpenCode, CodingAgent::Fx, CodingAgent::Pi, CodingAgent::DeepseekHarness,
          CodingAgent::KiloCode, CodingAgent::Zed}) {
        const std::string snippet = cli::format_agent_setup(agent, "inkling-2-mini", 9000, 65536);
        EXPECT_NE(snippet.find("inkling-2-mini"), std::string::npos);
        EXPECT_NE(snippet.find("9000"), std::string::npos);
    }

    std::istringstream in("2\nn\n");
    std::ostringstream out;
    Prompter p(in, out);
    const auto picked = cli::prompt_coding_agent(p);
    ASSERT_TRUE(picked);
    EXPECT_EQ(picked->agent, CodingAgent::ClaudeCode);
    EXPECT_FALSE(picked->copy_to_clipboard);
}

TEST(CliInteractive, FormatRunningCommandQuotesSpaces) {
    const std::vector<std::string> words = {"generate", "gpt-oss-20b", "Hello world"};
    EXPECT_EQ(cli::format_running_command(words),
              "Running: macinfer generate gpt-oss-20b 'Hello world'");
}

TEST(CliInteractive, ChatAndServeResolveShortModelNameFromEnvModelsDir) {
    TempDir models;
    const fs::path folder = models / "my-gpt-oss";
    fs::create_directories(folder);
    ASSERT_TRUE(write_text_file(folder / "config.json", R"({"model_type":"gpt_oss"})"));

    const std::vector<std::string> env = {"MACINFER_MODELS_DIR=" + models.path().string()};
    // Short name resolves into MACINFER_MODELS_DIR and reports the resolved folder family.
    const auto chat = run_macinfer({"chat", "my-gpt-oss"}, env);
    EXPECT_EQ(chat.exit_code, 2);
    EXPECT_NE(chat.err.find(folder.string()), std::string::npos) << chat.err;

    const auto serve = run_macinfer({"serve", "my-gpt-oss"}, env);
    EXPECT_EQ(serve.exit_code, 2);
    EXPECT_NE(serve.err.find(folder.string()), std::string::npos) << serve.err;
}

} // namespace
} // namespace macinfer::test
