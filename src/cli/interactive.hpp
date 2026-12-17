// Interactive CLI flows for pull, chat, and serve (design doc: Repository layout, cli/).
//
// Keeps the model-resolution rules, hardware-aware catalog labels, installed-model menus,
// thinking-mode options, and coding-agent setup snippets out of main.cpp so each flow is
// easy to read and unit-test without Metal or network access.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli/prompt.hpp"
#include "hub/catalog.hpp"
#include "model/family.hpp"
#include "server/catalog.hpp"

namespace macinfer::cli {

// Resolves a user model argument to a folder path. Existing directory paths pass through
// unchanged. Short names (such as "qwen4-35b-a3b-fp8") and Hugging Face repo ids resolve
// inside models_dir when a matching folder exists there.
std::filesystem::path resolve_model_arg(std::string_view arg,
                                        const std::filesystem::path& models_dir);

// Free space in bytes on the filesystem that holds dir (walks up to the nearest existing
// ancestor when dir does not exist yet). Returns nullopt when the query fails.
std::optional<std::uint64_t> free_disk_bytes(const std::filesystem::path& dir);

// Result of building the interactive `macinfer pull` menu. The last entry is always a
// custom Hugging Face repo prompt.
struct PullMenu {
    std::vector<Choice> choices;
    std::size_t default_index = 0;
};

PullMenu build_pull_menu(std::span<const hub::CatalogModel> catalog,
                         std::span<const server::ModelFolder> installed,
                         std::optional<std::uint64_t> ram_bytes,
                         std::optional<std::uint64_t> free_ssd_bytes);

// Result of building the installed-model menu for `chat` or `serve`. When for_serve is true,
// the last entry lets the user start the server unloaded.
struct InstalledMenu {
    std::vector<Choice> choices;
    std::size_t default_index = 0;
    bool has_usable_model = false;
};

InstalledMenu build_installed_menu(std::span<const server::ModelFolder> installed, bool for_serve);

// Asks for the thinking mode of a chat-capable model family. Returns nullopt on cancel, an
// empty string when the family's built-in default should be used, or the --effort flag value.
std::optional<std::string> prompt_chat_effort(Prompter& prompter, ModelFamily family);

enum class CodingAgent {
    None,
    ClaudeCode,
    Codex,
    OpenCode,
    Fx,
    Pi,
    DeepseekHarness,
    KiloCode,
    Zed,
};

struct AgentChoiceResult {
    CodingAgent agent = CodingAgent::None;
    bool copy_to_clipboard = false;
};

// Asks whether to display a setup snippet for a coding agent when `serve` starts.
std::optional<AgentChoiceResult> prompt_coding_agent(Prompter& prompter);

// Formats the copy-paste setup instructions for `agent`, pre-filled with the running
// model folder id, bound port, and context window.
std::string format_agent_setup(CodingAgent agent, std::string_view model_id, int port,
                               int context_window = 65536);

// Copies text to the macOS clipboard via pbcopy. Returns true on success.
bool copy_to_clipboard(std::string_view text);

// Formats an equivalent non-interactive CLI command line for printing in dim text.
std::string format_running_command(std::span<const std::string> words);

} // namespace macinfer::cli
