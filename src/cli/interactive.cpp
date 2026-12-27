// Interactive CLI flows for pull, chat, and serve (design doc: Repository layout, cli/).
#include "cli/interactive.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <format>

#include "hub/model_store.hpp"

namespace macinfer::cli {
namespace {

constexpr double kGB = 1e9;

std::string shell_quote(std::string_view text) {
    const bool plain = !text.empty() && std::ranges::all_of(text, [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '/' || c == '.' ||
               c == '_' || c == '-' || c == '~' || c == '+';
    });
    if (plain) {
        return std::string(text);
    }
    std::string quoted = "'";
    for (const char c : text) {
        quoted += c == '\'' ? std::string("'\\''") : std::string(1, c);
    }
    return quoted + "'";
}

const server::ModelFolder* find_installed(std::span<const server::ModelFolder> installed,
                                          std::string_view id) {
    for (const auto& folder : installed) {
        if (folder.id == id) {
            return &folder;
        }
    }
    return nullptr;
}

double recommended_ram_gb(ModelFamily family) {
    switch (family) {
    case ModelFamily::GptOss:
    case ModelFamily::Inkling2:
        return 16.0;
    case ModelFamily::Qwen4:
    case ModelFamily::Gemma4:
    case ModelFamily::DeepseekV4:
    case ModelFamily::Mistral5:
        return 24.0;
    case ModelFamily::Glm5Next:
        return 128.0;
    case ModelFamily::Unknown:
        return 24.0;
    }
    return 24.0;
}

std::string_view family_role(ModelFamily family) {
    switch (family) {
    case ModelFamily::Inkling2:
        return "fast coding";
    case ModelFamily::Qwen4:
        return "coding";
    case ModelFamily::Gemma4:
        return "general";
    case ModelFamily::DeepseekV4:
        return "284B frontier";
    case ModelFamily::GptOss:
        return "fast single prompt";
    case ModelFamily::Glm5Next:
        return "large MoE";
    case ModelFamily::Mistral5:
        return "hybrid MoE";
    case ModelFamily::Unknown:
        return "";
    }
    return "";
}

} // namespace

std::filesystem::path resolve_model_arg(std::string_view arg,
                                        const std::filesystem::path& models_dir) {
    if (arg.empty()) {
        return {};
    }
    const std::filesystem::path direct(arg);
    std::error_code error;
    if (std::filesystem::is_directory(direct, error)) {
        return direct;
    }
    if (models_dir.empty() || direct.is_absolute() || arg.starts_with("./") ||
        arg.starts_with("../") || arg == "." || arg == "..") {
        return direct;
    }
    const std::filesystem::path by_name = models_dir / direct;
    if (std::filesystem::is_directory(by_name, error)) {
        return by_name;
    }
    if (auto normalized = hub::model_folder_name(arg); normalized) {
        const std::filesystem::path candidate = models_dir / *normalized;
        if (std::filesystem::is_directory(candidate, error)) {
            return candidate;
        }
    }
    return direct;
}

std::optional<std::uint64_t> free_disk_bytes(const std::filesystem::path& dir) {
    if (dir.empty()) {
        return std::nullopt;
    }
    std::filesystem::path probe = dir;
    std::error_code error;
    while (!probe.empty() && !std::filesystem::exists(probe, error)) {
        const std::filesystem::path parent = probe.parent_path();
        if (parent == probe) {
            break;
        }
        probe = parent;
    }
    if (probe.empty()) {
        return std::nullopt;
    }
    const auto info = std::filesystem::space(probe, error);
    if (error) {
        return std::nullopt;
    }
    return static_cast<std::uint64_t>(info.available);
}

PullMenu build_pull_menu(std::span<const hub::CatalogModel> catalog,
                         std::span<const server::ModelFolder> installed,
                         std::optional<std::uint64_t> ram_bytes,
                         std::optional<std::uint64_t> free_ssd_bytes) {
    PullMenu menu;
    menu.choices.reserve(catalog.size() + 1);
    const double ram_gb =
        ram_bytes ? static_cast<double>(*ram_bytes) / (1024.0 * 1024.0 * 1024.0) : 0.0;
    const double free_gb = free_ssd_bytes ? static_cast<double>(*free_ssd_bytes) / kGB : -1.0;

    std::optional<std::size_t> best_new_fit;
    std::optional<std::size_t> first_fit;
    for (std::size_t i = 0; i < catalog.size(); ++i) {
        const auto& model = catalog[i];
        const auto* local = find_installed(installed, model.id);
        const double need_ram = model.recommended_ram_gb > 0.0 ? model.recommended_ram_gb
                                                               : recommended_ram_gb(model.family);
        const bool ram_tight = ram_gb > 0.0 && ram_gb + 1.0 < need_ram;

        double need_ssd_gb = model.download_gb + model.repack_gb;
        if (local != nullptr) {
            if (local->disk.state == hub::FolderState::Ready) {
                need_ssd_gb = 0.0;
            } else if (local->disk.state == hub::FolderState::NotRepacked ||
                       local->disk.state == hub::FolderState::RepackDue) {
                need_ssd_gb = model.repack_gb;
            }
        }
        const bool low_ssd = free_gb >= 0.0 && need_ssd_gb > free_gb;

        std::string detail;
        if (local != nullptr) {
            switch (local->disk.state) {
            case hub::FolderState::Ready:
                detail = std::format("installed ({})", hub::size_text(local->disk.bytes));
                break;
            case hub::FolderState::DownloadStopped:
                detail =
                    std::format("download stopped ({}), resume", hub::size_text(local->disk.bytes));
                break;
            case hub::FolderState::NotRepacked:
            case hub::FolderState::RepackDue:
                detail =
                    std::format("downloaded ({}), needs repack", hub::size_text(local->disk.bytes));
                break;
            }
        } else {
            detail =
                std::format("{:.0f} GB + {:.0f} GB repack", model.download_gb, model.repack_gb);
        }

        if (const auto role = family_role(model.family); !role.empty()) {
            detail += ", " + std::string(role);
        }
        if (ram_tight) {
            detail += std::format(", needs {:.0f} GB+ RAM", need_ram);
        }
        if (low_ssd) {
            detail +=
                std::format(", needs {:.0f} GB free SSD ({:.0f} GB free)", need_ssd_gb, free_gb);
        }

        const bool fits = !ram_tight && !low_ssd;
        if (fits && !first_fit) {
            first_fit = i;
        }
        if (fits && local == nullptr && !best_new_fit) {
            best_new_fit = i;
        }
        menu.choices.push_back(Choice{.label = std::string(model.id), .detail = detail});
    }

    menu.choices.push_back(Choice{.label = "Custom Hugging Face repo...",
                                  .detail = "enter owner/name or owner/name@revision"});
    if (best_new_fit) {
        menu.default_index = *best_new_fit;
    } else if (first_fit) {
        menu.default_index = *first_fit;
    } else {
        menu.default_index = 0;
    }
    return menu;
}

InstalledMenu build_installed_menu(std::span<const server::ModelFolder> installed, bool for_serve) {
    InstalledMenu menu;
    menu.choices.reserve(installed.size() + (for_serve ? 1U : 0U));
    std::optional<std::size_t> first_ready;
    std::optional<std::size_t> first_enabled;

    for (std::size_t i = 0; i < installed.size(); ++i) {
        const auto& folder = installed[i];
        const bool supported = server::served_family(folder.family) != nullptr;
        std::string detail = std::format("{}, {}", hub::size_text(folder.disk.bytes),
                                         hub::folder_state_text(folder.disk.state));
        if (!supported) {
            detail += folder.family == ModelFamily::GptOss ? ", generate only" : ", unsupported";
        }
        menu.choices.push_back(
            Choice{.label = folder.id, .detail = detail, .disabled = !supported});
        if (supported) {
            menu.has_usable_model = true;
            if (!first_enabled) {
                first_enabled = i;
            }
            if (folder.disk.state == hub::FolderState::Ready && !first_ready) {
                first_ready = i;
            }
        }
    }

    if (for_serve) {
        const std::size_t unloaded_index = menu.choices.size();
        menu.choices.push_back(Choice{.label = "Start unloaded",
                                      .detail = "load a model later with POST /macinfer/v1/model"});
        if (!first_enabled) {
            first_enabled = unloaded_index;
        }
    }

    if (first_ready) {
        menu.default_index = *first_ready;
    } else if (first_enabled) {
        menu.default_index = *first_enabled;
    }
    return menu;
}

std::optional<std::string> prompt_chat_effort(Prompter& prompter, ModelFamily family) {
    struct EffortOption {
        Choice choice;
        std::string_view flag_value; // empty means keep command default
    };
    std::vector<EffortOption> options;
    switch (family) {
    case ModelFamily::DeepseekV4:
        options = {
            {{"Fast answers", "no thinking (default)"}, ""},
            {{"Thinking mode (high)", "reasons before answering"}, "high"},
            {{"Thinking mode (low)", "short reasoning"}, "low"},
        };
        break;
    case ModelFamily::Inkling2:
        options = {
            {{"Thinking mode (high)", "default for Inkling-2-Mini"}, ""},
            {{"Fast answers", "no thinking (--effort none)"}, "none"},
            {{"Thinking mode (low)", "short reasoning"}, "low"},
        };
        break;
    case ModelFamily::Qwen4:
        options = {
            {{"Thinking mode (high)", "default for Qwen 4"}, ""},
            {{"Fast answers", "no thinking (--effort off)"}, "off"},
            {{"Thinking mode (low)", "short reasoning"}, "low"},
        };
        break;
    case ModelFamily::Glm5Next:
        options = {
            {{"Thinking mode (max)", "default for GLM-5.3-Flash"}, ""},
            {{"Fast answers", "no thinking (--effort off)"}, "off"},
            {{"Thinking mode (low)", "short reasoning"}, "low"},
        };
        break;
    case ModelFamily::Gemma4:
        options = {
            {{"Fast answers", "no thinking (default)"}, ""},
            {{"Thinking mode (high)", "reasons before answering"}, "high"},
        };
        break;
    case ModelFamily::Mistral5:
        options = {
            {{"Thinking mode (high)", "default for Mistral 5"}, ""},
            {{"Thinking mode (max)", "deeper reasoning"}, "max"},
            {{"Thinking mode (low)", "short reasoning"}, "low"},
            {{"Fast answers", "no thinking (--effort off)"}, "off"},
        };
        break;
    case ModelFamily::GptOss:
    case ModelFamily::Unknown:
        return std::string{};
    }

    std::vector<Choice> choices;
    choices.reserve(options.size());
    for (const auto& opt : options) {
        choices.push_back(opt.choice);
    }
    const auto picked = prompter.select("Choose chat mode:", choices, 0);
    if (!picked) {
        return std::nullopt;
    }
    return std::string(options[*picked].flag_value);
}

std::optional<AgentChoiceResult> prompt_coding_agent(Prompter& prompter) {
    const std::vector<Choice> choices = {
        {"Skip", "just start the server"},
        {"Claude Code", "Anthropic Messages API (tested)"},
        {"Codex", "OpenAI Responses API (tested)"},
        {"OpenCode", "Anthropic-compatible provider (tested)"},
        {"fx", "OpenAI Chat Completions API (tested)"},
        {"Pi", "Anthropic Messages API (tested)"},
        {"DeepSeek Harness", "desktop app patch (tested)"},
        {"Kilo Code", "kilo.json provider"},
        {"Zed", "settings.json provider"},
    };
    const auto picked = prompter.select("Show setup snippet for a coding agent?", choices, 0);
    if (!picked) {
        return std::nullopt;
    }
    constexpr CodingAgent kAgents[] = {
        CodingAgent::None,
        CodingAgent::ClaudeCode,
        CodingAgent::Codex,
        CodingAgent::OpenCode,
        CodingAgent::Fx,
        CodingAgent::Pi,
        CodingAgent::DeepseekHarness,
        CodingAgent::KiloCode,
        CodingAgent::Zed,
    };
    AgentChoiceResult result{.agent = kAgents[*picked], .copy_to_clipboard = false};
    if (result.agent != CodingAgent::None) {
        const auto copy =
            prompter.confirm("Copy setup snippet to clipboard when server starts?", true);
        if (!copy) {
            return std::nullopt;
        }
        result.copy_to_clipboard = *copy;
    }
    return result;
}

std::string format_agent_setup(CodingAgent agent, std::string_view model_id, int port,
                               int context_window) {
    switch (agent) {
    case CodingAgent::None:
        return {};
    case CodingAgent::ClaudeCode:
        return std::format("export ANTHROPIC_BASE_URL=http://127.0.0.1:{0}\n"
                           "export ANTHROPIC_API_KEY=macinfer\n"
                           "export ANTHROPIC_MODEL={1}\n"
                           "export ANTHROPIC_DEFAULT_OPUS_MODEL={1}\n"
                           "export ANTHROPIC_DEFAULT_SONNET_MODEL={1}\n"
                           "export ANTHROPIC_DEFAULT_HAIKU_MODEL={1}\n"
                           "claude\n",
                           port, model_id);
    case CodingAgent::Codex:
        return std::format("# Add to ~/.codex/config.toml:\n"
                           "model = \"{1}\"\n"
                           "model_provider = \"macinfer\"\n"
                           "model_context_window = {2}\n"
                           "\n"
                           "[model_providers.macinfer]\n"
                           "name = \"MacInfer\"\n"
                           "base_url = \"http://127.0.0.1:{0}/v1\"\n"
                           "env_key = \"MACINFER_API_KEY\"\n"
                           "\n"
                           "# Then start Codex:\n"
                           "export MACINFER_API_KEY=macinfer\n"
                           "codex\n",
                           port, model_id, context_window);
    case CodingAgent::OpenCode:
        return std::format("// Add to opencode.json:\n"
                           "{{\n"
                           "  \"$schema\": \"https://opencode.ai/config.json\",\n"
                           "  \"provider\": {{\n"
                           "    \"macinfer\": {{\n"
                           "      \"npm\": \"@ai-sdk/anthropic\",\n"
                           "      \"name\": \"MacInfer\",\n"
                           "      \"options\": {{ \"baseURL\": \"http://127.0.0.1:{0}/v1\", "
                           "\"apiKey\": \"macinfer\" }},\n"
                           "      \"models\": {{\n"
                           "        \"{1}\": {{ \"name\": \"{1}\", \"limit\": {{ \"context\": {2}, "
                           "\"output\": 16384 }} }}\n"
                           "      }}\n"
                           "    }}\n"
                           "  }},\n"
                           "  \"model\": \"macinfer/{1}\"\n"
                           "}}\n",
                           port, model_id, context_window);
    case CodingAgent::Fx:
        return std::format("// Add to ~/.fx/settings.json:\n"
                           "{{\n"
                           "  \"provider\": \"macinfer\",\n"
                           "  \"providers\": {{\n"
                           "    \"macinfer\": {{\n"
                           "      \"protocol\": \"openai-chat-completions\",\n"
                           "      \"base_url\": \"http://127.0.0.1:{0}/v1\",\n"
                           "      \"auth\": {{ \"type\": \"none\" }},\n"
                           "      \"tool_choice_mode\": \"send\",\n"
                           "      \"fetch_models\": true,\n"
                           "      \"model_defaults\": {{\n"
                           "        \"context_window\": {2},\n"
                           "        \"max_output_tokens\": 16384,\n"
                           "        \"supports_tool_use\": true,\n"
                           "        \"supports_vision\": false\n"
                           "      }}\n"
                           "    }}\n"
                           "  }},\n"
                           "  \"models\": {{ \"macinfer\": \"{1}\" }}\n"
                           "}}\n",
                           port, model_id, context_window);
    case CodingAgent::Pi:
        return std::format("// Add to ~/.pi/agent/models.json, then run: pi --model macinfer/{1}\n"
                           "{{\n"
                           "  \"providers\": {{\n"
                           "    \"macinfer\": {{\n"
                           "      \"baseUrl\": \"http://127.0.0.1:{0}\",\n"
                           "      \"api\": \"anthropic-messages\",\n"
                           "      \"apiKey\": \"macinfer\",\n"
                           "      \"models\": [\n"
                           "        {{\n"
                           "          \"id\": \"{1}\",\n"
                           "          \"reasoning\": true,\n"
                           "          \"input\": [\"text\"],\n"
                           "          \"contextWindow\": {2},\n"
                           "          \"maxTokens\": 16384,\n"
                           "          \"cost\": {{ \"input\": 0, \"output\": 0, \"cacheRead\": 0, "
                           "\"cacheWrite\": 0 }}\n"
                           "        }}\n"
                           "      ]\n"
                           "    }}\n"
                           "  }}\n"
                           "}}\n",
                           port, model_id, context_window);
    case CodingAgent::DeepseekHarness:
        return std::format("# Add to ~/Library/Application "
                           "Support/dsh-desktop/harness/profiles/desktop/cordis.patch.yml:\n"
                           "- id: llm-deepseek\n"
                           "  config:\n"
                           "    baseURL: http://127.0.0.1:{0}\n"
                           "    maxTokens: 16384\n"
                           "    models:\n"
                           "      - id: {1}\n"
                           "        contextWindow: {2}\n"
                           "        maxTokens: 16384\n",
                           port, model_id, context_window);
    case CodingAgent::KiloCode:
        return std::format("// Add to ~/.config/kilo/kilo.json or ./kilo.json:\n"
                           "{{\n"
                           "  \"$schema\": \"https://app.kilo.ai/config.json\",\n"
                           "  \"provider\": {{\n"
                           "    \"macinfer\": {{\n"
                           "      \"npm\": \"@ai-sdk/anthropic\",\n"
                           "      \"name\": \"MacInfer\",\n"
                           "      \"options\": {{ \"baseURL\": \"http://127.0.0.1:{0}/v1\", "
                           "\"apiKey\": \"macinfer\" }},\n"
                           "      \"models\": {{\n"
                           "        \"{1}\": {{ \"name\": \"{1}\", \"limit\": {{ \"context\": {2}, "
                           "\"output\": 16384 }} }}\n"
                           "      }}\n"
                           "    }}\n"
                           "  }},\n"
                           "  \"model\": \"macinfer/{1}\"\n"
                           "}}\n",
                           port, model_id, context_window);
    case CodingAgent::Zed:
        return std::format("// Add to Zed settings.json:\n"
                           "{{\n"
                           "  \"language_models\": {{\n"
                           "    \"anthropic_compatible\": {{\n"
                           "      \"MacInfer\": {{\n"
                           "        \"api_url\": \"http://127.0.0.1:{0}\",\n"
                           "        \"available_models\": [\n"
                           "          {{\n"
                           "            \"name\": \"{1}\",\n"
                           "            \"display_name\": \"{1}\",\n"
                           "            \"max_tokens\": {2},\n"
                           "            \"max_output_tokens\": 16384,\n"
                           "            \"capabilities\": {{ \"tools\": true, \"images\": false, "
                           "\"prompt_caching\": false }}\n"
                           "          }}\n"
                           "        ]\n"
                           "      }}\n"
                           "    }}\n"
                           "  }}\n"
                           "}}\n",
                           port, model_id, context_window);
    }
    return {};
}

bool copy_to_clipboard(std::string_view text) {
    if (text.empty()) {
        return false;
    }
    FILE* pipe = ::popen("/usr/bin/pbcopy", "w");
    if (pipe == nullptr) {
        return false;
    }
    const std::size_t written = std::fwrite(text.data(), 1, text.size(), pipe);
    const int status = ::pclose(pipe);
    return written == text.size() && status == 0;
}

std::string format_running_command(std::span<const std::string> words) {
    std::string out = "Running: macinfer";
    for (const auto& word : words) {
        out += ' ';
        out += shell_quote(word);
    }
    return out;
}

} // namespace macinfer::cli
