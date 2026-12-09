// The help of the macinfer program (design doc: Repository layout, cli/). `macinfer --help`
// prints a short list of the commands, and `macinfer <command> --help` prints the options of
// one command. The option lists match the parsers in cli/flags.hpp, and a test makes sure of it
// (tests/cli/help_command_test.cpp).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli/flags.hpp"

namespace macinfer::cli {

// Every line of the help fits in a terminal of this many columns.
inline constexpr std::size_t kHelpWidth = 80;

// The column where the text of an option starts.
inline constexpr std::size_t kOptionColumn = 26;

inline constexpr std::string_view kUserGuide =
    "https://github.com/macinfer/macinfer/blob/main/docs/usage.md";

struct OptionHelp {
    std::string_view flag;
    std::string_view value; // empty for an option that stands alone
    std::string_view text;
    unsigned families = 0; // FamilyBit values; 0 when every family of the command takes it
};

struct CommandHelp {
    std::string_view name;
    std::string_view group;   // the heading in `macinfer --help`
    std::string_view summary; // one line in `macinfer --help`
    std::string_view usage;   // the words after "macinfer "
    unsigned families = 0;    // the families that the command runs; 0 when it has none
    std::string_view description;
    std::span<const OptionHelp> options;
    std::string_view notes; // printed as written, after the options
};

// The same text in the help of several commands.
inline constexpr std::string_view kDirText =
    "The models folder. The default is $MACINFER_MODELS_DIR, or ~/.macinfer/models when it is "
    "not set.";
inline constexpr std::string_view kCacheGbText =
    "The RAM for the expert cache, which keeps the most used experts in memory. Without it, "
    "MacInfer sizes the cache from the memory that Metal recommends.";
inline constexpr std::string_view kFixedCacheText =
    "Keep the size of the expert cache. Without it, the cache gives memory back to macOS when "
    "other apps need RAM.";
inline constexpr std::string_view kCacheBonusText =
    "Prefer an expert that is in the cache when its router score is within B of the best one. "
    "This is faster, but the answers change from run to run. The default is 0.32, and 0 gives "
    "the exact model.";
inline constexpr std::string_view kNoPrefetchText =
    "Do not read experts from the SSD before the model asks for them";
inline constexpr std::string_view kGuessesText =
    "The number of experts to guess and read ahead. The default is the choice of the engine.";
inline constexpr std::string_view kTraceText =
    "Write the expert choices of each token to a JSONL file";
inline constexpr std::string_view kSeedText =
    "The random seed. The default is a new seed for each run.";
inline constexpr std::string_view kTopPText =
    "Sample only from the most likely tokens whose probabilities add up to P";
inline constexpr std::string_view kTopKText = "Sample only from the K most likely tokens";
inline constexpr std::string_view kBandwidthText =
    "The RAM bandwidth for the times. The default is the figure of Apple for this chip.";
inline constexpr std::string_view kInfoBandwidthText =
    "The RAM bandwidth for the speed limit. The default is the figure of Apple for this chip.";

inline constexpr std::string_view kChatNotes =
    "Values of --effort:\n"
    "  DeepSeek-V4     none (the default, no thinking), low, high, max\n"
    "  Inkling-2-Mini  none, minimal, low, medium, high (the default), xhigh,\n"
    "                  max, or a number from 0 to 0.99\n"
    "  Qwen 4          off, low, high (the default), xhigh\n"
    "  GLM-5.3-Flash   off, none, low, high, max (the default)\n"
    "\n"
    "Default sampling:\n"
    "  DeepSeek-V4 and Inkling-2-Mini  temperature 1, top-p 1\n"
    "  Qwen 4                          temperature 1, top-p 0.95, top-k 20\n"
    "  Qwen 4 with --effort off        temperature 0.7, top-p 0.8, top-k 20\n"
    "  GLM-5.3-Flash                   temperature 1, top-p 0.95\n";

inline constexpr auto kPullOptions = std::to_array<OptionHelp>({
    {"--dir", "<dir>", kDirText},
    {"--jobs", "<N>", "The number of files to download at the same time (default 4)"},
    {"--no-repack", "", "Download the files, but do not run macinfer-repack"},
    {"--verify", "", "Read every file again and compare it with its checksum"},
});

inline constexpr auto kChatOptions = std::to_array<OptionHelp>({
    {"--system", "<text>", "The system prompt"},
    {"--effort", "<effort>", "How much the model thinks before it answers. The values are below."},
    {"--max-tokens", "<N>",
     "The most new tokens in one answer. The default is 4096 for DeepSeek-V4, and the room "
     "left in the context for the other families."},
    {"--context", "<N>",
     "The number of positions for the whole conversation (default 16384). A larger context "
     "uses more RAM."},
    {"--temperature", "<T>", "The sampling temperature. The defaults are below."},
    {"--top-p", "<P>", kTopPText},
    {"--top-k", "<K>", kTopKText, kQwen4},
    {"--seed", "<N>", kSeedText},
    {"--hide-reasoning", "", "Do not print the reasoning of a thinking model"},
    {"--cache-gb", "<GB>", kCacheGbText},
    {"--fixed-cache", "", kFixedCacheText},
    {"--cache-bonus", "<B>", kCacheBonusText, kDeepseekV4 | kQwen4},
    {"--no-prefetch", "", kNoPrefetchText, kDeepseekV4 | kInkling2 | kGlm5Next},
    {"--prefetch-guesses", "<N>", kGuessesText, kDeepseekV4 | kInkling2 | kGlm5Next},
    {"--prefill-chunk", "<N>",
     "The most prompt tokens in one pass (default 2048, 128 for GLM-5.3-Flash)"},
    {"--trace", "<file>", kTraceText, kDeepseekV4},
});

inline constexpr auto kServeOptions = std::to_array<OptionHelp>({
    {"--port", "<N>", "The port of the server (default 8740)"},
    {"--api-key-file", "<file>",
     "Accept only requests with the key on the first line of this file. Without it, the "
     "server accepts any key."},
    {"--exit-with-stdin", "", "Stop when stdin closes, for an app that starts the server"},
    {"--context", "<N>", "The number of positions for one conversation (default 65536)"},
    {"--temperature", "<T>", "The sampling temperature when a request gives none"},
    {"--top-p", "<P>", kTopPText},
    {"--top-k", "<K>", kTopKText, kQwen4},
    {"--seed", "<N>", kSeedText},
    {"--checkpoints", "<N>",
     "The copies of the model state that the server keeps, so that a retry does not read the "
     "whole prompt again. The default is 4, or 3 for Inkling-2-Mini."},
    {"--park-mb", "<MB>",
     "The RAM for one parked conversation. A short request of another conversation then does "
     "not end the live one. The default is 1024, or 2048 for Inkling-2-Mini. 0 parks none."},
    {"--slot-gb", "<GB>", "The SSD space for saved conversations (default 8). 0 saves none."},
    {"--slot-dir", "<dir>",
     "The folder of the saved conversations (default ~/Library/Caches/macinfer/slots)"},
    {"--cache-gb", "<GB>", kCacheGbText},
    {"--fixed-cache", "", kFixedCacheText},
    {"--cache-bonus", "<B>", kCacheBonusText, kDeepseekV4},
    {"--no-prefetch", "", kNoPrefetchText},
    {"--prefetch-guesses", "<N>", kGuessesText, kDeepseekV4 | kInkling2 | kGlm5Next},
    {"--prefill-chunk", "<N>",
     "The most prompt tokens in one pass (default 2048, 128 for GLM-5.3-Flash)"},
    {"--trace", "<file>", kTraceText, kDeepseekV4},
});

inline constexpr auto kModelsOptions = std::to_array<OptionHelp>({
    {"--dir", "<dir>", kDirText},
    {"--json", "", "Print one JSON object, for an app"},
});

inline constexpr auto kRmOptions = std::to_array<OptionHelp>({
    {"--dir", "<dir>", kDirText},
    {"--yes", "", "Delete without a question. A script needs it, because nobody can answer."},
});

inline constexpr auto kBenchOptions = std::to_array<OptionHelp>({
    {"--cache-gb", "<GB>", kCacheGbText},
    {"--cache-bonus", "<B>", kCacheBonusText, kDeepseekV4},
    {"--json", "", "Print one JSON object instead of the text"},
});

inline constexpr auto kGenerateOptions = std::to_array<OptionHelp>({
    {"--prompt-file", "<file>", "Read the prompt from a file instead of <prompt>"},
    {"--system", "<text>", "The system prompt"},
    {"--effort", "<effort>", "How much the model thinks before it answers. The values are below."},
    {"--max-tokens", "<N>", "The most new tokens in the answer (default 2048)"},
    {"--context", "<N>", "The number of positions for the prompt and the answer (default 8192)"},
    {"--temperature", "<T>", "The sampling temperature. The defaults are below."},
    {"--top-p", "<P>", kTopPText},
    {"--top-k", "<K>", kTopKText, kQwen4},
    {"--seed", "<N>", kSeedText},
    {"--show-reasoning", "", "Print the reasoning of a thinking model on stderr"},
    {"--raw", "", "Send the prompt as it is, without the chat format", kGptOss | kDeepseekV4},
    {"--cache-gb", "<GB>", kCacheGbText},
    {"--fixed-cache", "", kFixedCacheText, kDeepseekV4 | kInkling2 | kQwen4 | kGlm5Next},
    {"--cache-bonus", "<B>", kCacheBonusText, kDeepseekV4 | kQwen4},
    {"--no-prefetch", "", kNoPrefetchText, kGptOss | kDeepseekV4 | kInkling2 | kGlm5Next},
    {"--prefetch-guesses", "<N>", kGuessesText, kGptOss | kDeepseekV4 | kInkling2 | kGlm5Next},
    {"--prefill-chunk", "<N>",
     "The most prompt tokens in one pass (default 2048, 128 for GLM-5.3-Flash, 512 with --cpu)"},
    {"--trace", "<file>", kTraceText, kGptOss | kDeepseekV4},
    {"--cpu", "", "Run the model on the CPU instead of the GPU", kGptOss},
    {"--profile", "<file>", "Write the time of each step to a JSONL file for profile-report",
     kGptOss},
    {"--bandwidth", "<GB/s>",
     "The RAM bandwidth to write in the profile. The default is the figure of Apple for this "
     "chip.",
     kGptOss},
    {"--ssd", "<GB/s>", "The SSD read speed to write in the profile", kGptOss},
    {"--date", "<YYYY-MM-DD>",
     "The date in the prompt of gpt-oss. The default is today, so an answer can change from "
     "day to day.",
     kGptOss},
});

inline constexpr auto kChatPromptOptions = std::to_array<OptionHelp>({
    {"--system", "<text>", "The system prompt"},
    {"--effort", "<effort>", "The effort, with the same values as in chat"},
});

inline constexpr auto kTokenizeOptions = std::to_array<OptionHelp>({
    {"--no-special", "", "Read the names of special tokens in the text as plain text"},
});

inline constexpr auto kInfoOptions = std::to_array<OptionHelp>({
    {"--bandwidth", "<GB/s>", kInfoBandwidthText, kGptOss},
});

inline constexpr auto kPlanOptions = std::to_array<OptionHelp>({
    {"--bandwidth", "<GB/s>", kBandwidthText},
    {"--context", "<N>", "The context length that the plan assumes (default 8192)"},
    {"--chunk", "<N>", "The prompt tokens in one pass that the plan assumes (default 2048)"},
    {"--no-prefetch", "", "Plan without expert guesses ahead of time"},
    {"--steps", "", "Also list each step inside each segment"},
});

inline constexpr std::string_view kGetStarted = "Get started";
inline constexpr std::string_view kManageModels = "Manage models";
inline constexpr std::string_view kYourMac = "Your Mac";
inline constexpr std::string_view kDeveloperTools = "Developer tools";
inline constexpr std::array<std::string_view, 4> kGroups = {kGetStarted, kManageModels, kYourMac,
                                                            kDeveloperTools};

inline constexpr auto kCommands = std::to_array<CommandHelp>({
    {"pull", kGetStarted, "Download a model from Hugging Face and prepare it",
     "pull [<model>] [options]", 0,
     "Downloads a model from Hugging Face into the models folder, makes sure that every file "
     "matches its checksum, and prepares the model with macinfer-repack. <model> is a short "
     "name, or a Hugging Face repo id such as owner/name or owner/name@revision. Without "
     "<model>, pull lists the short names.\n"
     "If a download stops, run the same command again. It continues the unfinished files.",
     kPullOptions,
     "Environment variables:\n"
     "  HF_TOKEN     A Hugging Face token, for a repo that needs one\n"
     "  HF_ENDPOINT  The address of a Hugging Face mirror\n"},
    {"chat", kGetStarted, "Chat with a model in the terminal", "chat <model_dir> [options]",
     kDeepseekV4 | kInkling2 | kQwen4 | kGlm5Next,
     "Starts a conversation in the terminal with a DeepSeek-V4, Inkling-2-Mini, Qwen 4 or "
     "GLM-5.3-Flash model folder. Each turn reads only its new tokens.\n"
     "In the chat, /reset starts a new conversation, /stats shows the expert cache, /help "
     "lists these commands, and /exit quits. For gpt-oss, use generate.",
     kChatOptions, kChatNotes},
    {"serve", kGetStarted, "Start a local server for coding agents and other apps",
     "serve [<model_dir>] [options]", kDeepseekV4 | kInkling2 | kQwen4 | kGlm5Next,
     "Starts a server on 127.0.0.1, so only this Mac can connect to it. It answers three "
     "APIs:\n"
     "  Anthropic Messages        POST /v1/messages\n"
     "  OpenAI Chat Completions   POST /v1/chat/completions\n"
     "  OpenAI Responses          POST /v1/responses\n"
     "GET /v1/models lists the loaded model. The control API under /macinfer/v1/ shows the "
     "status, cancels a request, and loads or unloads the model.\n"
     "One server runs one model family, and the model folder picks it. Without <model_dir>, "
     "the server starts with no model, and the control API can load a DeepSeek-V4 folder.",
     kServeOptions,
     "Default sampling, when a request gives none:\n"
     "  DeepSeek-V4 and Inkling-2-Mini  temperature 1, top-p 1\n"
     "  Qwen 4                          temperature 1, top-p 0.95, top-k 20\n"
     "  GLM-5.3-Flash                   temperature 1, top-p 0.95\n"
     "\n"
     "Setup for coding agents:\n"
     "  https://github.com/macinfer/macinfer/blob/main/docs/coding-agents.md\n"},
    {"models", kManageModels, "List the model folders and the model families", "models [options]",
     0,
     "Lists the model families that serve runs, with their effort values and default context. "
     "Then it lists the model folders in the models folder, with the family, the state and "
     "the size of each.",
     kModelsOptions, std::string_view{}},
    {"info", kManageModels, "Show what a model folder holds and what it still needs",
     "info <model_dir> [options]", kGptOss | kDeepseekV4 | kInkling2 | kQwen4 | kGlm5Next,
     "Prints the family of a model folder, its longest context, its size on the SSD, where "
     "macinfer pull got it, its repack, and its state. If the folder still needs a step, such "
     "as a repack, info prints the command for it.\n"
     "For gpt-oss, info also prints the bytes that the model reads for each new token, and the "
     "speed limit that the RAM bandwidth sets.",
     kInfoOptions, std::string_view{}},
    {"rm", kManageModels, "Delete a model folder", "rm <model> [options]", 0,
     "Deletes one model folder: its weights, its repack and the files of an unfinished "
     "download. <model> is a name that \"macinfer models\" shows, a short name of pull, or a "
     "Hugging Face repo id. rm asks before it deletes.",
     kRmOptions, std::string_view{}},
    {"bench", kYourMac, "Measure the speed of a model on this Mac", "bench <model_dir> [options]",
     kGptOss | kDeepseekV4 | kInkling2 | kQwen4 | kGlm5Next,
     "Reads a fixed prompt and writes 256 tokens with greedy sampling, which always takes the "
     "most likely token. Every Mac does the same work, so the results compare. bench prints "
     "the speeds and one summary line to post.",
     kBenchOptions, std::string_view{}},
    {"device",
     kYourMac,
     "Show the GPU, the memory and the Metal support of this Mac",
     "device",
     0,
     "Prints the name of the chip, the memory that Metal recommends for one app, the Metal 4 "
     "support, the number of GPU cores and the RAM bandwidth that Apple gives for this chip.",
     {},
     std::string_view{}},
    {"generate", kDeveloperTools, "Write one answer to one prompt",
     "generate <model_dir> <prompt> [options]",
     kGptOss | kDeepseekV4 | kInkling2 | kQwen4 | kGlm5Next,
     "Writes one answer to one prompt, then stops. The answer goes to stdout, and the "
     "statistics go to stderr. generate runs every family, and it is the command for gpt-oss.",
     kGenerateOptions,
     "Values of --effort:\n"
     "  gpt-oss         low, medium (the default), high\n"
     "  DeepSeek-V4     none (the default, no thinking), low, high, max\n"
     "  Inkling-2-Mini  none, minimal, low, medium, high (the default), xhigh,\n"
     "                  max, or a number from 0 to 0.99\n"
     "  Qwen 4          off, low, high (the default), xhigh\n"
     "  GLM-5.3-Flash   off, none, low, high, max (the default)\n"
     "\n"
     "Default sampling:\n"
     "  gpt-oss, DeepSeek-V4, Inkling-2-Mini  temperature 1, top-p 1\n"
     "  Qwen 4                                temperature 1, top-p 0.95, top-k 20\n"
     "  Qwen 4 with --effort off              temperature 0.7, top-p 0.8, top-k 20\n"
     "  GLM-5.3-Flash                         temperature 1, top-p 0.95\n"},
    {"chat-prompt", kDeveloperTools, "Print the chat prompt of one message",
     "chat-prompt <model_dir> <message> [options]", 0,
     "Prints the prompt that chat builds for one user message, in the chat format of the "
     "model folder. The number of tokens goes to stderr.",
     kChatPromptOptions, std::string_view{}},
    {"tokenize", kDeveloperTools, "Turn text into token ids",
     "tokenize <model_dir> <text> [options]", 0,
     "Prints the token ids of <text> with the tokenizer of the model folder. The number of "
     "tokens goes to stderr.",
     kTokenizeOptions, std::string_view{}},
    {"detokenize",
     kDeveloperTools,
     "Turn token ids into text",
     "detokenize <model_dir> <id>...",
     0,
     "Prints the text of the token ids with the tokenizer of the model folder.",
     {},
     std::string_view{}},
    {"plan", kDeveloperTools, "Show the time of each step of a token for gpt-oss",
     "plan <model_dir> [options]", 0,
     "Lists the steps that a gpt-oss model runs for one new token, with the bytes and the "
     "time of each step. The time is a limit: the weight bytes divided by the RAM bandwidth.",
     kPlanOptions, std::string_view{}},
    {"profile-report",
     kDeveloperTools,
     "Summarize a profile that generate --profile wrote",
     "profile-report <profile.jsonl>",
     0,
     "Reads a profile file that generate --profile wrote, and prints the time of each step "
     "next to the limit that the RAM bandwidth sets.",
     {},
     std::string_view{}},
});

// The help of a command, or nothing for an unknown name.
inline const CommandHelp* find_command(std::string_view name) {
    const auto found = std::ranges::find(kCommands, name, &CommandHelp::name);
    return found == kCommands.end() ? nullptr : &*found;
}

// True when the arguments ask for help: --help or -h anywhere in them.
inline bool asks_for_help(std::span<const std::string> args) {
    return std::ranges::any_of(
        args, [](const std::string& arg) { return arg == "--help" || arg == "-h"; });
}

// Breaks `given` into lines of at most `width` columns. Each "\n" in `given` starts a new line.
// A line that starts with a space keeps its own layout, for a small table in a description.
// `indent` spaces start every line after the first one, and the first line starts at that
// column too.
inline std::string wrap(std::string_view given, std::size_t width, std::size_t indent) {
    // A family name of two words stays on one line: its space becomes a mark that is part of a
    // word, and the mark turns back into a space at the end.
    constexpr char kKeep = '\x1f';
    std::string kept(given);
    for (std::size_t at = 0; (at = kept.find("Qwen 4", at)) != std::string::npos; at += 6) {
        kept[at + 4] = kKeep;
    }
    const std::string_view text = kept;
    std::string out;
    std::size_t column = indent; // the caller already wrote the start of the first line
    bool first_line = true;
    const auto new_line = [&] {
        out += '\n';
        out.append(indent, ' ');
        column = indent;
    };
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t end = std::min(text.find('\n', start), text.size());
        const std::string_view line = text.substr(start, end - start);
        if (!first_line) {
            new_line();
        }
        first_line = false;
        if (line.starts_with(' ')) {
            out += line;
            column += line.size();
        } else {
            bool line_start = true;
            std::size_t word_start = 0;
            while (word_start < line.size()) {
                const std::size_t word_end = std::min(line.find(' ', word_start), line.size());
                const std::string_view word = line.substr(word_start, word_end - word_start);
                if (!line_start && column + 1 + word.size() > width) {
                    new_line();
                    line_start = true;
                }
                if (!line_start) {
                    out += ' ';
                    ++column;
                }
                out += word;
                column += word.size();
                line_start = false;
                word_start = word_end + 1;
            }
        }
        start = end + 1;
    }
    std::ranges::replace(out, kKeep, ' ');
    return out;
}

// "DeepSeek-V4", "gpt-oss and DeepSeek-V4", "gpt-oss, DeepSeek-V4 and Inkling-2-Mini".
inline std::string family_names(unsigned families) {
    static constexpr std::array<std::pair<unsigned, std::string_view>, 5> kNames = {{
        {kGptOss, "gpt-oss"},
        {kDeepseekV4, "DeepSeek-V4"},
        {kInkling2, "Inkling-2-Mini"},
        {kQwen4, "Qwen 4"},
        {kGlm5Next, "GLM-5.3-Flash"},
    }};
    std::vector<std::string_view> names;
    for (const auto& [bit, name] : kNames) {
        if ((families & bit) != 0) {
            names.push_back(name);
        }
    }
    std::string out;
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i > 0) {
            out += i + 1 == names.size() ? " and " : ", ";
        }
        out += names[i];
    }
    return out;
}

// One option, with its text in a column. The text names the families that take the option
// when not every family of the command does.
inline std::string option_line(const OptionHelp& option, unsigned command_families) {
    std::string head = "  ";
    head += option.flag;
    if (!option.value.empty()) {
        head += ' ';
        head += option.value;
    }
    std::string text(option.text);
    if (option.families != 0 && option.families != command_families) {
        text += " (" + family_names(option.families) + " only)";
    }
    if (head.size() + 2 > kOptionColumn) {
        head += '\n';
        head.append(kOptionColumn, ' ');
    } else {
        head.append(kOptionColumn - head.size(), ' ');
    }
    return head + wrap(text, kHelpWidth, kOptionColumn) + '\n';
}

// `macinfer --help`: the commands in groups, one line each.
inline std::string top_help(std::string_view version) {
    std::string out = "MacInfer ";
    out += version;
    out += " runs large mixture-of-experts models on your Mac.\n\n"
           "Usage: macinfer <command> [options]\n";
    constexpr std::size_t kNameColumn = 19;
    for (const auto group : kGroups) {
        out += '\n';
        out += group;
        out += ":\n";
        for (const auto& command : kCommands) {
            if (command.group != group) {
                continue;
            }
            std::string line = "  ";
            line += command.name;
            line.append(kNameColumn - line.size(), ' ');
            line += command.summary;
            out += line + '\n';
        }
    }
    out += "\nRun \"macinfer <command> --help\" for the options of one command.\n"
           "Run \"macinfer --version\" to print the version.\n"
           "User guide: ";
    out += kUserGuide;
    out += '\n';
    return out;
}

// `macinfer <command> --help`: the usage line, the description, the options and the notes.
inline std::string command_help(const CommandHelp& command) {
    std::string out = "Usage: macinfer ";
    out += command.usage;
    out += "\n\n";
    out += wrap(command.description, kHelpWidth, 0);
    out += '\n';
    if (!command.options.empty()) {
        out += "\nOptions:\n";
        for (const auto& option : command.options) {
            out += option_line(option, command.families);
        }
    }
    if (!command.notes.empty()) {
        out += '\n';
        out += command.notes;
    }
    return out;
}

// The short text for a command with the wrong arguments.
inline std::string usage_error(const CommandHelp& command) {
    std::string out = "usage: macinfer ";
    out += command.usage;
    out += "\nRun \"macinfer ";
    out += command.name;
    out += " --help\" for the options.";
    return out;
}

} // namespace macinfer::cli
