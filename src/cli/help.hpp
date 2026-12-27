// The help of the macinfer program (design doc: Repository layout, cli/). `macinfer --help`
// prints the commands with their arguments, the flags and a few examples, and
// `macinfer <command> --help` prints the usage, the options and the examples of one command.
// The option lists match the parsers in cli/flags.hpp, and a test makes sure of it
// (tests/cli/help_command_test.cpp). The same test runs every option of every example through
// those lists, so an example cannot name an option that its command refuses.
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
inline constexpr std::string_view kIssues =
    "https://github.com/macinfer/macinfer/issues/new/choose";

// Terminal styles. The help uses them only when it goes to a terminal that accepts them
// (help_color() in cli/main.cpp), so a pipe or a file gets the plain text.
inline constexpr std::string_view kBold = "\x1b[1m";
inline constexpr std::string_view kDim = "\x1b[2m";
inline constexpr std::string_view kPlain = "\x1b[0m";

// One example in the help: a whole command line, and what it does.
struct ExampleHelp {
    std::string_view command; // starts with "macinfer <command>"
    std::string_view text;
};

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
    std::span<const ExampleHelp> examples = {};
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
    "This is faster, but the answers change from run to run. The default is 0.32 for DeepSeek-V4 "
    "and 0 otherwise, and 0 gives the exact model.";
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
    "  Gemma 4         off, none (the default, no thinking), on, high\n"
    "  Mistral 5       off, none, low, high (the default), max\n"
    "\n"
    "Default sampling:\n"
    "  DeepSeek-V4, Inkling-2-Mini, Mistral 5  temperature 1, top-p 1\n"
    "  Qwen 4                                  temperature 1, top-p 0.95, top-k 20\n"
    "  Qwen 4 with --effort off                temperature 0.7, top-p 0.8, top-k 20\n"
    "  GLM-5.3-Flash and Gemma 4               temperature 1, top-p 0.95\n";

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
    {"--cache-bonus", "<B>", kCacheBonusText, kDeepseekV4 | kQwen4 | kMistral5},
    {"--no-prefetch", "", kNoPrefetchText,
     kDeepseekV4 | kInkling2 | kGlm5Next | kGemma4 | kMistral5},
    {"--prefetch-guesses", "<N>", kGuessesText,
     kDeepseekV4 | kInkling2 | kGlm5Next | kGemma4 | kMistral5},
    {"--prefill-chunk", "<N>",
     "The most prompt tokens in one pass (default 2048, 512 for Mistral 5, 128 for GLM-5.3-Flash, "
     "64 for Gemma 4)"},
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
    {"--cache-bonus", "<B>", kCacheBonusText, kDeepseekV4 | kMistral5},
    {"--no-prefetch", "", kNoPrefetchText},
    {"--prefetch-guesses", "<N>", kGuessesText,
     kDeepseekV4 | kInkling2 | kGlm5Next | kGemma4 | kMistral5},
    {"--prefill-chunk", "<N>",
     "The most prompt tokens in one pass (default 2048, 512 for Mistral 5, 128 for GLM-5.3-Flash, "
     "64 for Gemma 4)"},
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
    {"--cache-bonus", "<B>", kCacheBonusText, kDeepseekV4 | kMistral5},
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
    {"--fixed-cache", "", kFixedCacheText,
     kDeepseekV4 | kInkling2 | kQwen4 | kGlm5Next | kGemma4 | kMistral5},
    {"--cache-bonus", "<B>", kCacheBonusText, kDeepseekV4 | kQwen4 | kMistral5},
    {"--no-prefetch", "", kNoPrefetchText,
     kGptOss | kDeepseekV4 | kInkling2 | kGlm5Next | kGemma4 | kMistral5},
    {"--prefetch-guesses", "<N>", kGuessesText,
     kGptOss | kDeepseekV4 | kInkling2 | kGlm5Next | kGemma4 | kMistral5},
    {"--prefill-chunk", "<N>",
     "The most prompt tokens in one pass (default 2048, 512 for Mistral 5, 128 for GLM-5.3-Flash, "
     "64 for Gemma 4, 512 with --cpu)"},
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

// The examples use short names for pull, chat, serve, and rm, and ~/.macinfer/models for commands
// that take a folder path. The token ids are those of tests/data/gpt-oss-20b/tokenizer_cases.jsonl.
inline constexpr auto kTopExamples = std::to_array<ExampleHelp>({
    {"macinfer pull", "Pick a model for this Mac and download it"},
    {"macinfer chat", "Pick an installed model and chat in the terminal"},
    {"macinfer serve", "Serve a model and print setup for a coding agent"},
    {"macinfer chat qwen4-35b-a3b-fp8", "Start a chat directly by model name"},
    {"macinfer models", "List the model folders and their state"},
    {"macinfer bench ~/.macinfer/models/inkling-2-mini", "Measure its speed on this Mac"},
});

inline constexpr auto kPullExamples = std::to_array<ExampleHelp>({
    {"macinfer pull",
     "Open the interactive model picker on a terminal, or list short names in a pipe"},
    {"macinfer pull inkling-2-mini", "Download Inkling-2-Mini and prepare it"},
    {"macinfer pull thinkingmachines/Inkling-2-Mini@main",
     "Download a Hugging Face repo at one revision"},
    {"macinfer pull inkling-2-mini --verify",
     "Read every file again and compare it with its checksum"},
});

inline constexpr auto kChatExamples = std::to_array<ExampleHelp>({
    {"macinfer chat", "Pick an installed model and thinking mode"},
    {"macinfer chat qwen4-35b-a3b-fp8", "Chat with Qwen 4 by short name"},
    {"macinfer chat qwen4-35b-a3b-fp8 --effort off",
     "Chat with Qwen 4, and do not let it think before it answers"},
    {"macinfer chat deepseek-v4-flash-0731 --cache-gb 12",
     "Chat with DeepSeek-V4, and keep 12 GB of experts in RAM"},
});

inline constexpr auto kServeExamples = std::to_array<ExampleHelp>({
    {"macinfer serve", "Pick an installed model and print coding agent setup"},
    {"macinfer serve qwen4-35b-a3b-fp8", "Serve Qwen 4 on http://127.0.0.1:8740"},
    {"macinfer serve inkling-2-mini --context 131072",
     "Serve Inkling-2-Mini with 131072 positions for one conversation"},
    {"macinfer serve qwen4-35b-a3b-fp8 --api-key-file key.txt",
     "Accept only requests with the key in key.txt"},
});

inline constexpr auto kModelsExamples = std::to_array<ExampleHelp>({
    {"macinfer models", "List the model families and the model folders"},
    {"macinfer models --json", "Print the same lists as one JSON object"},
});

inline constexpr auto kInfoExamples = std::to_array<ExampleHelp>({
    {"macinfer info ~/.macinfer/models/qwen4-35b-a3b-fp8",
     "Show the family, the size and the state of the Qwen 4 folder"},
});

inline constexpr auto kRmExamples = std::to_array<ExampleHelp>({
    {"macinfer rm gpt-oss-20b", "Delete the gpt-oss-20b folder after a question"},
    {"macinfer rm gpt-oss-20b --yes", "Delete it without a question, for a script"},
});

inline constexpr auto kBenchExamples = std::to_array<ExampleHelp>({
    {"macinfer bench ~/.macinfer/models/inkling-2-mini", "Measure Inkling-2-Mini on this Mac"},
    {"macinfer bench ~/.macinfer/models/inkling-2-mini --json",
     "Print the results as one JSON object"},
});

inline constexpr auto kGenerateExamples = std::to_array<ExampleHelp>({
    {"macinfer generate ~/.macinfer/models/gpt-oss-20b \"Why is the sky blue?\"",
     "Write one answer with gpt-oss-20b"},
    {"macinfer generate ~/.macinfer/models/gpt-oss-20b --prompt-file prompt.txt",
     "Read the prompt from prompt.txt"},
});

inline constexpr auto kChatPromptExamples = std::to_array<ExampleHelp>({
    {"macinfer chat-prompt ~/.macinfer/models/qwen4-35b-a3b-fp8 \"Hi\" --effort off",
     "Print the prompt that chat builds for \"Hi\" with no thinking"},
});

inline constexpr auto kTokenizeExamples = std::to_array<ExampleHelp>({
    {"macinfer tokenize ~/.macinfer/models/gpt-oss-20b \"Hello, world\"",
     "Print the token ids 13225 11 2375"},
});

inline constexpr auto kDetokenizeExamples = std::to_array<ExampleHelp>({
    {"macinfer detokenize ~/.macinfer/models/gpt-oss-20b 13225 11 2375",
     "Print the text \"Hello, world\""},
});

inline constexpr auto kPlanExamples = std::to_array<ExampleHelp>({
    {"macinfer plan ~/.macinfer/models/gpt-oss-20b", "Show the time limit of each segment"},
    {"macinfer plan ~/.macinfer/models/gpt-oss-20b --steps",
     "Also list each step inside each segment"},
});

inline constexpr auto kProfileReportExamples = std::to_array<ExampleHelp>({
    {"macinfer generate ~/.macinfer/models/gpt-oss-20b \"Hi\" --profile run.jsonl",
     "Write the time of each step to run.jsonl"},
    {"macinfer profile-report run.jsonl",
     "Print each time next to the limit that the RAM bandwidth sets"},
});

inline constexpr std::string_view kGetStarted = "Get started";
inline constexpr std::string_view kManageModels = "Manage models";
inline constexpr std::string_view kYourMac = "Your Mac";
inline constexpr std::string_view kDeveloperTools = "Developer tools";
inline constexpr std::array<std::string_view, 4> kGroups = {kGetStarted, kManageModels, kYourMac,
                                                            kDeveloperTools};

inline constexpr auto kCommands = std::to_array<CommandHelp>({
    {"pull", kGetStarted, "Download a model from Hugging Face", "pull [<model>] [options]", 0,
     "Downloads a model from Hugging Face into the models folder, makes sure that every file "
     "matches its checksum, and prepares the model with macinfer-repack. <model> is a short "
     "name, or a Hugging Face repo id such as owner/name or owner/name@revision. Without "
     "<model>, pull opens an interactive picker on a terminal, or lists the short names in a "
     "pipe.\n"
     "If a download stops, run the same command again. It continues the unfinished files.",
     kPullOptions,
     "Environment variables:\n"
     "  HF_TOKEN     A Hugging Face token, for a repo that needs one\n"
     "  HF_ENDPOINT  The address of a Hugging Face mirror\n",
     kPullExamples},
    {"chat", kGetStarted, "Chat with a model in the terminal", "chat [<model>] [options]",
     kDeepseekV4 | kInkling2 | kQwen4 | kGlm5Next | kGemma4 | kMistral5,
     "Starts a conversation in the terminal with a DeepSeek-V4, Inkling-2-Mini, Qwen 4, "
     "GLM-5.3-Flash, Gemma 4 or Mistral 5 model. <model> is a folder path or a short name in the "
     "models folder. Without <model>, chat opens an interactive picker on a terminal. Each turn "
     "reads only its new tokens.\n"
     "In the chat, /reset starts a new conversation, /stats shows the expert cache, /help "
     "lists these commands, and /exit quits. For gpt-oss, use generate.",
     kChatOptions, kChatNotes, kChatExamples},
    {"serve", kGetStarted, "Serve a model to coding agents and apps", "serve [<model>] [options]",
     kDeepseekV4 | kInkling2 | kQwen4 | kGlm5Next | kGemma4 | kMistral5,
     "Starts a server on 127.0.0.1, so only this Mac can connect to it. It answers three "
     "APIs:\n"
     "  Anthropic Messages        POST /v1/messages\n"
     "  OpenAI Chat Completions   POST /v1/chat/completions\n"
     "  OpenAI Responses          POST /v1/responses\n"
     "GET /v1/models lists the loaded model. The control API under /macinfer/v1/ shows the "
     "status, cancels a request, and loads or unloads the model.\n"
     "One server runs one model family, and <model> (a folder path or a short name in the "
     "models folder) picks it. Without <model>, serve opens an interactive picker on a "
     "terminal, or starts unloaded in a pipe or with --exit-with-stdin.",
     kServeOptions,
     "Default sampling, when a request gives none:\n"
     "  DeepSeek-V4, Inkling-2-Mini, Mistral 5  temperature 1, top-p 1\n"
     "  Qwen 4                                  temperature 1, top-p 0.95, top-k 20\n"
     "  GLM-5.3-Flash and Gemma 4               temperature 1, top-p 0.95\n"
     "\n"
     "Setup for coding agents:\n"
     "  https://github.com/macinfer/macinfer/blob/main/docs/coding-agents.md\n",
     kServeExamples},
    {"models", kManageModels, "List the model folders and families", "models [options]", 0,
     "Lists the model families that serve runs, with their effort values and default context. "
     "Then it lists the model folders in the models folder, with the family, the state and "
     "the size of each.",
     kModelsOptions, std::string_view{}, kModelsExamples},
    {"info", kManageModels, "Show what a model folder holds and needs",
     "info <model_dir> [options]",
     kGptOss | kDeepseekV4 | kInkling2 | kQwen4 | kGlm5Next | kGemma4 | kMistral5,
     "Prints the family of a model folder, its longest context, its size on the SSD, where "
     "macinfer pull got it, its repack, and its state. If the folder still needs a step, such "
     "as a repack, info prints the command for it.\n"
     "For gpt-oss, info also prints the bytes that the model reads for each new token, and the "
     "speed limit that the RAM bandwidth sets.",
     kInfoOptions, std::string_view{}, kInfoExamples},
    {"rm", kManageModels, "Delete a model folder", "rm <model> [options]", 0,
     "Deletes one model folder: its weights, its repack and the files of an unfinished "
     "download. <model> is a name that \"macinfer models\" shows, a short name of pull, or a "
     "Hugging Face repo id. rm asks before it deletes.",
     kRmOptions, std::string_view{}, kRmExamples},
    {"bench", kYourMac, "Measure the speed of a model on this Mac", "bench <model_dir> [options]",
     kGptOss | kDeepseekV4 | kInkling2 | kQwen4 | kGlm5Next | kGemma4 | kMistral5,
     "Reads a fixed prompt and writes 256 tokens with greedy sampling, which always takes the "
     "most likely token. Every Mac does the same work, so the results compare. bench prints "
     "the speeds and one summary line to post.",
     kBenchOptions, std::string_view{}, kBenchExamples},
    {"device",
     kYourMac,
     "Show the GPU and the memory of this Mac",
     "device",
     0,
     "Prints the name of the chip, the memory that Metal recommends for one app, the Metal 4 "
     "support, the number of GPU cores and the RAM bandwidth that Apple gives for this chip.",
     {},
     std::string_view{}},
    {"generate", kDeveloperTools, "Write one answer to one prompt",
     "generate <model_dir> <prompt> [options]",
     kGptOss | kDeepseekV4 | kInkling2 | kQwen4 | kGlm5Next | kGemma4 | kMistral5,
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
     "  Gemma 4         off, none (the default, no thinking), on, high\n"
     "  Mistral 5       off, none, low, high (the default), max\n"
     "\n"
     "Default sampling:\n"
     "  gpt-oss, DeepSeek-V4, Inkling-2-Mini  temperature 1, top-p 1\n"
     "  Mistral 5                             temperature 1, top-p 1\n"
     "  Qwen 4                                temperature 1, top-p 0.95, top-k 20\n"
     "  Qwen 4 with --effort off              temperature 0.7, top-p 0.8, top-k 20\n"
     "  GLM-5.3-Flash and Gemma 4             temperature 1, top-p 0.95\n",
     kGenerateExamples},
    {"chat-prompt", kDeveloperTools, "Print the chat prompt of one message",
     "chat-prompt <model_dir> <message> [options]", 0,
     "Prints the prompt that chat builds for one user message, in the chat format of the "
     "model folder. The number of tokens goes to stderr.",
     kChatPromptOptions, std::string_view{}, kChatPromptExamples},
    {"tokenize", kDeveloperTools, "Turn text into token ids",
     "tokenize <model_dir> <text> [options]", 0,
     "Prints the token ids of <text> with the tokenizer of the model folder. The number of "
     "tokens goes to stderr.",
     kTokenizeOptions, std::string_view{}, kTokenizeExamples},
    {"detokenize",
     kDeveloperTools,
     "Turn token ids into text",
     "detokenize <model_dir> <id>...",
     0,
     "Prints the text of the token ids with the tokenizer of the model folder.",
     {},
     std::string_view{},
     kDetokenizeExamples},
    {"plan", kDeveloperTools, "Show the time limit of each gpt-oss step",
     "plan <model_dir> [options]", 0,
     "Lists the steps that a gpt-oss model runs for one new token, with the bytes and the "
     "time of each step. The time is a limit: the weight bytes divided by the RAM bandwidth.",
     kPlanOptions, std::string_view{}, kPlanExamples},
    {"profile-report",
     kDeveloperTools,
     "Summarize a generate --profile file",
     "profile-report <profile.jsonl>",
     0,
     "Reads a profile file that generate --profile wrote, and prints the time of each step "
     "next to the limit that the RAM bandwidth sets.",
     {},
     std::string_view{},
     kProfileReportExamples},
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
    for (std::size_t at = 0; (at = kept.find("Gemma 4", at)) != std::string::npos; at += 7) {
        kept[at + 5] = kKeep;
    }
    for (std::size_t at = 0; (at = kept.find("Mistral 5", at)) != std::string::npos; at += 9) {
        kept[at + 7] = kKeep;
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
    static constexpr std::array<std::pair<unsigned, std::string_view>, 7> kNames = {{
        {kGptOss, "gpt-oss"},
        {kDeepseekV4, "DeepSeek-V4"},
        {kInkling2, "Inkling-2-Mini"},
        {kQwen4, "Qwen 4"},
        {kGlm5Next, "GLM-5.3-Flash"},
        {kGemma4, "Gemma 4"},
        {kMistral5, "Mistral 5"},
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

// One line of a two-column list: `left` at column 2 and `text` at `column`, wrapped.
inline std::string column_line(std::string_view left, std::string_view text, std::size_t column) {
    std::string line = "  ";
    line += left;
    if (line.size() + 2 > column) {
        line += '\n';
        line.append(column, ' ');
    } else {
        line.append(column - line.size(), ' ');
    }
    return line + wrap(text, kHelpWidth, column) + '\n';
}

// One option, with its text in a column. The text names the families that take the option
// when not every family of the command does.
inline std::string option_line(const OptionHelp& option, unsigned command_families) {
    std::string head(option.flag);
    if (!option.value.empty()) {
        head += ' ';
        head += option.value;
    }
    std::string text(option.text);
    if (option.families != 0 && option.families != command_families) {
        text += " (" + family_names(option.families) + " only)";
    }
    return column_line(head, text, kOptionColumn);
}

// `text` in a terminal style, line by line, so that each line ends the style and a pager that
// shows part of the text never leaves a style on. Without color, `text` as it is.
inline std::string paint(std::string_view text, std::string_view style, bool color) {
    if (!color) {
        return std::string(text);
    }
    std::string out;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t end = std::min(text.find('\n', start), text.size());
        const std::string_view line = text.substr(start, end - start);
        if (!line.empty()) {
            out += style;
            out += line;
            out += kPlain;
        }
        if (end < text.size()) {
            out += '\n';
        }
        start = end + 1;
    }
    return out;
}

// A section heading such as "Usage:", on its own line.
inline std::string heading(std::string_view text, bool color) {
    return paint(text, kBold, color) + '\n';
}

// The notes of a command, with each heading in bold. A heading is a line that ends with ":" and
// does not start with a space, such as "Default sampling:".
inline std::string paint_notes(std::string_view notes, bool color) {
    std::string out;
    std::size_t start = 0;
    while (start < notes.size()) {
        const std::size_t end = std::min(notes.find('\n', start), notes.size());
        const std::string_view line = notes.substr(start, end - start);
        const bool is_heading = line.ends_with(':') && !line.starts_with(' ');
        out += is_heading ? paint(line, kBold, color) : std::string(line);
        if (end < notes.size()) {
            out += '\n';
        }
        start = end + 1;
    }
    return out;
}

// The words of a command in `macinfer --help`: its usage without "[options]", such as
// "chat <model_dir>". The arguments show what the command needs before a person opens its help.
inline constexpr std::string_view signature(const CommandHelp& command) {
    constexpr std::string_view kOptions = " [options]";
    std::string_view usage = command.usage;
    if (usage.ends_with(kOptions)) {
        usage.remove_suffix(kOptions.size());
    }
    return usage;
}

// The column where the summaries start in `macinfer --help`: three spaces after the longest
// command, so that a new command with long arguments moves the column and never breaks a line.
inline constexpr std::size_t command_column() {
    std::size_t longest = 0;
    for (const auto& command : kCommands) {
        longest = std::max(longest, signature(command).size());
    }
    return 2 + longest + 3;
}

// The examples: each command line, then its text below it with a deeper indent. A blank line
// separates two examples, so each command stands out from the text around it.
inline std::string examples_text(std::span<const ExampleHelp> examples) {
    constexpr std::size_t kTextColumn = 6;
    std::string out;
    for (std::size_t i = 0; i < examples.size(); ++i) {
        if (i > 0) {
            out += '\n';
        }
        out += "  ";
        out += examples[i].command;
        out += '\n';
        out.append(kTextColumn, ' ');
        out += wrap(examples[i].text, kHelpWidth, kTextColumn);
        out += '\n';
    }
    return out;
}

inline constexpr std::string_view kTagline = "Run large mixture-of-experts models on your Mac.";
inline constexpr std::string_view kIntro =
    "MacInfer keeps the most used experts in RAM and reads the others from the SSD, so a model "
    "can be larger than the RAM. Run \"macinfer pull\" to pick and download a model.";

// The flags that macinfer reads before a command.
inline constexpr std::array<std::string_view, 4> kTopFlags = {"--help", "--version", "-h", "-v"};

// `macinfer --help`: the name and the version, the usage, the commands in groups with their
// arguments, the flags, a few examples and the links. `color` adds terminal styles to the name
// and the headings, and it changes no other character.
inline std::string top_help(std::string_view version, bool color = false) {
    const std::size_t column = command_column();
    std::string out = paint("MacInfer", kBold, color);
    out += ' ';
    out += paint(version, kDim, color);
    out += '\n';
    out += paint(kTagline, kDim, color);
    out += "\n\n";
    out += paint(wrap(kIntro, kHelpWidth, 0), kDim, color);
    out += "\n\n";
    out += heading("Usage:", color);
    out += "  macinfer <command> [<args>] [options]\n"
           "  macinfer help [<command>]\n";
    for (const auto group : kGroups) {
        out += '\n';
        out += heading(std::string(group) + ":", color);
        for (const auto& command : kCommands) {
            if (command.group == group) {
                out += column_line(signature(command), command.summary, column);
            }
        }
    }
    out += '\n';
    out += heading("Flags:", color);
    out += column_line("-h, --help", "Show this help, or the help of a command", column);
    out += column_line("-v, --version", "Print the version and exit", column);
    out += '\n';
    out += heading("Examples:", color);
    out += examples_text(kTopExamples);
    out += "\nRun \"macinfer <command> --help\" for the options and examples of one command.\n\n";
    out += "User guide:        ";
    out += kUserGuide;
    out += "\nReport a problem:  ";
    out += kIssues;
    out += '\n';
    return out;
}

// `macinfer <command> --help`: the name and the summary, the description, the usage, the
// options, the notes and the examples. `color` works as in top_help().
inline std::string command_help(const CommandHelp& command, bool color = false) {
    std::string out = paint(std::string("macinfer ") + std::string(command.name), kBold, color);
    out += '\n';
    out += paint(command.summary, kDim, color);
    out += "\n\n";
    out += wrap(command.description, kHelpWidth, 0);
    out += "\n\n";
    out += heading("Usage:", color);
    out += "  macinfer ";
    out += command.usage;
    out += '\n';
    if (!command.options.empty()) {
        out += '\n';
        out += heading("Options:", color);
        for (const auto& option : command.options) {
            out += option_line(option, command.families);
        }
    }
    if (!command.notes.empty()) {
        out += '\n';
        out += paint_notes(command.notes, color);
    }
    if (!command.examples.empty()) {
        out += '\n';
        out += heading("Examples:", color);
        out += examples_text(command.examples);
    }
    return out;
}

// The number of edits between two words, where one edit adds, removes or changes a letter, or
// swaps two letters next to each other (the optimal string alignment distance). A swap counts
// as one edit, because "caht" for "chat" is a common typo.
inline std::size_t edit_distance(std::string_view a, std::string_view b) {
    // d[i][j] is the distance between the first i letters of a and the first j letters of b.
    std::vector<std::vector<std::size_t>> d(a.size() + 1, std::vector<std::size_t>(b.size() + 1));
    for (std::size_t i = 0; i <= a.size(); ++i) {
        d[i][0] = i;
    }
    for (std::size_t j = 0; j <= b.size(); ++j) {
        d[0][j] = j;
    }
    for (std::size_t i = 1; i <= a.size(); ++i) {
        for (std::size_t j = 1; j <= b.size(); ++j) {
            const std::size_t change = a[i - 1] == b[j - 1] ? 0 : 1;
            d[i][j] = std::min({d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + change});
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) {
                d[i][j] = std::min(d[i][j], d[i - 2][j - 2] + 1);
            }
        }
    }
    return d[a.size()][b.size()];
}

// The name that `given` most likely meant, for a "did you mean" hint, or empty when no name is
// close. The letters after the dashes set the limit: two edits for four letters or more, one
// edit for two or three, and none for one letter, so that "-x" suggests nothing.
inline std::string_view closest_name(std::string_view given,
                                     std::span<const std::string_view> names) {
    const std::size_t letters = given.size() - std::min(given.find_first_not_of('-'), given.size());
    const std::size_t limit = letters >= 4 ? 2 : letters >= 2 ? 1 : 0;
    std::string_view best;
    std::size_t best_distance = limit + 1;
    for (const auto name : names) {
        const std::size_t distance = edit_distance(given, name);
        if (distance < best_distance) {
            best = name;
            best_distance = distance;
        }
    }
    return best;
}

// The error for a first word that is neither a command nor a flag of macinfer. It names the
// closest command or flag when one is close.
inline std::string unknown_command(std::string_view name) {
    const bool is_flag = name.starts_with('-');
    std::vector<std::string_view> names;
    if (is_flag) {
        names.assign(kTopFlags.begin(), kTopFlags.end());
    } else {
        for (const auto& command : kCommands) {
            names.push_back(command.name);
        }
        names.emplace_back("help");
    }
    std::string out = is_flag ? "error: unknown option \"" : "error: unknown command \"";
    out += name;
    out += '"';
    if (const auto close = closest_name(name, names); !close.empty()) {
        out += " (did you mean \"";
        out += close;
        out += "\"?)";
    }
    out += "\nRun \"macinfer --help\" to list the commands.";
    return out;
}

// The error for an option that a command refuses. It names the closest option that the command
// accepts when one is close.
inline std::string unknown_option(std::string_view option,
                                  std::span<const std::string_view> with_value,
                                  std::span<const std::string_view> alone) {
    std::vector<std::string_view> names(with_value.begin(), with_value.end());
    names.insert(names.end(), alone.begin(), alone.end());
    std::string out = "error: unknown option ";
    out += option;
    if (const auto close = closest_name(option, names); !close.empty()) {
        out += " (did you mean ";
        out += close;
        out += "?)";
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
