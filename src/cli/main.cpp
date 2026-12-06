// The macinfer command-line program (design doc: Repository layout, cli/).
//
//   macinfer device                                 GPU name, memory limits, Metal 4 support
//   macinfer info <model_dir> [--bandwidth GB/s]    config, decode byte budget, repack status
//   macinfer tokenize <model_dir> <text> [--no-special]
//   macinfer detokenize <model_dir> <id>...
//   macinfer chat-prompt <model_dir> <user text> [--system <text>] [--effort <effort>]
//   macinfer plan <model_dir> [--bandwidth GB/s] [--context N] [--chunk N] [--no-prefetch]
//                 [--steps]                       the forward pass of one token, step by step
//   macinfer profile-report <profile.jsonl>         each term of a token against its limit
//   macinfer generate <model_dir> <prompt> [options] text for one prompt (options: see usage)
//   macinfer chat <model_dir> [options]             a conversation with DeepSeek-V4, Inkling
//                                                   or Qwen 4
//   macinfer serve [<model_dir>] [options]          the Anthropic Messages API for DeepSeek-V4,
//                                                   Inkling or Qwen 4
//   macinfer models [--dir <models_dir>] [--json]   the model families and the model folders
//   macinfer pull [<model>] [options]               a model from Hugging Face, checked and repacked
//   macinfer rm <model> [options]                   a model folder, deleted after a question
//   macinfer bench <model_dir> [--json]             the same fixed run on every Mac (ADR-086)
//
// generate runs the whole text path: the chat prompt, sampling, the streamed answer, the
// statistics and the profile. The model folder's config.json picks the model: gpt-oss with
// the harmony format, DeepSeek-V4, Inkling-2-Mini or Qwen 4 with its own format. Each runner first
// lists what a run still needs, such as the repacked weights or the Metal kernels.
//
// chat keeps the model's state between turns, so each turn reads only its new tokens
// (generate/conversation.hpp for DeepSeek-V4, generate/inkling2_conversation.hpp for
// Inkling-2-Mini, generate/qwen4_conversation.hpp for Qwen 4). It runs these three models only.
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <editline/readline.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <spawn.h>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "core/chip_specs.hpp"
#include "core/file_io.hpp"
#include "core/memory_stats.hpp"
#include "core/metallib_path.hpp"
#include "core/safetensors.hpp"
#include "core/system_info.hpp"
#include "core/version.hpp"
#include "experts/expert_file.hpp"
#include "experts/repack.hpp"
#include "generate/conversation.hpp"
#include "generate/generation_config.hpp"
#include "generate/inkling2_conversation.hpp"
#include "generate/qwen4_conversation.hpp"
#include "generate/session.hpp"
#include "generate/state_slots.hpp"
#include "hub/catalog.hpp"
#include "hub/model_store.hpp"
#include "hub/pull.hpp"
#include "metal/device.hpp"
#include "metal/foundation.hpp"
#include "model/deepseek_v4/runner.hpp"
#include "model/family.hpp"
#include "model/gpt_oss/config.hpp"
#include "model/gpt_oss/plan.hpp"
#include "model/gpt_oss/runner.hpp"
#include "model/gpt_oss/weights.hpp"
#include "model/inkling2/runner.hpp"
#include "model/kv_cache.hpp"
#include "model/qwen4/runner.hpp"
#include "profile/bench.hpp"
#include "profile/profile.hpp"
#include "server/catalog.hpp"
#include "server/deepseek_v4/format.hpp"
#include "server/inkling2/format.hpp"
#include "server/qwen4/format.hpp"
#include "server/shared/serve.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/deepseek_chat.hpp"
#include "tokenizer/inkling2_chat.hpp"
#include "tokenizer/qwen4_chat.hpp"

// The environment of this process, for the macinfer-repack child of `macinfer pull`.
extern char** environ;

namespace {

using namespace macinfer;

constexpr double kGB = 1e9;

// Bytes to decimal gigabytes, for printing.
double gb(std::uint64_t bytes) {
    return static_cast<double>(bytes) / kGB;
}

void print_usage() {
    std::println(stderr,
                 "MacInfer {}\n"
                 "usage:\n"
                 "  macinfer device\n"
                 "  macinfer info <model_dir> [--bandwidth <GB/s>]\n"
                 "  macinfer tokenize <model_dir> <text> [--no-special]\n"
                 "  macinfer detokenize <model_dir> <id>...\n"
                 "  macinfer chat-prompt <model_dir> <user text> [--system <text>] "
                 "[--effort <effort>]\n"
                 "  macinfer plan <model_dir> [--bandwidth <GB/s>] [--context <N>] "
                 "[--chunk <N>] [--no-prefetch] [--steps]\n"
                 "  macinfer profile-report <profile.jsonl>\n"
                 "  macinfer generate <model_dir> <prompt> [--prompt-file <file>] [--raw] "
                 "[--system <text>]\n"
                 "        [--effort low|medium|high] [--max-tokens <N>] [--temperature <T>] "
                 "[--top-p <P>] [--seed <N>]\n"
                 "        [--show-reasoning] [--profile <out.jsonl>] [--context <N>] "
                 "[--cache-gb <GB>] [--bandwidth <GB/s>]\n"
                 "        [--ssd <GB/s>] [--cpu] [--no-prefetch] [--prefetch-guesses <N>] "
                 "[--trace <out.jsonl>]\n"
                 "        [--prefill-chunk <N>] [--date <YYYY-MM-DD>]\n"
                 "  macinfer chat <model_dir> [--system <text>] [--effort none|low|high|max] "
                 "[--max-tokens <N>]\n"
                 "        [--temperature <T>] [--top-p <P>] [--seed <N>] [--hide-reasoning] "
                 "[--context <N>] [--cache-gb <GB>]\n"
                 "        [--no-prefetch] [--prefetch-guesses <N>] [--prefill-chunk <N>] "
                 "[--fixed-cache] [--trace <out.jsonl>]\n"
                 "        [--cache-bonus <B>]\n"
                 "  macinfer serve [<model_dir>] [--port <N>] [--api-key-file <file>] "
                 "[--exit-with-stdin] [--context <N>]\n"
                 "        [--cache-gb <GB>] [--cache-bonus <B>] [--checkpoints <N>] "
                 "[--park-mb <MB>] [--slot-gb <GB>] [--slot-dir <dir>]\n"
                 "        [--temperature <T>] [--top-p <P>] [--seed <N>] [--no-prefetch] "
                 "[--prefetch-guesses <N>] [--prefill-chunk <N>]\n"
                 "        [--fixed-cache] [--trace <out.jsonl>]\n"
                 "  macinfer models [--dir <models_dir>] [--json]\n"
                 "  macinfer pull [<model>] [--dir <models_dir>] [--no-repack] [--verify] "
                 "[--jobs <N>]\n"
                 "  macinfer rm <model> [--dir <models_dir>] [--yes]\n"
                 "  macinfer bench <model_dir> [--json] [--cache-gb <GB>] [--cache-bonus <B>]\n"
                 "serve listens on 127.0.0.1 (port 8740 by default) and answers POST /v1/messages "
                 "of the Anthropic API\nand POST /v1/chat/completions and POST /v1/responses of "
                 "the OpenAI API.\n"
                 "Its control API under /macinfer/v1/ gives the status (GET status, GET events) "
                 "and what it runs\n(GET capabilities), cancels a request (POST cancel), and "
                 "loads or unloads the model (POST or\nDELETE model). GET /v1/models lists the "
                 "loaded model. Without <model_dir> it starts with no model.\n"
                 "With --exit-with-stdin it stops when its input ends, for an app that starts it.\n"
                 "--checkpoints N (4 by default) keeps N copies of the model's rolling state, so "
                 "a retry or a changed\nmessage does not read the whole prompt again. Each copy "
                 "takes about 18 MB for DeepSeek-V4-Flash.\n"
                 "--park-mb MB (1024 by default) is the RAM for one parked conversation: a "
                 "request of another\nconversation, such as a title request, parks the live one, "
                 "and a later request brings it back\nwithout reading. 0 parks none.\n"
                 "--slot-gb GB (8 by default) is the SSD room for saved conversations: one that "
                 "leaves RAM, and every\nconversation when the server stops, goes into a slot "
                 "in --slot-dir (~/Library/Caches/macinfer/slots\nby default). A request that a "
                 "slot serves loads it instead of reading the prompt. 0 saves none.\n"
                 "For DeepSeek-V4, --effort none is chat mode (the default), and low, high or max "
                 "is thinking mode.\n"
                 "For Inkling-2-Mini, --effort is none, minimal, low, medium, high (the default), "
                 "xhigh, max or a number\nfrom 0 to 0.99. chat, generate and chat-prompt run it.\n"
                 "For Qwen 4, --effort is xhigh, high (the default), low or off. chat, generate "
                 "and chat-prompt run it.\nIt samples with temperature 1, top-p 0.95 and --top-k "
                 "20, or temperature 0.7 and top-p 0.8 with\n--effort off, as its model card "
                 "says. It reads a prompt in passes of up to 2048\ntokens; --prefill-chunk 1 "
                 "reads it token by token.\n"
                 "When RAM is short, the expert cache of DeepSeek-V4, Inkling-2-Mini and Qwen 4 "
                 "gives memory back to\nother apps; --fixed-cache keeps its size.\n"
                 "--cache-bonus B (DeepSeek-V4) prefers experts in the cache when the router's "
                 "scores are within B: faster, but the answers change and differ from run to "
                 "run. The default is 0.32; --cache-bonus 0 gives the exact model.\n"
                 "serve <folder> of Inkling-2-Mini serves it with --context 65536, --checkpoints 3 "
                 "and --park-mb 2048 by\ndefault. A checkpoint takes about 172 MB, and the "
                 "automatic cache leaves that RAM free. It has no\n--cache-bonus or --trace.\n"
                 "serve <folder> of Qwen 4 serves it with --context 65536 by default. A "
                 "checkpoint takes about 66 MB.\nIt samples with temperature 1, top-p 0.95 and "
                 "--top-k 20 unless a request gives its own values.\nIt has no --cache-bonus or "
                 "--trace. One server runs one model family: the folder picks it, and\nwithout a "
                 "folder the server is DeepSeek-V4's.\n"
                 "models lists the model families that serve runs, whether each thinks by "
                 "default, its efforts and\ndefault context, and the model folders in --dir (or "
                 "$MACINFER_MODELS_DIR, or ~/.macinfer/models): the\nfamily of each, whether "
                 "serve runs it, whether it is repacked, and its longest context.\n"
                 "pull downloads a model from Hugging Face into --dir (or $MACINFER_MODELS_DIR, "
                 "or ~/.macinfer/models),\nchecks the checksum of every file and runs "
                 "macinfer-repack. <model> is a name that `macinfer pull` lists,\nor a repo id "
                 "owner/name[@revision]. A break leaves .part files, and the next pull "
                 "continues them.\n--verify reads every file again. HF_TOKEN is a token for "
                 "gated repos, and HF_ENDPOINT a mirror of\nHugging Face.\n"
                 "--json prints one JSON object, for an app.\n"
                 "bench reads a fixed prompt of 1,024 gpt-oss tokens and writes 256 tokens with "
                 "greedy sampling, the same\non every Mac, then prints the speeds and one summary "
                 "line to post. --json prints one JSON object instead.\n"
                 "generate takes the same DeepSeek-V4 options, with --prompt-file, --raw and "
                 "--show-reasoning.\n"
                 "--bandwidth is the RAM bandwidth for the time estimates. Without it, Apple's "
                 "figure for this Mac's chip is used.\n"
                 "--date is the date in the harmony prompt. Without it, today's date is used, so "
                 "the answer can change from day to day.\n"
                 "--prefill-chunk is the most prompt tokens per pass: 2048 by default, 512 with "
                 "--cpu.",
                 version());
}

int report(const Error& error) {
    std::println(stderr, "error: {}", error.describe());
    return 1;
}

// The value after a flag, or nothing.
std::optional<std::string> flag_value(const std::vector<std::string>& args, std::string_view flag) {
    for (std::size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == flag) {
            return args[i + 1];
        }
    }
    return std::nullopt;
}

bool has_flag(const std::vector<std::string>& args, std::string_view flag) {
    return std::ranges::find(args, flag) != args.end();
}

// A path as a shell word: in single quotes when it holds a character that a shell reads.
std::string shell_word(const std::string& text) {
    const bool plain = std::ranges::all_of(text, [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '/' || c == '.' ||
               c == '_' || c == '-' || c == '~' || c == '+';
    });
    if (plain && !text.empty()) {
        return text;
    }
    std::string quoted = "'";
    for (const char c : text) {
        quoted += c == '\'' ? std::string("'\\''") : std::string(1, c);
    }
    return quoted + "'";
}

// The command that a model folder needs next (hub::FolderState), with the folder as a shell
// word, or nothing for a ready folder. `macinfer models` and `macinfer info` print the same
// advice for the same folder.
std::string next_step(const std::filesystem::path& folder, hub::FolderState state) {
    switch (state) {
    case hub::FolderState::Ready:
        return {};
    case hub::FolderState::DownloadStopped:
        return "run the same macinfer pull again, and it continues the part files";
    case hub::FolderState::NotRepacked:
    case hub::FolderState::RepackDue:
        return "run macinfer-repack " + shell_word(folder.string());
    }
    return {};
}

// A number after a flag, or the default. A value that is not a finite number, or that is below
// the minimum (or equal to it, when allow_minimum is false), is an error. strtod() reads "inf",
// "nan" and "1e999" as numbers, and an infinite size turned into an integer is undefined.
std::optional<double> number_flag(const std::vector<std::string>& args, std::string_view flag,
                                  double fallback, double minimum = 0.0,
                                  bool allow_minimum = false) {
    const auto value = flag_value(args, flag);
    if (!value) {
        return fallback;
    }
    char* end = nullptr;
    const double number = std::strtod(value->c_str(), &end);
    const bool in_range = allow_minimum ? number >= minimum : number > minimum;
    if (end == value->c_str() || *end != '\0' || !std::isfinite(number) || !in_range) {
        std::println(stderr, "error: {} needs a number {} {}, got \"{}\"", flag,
                     allow_minimum ? "of at least" : "above", minimum, *value);
        return std::nullopt;
    }
    return number;
}

// The RAM bandwidth that the time estimates divide by, and where it comes from (ADR-011).
struct Bandwidth {
    double gb_per_s = 0; // 0 when unknown
    std::string source;
};

// --bandwidth when given, else Apple's figure for this Mac's chip. Nothing after a bad
// --bandwidth value.
std::optional<Bandwidth> ram_bandwidth(const std::vector<std::string>& args) {
    if (flag_value(args, "--bandwidth")) {
        const auto value = number_flag(args, "--bandwidth", 0.0);
        if (!value) {
            return std::nullopt;
        }
        return Bandwidth{.gb_per_s = *value, .source = "--bandwidth"};
    }
    const metal::ScopedPool pool;
    auto device = metal::Device::create_default();
    if (!device) {
        return Bandwidth{.gb_per_s = 0, .source = "no Metal device"};
    }
    const auto info = device->info();
    const auto spec = spec_ram_gb_per_s(info.name, info.gpu_cores);
    return Bandwidth{.gb_per_s = spec.value_or(0.0),
                     .source = std::format("Apple's figure for the {}", info.name)};
}

// The model family of a folder (model/family.hpp). serve and `macinfer models` ask the same
// function.
using Family = ModelFamily;

// The default --context of serve for a family that it runs (server/catalog.hpp).
double serve_context(Family family) {
    return static_cast<double>(server::served_family(family)->default_context);
}

// DeepSeek-V4's --effort: "none" is chat mode, and low, high or max is thinking mode with
// that effort (deepseek_chat.hpp). Nothing after a bad value.
struct DeepseekMode {
    bool thinking = false;
    std::string effort = "low";
};

std::optional<DeepseekMode> deepseek_mode(const std::vector<std::string>& args) {
    const auto value = flag_value(args, "--effort").value_or("none");
    if (value == "none") {
        return DeepseekMode{};
    }
    if (tokenizer::is_deepseek_effort(value)) {
        return DeepseekMode{.thinking = true, .effort = value};
    }
    std::println(stderr, "error: --effort for DeepSeek-V4 is none, low, high or max, got \"{}\"",
                 value);
    return std::nullopt;
}

// Inkling-2-Mini's --effort without the flag: the effort that a chat uses by default.
constexpr std::string_view kInkling2Effort = "high";

// Inkling-2-Mini's --effort: a name or a number from 0 to 0.99 (inkling2_chat.hpp). Nothing
// after a bad value.
std::optional<std::string> inkling2_effort(const std::vector<std::string>& args) {
    auto value = flag_value(args, "--effort").value_or(std::string(kInkling2Effort));
    if (tokenizer::inkling2_effort_text(value)) {
        return value;
    }
    std::println(stderr,
                 "error: --effort for Inkling-2-Mini is none, minimal, low, medium, high, xhigh, "
                 "max or a number from 0 to 0.99, got \"{}\"",
                 value);
    return std::nullopt;
}

// Qwen 4's --effort: xhigh, high, low or off (qwen4_chat.hpp). Without the flag, high, the
// release's default. Nothing after a bad value.
std::optional<std::string> qwen4_effort(const std::vector<std::string>& args) {
    auto value = flag_value(args, "--effort").value_or("high");
    if (value == "xhigh" || value == "high" || value == "low" || value == "off") {
        return value;
    }
    std::println(stderr, "error: --effort for Qwen 4 is xhigh, high, low or off, got \"{}\"",
                 value);
    return std::nullopt;
}

int cmd_device() {
    const metal::ScopedPool pool;
    auto device = metal::Device::create_default();
    if (!device) {
        return report(device.error());
    }
    const auto info = device->info();
    std::println("device:                         {}", info.name);
    std::println("unified memory:                 {}", info.unified_memory ? "yes" : "no");
    std::println("Metal 4:                        {}", info.supports_metal4 ? "yes" : "no");
    std::println("recommendedMaxWorkingSetSize:   {:.2f} GB", gb(info.recommended_max_working_set));
    std::println("maxBufferLength:                {:.2f} GB", gb(info.max_buffer_length));
    std::println("GPU cores:                      {}",
                 info.gpu_cores > 0 ? std::to_string(info.gpu_cores) : "unknown");
    if (const auto bandwidth = spec_ram_gb_per_s(info.name, info.gpu_cores)) {
        std::println("RAM bandwidth (Apple's figure): {:.0f} GB/s", *bandwidth);
    } else {
        std::println("RAM bandwidth (Apple's figure): unknown for this chip");
    }
    return 0;
}

// Byte sizes of the checkpoint tensors: from the weight files when they are present, or
// from the headers that the tests fetch with HTTP range requests.
std::map<std::string, std::uint64_t, std::less<>> tensor_sizes(const std::filesystem::path& dir) {
    std::map<std::string, std::uint64_t, std::less<>> sizes;
    if (auto checkpoint = Checkpoint::open(dir)) {
        for (const auto& entry : checkpoint->entries()) {
            sizes[entry.tensor->name] = entry.tensor->size;
        }
        return sizes;
    }
    std::error_code error;
    for (const auto& item : std::filesystem::directory_iterator(dir / "headers", error)) {
        auto text = read_text_file(item.path());
        if (!text) {
            continue;
        }
        const auto root = nlohmann::json::parse(*text, nullptr, false);
        if (root.is_discarded()) {
            continue;
        }
        for (const auto& [name, value] : root.items()) {
            if (name != "__metadata__") {
                const auto offsets = value["data_offsets"];
                sizes[name] = offsets[1].get<std::uint64_t>() - offsets[0].get<std::uint64_t>();
            }
        }
    }
    return sizes;
}

int cmd_info(const std::vector<std::string>& args) {
    const std::filesystem::path dir = args[0];
    auto config = gpt_oss::GptOssConfig::load(dir / "config.json");
    if (!config) {
        return report(config.error());
    }
    std::println(
        "model:     gpt-oss, {} layers, hidden {}, {} experts ({} active), {} query heads, "
        "{} KV heads",
        config->num_layers, config->hidden_size, config->num_experts, config->experts_per_token,
        config->num_heads, config->num_kv_heads);

    const auto sizes = tensor_sizes(dir);
    if (sizes.empty()) {
        std::println("weights:   not found, so no byte budget");
    } else {
        auto budget = gpt_oss::decode_byte_budget(*config, [&](std::string_view name) {
            const auto it = sizes.find(name);
            return it == sizes.end() ? std::nullopt : std::optional<std::uint64_t>(it->second);
        });
        if (!budget) {
            return report(budget.error());
        }
        const auto bandwidth = ram_bandwidth(args);
        if (!bandwidth) {
            return 2;
        }
        std::println("decode bytes per token (KV cache not counted):");
        std::println("  attention   {:7.3f} GB", gb(budget->attention));
        std::println("  experts     {:7.3f} GB", gb(budget->experts));
        std::println("  lm_head     {:7.3f} GB", gb(budget->lm_head));
        std::println("  routers     {:7.3f} GB", gb(budget->routers));
        std::println("  norms       {:7.3f} GB", gb(budget->norms));
        std::println("  embedding   {:7.3f} GB", gb(budget->embedding_row));
        std::println("  total       {:7.3f} GB", gb(budget->total()));
        if (bandwidth->gb_per_s > 0) {
            std::println("decode ceiling at {:.0f} GB/s ({}): {:.1f} tokens/s", bandwidth->gb_per_s,
                         bandwidth->source, bandwidth->gb_per_s / gb(budget->total()));
        } else {
            std::println("decode ceiling: the RAM bandwidth of this chip is unknown; pass "
                         "--bandwidth <GB/s>");
        }
    }

    // The same state and the same advice as `macinfer models` (hub/model_store.hpp). So a repack
    // that is older than new weights, or a stopped download, does not show as ready.
    const hub::FolderState state = hub::read_folder_disk(dir).state;
    auto index = experts::read_expert_index(dir / "macinfer" / "experts.json");
    if (index && state != hub::FolderState::NotRepacked) {
        std::println("repacked:  {} ({:.2f} GB of expert records, slot size {} bytes)",
                     (dir / "macinfer").string(), gb(index->total_bytes()), index->slot_size());
    } else {
        std::println("repacked:  no");
    }
    const std::string step = next_step(dir, state);
    std::println("state:     {}{}", hub::folder_state_text(state), step.empty() ? "" : "; " + step);
    return 0;
}

int cmd_tokenize(const std::vector<std::string>& args) {
    auto tokenizer =
        tokenizer::BpeTokenizer::load(std::filesystem::path(args[0]) / "tokenizer.json");
    if (!tokenizer) {
        return report(tokenizer.error());
    }
    auto ids = tokenizer->encode(args[1], !has_flag(args, "--no-special"));
    if (!ids) {
        return report(ids.error());
    }
    std::string line;
    for (const auto id : *ids) {
        line += std::format("{} ", id);
    }
    std::println("{}", line);
    std::println(stderr, "{} tokens", ids->size());
    return 0;
}

int cmd_detokenize(const std::vector<std::string>& args) {
    auto tokenizer =
        tokenizer::BpeTokenizer::load(std::filesystem::path(args[0]) / "tokenizer.json");
    if (!tokenizer) {
        return report(tokenizer.error());
    }
    std::vector<std::int32_t> ids;
    for (std::size_t i = 1; i < args.size(); ++i) {
        std::int32_t id = 0;
        const auto& text = args[i];
        if (std::from_chars(text.data(), text.data() + text.size(), id).ec != std::errc{}) {
            std::println(stderr, "error: {} is not a token ID", text);
            return 2;
        }
        ids.push_back(id);
    }
    auto text = tokenizer->decode(ids);
    if (!text) {
        return report(text.error());
    }
    std::println("{}", *text);
    return 0;
}

int cmd_chat_prompt(const std::vector<std::string>& args) {
    std::vector<tokenizer::ChatMessage> messages;
    if (auto system = flag_value(args, "--system")) {
        messages.push_back({tokenizer::ChatMessage::Role::System, *system, ""});
    }
    messages.push_back({tokenizer::ChatMessage::Role::User, args[1], ""});
    if (model_family(args[0]) == Family::Qwen4) {
        // Qwen 4 turns each segment into tokens on its own (qwen4_chat.hpp).
        const auto effort = qwen4_effort(args);
        if (!effort) {
            return 2;
        }
        auto pieces = tokenizer::render_qwen4_pieces(messages, {.reasoning_effort = *effort});
        if (!pieces) {
            return report(pieces.error());
        }
        std::string text;
        for (const tokenizer::Qwen4Piece& piece : *pieces) {
            text += piece.text;
        }
        std::println("{}", text);
        if (auto tokenizer = tokenizer::BpeTokenizer::load(qwen4::tokenizer_path(args[0]))) {
            if (auto ids = tokenizer::encode_qwen4_prompt(*tokenizer, *pieces)) {
                std::println(stderr, "{} tokens", ids->size());
            }
        }
        return 0;
    }
    Result<std::string> prompt = std::string();
    if (model_family(args[0]) == Family::Inkling2) {
        const auto effort = inkling2_effort(args);
        if (!effort) {
            return 2;
        }
        prompt = tokenizer::render_inkling2(messages, {.reasoning_effort = *effort});
    } else if (model_family(args[0]) == Family::DeepseekV4) {
        const auto mode = deepseek_mode(args);
        if (!mode) {
            return 2;
        }
        prompt = tokenizer::render_deepseek_v4(
            messages, {.thinking = mode->thinking, .reasoning_effort = mode->effort});
    } else {
        tokenizer::HarmonyOptions options;
        options.current_date = tokenizer::today_iso_date();
        if (auto effort = flag_value(args, "--effort")) {
            options.reasoning_effort = *effort;
        }
        prompt = tokenizer::render_harmony(messages, options);
    }
    if (!prompt) {
        return report(prompt.error());
    }
    std::println("{}", *prompt);
    auto tokenizer =
        tokenizer::BpeTokenizer::load(std::filesystem::path(args[0]) / "tokenizer.json");
    if (tokenizer) {
        if (auto ids = tokenizer->encode(*prompt)) {
            std::println(stderr, "{} tokens", ids->size());
        }
    }
    return 0;
}

// What one decode token does, step by step, with each step's time at the memory bandwidth.
// The time is weight bytes / bandwidth: the limit of a kernel that only streams its weights.
int cmd_plan(const std::vector<std::string>& args) {
    const std::filesystem::path dir = args[0];
    const auto bandwidth = ram_bandwidth(args);
    const auto context = number_flag(args, "--context", 8192.0);
    const auto chunk = number_flag(args, "--chunk", 2048.0); // the GPU runner's default
    if (!bandwidth || !context || !chunk) {
        return 2;
    }
    if (bandwidth->gb_per_s <= 0) {
        std::println(stderr, "error: the RAM bandwidth of this chip is unknown; pass "
                             "--bandwidth <GB/s>");
        return 2;
    }
    auto config = gpt_oss::GptOssConfig::load(dir / "config.json");
    if (!config) {
        return report(config.error());
    }
    const auto sizes = tensor_sizes(dir);
    const gpt_oss::TensorBytes bytes_of = [&](std::string_view name) {
        const auto it = sizes.find(name);
        return it == sizes.end() ? std::nullopt : std::optional<std::uint64_t>(it->second);
    };
    auto plan = gpt_oss::decode_plan(*config, bytes_of,
                                     {.prefetch_guess = !has_flag(args, "--no-prefetch")});
    if (!plan) {
        return report(plan.error());
    }
    const double bytes_per_us = bandwidth->gb_per_s * 1e3; // GB/s = 1e3 bytes per us
    const auto us = [&](std::uint64_t bytes) { return static_cast<double>(bytes) / bytes_per_us; };

    std::println("one decode token: {} steps in {} segments, {} hand-offs to the CPU",
                 plan->step_count(), plan->segments.size(), plan->segments.size());
    std::println("{:>3}  {:<38} {:>5} {:>9} {:>9}  {}", "seg", "GPU work", "steps", "MB", "us",
                 "then the CPU");
    const std::size_t last = plan->segments.size() - 1;
    for (std::size_t s = 0; s <= last; ++s) {
        const auto& segment = plan->segments[s];
        std::uint64_t bytes = 0;
        for (const auto& step : segment.steps) {
            bytes += step.weight_bytes;
            if (has_flag(args, "--steps")) {
                std::println("       {:<44} {:>9.3f} MB {:>8.1f} us", step.label,
                             static_cast<double>(step.weight_bytes) / 1e6, us(step.weight_bytes));
            }
        }
        const std::string work =
            s == 0      ? std::string("embedding, layer 0 attention")
            : s == last ? std::format("layer {} experts, output head", s - 1)
                        : std::format("layer {} experts, layer {} attention", s - 1, s);
        const std::string handoff =
            segment.handoff == gpt_oss::Handoff::Logits
                ? std::string("samples the next token")
                : std::format("maps layer {} experts to slots", segment.handoff_layer);
        std::println("{:>3}  {:<38} {:>5} {:>9.1f} {:>9.1f}  {}", s, work, segment.steps.size(),
                     static_cast<double>(bytes) / 1e6, us(bytes), handoff);
    }

    std::map<std::string_view, std::pair<int, std::uint64_t>> by_op;
    for (const auto& segment : plan->segments) {
        for (const auto& step : segment.steps) {
            auto& [count, bytes] = by_op[gpt_oss::op_name(step.op)];
            ++count;
            bytes += step.weight_bytes;
        }
    }
    const std::uint64_t total = plan->weight_bytes_per_token();
    std::println("\nby operation, at {:.0f} GB/s ({}):", bandwidth->gb_per_s, bandwidth->source);
    for (const auto& [name, entry] : by_op) {
        std::println("  {:<16} {:>4} steps {:>9.3f} GB {:>6.1f}% {:>9.1f} us", name, entry.first,
                     gb(entry.second),
                     total == 0
                         ? 0.0
                         : 100.0 * static_cast<double>(entry.second) / static_cast<double>(total),
                     us(entry.second));
    }
    std::println("  {:<16} {:>4} steps {:>9.3f} GB {:>7} {:>9.1f} us  ({:.1f} tokens/s)", "total",
                 plan->step_count(), gb(total), "", us(total), 1e6 / us(total));

    // Attention also reads the KV cache: every visible row of K and V, in every layer.
    const auto ctx = static_cast<std::int64_t>(*context);
    const KvCacheConfig kv{.max_context = ctx, .max_chunk = static_cast<std::int64_t>(*chunk)};
    std::uint64_t kv_reads = 0;
    for (const auto& layer : gpt_oss::kv_layers(*config)) {
        const std::int64_t visible = layer.window == 0 ? ctx : std::min(ctx, layer.window);
        kv_reads += 2 * static_cast<std::uint64_t>(visible) *
                    static_cast<std::uint64_t>(layer.kv_heads * layer.head_dim) * 2;
    }
    std::println("\nat position {} the attention also reads {:.3f} GB of KV cache per token "
                 "({:.1f} us)",
                 ctx, gb(kv_reads), us(kv_reads));
    std::println("memory: KV cache for {} tokens (BF16) {:.3f} GB, workspace for {} tokens "
                 "{:.1f} MB",
                 ctx, gb(KvCache::bytes_needed(gpt_oss::kv_layers(*config), kv)), kv.max_chunk,
                 static_cast<double>(plan->workspace_bytes(kv.max_chunk)) / 1e6);
    return 0;
}

int cmd_profile_report(const std::vector<std::string>& args) {
    auto profile = profile::read_profile(args[0]);
    if (!profile) {
        return report(profile.error());
    }
    std::print("{}", profile::format_report(*profile, profile::summarize(*profile)));
    return 0;
}

// Text for one prompt. The answer goes to stdout as it arrives. The reasoning (with
// --show-reasoning), tool calls and the statistics go to stderr, so stdout holds only the
// answer and can go into a file or a pipe.
// Checks the arguments after the model folder: options that take a value skip it, options
// that stand alone are skipped. Anything else that starts with "--" is a typo, and a typo
// must not pass silently. Returns the other arguments, or nothing after an error.
std::optional<std::vector<std::string>>
positional_args(const std::vector<std::string>& args, std::span<const std::string_view> with_value,
                std::span<const std::string_view> alone) {
    std::vector<std::string> positional;
    for (std::size_t i = 1; i < args.size(); ++i) {
        const std::string_view arg = args[i];
        if (std::ranges::contains(with_value, arg)) {
            if (i + 1 == args.size()) {
                // flag_value() then finds nothing, and the default applies in silence.
                std::println(stderr, "error: {} needs a value", arg);
                return std::nullopt;
            }
            ++i; // skip the value
        } else if (std::ranges::contains(alone, arg)) {
            continue;
        } else if (arg.starts_with("--")) {
            std::println(stderr, "error: unknown option {}", arg);
            return std::nullopt;
        } else {
            positional.emplace_back(arg);
        }
    }
    return positional;
}

// --seed, or a random seed. Nothing after a bad value.
std::optional<std::uint64_t> seed_flag(const std::vector<std::string>& args) {
    std::uint64_t seed = std::random_device{}();
    if (auto value = flag_value(args, "--seed")) {
        if (std::from_chars(value->data(), value->data() + value->size(), seed).ec != std::errc{}) {
            std::println(stderr, "error: --seed needs a whole number, got \"{}\"", *value);
            return std::nullopt;
        }
    }
    return seed;
}

// The options of `generate` and `chat` for DeepSeek-V4 that set up the runner and the token
// loop.
struct DeepseekSetup {
    deepseek_v4::RunnerOptions runner;
    generate::GenerateOptions generate;
    DeepseekMode mode;
    std::uint64_t seed = 0;
};

// The cache bonus of DeepSeek-V4 without --cache-bonus (ADR-057). On the M5 Pro it decoded
// a coding answer 50% faster, and the top token agreed with the exact model's at 98.8% of the
// positions; for prose at 92.8%. The owner chose it for chat on 2026-11-23, and for generate
// too on 2026-11-24. The tests and gates set the runner's options themselves, so they keep
// the exact model.
constexpr double kCacheBonus = 0.32;

// The routing that a run uses, for its first lines.
std::string routing_text(float cache_bonus) {
    return cache_bonus > 0 ? std::format("cache-aware routing with a bonus of {:g} "
                                         "(--cache-bonus 0 for the exact model)",
                                         cache_bonus)
                           : std::string("exact routing");
}

// The options without the model folder: what `serve` checks before it has a model.
std::optional<DeepseekSetup> deepseek_flags(const std::vector<std::string>& args,
                                            double default_context, double default_max_tokens) {
    const auto mode = deepseek_mode(args);
    const auto max_tokens = number_flag(args, "--max-tokens", default_max_tokens, 1, true);
    // DeepSeek's generation_config.json gives temperature 1 and top_p 1.
    const auto temperature = number_flag(args, "--temperature", 1.0, 0, true);
    const auto top_p = number_flag(args, "--top-p", 1.0);
    const auto context = number_flag(args, "--context", default_context, 1, true);
    const auto cache_gb = number_flag(args, "--cache-gb", 0, 0, true);
    const auto guesses = number_flag(args, "--prefetch-guesses", 0, 0, true);
    // 0 is not a valid value to pass, but as the default it means the runner's own default.
    const auto prefill_chunk = number_flag(args, "--prefill-chunk", 0, 1, true);
    const auto cache_bonus = number_flag(args, "--cache-bonus", kCacheBonus, 0, true);
    const auto seed = seed_flag(args);
    if (!mode || !max_tokens || !temperature || !top_p || !context || !cache_gb || !guesses ||
        !prefill_chunk || !cache_bonus || !seed) {
        return std::nullopt;
    }
    DeepseekSetup setup;
    setup.mode = *mode;
    setup.seed = *seed;
    setup.runner.max_context = static_cast<std::int64_t>(*context);
    setup.runner.expert_cache_bytes = static_cast<std::uint64_t>(*cache_gb * kGB);
    setup.runner.prefetch = !has_flag(args, "--no-prefetch");
    setup.runner.shrink_cache = !has_flag(args, "--fixed-cache");
    setup.runner.trace = flag_value(args, "--trace").value_or("");
    setup.runner.cache_bonus = static_cast<float>(*cache_bonus);
    setup.runner.prefetch_guesses = static_cast<int>(*guesses);
    setup.runner.prompt_pass_tokens = static_cast<int>(*prefill_chunk);
    // Without --cache-gb the expert cache fills the GPU's working set. When RAM is short, it
    // gives blocks back to macOS, unless --fixed-cache keeps its size.
    setup.runner.shrink_cache = !has_flag(args, "--fixed-cache");
    setup.generate.max_new_tokens = static_cast<int>(*max_tokens);
    setup.generate.sampling = {.temperature = static_cast<float>(*temperature),
                               .top_p = static_cast<float>(*top_p),
                               .seed = *seed};
    return setup;
}

// The options of `generate` and `chat`, with the stop tokens of the model's
// generation_config.json.
std::optional<DeepseekSetup> deepseek_setup(const std::vector<std::string>& args,
                                            const std::filesystem::path& dir,
                                            double default_context, double default_max_tokens) {
    auto setup = deepseek_flags(args, default_context, default_max_tokens);
    if (!setup) {
        return std::nullopt;
    }
    auto generation_config = generate::load_generation_config(dir / "generation_config.json");
    if (!generation_config) {
        report(generation_config.error());
        return std::nullopt;
    }
    setup->generate.stop_tokens = generation_config->stop_tokens;
    return setup;
}

// The options that `generate` and `chat` share for DeepSeek-V4.
constexpr std::array<std::string_view, 12> kDeepseekWithValue = {
    "--system",   "--effort",     "--max-tokens", "--temperature",      "--top-p",
    "--seed",     "--context",    "--trace",      "--prefetch-guesses", "--prefill-chunk",
    "--cache-gb", "--cache-bonus"};

// Prints the reasoning dim on stderr and the answer on stdout, as `generate` does for gpt-oss.
struct ReasoningPrinter {
    bool show = true;
    bool color = isatty(STDERR_FILENO) != 0;
    bool in_reasoning = false;

    void end() {
        if (in_reasoning) {
            std::print(stderr, "{}\n", color ? "\x1b[0m" : "");
            in_reasoning = false;
        }
    }
    generate::SessionOutput output() {
        generate::SessionOutput out;
        out.answer = [this](std::string_view text) {
            end();
            std::fwrite(text.data(), 1, text.size(), stdout);
            std::fflush(stdout);
        };
        if (show) {
            out.reasoning = [this](std::string_view text) {
                if (!in_reasoning) {
                    std::print(stderr, "{}", color ? "\x1b[2m" : "[reasoning] ");
                    in_reasoning = true;
                }
                std::fwrite(text.data(), 1, text.size(), stderr);
            };
        }
        return out;
    }
};

const char* stop_text(generate::StopReason stop) {
    switch (stop) {
    case generate::StopReason::StopToken:
        return "a stop token";
    case generate::StopReason::MaxTokens:
        return "the token limit";
    case generate::StopReason::Caller:
        return "Ctrl-C";
    }
    return "an error";
}

// `generate` for DeepSeek-V4: one prompt in, the answer out.
int cmd_generate_deepseek(const std::vector<std::string>& args) {
    const std::filesystem::path dir = args[0];
    std::vector<std::string_view> with_value(kDeepseekWithValue.begin(), kDeepseekWithValue.end());
    with_value.push_back("--prompt-file");
    static constexpr std::array<std::string_view, 4> kAlone = {"--raw", "--show-reasoning",
                                                               "--no-prefetch", "--fixed-cache"};
    const auto positional = positional_args(args, with_value, kAlone);
    if (!positional) {
        return 2;
    }
    std::string prompt;
    if (auto file = flag_value(args, "--prompt-file")) {
        auto text = read_text_file(*file);
        if (!text) {
            return report(text.error());
        }
        prompt = std::move(*text);
    } else if (positional->size() == 1) {
        prompt = positional->front();
    } else {
        std::println(stderr, "error: give one prompt, as text or with --prompt-file <file>");
        return 2;
    }
    const auto setup = deepseek_setup(args, dir, 8192, 2048);
    if (!setup) {
        return 2;
    }
    auto tokenizer = tokenizer::BpeTokenizer::load(dir / "tokenizer.json");
    if (!tokenizer) {
        return report(tokenizer.error());
    }
    generate::SessionOptions options;
    options.chat = !has_flag(args, "--raw");
    options.format = generate::ChatFormat::DeepseekV4;
    options.system = flag_value(args, "--system").value_or("");
    options.thinking = setup->mode.thinking;
    options.reasoning_effort = setup->mode.effort;
    options.generate = setup->generate;

    // The prompt works without a model, so show its size before the runner can fail.
    auto rendered = generate::render_prompt(prompt, options);
    if (!rendered) {
        return report(rendered.error());
    }
    auto prompt_ids = tokenizer->encode(*rendered, true);
    if (!prompt_ids) {
        return report(prompt_ids.error());
    }
    std::println(stderr, "prompt: {} token{}, {}; {}", prompt_ids->size(),
                 prompt_ids->size() == 1 ? "" : "s",
                 !options.chat      ? "raw text"
                 : options.thinking ? "DeepSeek-V4 chat format, thinking mode"
                                    : "DeepSeek-V4 chat format, chat mode",
                 routing_text(setup->runner.cache_bonus));
    auto model = deepseek_v4::open_runner(dir, setup->runner);
    if (!model) {
        return report(model.error());
    }
    std::println(stderr, "{}", model->description);

    ReasoningPrinter printer{.show = has_flag(args, "--show-reasoning")};
    auto result = generate::run_prompt(*tokenizer, model->step, prompt, options, printer.output());
    printer.end();
    std::println("");
    std::fflush(stdout); // the answer's last line before the statistics on stderr
    if (!result) {
        return report(result.error());
    }
    const auto& stats = result->generation.stats;
    std::println(stderr,
                 "prefill: {} tokens in {:.3f} s ({:.1f} tokens/s), first token after "
                 "{:.3f} s",
                 stats.prompt_tokens, stats.prefill_seconds, stats.prefill_tokens_per_second(),
                 stats.prefill_seconds);
    std::println(stderr, "decode:  {} new tokens, {:.1f} tokens/s, stopped at {}, seed {}",
                 stats.new_tokens, stats.decode_tokens_per_second(),
                 stop_text(result->generation.stop), setup->seed);
    for (const std::string& note : model->cache_notes()) {
        std::println(stderr, "{}", note);
    }
    std::println(stderr, "{}", model->stats());
    return 0;
}

// Ctrl-C during an answer sets this flag, and the conversation stops after the current
// token. At the prompt, Ctrl-C quits as usual.
std::atomic<bool> g_interrupted{false};

extern "C" void on_interrupt(int /*signal*/) {
    g_interrupted.store(true);
}

// Sets the Ctrl-C handler for the time of one answer.
class InterruptScope {
public:
    InterruptScope() {
        g_interrupted.store(false);
        struct sigaction action{};
        action.sa_handler = on_interrupt;
        sigemptyset(&action.sa_mask);
        sigaction(SIGINT, &action, &previous_);
    }
    ~InterruptScope() { sigaction(SIGINT, &previous_, nullptr); }
    InterruptScope(const InterruptScope&) = delete;
    InterruptScope& operator=(const InterruptScope&) = delete;

private:
    struct sigaction previous_{};
};

// One line of input. On a terminal, libedit gives line editing and history. From a pipe, it
// is a plain read. Nothing at the end of the input.
std::optional<std::string> read_line(const char* prompt, bool terminal) {
    if (!terminal) {
        std::string line;
        if (!std::getline(std::cin, line)) {
            return std::nullopt;
        }
        return line;
    }
    char* raw = readline(prompt);
    if (raw == nullptr) {
        return std::nullopt;
    }
    std::string line(raw);
    std::free(raw);
    return line;
}

// The user's next message: one line, or the lines between two lines of """ for text that
// has line breaks, such as pasted code. Nothing at the end of the input.
std::optional<std::string> read_message(bool terminal) {
    auto line = read_line("> ", terminal);
    if (!line || *line != "\"\"\"") {
        return line;
    }
    std::string text;
    while (auto next = read_line("... ", terminal)) {
        if (*next == "\"\"\"") {
            return text;
        }
        text += text.empty() ? *next : "\n" + *next;
    }
    return std::nullopt;
}

constexpr std::string_view kChatHelp =
    "Type a message and press Return. For text with line breaks, type \"\"\" on a line, the "
    "text, then \"\"\" again.\n"
    "Ctrl-C stops an answer; at the prompt, it quits. Ctrl-D quits too.\n"
    "/reset starts a new conversation, /stats shows the expert cache, /help shows this, /exit "
    "quits.";

// `chat`: a conversation of many turns with DeepSeek-V4 that keeps the model's state, so each
// turn reads only its new tokens (generate/conversation.hpp).
int cmd_chat_inkling2(const std::vector<std::string>& args);
int cmd_chat_qwen4(const std::vector<std::string>& args);

int cmd_chat(const std::vector<std::string>& args) {
    const std::filesystem::path dir = args[0];
    if (model_family(dir) == Family::Inkling2) {
        return cmd_chat_inkling2(args);
    }
    if (model_family(dir) == Family::Qwen4) {
        return cmd_chat_qwen4(args);
    }
    if (model_family(dir) != Family::DeepseekV4) {
        std::println(stderr,
                     "error: chat runs DeepSeek-V4, Inkling-2-Mini and Qwen 4 only; {} is none "
                     "of them. Use generate for gpt-oss.",
                     dir.string());
        return 2;
    }
    static constexpr std::array<std::string_view, 3> kAlone = {"--no-prefetch", "--hide-reasoning",
                                                               "--fixed-cache"};
    const auto positional = positional_args(args, kDeepseekWithValue, kAlone);
    if (!positional) {
        return 2;
    }
    if (!positional->empty()) {
        std::println(stderr, "error: chat reads its messages from the input, not from \"{}\"",
                     positional->front());
        return 2;
    }
    const auto setup = deepseek_setup(args, dir, 16384, 4096);
    if (!setup) {
        return 2;
    }
    auto tokenizer = tokenizer::BpeTokenizer::load(dir / "tokenizer.json");
    if (!tokenizer) {
        return report(tokenizer.error());
    }
    // The runner's warm-up makes all of its memory resident before the first question
    // (ADR-056). With other apps open, macOS can first need seconds to make room.
    std::println(stderr, "Loading the model into memory...");
    auto model = deepseek_v4::open_runner(dir, setup->runner);
    if (!model) {
        return report(model.error());
    }
    std::println(stderr, "{}", model->description);
    auto conversation =
        generate::Conversation::create(*tokenizer, model->step, model->reset,
                                       {.system = flag_value(args, "--system").value_or(""),
                                        .thinking = setup->mode.thinking,
                                        .reasoning_effort = setup->mode.effort,
                                        .generate = setup->generate});
    if (!conversation) {
        return report(conversation.error());
    }
    const bool terminal = isatty(STDIN_FILENO) != 0;
    const bool color = isatty(STDERR_FILENO) != 0;
    std::println(stderr, "DeepSeek-V4, {}, {}. /help lists the commands.",
                 setup->mode.thinking ? std::format("thinking mode, {} effort", setup->mode.effort)
                                      : std::string("chat mode"),
                 routing_text(setup->runner.cache_bonus));
    while (auto message = read_message(terminal)) {
        if (message->empty()) {
            continue;
        }
        if (terminal) {
            add_history(message->c_str());
        }
        if (*message == "/exit" || *message == "/quit") {
            break;
        }
        if (*message == "/help") {
            std::println(stderr, "{}", kChatHelp);
            continue;
        }
        if (*message == "/stats") {
            std::println(stderr, "{}; {} of {} positions used", model->stats(),
                         conversation->context_tokens(), model->max_context);
            continue;
        }
        if (*message == "/reset") {
            conversation->reset();
            std::println(stderr, "new conversation");
            continue;
        }
        ReasoningPrinter printer{.show = !has_flag(args, "--hide-reasoning"), .color = color};
        auto turn = [&] {
            const InterruptScope interrupt;
            return conversation->say(*message, printer.output(),
                                     [] { return g_interrupted.load(); });
        }();
        printer.end();
        std::println("");
        std::fflush(stdout);
        if (!turn) {
            report(turn.error());
            std::println(stderr,
                         "/reset starts a new conversation. A conversation longer than {} "
                         "positions needs a larger --context.",
                         model->max_context);
            continue;
        }
        const auto& stats = turn->generation.stats;
        std::println(stderr,
                     "{}[{} tokens read in {:.1f} s, {} written at {:.1f} tokens/s, "
                     "stopped at {}; {} of {} positions]{}",
                     color ? "\x1b[2m" : "", turn->fed.size(), stats.prefill_seconds,
                     stats.new_tokens, stats.decode_tokens_per_second(),
                     stop_text(turn->generation.stop), conversation->context_tokens(),
                     model->max_context, color ? "\x1b[0m" : "");
        // A block of the expert cache that went back to macOS during the answer (ADR-056).
        for (const std::string& note : model->cache_notes()) {
            std::println(stderr, "{}[{}]{}", color ? "\x1b[2m" : "", note, color ? "\x1b[0m" : "");
        }
    }
    return 0;
}

// ----- Inkling-2-Mini (milestone 10) -----

// The options of `generate` and `chat` for Inkling-2-Mini.
struct Inkling2Setup {
    inkling2::RunnerOptions runner;
    generate::GenerateOptions generate;
    std::string effort;
    std::uint64_t seed = 0;
};

constexpr std::array<std::string_view, 10> kInkling2WithValue = {
    "--system", "--effort",  "--max-tokens", "--temperature",      "--top-p",
    "--seed",   "--context", "--cache-gb",   "--prefetch-guesses", "--prefill-chunk"};

std::optional<Inkling2Setup> inkling2_setup(const std::vector<std::string>& args,
                                            const std::filesystem::path& dir,
                                            double default_context, double default_max_tokens) {
    const auto effort = inkling2_effort(args);
    const auto max_tokens = number_flag(args, "--max-tokens", default_max_tokens, 1, true);
    // Inkling's generation_config.json gives temperature 1 and no top_p.
    const auto temperature = number_flag(args, "--temperature", 1.0, 0, true);
    const auto top_p = number_flag(args, "--top-p", 1.0);
    const auto context = number_flag(args, "--context", default_context, 1, true);
    // Without --cache-gb the expert cache fills the GPU's working set. When RAM is short, it
    // gives blocks back to macOS, unless --fixed-cache keeps its size.
    const auto cache_gb = number_flag(args, "--cache-gb", 0, 0, true);
    // 0 means the runner's own default.
    const auto guesses = number_flag(args, "--prefetch-guesses", 0, 0, true);
    const auto prefill_chunk = number_flag(args, "--prefill-chunk", 0, 1, true);
    const auto seed = seed_flag(args);
    if (!effort || !max_tokens || !temperature || !top_p || !context || !cache_gb || !guesses ||
        !prefill_chunk || !seed) {
        return std::nullopt;
    }
    auto generation_config = generate::load_generation_config(dir / "generation_config.json");
    if (!generation_config) {
        report(generation_config.error());
        return std::nullopt;
    }
    Inkling2Setup setup;
    setup.effort = *effort;
    setup.seed = *seed;
    setup.runner.max_context = static_cast<std::int64_t>(*context);
    setup.runner.expert_cache_bytes = static_cast<std::uint64_t>(*cache_gb * kGB);
    setup.runner.shrink_cache = !has_flag(args, "--fixed-cache");
    setup.runner.prefetch = !has_flag(args, "--no-prefetch");
    setup.runner.prefetch_guesses = static_cast<int>(*guesses);
    setup.runner.prompt_pass_tokens = static_cast<int>(*prefill_chunk);
    setup.generate.max_new_tokens = static_cast<int>(*max_tokens);
    setup.generate.stop_tokens = generation_config->stop_tokens;
    setup.generate.sampling = {.temperature = static_cast<float>(*temperature),
                               .top_p = static_cast<float>(*top_p),
                               .seed = *seed};
    return setup;
}

// `generate` for Inkling-2-Mini: one prompt in, the answer out. It is a conversation of one
// turn (generate/inkling2_conversation.hpp).
int cmd_generate_inkling2(const std::vector<std::string>& args) {
    const std::filesystem::path dir = args[0];
    std::vector<std::string_view> with_value(kInkling2WithValue.begin(), kInkling2WithValue.end());
    with_value.push_back("--prompt-file");
    static constexpr std::array<std::string_view, 3> kAlone = {"--show-reasoning", "--fixed-cache",
                                                               "--no-prefetch"};
    const auto positional = positional_args(args, with_value, kAlone);
    if (!positional) {
        return 2;
    }
    std::string prompt;
    if (auto file = flag_value(args, "--prompt-file")) {
        auto text = read_text_file(*file);
        if (!text) {
            return report(text.error());
        }
        prompt = std::move(*text);
    } else if (positional->size() == 1) {
        prompt = positional->front();
    } else {
        std::println(stderr, "error: give one prompt, as text or with --prompt-file <file>");
        return 2;
    }
    const auto setup = inkling2_setup(args, dir, 8192, 2048);
    if (!setup) {
        return 2;
    }
    auto tokenizer = tokenizer::BpeTokenizer::load(dir / "tokenizer.json");
    if (!tokenizer) {
        return report(tokenizer.error());
    }
    auto model = inkling2::open_runner(dir, setup->runner);
    if (!model) {
        return report(model.error());
    }
    std::println(stderr, "{}", model->description);
    auto conversation =
        generate::Inkling2Conversation::create(*tokenizer, model->step, model->reset,
                                               {.system = flag_value(args, "--system").value_or(""),
                                                .reasoning_effort = setup->effort,
                                                .generate = setup->generate});
    if (!conversation) {
        return report(conversation.error());
    }
    ReasoningPrinter printer{.show = has_flag(args, "--show-reasoning")};
    auto turn = conversation->say(prompt, printer.output());
    printer.end();
    std::println("");
    std::fflush(stdout); // the answer's last line before the statistics on stderr
    if (!turn) {
        return report(turn.error());
    }
    const auto& stats = turn->generation.stats;
    std::println(stderr,
                 "prompt:  {} tokens in {:.3f} s ({:.1f} tokens/s), Inkling-2-Mini chat format, "
                 "effort {}",
                 turn->fed.size(), stats.prefill_seconds, stats.prefill_tokens_per_second(),
                 setup->effort);
    std::println(stderr, "decode:  {} new tokens, {:.1f} tokens/s, stopped at {}, seed {}",
                 stats.new_tokens, stats.decode_tokens_per_second(),
                 stop_text(turn->generation.stop), setup->seed);
    for (const std::string& note : model->cache_notes()) {
        std::println(stderr, "{}", note);
    }
    std::println(stderr, "{}", model->stats());
    return 0;
}

// The note after a chat turn that stopped at the token limit: what to do next. `limit` is
// the limit of the turn and `asked` the limit of --max-tokens, or the context without it. A
// turn with a smaller limit than asked ran out of positions in the context.
std::string chat_limit_note(int limit, int asked) {
    if (limit < asked) {
        return "the conversation filled the context. /reset starts a new one, and a larger "
               "--context gives room for longer conversations";
    }
    return std::format("the answer stopped at the limit of {} new tokens. Type \"continue\" "
                       "for the rest, or start chat with a larger --max-tokens",
                       limit);
}

// `chat` for Inkling-2-Mini: a conversation of many turns that keeps the model's state, so
// each turn reads only its new tokens (generate/inkling2_conversation.hpp).
int cmd_chat_inkling2(const std::vector<std::string>& args) {
    const std::filesystem::path dir = args[0];
    static constexpr std::array<std::string_view, 3> kAlone = {"--hide-reasoning", "--fixed-cache",
                                                               "--no-prefetch"};
    const auto positional = positional_args(args, kInkling2WithValue, kAlone);
    if (!positional) {
        return 2;
    }
    if (!positional->empty()) {
        std::println(stderr, "error: chat reads its messages from the input, not from \"{}\"",
                     positional->front());
        return 2;
    }
    auto setup = inkling2_setup(args, dir, 16384, 4096);
    if (!setup) {
        return 2;
    }
    // Inkling thinks before it answers, and its thinking counts as new tokens. A fixed limit
    // of a few thousand tokens cut long answers before they began. Without --max-tokens, a
    // turn can use every position that is left in the context.
    if (!flag_value(args, "--max-tokens")) {
        setup->generate.max_new_tokens = static_cast<int>(setup->runner.max_context);
    }
    auto tokenizer = tokenizer::BpeTokenizer::load(dir / "tokenizer.json");
    if (!tokenizer) {
        return report(tokenizer.error());
    }
    std::println(stderr, "Loading the model into memory...");
    auto model = inkling2::open_runner(dir, setup->runner);
    if (!model) {
        return report(model.error());
    }
    std::println(stderr, "{}", model->description);
    auto conversation =
        generate::Inkling2Conversation::create(*tokenizer, model->step, model->reset,
                                               {.system = flag_value(args, "--system").value_or(""),
                                                .reasoning_effort = setup->effort,
                                                .generate = setup->generate,
                                                .max_context = model->max_context});
    if (!conversation) {
        return report(conversation.error());
    }
    const bool terminal = isatty(STDIN_FILENO) != 0;
    const bool color = isatty(STDERR_FILENO) != 0;
    std::println(stderr, "Inkling-2-Mini, effort {}. /help lists the commands.", setup->effort);
    while (auto message = read_message(terminal)) {
        if (message->empty()) {
            continue;
        }
        if (terminal) {
            add_history(message->c_str());
        }
        if (*message == "/exit" || *message == "/quit") {
            break;
        }
        if (*message == "/help") {
            std::println(stderr, "{}", kChatHelp);
            continue;
        }
        if (*message == "/stats") {
            std::println(stderr, "{}; {} of {} positions used", model->stats(),
                         conversation->context_tokens(), model->max_context);
            continue;
        }
        if (*message == "/reset") {
            conversation->reset();
            std::println(stderr, "new conversation");
            continue;
        }
        ReasoningPrinter printer{.show = !has_flag(args, "--hide-reasoning"), .color = color};
        auto turn = [&] {
            const InterruptScope interrupt;
            return conversation->say(*message, printer.output(),
                                     [] { return g_interrupted.load(); });
        }();
        printer.end();
        std::println("");
        std::fflush(stdout);
        if (!turn) {
            report(turn.error());
            std::println(stderr,
                         "/reset starts a new conversation. A conversation longer than {} "
                         "positions needs a larger --context.",
                         model->max_context);
            continue;
        }
        const auto& stats = turn->generation.stats;
        std::println(stderr,
                     "{}[{} tokens read in {:.1f} s, {} written at {:.1f} tokens/s, "
                     "stopped at {}; {} of {} positions]{}",
                     color ? "\x1b[2m" : "", turn->fed.size(), stats.prefill_seconds,
                     stats.new_tokens, stats.decode_tokens_per_second(),
                     stop_text(turn->generation.stop), conversation->context_tokens(),
                     model->max_context, color ? "\x1b[0m" : "");
        if (turn->generation.stop == generate::StopReason::MaxTokens) {
            std::println(stderr, "{}[{}]{}", color ? "\x1b[2m" : "",
                         chat_limit_note(turn->max_new_tokens, setup->generate.max_new_tokens),
                         color ? "\x1b[0m" : "");
        }
        // A block of the expert cache that went back to macOS during the turn.
        for (const std::string& note : model->cache_notes()) {
            std::println(stderr, "{}[{}]{}", color ? "\x1b[2m" : "", note, color ? "\x1b[0m" : "");
        }
    }
    return 0;
}

// ----- Qwen 4 (milestone 11) -----

// The options of `generate` and `chat` for Qwen 4.
struct Qwen4Setup {
    qwen4::RunnerOptions runner;
    generate::GenerateOptions generate;
    std::string effort;
    std::uint64_t seed = 0;
};

constexpr std::array<std::string_view, 10> kQwen4WithValue = {
    "--system", "--effort", "--max-tokens", "--temperature", "--top-p",
    "--top-k",  "--seed",   "--context",    "--cache-gb",    "--prefill-chunk"};

std::optional<Qwen4Setup> qwen4_setup(const std::vector<std::string>& args,
                                      const std::filesystem::path& dir, double default_context,
                                      double default_max_tokens) {
    const auto effort = qwen4_effort(args);
    if (!effort) {
        return std::nullopt;
    }
    // generation_config.json gives temperature 1, top-p 0.95 and top-k 20, the model card's
    // settings for thinking. For the effort off, the card gives temperature 0.7 and top-p
    // 0.8. Its presence penalty of 1.5 for that mode is not in the sampler.
    const bool thinking = *effort != "off";
    const auto max_tokens = number_flag(args, "--max-tokens", default_max_tokens, 1, true);
    const auto temperature = number_flag(args, "--temperature", thinking ? 1.0 : 0.7, 0, true);
    const auto top_p = number_flag(args, "--top-p", thinking ? 0.95 : 0.8);
    const auto top_k = number_flag(args, "--top-k", 20, 0, true);
    const auto context = number_flag(args, "--context", default_context, 1, true);
    // Without --cache-gb the expert cache fills what is left of the GPU's working set.
    const auto cache_gb = number_flag(args, "--cache-gb", 0, 0, true);
    // The most tokens per prompt pass: 0 means the runner's default, 1 token by token.
    const auto prefill_chunk = number_flag(args, "--prefill-chunk", 0, 0, true);
    const auto seed = seed_flag(args);
    if (!max_tokens || !temperature || !top_p || !top_k || !context || !cache_gb ||
        !prefill_chunk || !seed) {
        return std::nullopt;
    }
    auto generation_config = generate::load_generation_config(dir / "generation_config.json");
    if (!generation_config) {
        report(generation_config.error());
        return std::nullopt;
    }
    Qwen4Setup setup;
    setup.effort = *effort;
    setup.seed = *seed;
    setup.runner.max_context = static_cast<std::int64_t>(*context);
    setup.runner.cache_bytes = static_cast<std::uint64_t>(*cache_gb * kGB);
    // When RAM is short, the expert cache gives blocks back to macOS, unless --fixed-cache
    // keeps its size. chat and generate accept the flag, so it must reach the runner.
    setup.runner.shrink_cache = !has_flag(args, "--fixed-cache");
    // Greedy decoding needs no cut.
    setup.runner.top_k = *temperature > 0 ? static_cast<int>(*top_k) : 0;
    setup.runner.prompt_pass_tokens = static_cast<int>(*prefill_chunk);
    setup.generate.max_new_tokens = static_cast<int>(*max_tokens);
    setup.generate.stop_tokens = generation_config->stop_tokens;
    setup.generate.sampling = {.temperature = static_cast<float>(*temperature),
                               .top_p = static_cast<float>(*top_p),
                               .seed = *seed};
    return setup;
}

// `generate` for Qwen 4: one prompt in, the answer out. It is a conversation of one turn
// (generate/qwen4_conversation.hpp).
int cmd_generate_qwen4(const std::vector<std::string>& args) {
    const std::filesystem::path dir = args[0];
    std::vector<std::string_view> with_value(kQwen4WithValue.begin(), kQwen4WithValue.end());
    with_value.push_back("--prompt-file");
    static constexpr std::array<std::string_view, 2> kAlone = {"--show-reasoning", "--fixed-cache"};
    const auto positional = positional_args(args, with_value, kAlone);
    if (!positional) {
        return 2;
    }
    std::string prompt;
    if (auto file = flag_value(args, "--prompt-file")) {
        auto text = read_text_file(*file);
        if (!text) {
            return report(text.error());
        }
        prompt = std::move(*text);
    } else if (positional->size() == 1) {
        prompt = positional->front();
    } else {
        std::println(stderr, "error: give one prompt, as text or with --prompt-file <file>");
        return 2;
    }
    const auto setup = qwen4_setup(args, dir, 8192, 2048);
    if (!setup) {
        return 2;
    }
    auto tokenizer = tokenizer::BpeTokenizer::load(qwen4::tokenizer_path(dir));
    if (!tokenizer) {
        return report(tokenizer.error());
    }
    auto model = qwen4::open_runner(dir, setup->runner);
    if (!model) {
        return report(model.error());
    }
    std::println(stderr, "{}", model->description);
    auto conversation =
        generate::Qwen4Conversation::create(*tokenizer, model->step, model->reset,
                                            {.system = flag_value(args, "--system").value_or(""),
                                             .reasoning_effort = setup->effort,
                                             .generate = setup->generate});
    if (!conversation) {
        return report(conversation.error());
    }
    ReasoningPrinter printer{.show = has_flag(args, "--show-reasoning")};
    auto turn = conversation->say(prompt, printer.output());
    printer.end();
    std::println("");
    std::fflush(stdout); // the answer's last line before the statistics on stderr
    if (!turn) {
        return report(turn.error());
    }
    const auto& stats = turn->generation.stats;
    std::println(
        stderr, "prompt:  {} tokens in {:.3f} s ({:.1f} tokens/s), Qwen 4 chat format, effort {}",
        turn->fed.size(), stats.prefill_seconds, stats.prefill_tokens_per_second(), setup->effort);
    std::println(stderr, "decode:  {} new tokens, {:.1f} tokens/s, stopped at {}, seed {}",
                 stats.new_tokens, stats.decode_tokens_per_second(),
                 stop_text(turn->generation.stop), setup->seed);
    for (const std::string& note : model->cache_notes()) {
        std::println(stderr, "{}", note);
    }
    std::println(stderr, "{}", model->stats());
    return 0;
}

// `chat` for Qwen 4: a conversation of many turns that keeps the model's state, so each turn
// reads only its new tokens (generate/qwen4_conversation.hpp).
int cmd_chat_qwen4(const std::vector<std::string>& args) {
    const std::filesystem::path dir = args[0];
    static constexpr std::array<std::string_view, 2> kAlone = {"--hide-reasoning", "--fixed-cache"};
    const auto positional = positional_args(args, kQwen4WithValue, kAlone);
    if (!positional) {
        return 2;
    }
    if (!positional->empty()) {
        std::println(stderr, "error: chat reads its messages from the input, not from \"{}\"",
                     positional->front());
        return 2;
    }
    auto setup = qwen4_setup(args, dir, 16384, 4096);
    if (!setup) {
        return 2;
    }
    // Qwen 4 thinks before it answers, and its thinking counts as new tokens. A fixed limit of
    // a few thousand tokens cut long answers before they began. Without --max-tokens, a turn
    // can use every position that is left in the context.
    if (!flag_value(args, "--max-tokens")) {
        setup->generate.max_new_tokens = static_cast<int>(setup->runner.max_context);
    }
    auto tokenizer = tokenizer::BpeTokenizer::load(qwen4::tokenizer_path(dir));
    if (!tokenizer) {
        return report(tokenizer.error());
    }
    std::println(stderr, "Loading the model into memory...");
    auto model = qwen4::open_runner(dir, setup->runner);
    if (!model) {
        return report(model.error());
    }
    std::println(stderr, "{}", model->description);
    auto conversation =
        generate::Qwen4Conversation::create(*tokenizer, model->step, model->reset,
                                            {.system = flag_value(args, "--system").value_or(""),
                                             .reasoning_effort = setup->effort,
                                             .generate = setup->generate,
                                             .max_context = model->max_context});
    if (!conversation) {
        return report(conversation.error());
    }
    const bool terminal = isatty(STDIN_FILENO) != 0;
    const bool color = isatty(STDERR_FILENO) != 0;
    std::println(stderr, "Qwen 4, effort {}. /help lists the commands.", setup->effort);
    while (auto message = read_message(terminal)) {
        if (message->empty()) {
            continue;
        }
        if (terminal) {
            add_history(message->c_str());
        }
        if (*message == "/exit" || *message == "/quit") {
            break;
        }
        if (*message == "/help") {
            std::println(stderr, "{}", kChatHelp);
            continue;
        }
        if (*message == "/stats") {
            std::println(stderr, "{}; {} of {} positions used", model->stats(),
                         conversation->context_tokens(), model->max_context);
            continue;
        }
        if (*message == "/reset") {
            conversation->reset();
            std::println(stderr, "new conversation");
            continue;
        }
        ReasoningPrinter printer{.show = !has_flag(args, "--hide-reasoning"), .color = color};
        auto turn = [&] {
            const InterruptScope interrupt;
            return conversation->say(*message, printer.output(),
                                     [] { return g_interrupted.load(); });
        }();
        printer.end();
        std::println("");
        std::fflush(stdout);
        if (!turn) {
            report(turn.error());
            std::println(stderr,
                         "/reset starts a new conversation. A conversation longer than {} "
                         "positions needs a larger --context.",
                         model->max_context);
            continue;
        }
        const auto& stats = turn->generation.stats;
        std::println(stderr,
                     "{}[{} tokens read in {:.1f} s, {} written at {:.1f} tokens/s, "
                     "stopped at {}; {} of {} positions]{}",
                     color ? "\x1b[2m" : "", turn->fed.size(), stats.prefill_seconds,
                     stats.new_tokens, stats.decode_tokens_per_second(),
                     stop_text(turn->generation.stop), conversation->context_tokens(),
                     model->max_context, color ? "\x1b[0m" : "");
        if (turn->generation.stop == generate::StopReason::MaxTokens) {
            std::println(stderr, "{}[{}]{}", color ? "\x1b[2m" : "",
                         chat_limit_note(turn->max_new_tokens, setup->generate.max_new_tokens),
                         color ? "\x1b[0m" : "");
        }
        // A block of the expert cache that went back to macOS during the turn.
        for (const std::string& note : model->cache_notes()) {
            std::println(stderr, "{}[{}]{}", color ? "\x1b[2m" : "", note, color ? "\x1b[0m" : "");
        }
    }
    return 0;
}

// The first line of a file, without the space around it. For the API key of `serve`.
std::optional<std::string> first_line(const std::filesystem::path& path) {
    std::ifstream in(path);
    std::string line;
    if (!in || !std::getline(in, line)) {
        return std::nullopt;
    }
    const auto first = line.find_first_not_of(" \t\r");
    const auto last = line.find_last_not_of(" \t\r");
    return first == std::string::npos ? std::string() : line.substr(first, last - first + 1);
}

// The name of the folder for a model's slots (generate/state_slots.hpp). A slot holds the
// model's state, so it fits only the same model files and the same slot format. The name
// changes when config.json changes, or the size or the time of a repack file.
std::string slot_key(const std::filesystem::path& dir) {
    std::uint64_t hash = 14695981039346656037ULL; // FNV-1a
    const auto mix = [&](std::span<const std::byte> bytes) {
        for (const std::byte byte : bytes) {
            hash = (hash ^ static_cast<std::uint8_t>(byte)) * 1099511628211ULL;
        }
    };
    const auto mix_word = [&](std::uint64_t value) { mix(std::as_bytes(std::span(&value, 1))); };
    mix_word(generate::StateSlots::kFormatVersion);
    std::ifstream config(dir / "config.json", std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(config), {}};
    mix(std::as_bytes(std::span(text)));
    for (const char* name : {"experts.bin", "experts.json", "fixed.safetensors"}) {
        const auto path = dir / "macinfer" / name;
        std::error_code error;
        mix_word(std::filesystem::file_size(path, error));
        const auto time = std::filesystem::last_write_time(path, error);
        mix_word(static_cast<std::uint64_t>(time.time_since_epoch().count()));
    }
    return std::format("deepseek-v4-{:016x}", hash);
}

// The folder of model folders: --dir, or else $MACINFER_MODELS_DIR, or else ~/.macinfer/models,
// the folder that `macinfer pull` fills by default. Empty when HOME is not set.
std::filesystem::path models_dir(const std::vector<std::string>& args) {
    if (auto chosen = flag_value(args, "--dir")) {
        return *chosen;
    }
    if (const char* from_env = std::getenv("MACINFER_MODELS_DIR");
        from_env != nullptr && *from_env != '\0') {
        return from_env;
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        return std::filesystem::path(home) / ".macinfer" / "models";
    }
    return {};
}

// The model families that serve runs, and the model folders in a folder (server/catalog.hpp),
// for an app that must not keep its own list of them. The folder is models_dir(). When none of
// its three places names a folder that exists, the list of folders is empty. --json prints one
// JSON object, and without it a table.
int cmd_models(const std::vector<std::string>& args) {
    static constexpr std::array<std::string_view, 1> kWithValue = {"--dir"};
    static constexpr std::array<std::string_view, 1> kAlone = {"--json"};
    // positional_args() starts after a model folder, and models has none.
    std::vector<std::string> checked = {std::string()};
    checked.insert(checked.end(), args.begin(), args.end());
    const auto positional = positional_args(checked, kWithValue, kAlone);
    if (!positional) {
        return 2;
    }
    if (!positional->empty()) {
        std::println(stderr, "error: models takes no folder, but --dir <models_dir>; got \"{}\"",
                     positional->front());
        return 2;
    }
    std::filesystem::path dir = models_dir(args);
    // The default folder exists only after the first pull. Before that, no folder is listed.
    const char* from_env = std::getenv("MACINFER_MODELS_DIR");
    const bool named =
        flag_value(args, "--dir").has_value() || (from_env != nullptr && *from_env != '\0');
    if (std::error_code error; !named && !std::filesystem::is_directory(dir, error)) {
        dir.clear();
    }
    std::vector<server::ModelFolder> folders;
    if (!dir.empty()) {
        auto found = server::find_model_folders(dir);
        if (!found) {
            return report(found.error());
        }
        folders = std::move(*found);
    }
    if (has_flag(args, "--json")) {
        // A folder's name can hold bytes that are not UTF-8.
        std::println("{}", server::models_report_json(folders).dump(
                               2, ' ', false, nlohmann::ordered_json::error_handler_t::replace));
        return 0;
    }

    // The table: each column as wide as its widest cell.
    const auto print_rows = [](const std::vector<std::vector<std::string>>& rows) {
        std::vector<std::size_t> widths;
        for (const auto& row : rows) {
            widths.resize(std::max(widths.size(), row.size()));
            for (std::size_t c = 0; c < row.size(); ++c) {
                widths[c] = std::max(widths[c], row[c].size());
            }
        }
        for (const auto& row : rows) {
            // Two spaces before each cell. The last cell gets no padding at the line's end.
            std::string line;
            for (std::size_t c = 0; c < row.size(); ++c) {
                line += c + 1 == row.size() ? "  " + row[c]
                                            : std::format("  {:<{}}", row[c], widths[c]);
            }
            std::println("{}", line);
        }
    };
    const auto joined = [](std::span<const std::string_view> words) {
        std::string text;
        for (const std::string_view word : words) {
            text += (text.empty() ? "" : ", ") + std::string(word);
        }
        return text;
    };
    std::println("MacInfer {}: macinfer serve runs these model families", version());
    std::vector<std::vector<std::string>> rows = {
        {"family", "thinks by default", "efforts", "default effort", "default context"}};
    for (const server::ServedFamily& family : server::served_families()) {
        rows.push_back({std::string(family.id), family.default_thinking ? "yes" : "no",
                        joined(family.efforts), std::string(family.default_effort),
                        std::to_string(family.default_context)});
    }
    print_rows(rows);
    std::println("");
    if (dir.empty()) {
        std::println("model folders: none listed; pass --dir <models_dir>, set "
                     "MACINFER_MODELS_DIR, or run macinfer pull");
        return 0;
    }
    if (folders.empty()) {
        std::println("model folders in {}: none", std::filesystem::absolute(dir).string());
        return 0;
    }
    std::println("model folders in {}", std::filesystem::absolute(dir).string());
    rows = {{"id", "family", "serve", "state", "size", "max context", "source"}};
    std::uint64_t total = 0;
    for (const server::ModelFolder& folder : folders) {
        const hub::FolderDisk& disk = folder.disk;
        // The repo and the short commit that `macinfer pull` recorded.
        std::string source = "-";
        if (disk.repo) {
            source = *disk.repo + (disk.commit ? "@" + disk.commit->substr(0, 7) : "");
        }
        rows.push_back({folder.id, std::string(family_id(folder.family).value_or("unknown")),
                        server::served_family(folder.family) != nullptr ? "yes" : "no",
                        std::string(hub::folder_state_text(disk.state)), hub::size_text(disk.bytes),
                        folder.max_context ? std::to_string(*folder.max_context) : "unknown",
                        source});
        constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
        total = disk.bytes > kMax - total ? kMax : total + disk.bytes;
    }
    print_rows(rows);
    std::println("");
    std::println("{} in {} {}. macinfer rm <id> deletes a folder.", hub::size_text(total),
                 folders.size(), folders.size() == 1 ? "folder" : "folders");
    // One line for each folder that needs a step, with the command for that folder.
    for (const server::ModelFolder& folder : folders) {
        if (const std::string step = next_step(folder.path, folder.disk.state); !step.empty()) {
            std::println("{}: {}", folder.id, step);
        }
    }
    return 0;
}

// Deletes a model folder of the models folder: the checkpoint, the repack, the part files and
// the record of pull (hub/model_store.hpp, ADR-088). The model is the id that `macinfer models`
// shows, a short name of pull or a Hugging Face repo id. rm asks before it deletes, unless
// --yes. When stdin is not a terminal, nobody can answer, so rm then needs --yes.
int cmd_rm(const std::vector<std::string>& args) {
    static constexpr std::array<std::string_view, 1> kWithValue = {"--dir"};
    static constexpr std::array<std::string_view, 1> kAlone = {"--yes"};
    // positional_args() starts after a model folder, and the model of rm is a name.
    std::vector<std::string> checked = {std::string()};
    checked.insert(checked.end(), args.begin(), args.end());
    const auto positional = positional_args(checked, kWithValue, kAlone);
    if (!positional) {
        return 2;
    }
    if (positional->size() != 1) {
        std::println(stderr, "usage: macinfer rm <model> [--dir <models_dir>] [--yes]");
        return 2;
    }
    const std::string& text = positional->front();
    // "models/gpt-oss-20b" is also a valid repo id. When it is a path here, the user means that
    // folder, not the folder "gpt-oss-20b" of the models folder, so rm refuses it.
    if (std::error_code error;
        text.contains('/') && std::filesystem::exists(std::filesystem::path(text), error)) {
        std::println(stderr,
                     "error: \"{}\" is a path. rm takes the id that macinfer models shows. "
                     "For another models folder, pass --dir <models_dir>",
                     text);
        return 2;
    }
    auto name = hub::model_folder_name(text);
    if (!name) {
        std::println(stderr, "error: {}", name.error().message);
        return 2;
    }
    const std::filesystem::path dir = models_dir(args);
    if (dir.empty()) {
        std::println(stderr, "error: no models folder: pass --dir <models_dir>");
        return 2;
    }
    auto target = hub::find_removal_target(dir, *name);
    if (!target) {
        return report(target.error());
    }
    const std::string path = target->path.string();
    const std::string what =
        target->is_link
            ? std::format("the link {} (the files in {} stay)", path, target->link_target.string())
            : std::format("{} ({})", path, hub::size_text(target->bytes));
    if (!has_flag(args, "--yes")) {
        if (::isatty(STDIN_FILENO) == 0) {
            std::println(stderr,
                         "error: rm asks before it deletes, but its input is not a terminal. "
                         "Pass --yes to delete {}",
                         path);
            return 2;
        }
        std::print("delete {}? [y/N] ", what);
        std::fflush(stdout);
        std::string answer;
        std::getline(std::cin, answer);
        std::ranges::transform(answer, answer.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (answer != "y" && answer != "yes") {
            std::println("nothing deleted");
            return 1;
        }
    }
    if (auto removed = hub::remove_model_folder(*target); !removed) {
        return report(removed.error());
    }
    std::println("deleted {}", what);
    return 0;
}

// Prints what a pull does. On a terminal, the progress is one line that rewrites itself. In a
// pipe, for an app that reads the output, a progress line goes out every 10 seconds.
class PullPrinter : public hub::PullReporter {
public:
    PullPrinter() : terminal_(isatty(STDOUT_FILENO) != 0) {}

    void line(std::string_view text) override {
        clear();
        std::println("{}", text);
    }

    void progress(std::uint64_t done, std::uint64_t total) override {
        const auto now = std::chrono::steady_clock::now();
        if (total != total_) {
            // A new phase: the check of old files, or the download.
            total_ = total;
            start_ = now;
            start_done_ = done;
            last_print_ = now;
        }
        if (done < start_done_) {
            // A file started again at byte 0, so the count went down.
            start_ = now;
            start_done_ = done;
        }
        const double seconds = std::chrono::duration<double>(now - start_).count();
        const double rate = seconds > 0 ? static_cast<double>(done - start_done_) / seconds : 0;
        std::string text = std::format("  {:.2f} of {:.2f} GB", gb(done), gb(total));
        if (rate > 0 && seconds >= 2 && done <= total) {
            const auto left = static_cast<long>(static_cast<double>(total - done) / rate);
            text += std::format(", {:.0f} MB/s, {}m{:02}s left", rate / 1e6, left / 60, left % 60);
        }
        if (terminal_) {
            std::print("\r\033[K{}", text);
            std::fflush(stdout);
            shown_ = true;
        } else if (now - last_print_ >= std::chrono::seconds(10)) {
            std::println("{}", text);
            last_print_ = now;
        }
    }

    // Ends the progress line, so the next output starts on a line of its own.
    void clear() {
        if (shown_) {
            std::print("\r\033[K");
            shown_ = false;
        }
    }

private:
    bool terminal_;
    bool shown_ = false;
    std::uint64_t total_ = 0;
    std::uint64_t start_done_ = 0;
    std::chrono::steady_clock::time_point start_{};
    std::chrono::steady_clock::time_point last_print_{};
};

// The macinfer-repack program: $MACINFER_REPACK, or the one next to this program (the install
// and Homebrew layout), or the one of the build folder, or else a name for the PATH.
std::filesystem::path repack_program() {
    if (const char* from_env = std::getenv("MACINFER_REPACK");
        from_env != nullptr && *from_env != '\0') {
        return from_env;
    }
    const std::filesystem::path dir = current_executable_dir();
    if (!dir.empty()) {
        // build/<preset>/src/cli/macinfer and build/<preset>/tools/repack/macinfer-repack.
        for (const auto& candidate : {dir / "macinfer-repack",
                                      dir / ".." / ".." / "tools" / "repack" / "macinfer-repack"}) {
            if (std::error_code error; std::filesystem::is_regular_file(candidate, error)) {
                return candidate.lexically_normal();
            }
        }
    }
    return "macinfer-repack";
}

// Runs macinfer-repack on a folder. It prints its own progress to the same terminal or pipe.
int run_repack(const std::filesystem::path& folder) {
    const std::filesystem::path program = repack_program();
    std::println("repack: {} {}", program.string(), folder.string());
    std::fflush(stdout);
    std::vector<std::string> words = {program.string(), folder.string()};
    std::vector<char*> argv;
    for (auto& word : words) {
        argv.push_back(word.data());
    }
    argv.push_back(nullptr);
    // Ctrl-C reaches the whole process group. While the repack runs, this process ignores it,
    // so it lives to clean up after the child. The child gets the default handling back.
    sigset_t defaults;
    sigemptyset(&defaults);
    sigaddset(&defaults, SIGINT);
    sigaddset(&defaults, SIGTERM);
    posix_spawnattr_t attributes;
    posix_spawnattr_init(&attributes);
    posix_spawnattr_setsigdefault(&attributes, &defaults);
    posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETSIGDEF);
    const auto old_int = std::signal(SIGINT, SIG_IGN);
    const auto old_term = std::signal(SIGTERM, SIG_IGN);
    pid_t pid = -1;
    // posix_spawnp() looks a name without a "/" up in the PATH.
    const int spawned = ::posix_spawnp(&pid, argv[0], nullptr, &attributes, argv.data(), environ);
    posix_spawnattr_destroy(&attributes);
    int status = 0;
    if (spawned == 0) {
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
    }
    std::signal(SIGINT, old_int);
    std::signal(SIGTERM, old_term);
    if (spawned != 0) {
        std::println(stderr,
                     "error: cannot start {}: {}. Install it next to macinfer, or set "
                     "MACINFER_REPACK.",
                     program.string(), std::strerror(spawned));
        return 1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        // A repack that failed or stopped can leave new files next to old ones. Without
        // experts.json, the folder counts as not repacked, so the next pull repacks again.
        std::error_code ignored;
        std::filesystem::remove(folder / "macinfer" / "experts.json", ignored);
        std::println(stderr,
                     "error: macinfer-repack {} on {}. Run macinfer pull again: it repacks and "
                     "checks every byte.",
                     WIFSIGNALED(status) ? "stopped" : "failed", folder.string());
        return WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 1;
    }
    return 0;
}

// `macinfer pull <model>`: downloads a model folder from Hugging Face, checks the checksum of
// every file, and repacks it (hub/pull.hpp, ADR-087). Without a model, it lists the names that
// it knows.
int cmd_pull(const std::vector<std::string>& args) {
    // An app reads the lines through a pipe, so each line must go out when it is printed.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    static constexpr std::array<std::string_view, 2> kWithValue = {"--dir", "--jobs"};
    static constexpr std::array<std::string_view, 2> kAlone = {"--no-repack", "--verify"};
    std::vector<std::string> checked = {std::string()};
    checked.insert(checked.end(), args.begin(), args.end());
    const auto positional = positional_args(checked, kWithValue, kAlone);
    if (!positional) {
        return 2;
    }
    const std::filesystem::path dir = models_dir(args);
    if (positional->empty()) {
        std::println("models that pull knows by name (or pass a Hugging Face repo id, "
                     "owner/name[@revision]):");
        for (const hub::CatalogModel& model : hub::catalog_models()) {
            std::println("  {:<24} {:<36} {:>6.1f} GB download, {:>6.1f} GB repack", model.id,
                         model.repo, model.download_gb, model.repack_gb);
        }
        std::println("folder: {}",
                     dir.empty() ? std::string("none (set HOME or pass --dir)") : dir.string());
        return 0;
    }
    if (positional->size() > 1) {
        std::println(stderr, "error: pull takes one model, got \"{}\" and \"{}\"", (*positional)[0],
                     (*positional)[1]);
        return 2;
    }
    if (dir.empty()) {
        std::println(stderr, "error: no models folder: pass --dir <models_dir>");
        return 2;
    }
    const auto jobs = number_flag(args, "--jobs", 4, 1, true);
    if (!jobs) {
        return 2;
    }
    auto ref = hub::parse_model_ref((*positional)[0]);
    if (!ref) {
        return report(ref.error());
    }
    const bool repack = !has_flag(args, "--no-repack");

    hub::PullOptions options;
    options.models_dir = dir;
    options.hub = hub::hub_config_from_env();
    options.verify = has_flag(args, "--verify");
    options.count_repack = repack;
    options.jobs = static_cast<int>(*jobs);
    PullPrinter printer;
    if (options.hub.endpoint != hub::kDefaultEndpoint) {
        printer.line(std::format("mirror: {}", options.hub.endpoint));
    }
    auto pulled = hub::pull_model(*ref, options, printer);
    printer.clear();
    if (!pulled) {
        // After a network failure, the next pull continues where this one stopped.
        if (pulled.error().code == ErrorCode::Io || pulled.error().code == ErrorCode::Timeout) {
            std::println(stderr, "Files that finished stay, and part files continue at the next "
                                 "pull.");
        }
        return report(pulled.error());
    }
    const std::filesystem::path& folder = pulled->folder;
    // A repack is due when there is none, or when a file that it reads is newer than it.
    const bool due = pulled->repack_due;
    if (repack && due) {
        if (const int code = run_repack(folder); code != 0) {
            return code;
        }
    } else if (due) {
        std::println("repack later with: macinfer-repack {}", shell_word(folder.string()));
    } else {
        std::println("the repack in {} is up to date", (folder / "macinfer").string());
    }
    // gpt-oss runs one prompt at a time. The other families also chat.
    if (pulled->family == ModelFamily::GptOss) {
        std::println("run: macinfer generate {} \"Hello\"", shell_word(folder.string()));
    } else {
        std::println("run: macinfer chat {}", shell_word(folder.string()));
    }
    return 0;
}

// `macinfer serve` for DeepSeek-V4 on 127.0.0.1: the shared server (server/shared/serve.hpp)
// with DeepSeek's format (server/deepseek_v4/format.hpp). The client sends the conversation, the
// mode and the effort, so serve has no --system, --effort or --max-tokens.
//
// The model folder is optional. Without it the server starts unloaded, and an app loads a
// model with POST /macinfer/v1/model. The model options on the command line are the defaults
// of each load, and the request of a load can change the cache size, the cache bonus and the
// context.
int cmd_serve_inkling2(const std::vector<std::string>& args);
int cmd_serve_qwen4(const std::vector<std::string>& args);

int cmd_serve(const std::vector<std::string>& given) {
    std::vector<std::string> args = given;
    if (args.empty() || args.front().starts_with("--")) {
        args.insert(args.begin(), std::string()); // no model folder
    }
    const std::filesystem::path dir = args[0];
    if (!dir.empty() && model_family(dir) == Family::Inkling2) {
        return cmd_serve_inkling2(args);
    }
    if (!dir.empty() && model_family(dir) == Family::Qwen4) {
        return cmd_serve_qwen4(args);
    }
    if (!dir.empty() && model_family(dir) != Family::DeepseekV4) {
        std::println(stderr,
                     "error: serve runs DeepSeek-V4, Inkling-2-Mini and Qwen 4; {} is a folder of "
                     "none of them",
                     dir.string());
        return 2;
    }
    static constexpr std::array<std::string_view, 15> kWithValue = {
        "--port",        "--api-key-file", "--temperature",      "--top-p",         "--seed",
        "--context",     "--trace",        "--prefetch-guesses", "--prefill-chunk", "--cache-gb",
        "--cache-bonus", "--checkpoints",  "--park-mb",          "--slot-gb",       "--slot-dir"};
    static constexpr std::array<std::string_view, 3> kAlone = {"--no-prefetch", "--fixed-cache",
                                                               "--exit-with-stdin"};
    const auto positional = positional_args(args, kWithValue, kAlone);
    if (!positional) {
        return 2;
    }
    if (!positional->empty()) {
        std::println(stderr, "error: serve takes one model folder first, and no text; got \"{}\"",
                     positional->front());
        return 2;
    }
    // An agent's prompt holds thousands of tokens of tools before the conversation starts:
    // 65,536 positions take about 0.9 GB of the cache for DeepSeek-V4.
    const auto flags = deepseek_flags(args, serve_context(Family::DeepseekV4), 4096);
    const auto port = number_flag(args, "--port", 8740, 1, true);
    const auto checkpoints = number_flag(args, "--checkpoints", 4, 0, true);
    const auto park_mb = number_flag(args, "--park-mb", 1024, 0, true);
    const auto slot_gb = number_flag(args, "--slot-gb", 8, 0, true);
    if (!flags || !port || *port > 65535 || !checkpoints || !park_mb || !slot_gb) {
        if (port && *port > 65535) {
            std::println(stderr, "error: --port is at most 65535");
        }
        return 2;
    }
    server::shared::ServeOptions options;
    options.http.port = static_cast<int>(*port);
    options.http.family = "deepseek-v4";
    options.http.model_name = "deepseek-v4-flash";
    options.http.cache_aware_routing = true;
    options.http.sampling = flags->generate.sampling;
    options.exit_with_stdin = has_flag(args, "--exit-with-stdin");
    if (auto key_file = flag_value(args, "--api-key-file")) {
        auto key = first_line(*key_file);
        if (!key || key->empty()) {
            std::println(stderr, "error: --api-key-file: no key in {}", *key_file);
            return 2;
        }
        options.http.api_key = *key;
    }

    // What every load shares: the engine's options, and the folder of all slot folders.
    server::shared::EngineOptions engine;
    engine.max_checkpoints = static_cast<std::size_t>(*checkpoints);
    engine.max_park_bytes = static_cast<std::uint64_t>(*park_mb * 1024 * 1024);
    engine.max_slot_bytes = static_cast<std::uint64_t>(*slot_gb * 1e9);
    engine.note = [](std::string_view line) { std::println(stderr, "{}", line); };
    std::filesystem::path slot_root;
    if (auto chosen = flag_value(args, "--slot-dir")) {
        slot_root = *chosen;
    } else if (const char* home = std::getenv("HOME"); home != nullptr) {
        slot_root = std::filesystem::path(home) / "Library" / "Caches" / "macinfer" / "slots";
    }
    const auto format = server::deepseek_v4::deepseek_format();

    // Runs on the model host's load thread (server/shared/control.hpp).
    const auto open_model =
        [runner_flags = flags->runner, engine, slot_root, format](
            const server::shared::ModelRequest& request) -> Result<server::shared::LoadedModel> {
        const std::filesystem::path model_dir = request.path;
        if (model_family(model_dir) != Family::DeepseekV4) {
            return fail(ErrorCode::Unsupported,
                        "serve runs DeepSeek-V4 only; {} is not a DeepSeek-V4 folder",
                        model_dir.string());
        }
        deepseek_v4::RunnerOptions runner = runner_flags;
        if (request.cache_gb) {
            runner.expert_cache_bytes = static_cast<std::uint64_t>(*request.cache_gb * kGB);
        }
        if (request.cache_bonus) {
            runner.cache_bonus = static_cast<float>(*request.cache_bonus);
        }
        if (request.context) {
            runner.max_context = *request.context;
        }
        auto tokenizer = tokenizer::BpeTokenizer::load(model_dir / "tokenizer.json");
        if (!tokenizer) {
            return forward_error(tokenizer);
        }
        std::println(stderr, "Loading {} into memory...", model_dir.string());
        auto model = deepseek_v4::open_runner(model_dir, runner);
        if (!model) {
            return forward_error(model);
        }
        std::println(stderr, "{}; {}", model->description, routing_text(runner.cache_bonus));
        server::shared::LoadedModel loaded;
        loaded.model = {.decode = model->step,
                        .state = model->state,
                        .reset = model->reset,
                        .max_context = model->max_context,
                        .cache = [use = model->cache_use] {
                            const deepseek_v4::CacheUse now = use();
                            return server::CacheCounters{
                                .bytes = now.bytes, .hits = now.hits, .misses = now.misses};
                        }};
        loaded.engine = engine;
        if (engine.max_slot_bytes > 0 && !slot_root.empty()) {
            loaded.engine.slot_folder = slot_root / slot_key(model_dir);
        }
        loaded.tokenizer = std::make_shared<const tokenizer::BpeTokenizer>(std::move(*tokenizer));
        loaded.format = format;
        std::error_code error;
        loaded.path = std::filesystem::absolute(model_dir, error).lexically_normal();
        loaded.name = loaded.path.filename().empty() ? loaded.path.parent_path().filename()
                                                     : loaded.path.filename();
        loaded.cache_bonus = runner.cache_bonus;
        return loaded;
    };
    server::shared::Loader loader = [open_model](const server::shared::ModelRequest& request) {
        auto loaded = open_model(request);
        if (!loaded) {
            std::println(stderr, "error: the model did not load: {}", loaded.error().describe());
        }
        return loaded;
    };

    std::optional<server::shared::ModelRequest> first;
    if (!dir.empty()) {
        first = server::shared::ModelRequest{.path = dir};
    }
    const auto served = server::shared::serve(std::move(loader), first, options, [&](int bound) {
        std::println(stderr,
                     "Serving on http://127.0.0.1:{}: POST /v1/messages, POST "
                     "/v1/chat/completions, POST /v1/responses, and the control API under "
                     "/macinfer/v1/; {}. {} "
                     "Ctrl-C stops.",
                     bound, options.http.api_key.empty() ? "no API key" : "an API key",
                     first ? "The model loads now."
                           : "No model: POST /macinfer/v1/model loads one.");
    });
    if (!served) {
        return report(served.error());
    }
    std::println(stderr, "Stopped.");
    return 0;
}

// The name of the folder for the slots of an Inkling-2-Mini model, as slot_key() names
// DeepSeek-V4's. A new config.json, or a new size or time of a repack file, gives a new name.
std::string inkling2_slot_key(const std::filesystem::path& dir) {
    std::uint64_t hash = 14695981039346656037ULL; // FNV-1a
    const auto mix = [&](std::span<const std::byte> bytes) {
        for (const std::byte byte : bytes) {
            hash = (hash ^ static_cast<std::uint8_t>(byte)) * 1099511628211ULL;
        }
    };
    const auto mix_word = [&](std::uint64_t value) { mix(std::as_bytes(std::span(&value, 1))); };
    mix_word(generate::StateSlots::kFormatVersion);
    std::ifstream config(dir / "config.json", std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(config), {}};
    mix(std::as_bytes(std::span(text)));
    for (const char* name : {"experts.bin", "experts.json", "fixed.safetensors"}) {
        const auto path = dir / "macinfer" / name;
        std::error_code error;
        mix_word(std::filesystem::file_size(path, error));
        const auto time = std::filesystem::last_write_time(path, error);
        mix_word(static_cast<std::uint64_t>(time.time_since_epoch().count()));
    }
    return std::format("inkling-2-mini-{:016x}", hash);
}

// `macinfer serve` for Inkling-2-Mini on 127.0.0.1: the shared server (server/shared/serve.hpp)
// with Inkling's format (server/inkling2/format.hpp). One server runs one model family, so the
// model folder comes first, and POST /macinfer/v1/model loads only Inkling-2-Mini folders.
//
// A copy of the rolling state takes about 172 MB with the bfloat16 caches (ADR-080), against
// 18 MB for DeepSeek-V4 (ADR-061, ADR-082). So the server keeps 3 checkpoints and parks a
// conversation in at most 2 GB, and the automatic expert cache leaves that RAM free. The global
// caches take GPU memory for the whole context at the load: 2 GiB for the default 65,536 positions,
// which the expert cache gives up too.
int cmd_serve_inkling2(const std::vector<std::string>& args) {
    const std::filesystem::path dir = args[0];
    static constexpr std::array<std::string_view, 13> kWithValue = {
        "--port",     "--api-key-file",     "--temperature",  "--top-p",   "--seed",
        "--context",  "--cache-gb",         "--checkpoints",  "--park-mb", "--slot-gb",
        "--slot-dir", "--prefetch-guesses", "--prefill-chunk"};
    static constexpr std::array<std::string_view, 3> kAlone = {"--no-prefetch", "--fixed-cache",
                                                               "--exit-with-stdin"};
    const auto positional = positional_args(args, kWithValue, kAlone);
    if (!positional) {
        return 2;
    }
    if (!positional->empty()) {
        std::println(stderr, "error: serve takes one model folder first, and no text; got \"{}\"",
                     positional->front());
        return 2;
    }
    // Inkling's generation_config.json gives temperature 1 and no top_p.
    const auto temperature = number_flag(args, "--temperature", 1.0, 0, true);
    const auto top_p = number_flag(args, "--top-p", 1.0);
    const auto seed = seed_flag(args);
    const auto context = number_flag(args, "--context", serve_context(Family::Inkling2), 1, true);
    const auto cache_gb = number_flag(args, "--cache-gb", 0, 0, true);
    // 0 means the runner's own default.
    const auto guesses = number_flag(args, "--prefetch-guesses", 0, 0, true);
    const auto prefill_chunk = number_flag(args, "--prefill-chunk", 0, 1, true);
    const auto port = number_flag(args, "--port", 8740, 1, true);
    const auto checkpoints = number_flag(args, "--checkpoints", 3, 0, true);
    const auto park_mb = number_flag(args, "--park-mb", 2048, 0, true);
    const auto slot_gb = number_flag(args, "--slot-gb", 8, 0, true);
    if (!temperature || !top_p || !seed || !context || !cache_gb || !guesses || !prefill_chunk ||
        !port || *port > 65535 || !checkpoints || !park_mb || !slot_gb) {
        if (port && *port > 65535) {
            std::println(stderr, "error: --port is at most 65535");
        }
        return 2;
    }
    inkling2::RunnerOptions runner_flags;
    runner_flags.max_context = static_cast<std::int64_t>(*context);
    runner_flags.expert_cache_bytes = static_cast<std::uint64_t>(*cache_gb * kGB);
    runner_flags.shrink_cache = !has_flag(args, "--fixed-cache");
    runner_flags.prefetch = !has_flag(args, "--no-prefetch");
    runner_flags.prefetch_guesses = static_cast<int>(*guesses);
    runner_flags.prompt_pass_tokens = static_cast<int>(*prefill_chunk);
    // The automatic expert cache leaves room for the copies of the rolling state that the
    // server keeps in RAM: the checkpoints, the parked conversation, and one more copy while a
    // conversation goes aside. Without that room, a long session ran into swap (ADR-077).
    runner_flags.rolling_copies = static_cast<std::size_t>(*checkpoints) + 1;
    runner_flags.host_bytes = static_cast<std::uint64_t>(*park_mb * 1024 * 1024);

    server::shared::ServeOptions options;
    options.http.port = static_cast<int>(*port);
    options.http.family = "inkling-2-mini";
    options.http.model_name = "inkling-2-mini";
    options.http.sampling = {.temperature = static_cast<float>(*temperature),
                             .top_p = static_cast<float>(*top_p),
                             .seed = *seed};
    options.exit_with_stdin = has_flag(args, "--exit-with-stdin");
    if (auto key_file = flag_value(args, "--api-key-file")) {
        auto key = first_line(*key_file);
        if (!key || key->empty()) {
            std::println(stderr, "error: --api-key-file: no key in {}", *key_file);
            return 2;
        }
        options.http.api_key = *key;
    }

    // What every load shares: the engine's options, and the folder of all slot folders.
    server::shared::EngineOptions engine;
    engine.max_checkpoints = static_cast<std::size_t>(*checkpoints);
    engine.max_park_bytes = static_cast<std::uint64_t>(*park_mb * 1024 * 1024);
    engine.max_slot_bytes = static_cast<std::uint64_t>(*slot_gb * 1e9);
    engine.note = [](std::string_view line) { std::println(stderr, "{}", line); };
    std::filesystem::path slot_root;
    if (auto chosen = flag_value(args, "--slot-dir")) {
        slot_root = *chosen;
    } else if (const char* home = std::getenv("HOME"); home != nullptr) {
        slot_root = std::filesystem::path(home) / "Library" / "Caches" / "macinfer" / "slots";
    }

    const auto format = server::inkling2::inkling2_format();

    // Runs on the model host's load thread (server/shared/control.hpp).
    const auto open_model =
        [runner_flags, engine, slot_root, format](
            const server::shared::ModelRequest& request) -> Result<server::shared::LoadedModel> {
        const std::filesystem::path model_dir = request.path;
        if (model_family(model_dir) != Family::Inkling2) {
            return fail(ErrorCode::Unsupported,
                        "this server runs Inkling-2-Mini; {} is not an Inkling-2-Mini folder. "
                        "Start another server for another model family",
                        model_dir.string());
        }
        inkling2::RunnerOptions runner = runner_flags;
        if (request.cache_gb) {
            runner.expert_cache_bytes = static_cast<std::uint64_t>(*request.cache_gb * kGB);
        }
        if (request.context) {
            runner.max_context = *request.context;
        }
        auto tokenizer = tokenizer::BpeTokenizer::load(model_dir / "tokenizer.json");
        if (!tokenizer) {
            return forward_error(tokenizer);
        }
        std::println(stderr, "Loading {} into memory...", model_dir.string());
        auto model = inkling2::open_runner(model_dir, runner);
        if (!model) {
            return forward_error(model);
        }
        std::println(stderr, "{}", model->description);
        server::shared::LoadedModel loaded;
        loaded.model = {.decode = model->step,
                        .state = model->state,
                        .reset = model->reset,
                        .max_context = model->max_context,
                        .cache = [use = model->cache_use] {
                            const inkling2::CacheUse now = use();
                            return server::CacheCounters{
                                .bytes = now.bytes, .hits = now.hits, .misses = now.misses};
                        }};
        loaded.engine = engine;
        if (engine.max_slot_bytes > 0 && !slot_root.empty()) {
            loaded.engine.slot_folder = slot_root / inkling2_slot_key(model_dir);
        }
        loaded.tokenizer = std::make_shared<const tokenizer::BpeTokenizer>(std::move(*tokenizer));
        loaded.format = format;
        std::error_code error;
        loaded.path = std::filesystem::absolute(model_dir, error).lexically_normal();
        loaded.name = loaded.path.filename().empty() ? loaded.path.parent_path().filename()
                                                     : loaded.path.filename();
        return loaded;
    };
    server::shared::Loader loader = [open_model](const server::shared::ModelRequest& request) {
        auto loaded = open_model(request);
        if (!loaded) {
            std::println(stderr, "error: the model did not load: {}", loaded.error().describe());
        }
        return loaded;
    };

    const server::shared::ModelRequest first{.path = dir};
    const auto served = server::shared::serve(std::move(loader), first, options, [&](int bound) {
        std::println(stderr,
                     "Serving Inkling-2-Mini on http://127.0.0.1:{}: POST /v1/messages, POST "
                     "/v1/chat/completions, POST /v1/responses, and the control API under "
                     "/macinfer/v1/; {}. The "
                     "model loads now. Ctrl-C stops.",
                     bound, options.http.api_key.empty() ? "no API key" : "an API key");
    });
    if (!served) {
        return report(served.error());
    }
    std::println(stderr, "Stopped.");
    return 0;
}

// The name of the folder for the slots of a model, as slot_key() names DeepSeek-V4's: the
// family's name and a hash. A new config.json, or a new size or time of a repack file, gives a
// new name. Each family names its own repack files. inkling2_slot_key() above is the same rule
// for Inkling-2-Mini, and it can move to this helper in its own change.
std::string repack_slot_key(const std::filesystem::path& dir, std::string_view family,
                            std::span<const char* const> repack_files) {
    std::uint64_t hash = 14695981039346656037ULL; // FNV-1a
    const auto mix = [&](std::span<const std::byte> bytes) {
        for (const std::byte byte : bytes) {
            hash = (hash ^ static_cast<std::uint8_t>(byte)) * 1099511628211ULL;
        }
    };
    const auto mix_word = [&](std::uint64_t value) { mix(std::as_bytes(std::span(&value, 1))); };
    mix_word(generate::StateSlots::kFormatVersion);
    std::ifstream config(dir / "config.json", std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(config), {}};
    mix(std::as_bytes(std::span(text)));
    for (const char* name : repack_files) {
        const auto path = dir / "macinfer" / name;
        std::error_code error;
        mix_word(std::filesystem::file_size(path, error));
        const auto time = std::filesystem::last_write_time(path, error);
        mix_word(static_cast<std::uint64_t>(time.time_since_epoch().count()));
    }
    return std::format("{}-{:016x}", family, hash);
}

// The Anthropic Messages API for Qwen 4 on 127.0.0.1, on the shared server
// (server/shared/serve.hpp) with the Qwen 4 format (server/qwen4/format.hpp). It has the same
// API and control API as the servers of DeepSeek-V4 and Inkling-2-Mini. One server runs one
// model family, so the model folder comes first, and POST /macinfer/v1/model loads only Qwen 4
// folders.
//
// A copy of the rolling state takes about 66 MB: the DeltaNet and convolution states of 30
// layers and the n-gram context. The attention caches are the entries, which a parked
// conversation keeps as far as they are written. The automatic expert cache leaves room for
// the checkpoints and the parked conversation, as for Inkling-2-Mini (ADR-077).
int cmd_serve_qwen4(const std::vector<std::string>& args) {
    const std::filesystem::path dir = args[0];
    static constexpr std::array<std::string_view, 13> kWithValue = {
        "--port",    "--api-key-file", "--temperature",  "--top-p",       "--top-k",
        "--seed",    "--context",      "--cache-gb",     "--checkpoints", "--park-mb",
        "--slot-gb", "--slot-dir",     "--prefill-chunk"};
    static constexpr std::array<std::string_view, 3> kAlone = {"--no-prefetch", "--fixed-cache",
                                                               "--exit-with-stdin"};
    const auto positional = positional_args(args, kWithValue, kAlone);
    if (!positional) {
        return 2;
    }
    if (!positional->empty()) {
        std::println(stderr, "error: serve takes one model folder first, and no text; got \"{}\"",
                     positional->front());
        return 2;
    }
    // generation_config.json gives temperature 1, top-p 0.95 and top-k 20. A request can give
    // its own temperature and top-p, for example the model card's 0.7 and 0.8 for the effort
    // off. The top-k cut is the runner's, so it is the same for every request.
    const auto temperature = number_flag(args, "--temperature", 1.0, 0, true);
    const auto top_p = number_flag(args, "--top-p", 0.95);
    const auto top_k = number_flag(args, "--top-k", 20, 0, true);
    const auto seed = seed_flag(args);
    const auto context = number_flag(args, "--context", serve_context(Family::Qwen4), 1, true);
    const auto cache_gb = number_flag(args, "--cache-gb", 0, 0, true);
    // 0 means the runner's own default.
    const auto prefill_chunk = number_flag(args, "--prefill-chunk", 0, 0, true);
    const auto port = number_flag(args, "--port", 8740, 1, true);
    const auto checkpoints = number_flag(args, "--checkpoints", 4, 0, true);
    const auto park_mb = number_flag(args, "--park-mb", 1024, 0, true);
    const auto slot_gb = number_flag(args, "--slot-gb", 8, 0, true);
    if (!temperature || !top_p || !top_k || !seed || !context || !cache_gb || !prefill_chunk ||
        !port || *port > 65535 || !checkpoints || !park_mb || !slot_gb) {
        if (port && *port > 65535) {
            std::println(stderr, "error: --port is at most 65535");
        }
        return 2;
    }
    qwen4::RunnerOptions runner_flags;
    runner_flags.max_context = static_cast<std::int64_t>(*context);
    runner_flags.cache_bytes = static_cast<std::uint64_t>(*cache_gb * kGB);
    runner_flags.top_k = static_cast<int>(*top_k);
    runner_flags.shrink_cache = !has_flag(args, "--fixed-cache");
    runner_flags.prefetch = !has_flag(args, "--no-prefetch");
    runner_flags.prompt_pass_tokens = static_cast<int>(*prefill_chunk);
    // The checkpoints, and one more copy while a conversation goes aside.
    runner_flags.rolling_copies = static_cast<std::size_t>(*checkpoints) + 1;
    runner_flags.host_bytes = static_cast<std::uint64_t>(*park_mb * 1024 * 1024);

    server::shared::ServeOptions options;
    options.http.port = static_cast<int>(*port);
    options.http.family = "qwen4";
    options.http.sampling = {.temperature = static_cast<float>(*temperature),
                             .top_p = static_cast<float>(*top_p),
                             .seed = *seed};
    options.exit_with_stdin = has_flag(args, "--exit-with-stdin");
    if (auto key_file = flag_value(args, "--api-key-file")) {
        auto key = first_line(*key_file);
        if (!key || key->empty()) {
            std::println(stderr, "error: --api-key-file: no key in {}", *key_file);
            return 2;
        }
        options.http.api_key = *key;
    }

    // What every load shares: the engine's options, and the folder of all slot folders.
    server::shared::EngineOptions engine;
    engine.max_checkpoints = static_cast<std::size_t>(*checkpoints);
    engine.max_park_bytes = static_cast<std::uint64_t>(*park_mb * 1024 * 1024);
    engine.max_slot_bytes = static_cast<std::uint64_t>(*slot_gb * 1e9);
    engine.note = [](std::string_view line) { std::println(stderr, "{}", line); };
    std::filesystem::path slot_root;
    if (auto chosen = flag_value(args, "--slot-dir")) {
        slot_root = *chosen;
    } else if (const char* home = std::getenv("HOME"); home != nullptr) {
        slot_root = std::filesystem::path(home) / "Library" / "Caches" / "macinfer" / "slots";
    }
    const auto format = server::qwen4::qwen4_format();

    // Runs on the model host's load thread (server/shared/control.hpp).
    const auto open_model =
        [runner_flags, engine, slot_root, format](
            const server::shared::ModelRequest& request) -> Result<server::shared::LoadedModel> {
        const std::filesystem::path model_dir = request.path;
        if (model_family(model_dir) != Family::Qwen4) {
            return fail(ErrorCode::Unsupported,
                        "this server runs Qwen 4; {} is not a Qwen 4 folder. Start another "
                        "server for another model family",
                        model_dir.string());
        }
        qwen4::RunnerOptions runner = runner_flags;
        if (request.cache_gb) {
            runner.cache_bytes = static_cast<std::uint64_t>(*request.cache_gb * kGB);
        }
        if (request.context) {
            runner.max_context = *request.context;
        }
        auto tokenizer = tokenizer::BpeTokenizer::load(qwen4::tokenizer_path(model_dir));
        if (!tokenizer) {
            return forward_error(tokenizer);
        }
        std::println(stderr, "Loading {} into memory...", model_dir.string());
        auto model = qwen4::open_runner(model_dir, runner);
        if (!model) {
            return forward_error(model);
        }
        std::println(stderr, "{}", model->description);
        server::shared::LoadedModel loaded;
        loaded.model = {.decode = model->step,
                        .state = model->state,
                        .reset = model->reset,
                        .max_context = model->max_context,
                        .cache = [use = model->cache_use] {
                            const qwen4::CacheUse now = use();
                            return server::CacheCounters{
                                .bytes = now.bytes, .hits = now.hits, .misses = now.misses};
                        }};
        loaded.engine = engine;
        if (engine.max_slot_bytes > 0 && !slot_root.empty()) {
            static constexpr std::array<const char*, 4> kRepackFiles = {
                "experts.bin", "experts.json", "fixed.safetensors", "ngram.safetensors"};
            loaded.engine.slot_folder =
                slot_root / repack_slot_key(model_dir, "qwen4", kRepackFiles);
        }
        loaded.tokenizer = std::make_shared<const tokenizer::BpeTokenizer>(std::move(*tokenizer));
        loaded.format = format;
        std::error_code error;
        loaded.path = std::filesystem::absolute(model_dir, error).lexically_normal();
        loaded.name = loaded.path.filename().empty() ? loaded.path.parent_path().filename()
                                                     : loaded.path.filename();
        return loaded;
    };
    server::shared::Loader loader = [open_model](const server::shared::ModelRequest& request) {
        auto loaded = open_model(request);
        if (!loaded) {
            std::println(stderr, "error: the model did not load: {}", loaded.error().describe());
        }
        return loaded;
    };

    const server::shared::ModelRequest first{.path = dir};
    const auto served = server::shared::serve(std::move(loader), first, options, [&](int bound) {
        std::println(stderr,
                     "Serving Qwen 4 on http://127.0.0.1:{}: POST /v1/messages, POST "
                     "/v1/chat/completions, POST /v1/responses, and the control API under "
                     "/macinfer/v1/; {}. The model loads now. Ctrl-C stops.",
                     bound, options.http.api_key.empty() ? "no API key" : "an API key");
    });
    if (!served) {
        return report(served.error());
    }
    std::println(stderr, "Stopped.");
    return 0;
}

int cmd_generate_inkling2(const std::vector<std::string>& args);
int cmd_generate_qwen4(const std::vector<std::string>& args);

int cmd_generate(const std::vector<std::string>& args) {
    const std::filesystem::path dir = args[0];
    if (model_family(dir) == Family::DeepseekV4) {
        return cmd_generate_deepseek(args);
    }
    if (model_family(dir) == Family::Inkling2) {
        return cmd_generate_inkling2(args);
    }
    if (model_family(dir) == Family::Qwen4) {
        return cmd_generate_qwen4(args);
    }
    // Options that take a value, and options that stand alone. Anything else that starts
    // with "--" is a typo, and a typo must not pass silently.
    static constexpr std::array<std::string_view, 16> kWithValue = {
        "--prompt-file",      "--system",   "--effort",        "--max-tokens",
        "--temperature",      "--top-p",    "--seed",          "--profile",
        "--context",          "--cache-gb", "--bandwidth",     "--ssd",
        "--prefetch-guesses", "--trace",    "--prefill-chunk", "--date"};
    static constexpr std::array<std::string_view, 4> kAlone = {"--raw", "--show-reasoning",
                                                               "--no-prefetch", "--cpu"};
    std::vector<std::string> positional;
    for (std::size_t i = 1; i < args.size(); ++i) {
        const std::string_view arg = args[i];
        if (std::ranges::contains(kWithValue, arg)) {
            if (i + 1 == args.size()) {
                // flag_value() would find nothing and the default would apply in silence.
                std::println(stderr, "error: {} needs a value", arg);
                return 2;
            }
            ++i; // skip the value
        } else if (std::ranges::contains(kAlone, arg)) {
            continue;
        } else if (arg.starts_with("--")) {
            std::println(stderr, "error: unknown option {}", arg);
            return 2;
        } else {
            positional.emplace_back(arg);
        }
    }
    std::string prompt;
    if (auto file = flag_value(args, "--prompt-file")) {
        auto text = read_text_file(*file);
        if (!text) {
            return report(text.error());
        }
        prompt = std::move(*text);
    } else if (positional.size() == 1) {
        prompt = positional.front();
    } else {
        std::println(stderr, "error: give one prompt, as text or with --prompt-file <file>");
        return 2;
    }
    const auto max_tokens = number_flag(args, "--max-tokens", 2048, 1, true);
    // The gpt-oss model card recommends temperature 1 and top_p 1.
    const auto temperature = number_flag(args, "--temperature", 1.0, 0, true);
    const auto top_p = number_flag(args, "--top-p", 1.0);
    const auto context = number_flag(args, "--context", 8192, 1, true);
    const auto cache_gb = number_flag(args, "--cache-gb", 0, 0, true);
    const auto bandwidth = ram_bandwidth(args); // 0 when unknown: the report leaves it out
    const auto ssd = number_flag(args, "--ssd", 0, 0, true);
    // Prompt tokens per pass of the CPU runner (ADR-016); 1 reads one token per pass.
    // 0 is not a valid value to pass, but as the default it means the runner's own default.
    const auto prefill_chunk = number_flag(args, "--prefill-chunk", 0, 1, true);
    if (!max_tokens || !temperature || !top_p || !context || !cache_gb || !bandwidth || !ssd ||
        !prefill_chunk) {
        return 2;
    }
    std::uint64_t seed = std::random_device{}();
    if (auto value = flag_value(args, "--seed")) {
        if (std::from_chars(value->data(), value->data() + value->size(), seed).ec != std::errc{}) {
            std::println(stderr, "error: --seed needs a whole number, got \"{}\"", *value);
            return 2;
        }
    }
    // The harmony prompt holds a date, and the answer depends on it. A fixed date lets runs
    // on different days compare their answers byte for byte (ADR-018).
    const auto date = flag_value(args, "--date");
    if (date && !tokenizer::is_iso_date(*date)) {
        std::println(stderr, "error: --date needs a date as YYYY-MM-DD, got \"{}\"", *date);
        return 2;
    }

    auto tokenizer = tokenizer::BpeTokenizer::load(dir / "tokenizer.json");
    if (!tokenizer) {
        return report(tokenizer.error());
    }
    auto generation_config = generate::load_generation_config(dir / "generation_config.json");
    if (!generation_config) {
        return report(generation_config.error());
    }
    generate::SessionOptions options;
    options.chat = !has_flag(args, "--raw");
    options.system = flag_value(args, "--system").value_or("");
    options.reasoning_effort = flag_value(args, "--effort").value_or("medium");
    options.current_date = date.value_or(""); // empty: today
    options.generate.max_new_tokens = static_cast<int>(*max_tokens);
    options.generate.stop_tokens = generation_config->stop_tokens;
    options.generate.sampling = {.temperature = static_cast<float>(*temperature),
                                 .top_p = static_cast<float>(*top_p),
                                 .seed = seed};

    // The prompt works without a model, so show its size before the runner can fail.
    auto rendered = generate::render_prompt(prompt, options);
    if (!rendered) {
        return report(rendered.error());
    }
    auto prompt_ids = tokenizer->encode(*rendered, true);
    if (!prompt_ids) {
        return report(prompt_ids.error());
    }
    std::println(stderr, "prompt: {} token{}, {}", prompt_ids->size(),
                 prompt_ids->size() == 1 ? "" : "s",
                 options.chat ? "harmony chat format" : "raw text");

    std::optional<profile::Writer> writer;
    if (auto path = flag_value(args, "--profile")) {
        auto config = gpt_oss::GptOssConfig::load(dir / "config.json");
        profile::RunInfo run{.model = dir.filename().string(),
                             .ram_gb_per_s = bandwidth->gb_per_s,
                             .ssd_gb_per_s = *ssd,
                             .segments_per_token = config ? config->num_layers + 1 : 0};
        if (auto device = metal::Device::create_default()) {
            run.machine = device->info().name;
        }
        auto created = profile::Writer::create(*path, run);
        if (!created) {
            return report(created.error());
        }
        writer.emplace(std::move(*created));
        options.profile = &*writer;
    }

    gpt_oss::RunnerOptions runner_options;
    runner_options.max_context = static_cast<std::int64_t>(*context);
    runner_options.expert_cache_bytes = static_cast<std::uint64_t>(*cache_gb * kGB);
    runner_options.cpu = has_flag(args, "--cpu");
    runner_options.prefetch = !has_flag(args, "--no-prefetch");
    if (const auto guesses = number_flag(args, "--prefetch-guesses", 0, 0, true)) {
        runner_options.prefetch_guesses = static_cast<int>(*guesses);
    } else {
        return 2;
    }
    runner_options.profile = writer ? &*writer : nullptr;
    runner_options.trace = flag_value(args, "--trace").value_or("");
    runner_options.prefill_chunk = static_cast<std::int64_t>(*prefill_chunk);
    auto model = gpt_oss::open_runner(dir, runner_options);
    if (!model) {
        return report(model.error());
    }
    std::println(stderr, "{}", model->description);

    const bool show_reasoning = has_flag(args, "--show-reasoning");
    const bool color = isatty(STDERR_FILENO) != 0;
    bool in_reasoning = false;
    const auto end_reasoning = [&] {
        if (in_reasoning) {
            std::print(stderr, "{}\n", color ? "\x1b[0m" : "");
            in_reasoning = false;
        }
    };
    generate::SessionOutput output;
    output.answer = [&](std::string_view text) {
        end_reasoning();
        std::fwrite(text.data(), 1, text.size(), stdout);
        std::fflush(stdout);
    };
    if (show_reasoning) {
        output.reasoning = [&](std::string_view text) {
            if (!in_reasoning) {
                std::print(stderr, "{}", color ? "\x1b[2m" : "[reasoning] ");
                in_reasoning = true;
            }
            std::fwrite(text.data(), 1, text.size(), stderr);
        };
    }
    output.other = [&](std::string_view text) {
        end_reasoning();
        std::print(stderr, "[commentary] {}", text);
    };

    auto result = generate::run_prompt(*tokenizer, model->step, prompt, options, output);
    end_reasoning();
    std::println("");
    std::fflush(stdout); // the answer's last line before the statistics on stderr
    if (!result) {
        return report(result.error());
    }
    const auto& stats = result->generation.stats;
    const char* reason = result->generation.stop == generate::StopReason::StopToken ? "a stop token"
                         : result->generation.stop == generate::StopReason::MaxTokens
                             ? "the token limit"
                             : "an error";
    std::println(stderr,
                 "prefill: {} tokens in {:.3f} s ({:.1f} tokens/s), first token after "
                 "{:.3f} s",
                 stats.prompt_tokens, stats.prefill_seconds, stats.prefill_tokens_per_second(),
                 stats.prefill_seconds);
    std::println(stderr, "decode:  {} new tokens, {:.1f} tokens/s, stopped at {}, seed {}",
                 stats.new_tokens, stats.decode_tokens_per_second(), reason, seed);
    if (model->stats) {
        std::println(stderr, "{}", model->stats());
    }
    return 0;
}

// ----- bench (ADR-086) -----

// What a bench run needs from a runner. The step function points into the runner, so the
// runner must stay alive for the whole run.
struct BenchRunner {
    const generate::ModelStep* step = nullptr;
    std::string description;
    std::function<std::string()> stats;         // empty when the runner has none
    std::function<std::uint64_t()> cache_bytes; // empty when the runner has no figure
};

// Runs the fixed prompt and the fixed number of tokens, then prints the result.
int run_bench(const BenchRunner& runner, const tokenizer::BpeTokenizer& tokenizer,
              profile::BenchResult& result, bool json) {
    std::println(stderr, "{}", runner.description);
    std::println(stderr,
                 "bench: the fixed prompt, then {} tokens. For numbers that compare, close other "
                 "apps and use the power adapter.",
                 profile::kBenchNewTokens);
    // Raw text, greedy sampling and no stop token: every Mac does the same work, and every run
    // writes all its tokens.
    generate::SessionOptions options;
    options.chat = false;
    options.generate.max_new_tokens = profile::kBenchNewTokens;
    options.generate.sampling = {.temperature = 0.0F, .top_p = 1.0F, .seed = 0};
    generate::SessionOutput output;
    output.answer = [](std::string_view) {}; // the text is not part of the result
    if (runner.cache_bytes) {
        result.cache_start_bytes = runner.cache_bytes();
    }
    // The swap counters of the whole Mac before and after the run show memory pressure.
    const auto before = read_memory_counters();
    auto run = generate::run_prompt(tokenizer, *runner.step, std::string(profile::bench_prompt()),
                                    options, output);
    if (!run) {
        return report(run.error());
    }
    if (const auto after = read_memory_counters(); before && after) {
        const auto grown = [](std::uint64_t from, std::uint64_t to) {
            return to > from ? to - from : std::uint64_t{0};
        };
        result.swap_in_bytes = after->bytes(grown(before->swapins, after->swapins));
        result.swap_out_bytes = after->bytes(grown(before->swapouts, after->swapouts));
    }
    const auto& stats = run->generation.stats;
    result.prompt_tokens = stats.prompt_tokens;
    result.prompt_seconds = stats.prefill_seconds;
    result.new_tokens = stats.new_tokens;
    result.decode_seconds = stats.decode_seconds;
    if (runner.cache_bytes) {
        result.cache_bytes = runner.cache_bytes();
    }
    if (runner.stats) {
        std::println(stderr, "{}", runner.stats());
    }
    if (result.new_tokens != profile::kBenchNewTokens) {
        std::println(stderr, "warning: the run wrote {} tokens, not {}", result.new_tokens,
                     profile::kBenchNewTokens);
    }
    if (const std::string pressure = profile::memory_pressure_text(result); !pressure.empty()) {
        std::println(stderr,
                     "warning: memory pressure: {}, because other apps needed RAM. For numbers "
                     "that compare, close other apps, wait a minute, and run again.",
                     pressure);
    }
    if (json) {
        std::println("{}", profile::bench_json(result).dump(2));
        return 0;
    }
    std::println("Mac:     {}", profile::machine_text(result.machine));
    std::println("Model:   {} ({}{})", result.model, result.family,
                 result.routing.empty() ? "" : ", " + result.routing);
    std::println("Prompt:  {} tokens, first token after {:.2f} s ({:.0f} tokens/s)",
                 result.prompt_tokens, result.prompt_seconds,
                 profile::prompt_tokens_per_second(result));
    std::println("Decode:  {} tokens, {:.1f} tokens/s", result.new_tokens,
                 profile::decode_tokens_per_second(result));
    std::println("Memory:  macOS swapped {:.2f} GB in and {:.2f} GB out during the run{}",
                 gb(result.swap_in_bytes), gb(result.swap_out_bytes),
                 result.cache_start_bytes > 0
                     ? std::format("; expert cache {:.2f} GB, then {:.2f} GB",
                                   gb(result.cache_start_bytes), gb(result.cache_bytes))
                     : std::string());
    std::println("Summary: {}", profile::bench_summary(result));
    return 0;
}

// `macinfer bench`: the same prompt and the same number of greedy tokens on every Mac
// (profile/bench.hpp), with one summary line to post. The runners get the options that
// `generate` gives them by default, with the context of profile::kBenchContext.
int cmd_bench(const std::vector<std::string>& args) {
    const std::filesystem::path dir = std::filesystem::path(args[0]).lexically_normal();
    static constexpr std::array<std::string_view, 2> kWithValue = {"--cache-gb", "--cache-bonus"};
    static constexpr std::array<std::string_view, 1> kAlone = {"--json"};
    const auto positional = positional_args(args, kWithValue, kAlone);
    if (!positional) {
        return 2;
    }
    if (!positional->empty()) {
        std::println(stderr, "error: bench takes only a model folder: its prompt is fixed");
        return 2;
    }
    const Family family = model_family(dir);
    const auto id = family_id(family);
    if (!id) {
        std::println(stderr, "error: {} has no config.json of a model that MacInfer runs",
                     dir.string());
        return 1;
    }
    if (family != Family::DeepseekV4 && flag_value(args, "--cache-bonus")) {
        std::println(stderr, "error: --cache-bonus is for DeepSeek-V4 only");
        return 2;
    }
    const auto cache_gb = number_flag(args, "--cache-gb", 0, 0, true);
    const auto cache_bonus = number_flag(args, "--cache-bonus", kCacheBonus, 0, true);
    if (!cache_gb || !cache_bonus) {
        return 2;
    }
    const auto cache_bytes = static_cast<std::uint64_t>(*cache_gb * kGB);

    profile::BenchResult result;
    result.version = std::string(version());
    {
        const metal::ScopedPool pool;
        if (auto device = metal::Device::create_default()) {
            const auto info = device->info();
            result.machine.chip = info.name;
            result.machine.gpu_cores = info.gpu_cores;
        }
    }
    result.machine.ram_bytes = physical_ram_bytes().value_or(0);
    result.machine.macos = macos_version().value_or("");
    result.model = profile::bench_model_name(args[0]);
    result.family = std::string(*id);

    auto tokenizer = tokenizer::BpeTokenizer::load(dir / "tokenizer.json");
    if (!tokenizer) {
        return report(tokenizer.error());
    }
    const bool json = has_flag(args, "--json");
    if (family == Family::DeepseekV4) {
        deepseek_v4::RunnerOptions options;
        options.max_context = profile::kBenchContext;
        options.expert_cache_bytes = cache_bytes;
        options.prefetch = true;
        options.shrink_cache = true;
        options.cache_bonus = static_cast<float>(*cache_bonus);
        auto model = deepseek_v4::open_runner(dir, options);
        if (!model) {
            return report(model.error());
        }
        result.routing = *cache_bonus > 0 ? std::format("cache bonus {:g}", *cache_bonus)
                                          : std::string("exact routing");
        return run_bench({.step = &model->step,
                          .description = model->description,
                          .stats = model->stats,
                          .cache_bytes = [&] { return model->cache_use().bytes; }},
                         *tokenizer, result, json);
    }
    if (family == Family::Inkling2) {
        inkling2::RunnerOptions options;
        options.max_context = profile::kBenchContext;
        options.expert_cache_bytes = cache_bytes;
        options.prefetch = true;
        options.shrink_cache = true;
        auto model = inkling2::open_runner(dir, options);
        if (!model) {
            return report(model.error());
        }
        return run_bench({.step = &model->step,
                          .description = model->description,
                          .stats = model->stats,
                          .cache_bytes = [&] { return model->cache_use().bytes; }},
                         *tokenizer, result, json);
    }
    gpt_oss::RunnerOptions options;
    options.max_context = profile::kBenchContext;
    options.expert_cache_bytes = cache_bytes;
    options.prefetch = true;
    auto model = gpt_oss::open_runner(dir, options);
    if (!model) {
        return report(model.error());
    }
    return run_bench(
        {.step = &model->step, .description = model->description, .stats = model->stats},
        *tokenizer, result, json);
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.empty() || args[0] == "--help" || args[0] == "-h") {
        print_usage();
        return args.empty() ? 2 : 0;
    }
    const std::string command = args[0];
    args.erase(args.begin());
    if (command == "--version") {
        std::println("MacInfer {}", version());
        return 0;
    }
    if (command == "device") {
        return cmd_device();
    }
    if (command == "info" && !args.empty()) {
        return cmd_info(args);
    }
    if (command == "tokenize" && args.size() >= 2) {
        return cmd_tokenize(args);
    }
    if (command == "detokenize" && args.size() >= 2) {
        return cmd_detokenize(args);
    }
    if (command == "chat-prompt" && args.size() >= 2) {
        return cmd_chat_prompt(args);
    }
    if (command == "plan" && !args.empty()) {
        return cmd_plan(args);
    }
    if (command == "profile-report" && !args.empty()) {
        return cmd_profile_report(args);
    }
    if (command == "generate" && !args.empty()) {
        return cmd_generate(args);
    }
    if (command == "chat" && !args.empty()) {
        return cmd_chat(args);
    }
    if (command == "serve") {
        return cmd_serve(args);
    }
    if (command == "models") {
        return cmd_models(args);
    }
    if (command == "pull") {
        return cmd_pull(args);
    }
    if (command == "rm") {
        return cmd_rm(args);
    }
    if (command == "bench" && !args.empty()) {
        return cmd_bench(args);
    }
    print_usage();
    return 2;
}
