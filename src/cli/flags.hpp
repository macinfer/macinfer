// The options that the commands of the macinfer program accept (design doc: Repository layout,
// cli/). The parsers in cli/main.cpp read these lists, and the help in cli/help.hpp describes
// the same options. A test (tests/cli/help_command_test.cpp) makes sure that the two agree, so
// a new option cannot stay out of the help.
#pragma once

#include <array>
#include <span>
#include <string_view>

namespace macinfer::cli {

// A model family whose options differ from the others. One bit for each family, so that one
// option can name several families.
enum FamilyBit : unsigned {
    kGptOss = 1U << 0U,
    kDeepseekV4 = 1U << 1U,
    kInkling2 = 1U << 2U,
    kQwen4 = 1U << 3U,
    kGlm5Next = 1U << 4U,
    kGemma4 = 1U << 5U,
    kMistral5 = 1U << 6U,
};

// The options of `chat` that take a value, for each family. `generate` takes the same ones,
// with --prompt-file.
inline constexpr std::array<std::string_view, 12> kDeepseekWithValue = {
    "--system",   "--effort",     "--max-tokens", "--temperature",      "--top-p",
    "--seed",     "--context",    "--trace",      "--prefetch-guesses", "--prefill-chunk",
    "--cache-gb", "--cache-bonus"};
inline constexpr std::array<std::string_view, 10> kInkling2WithValue = {
    "--system", "--effort",  "--max-tokens", "--temperature",      "--top-p",
    "--seed",   "--context", "--cache-gb",   "--prefetch-guesses", "--prefill-chunk"};
inline constexpr std::array<std::string_view, 11> kQwen4WithValue = {
    "--system", "--effort",  "--max-tokens", "--temperature",   "--top-p",      "--top-k",
    "--seed",   "--context", "--cache-gb",   "--prefill-chunk", "--cache-bonus"};
inline constexpr std::array<std::string_view, 10> kGlm5NextWithValue = {
    "--system", "--effort",  "--max-tokens", "--temperature",      "--top-p",
    "--seed",   "--context", "--cache-gb",   "--prefetch-guesses", "--prefill-chunk"};
inline constexpr std::array<std::string_view, 10> kGemma4WithValue = {
    "--system", "--effort",  "--max-tokens", "--temperature",      "--top-p",
    "--seed",   "--context", "--cache-gb",   "--prefetch-guesses", "--prefill-chunk"};
inline constexpr std::array<std::string_view, 11> kMistral5WithValue = {
    "--system",  "--effort",   "--max-tokens",       "--temperature",   "--top-p",      "--seed",
    "--context", "--cache-gb", "--prefetch-guesses", "--prefill-chunk", "--cache-bonus"};

// The options of `chat` that stand alone, for each family.
inline constexpr std::array<std::string_view, 3> kChatDeepseekAlone = {
    "--no-prefetch", "--hide-reasoning", "--fixed-cache"};
inline constexpr std::array<std::string_view, 3> kChatInkling2Alone = {
    "--hide-reasoning", "--fixed-cache", "--no-prefetch"};
inline constexpr std::array<std::string_view, 2> kChatQwen4Alone = {"--hide-reasoning",
                                                                    "--fixed-cache"};
inline constexpr std::array<std::string_view, 3> kChatGlm5NextAlone = {
    "--hide-reasoning", "--fixed-cache", "--no-prefetch"};
inline constexpr std::array<std::string_view, 3> kChatGemma4Alone = {
    "--hide-reasoning", "--fixed-cache", "--no-prefetch"};
inline constexpr std::array<std::string_view, 3> kChatMistral5Alone = {
    "--hide-reasoning", "--fixed-cache", "--no-prefetch"};

// The options of `generate`, for each family.
inline constexpr std::array<std::string_view, 16> kGenerateGptOssWithValue = {
    "--prompt-file",      "--system",   "--effort",        "--max-tokens",
    "--temperature",      "--top-p",    "--seed",          "--profile",
    "--context",          "--cache-gb", "--bandwidth",     "--ssd",
    "--prefetch-guesses", "--trace",    "--prefill-chunk", "--date"};
inline constexpr std::array<std::string_view, 4> kGenerateGptOssAlone = {
    "--raw", "--show-reasoning", "--no-prefetch", "--cpu"};
inline constexpr std::array<std::string_view, 13> kGenerateDeepseekWithValue = {
    "--system",   "--effort",      "--max-tokens", "--temperature",      "--top-p",
    "--seed",     "--context",     "--trace",      "--prefetch-guesses", "--prefill-chunk",
    "--cache-gb", "--cache-bonus", "--prompt-file"};
inline constexpr std::array<std::string_view, 4> kGenerateDeepseekAlone = {
    "--raw", "--show-reasoning", "--no-prefetch", "--fixed-cache"};
inline constexpr std::array<std::string_view, 11> kGenerateInkling2WithValue = {
    "--system",  "--effort",   "--max-tokens",       "--temperature",   "--top-p",      "--seed",
    "--context", "--cache-gb", "--prefetch-guesses", "--prefill-chunk", "--prompt-file"};
inline constexpr std::array<std::string_view, 3> kGenerateInkling2Alone = {
    "--show-reasoning", "--fixed-cache", "--no-prefetch"};
inline constexpr std::array<std::string_view, 12> kGenerateQwen4WithValue = {
    "--system", "--effort",  "--max-tokens", "--temperature",   "--top-p",       "--top-k",
    "--seed",   "--context", "--cache-gb",   "--prefill-chunk", "--cache-bonus", "--prompt-file"};
inline constexpr std::array<std::string_view, 2> kGenerateQwen4Alone = {"--show-reasoning",
                                                                        "--fixed-cache"};
inline constexpr std::array<std::string_view, 11> kGenerateGlm5NextWithValue = {
    "--system",  "--effort",   "--max-tokens",       "--temperature",   "--top-p",      "--seed",
    "--context", "--cache-gb", "--prefetch-guesses", "--prefill-chunk", "--prompt-file"};
inline constexpr std::array<std::string_view, 3> kGenerateGlm5NextAlone = {
    "--show-reasoning", "--fixed-cache", "--no-prefetch"};
inline constexpr std::array<std::string_view, 11> kGenerateGemma4WithValue = {
    "--system",  "--effort",   "--max-tokens",       "--temperature",   "--top-p",      "--seed",
    "--context", "--cache-gb", "--prefetch-guesses", "--prefill-chunk", "--prompt-file"};
inline constexpr std::array<std::string_view, 3> kGenerateGemma4Alone = {
    "--show-reasoning", "--fixed-cache", "--no-prefetch"};
inline constexpr std::array<std::string_view, 12> kGenerateMistral5WithValue = {
    "--system",      "--effort",     "--max-tokens", "--temperature",      "--top-p",
    "--seed",        "--context",    "--cache-gb",   "--prefetch-guesses", "--prefill-chunk",
    "--cache-bonus", "--prompt-file"};
inline constexpr std::array<std::string_view, 3> kGenerateMistral5Alone = {
    "--show-reasoning", "--fixed-cache", "--no-prefetch"};

// The options of `serve`, for each family. All four families take the same options that
// stand alone.
inline constexpr std::array<std::string_view, 15> kServeDeepseekWithValue = {
    "--port",        "--api-key-file", "--temperature",      "--top-p",         "--seed",
    "--context",     "--trace",        "--prefetch-guesses", "--prefill-chunk", "--cache-gb",
    "--cache-bonus", "--checkpoints",  "--park-mb",          "--slot-gb",       "--slot-dir"};
inline constexpr std::array<std::string_view, 13> kServeInkling2WithValue = {
    "--port",     "--api-key-file",     "--temperature",  "--top-p",   "--seed",
    "--context",  "--cache-gb",         "--checkpoints",  "--park-mb", "--slot-gb",
    "--slot-dir", "--prefetch-guesses", "--prefill-chunk"};
inline constexpr std::array<std::string_view, 13> kServeQwen4WithValue = {
    "--port",    "--api-key-file", "--temperature",  "--top-p",       "--top-k",
    "--seed",    "--context",      "--cache-gb",     "--checkpoints", "--park-mb",
    "--slot-gb", "--slot-dir",     "--prefill-chunk"};
inline constexpr std::array<std::string_view, 13> kServeGlm5NextWithValue = {
    "--port",     "--api-key-file",     "--temperature",  "--top-p",   "--seed",
    "--context",  "--cache-gb",         "--checkpoints",  "--park-mb", "--slot-gb",
    "--slot-dir", "--prefetch-guesses", "--prefill-chunk"};
inline constexpr std::array<std::string_view, 13> kServeGemma4WithValue = {
    "--port",     "--api-key-file",     "--temperature",  "--top-p",   "--seed",
    "--context",  "--cache-gb",         "--checkpoints",  "--park-mb", "--slot-gb",
    "--slot-dir", "--prefetch-guesses", "--prefill-chunk"};
inline constexpr std::array<std::string_view, 14> kServeMistral5WithValue = {
    "--port",     "--api-key-file",     "--temperature",   "--top-p",      "--seed",
    "--context",  "--cache-gb",         "--checkpoints",   "--park-mb",    "--slot-gb",
    "--slot-dir", "--prefetch-guesses", "--prefill-chunk", "--cache-bonus"};
inline constexpr std::array<std::string_view, 3> kServeAlone = {"--no-prefetch", "--fixed-cache",
                                                                "--exit-with-stdin"};

// The options of the commands that work on model folders and on the Mac.
inline constexpr std::array<std::string_view, 1> kInfoWithValue = {"--bandwidth"};
inline constexpr std::array<std::string_view, 1> kModelsWithValue = {"--dir"};
inline constexpr std::array<std::string_view, 1> kModelsAlone = {"--json"};
inline constexpr std::array<std::string_view, 1> kRmWithValue = {"--dir"};
inline constexpr std::array<std::string_view, 1> kRmAlone = {"--yes"};
inline constexpr std::array<std::string_view, 2> kPullWithValue = {"--dir", "--jobs"};
inline constexpr std::array<std::string_view, 2> kPullAlone = {"--no-repack", "--verify"};
inline constexpr std::array<std::string_view, 2> kBenchWithValue = {"--cache-gb", "--cache-bonus"};
inline constexpr std::array<std::string_view, 1> kBenchAlone = {"--json"};

// One parser: the options that a command accepts for one family. `family` is 0 for a command
// that takes the same options for every family.
struct Parser {
    std::string_view command;
    unsigned family = 0;
    std::span<const std::string_view> with_value;
    std::span<const std::string_view> alone;
};

// Every parser that refuses an unknown option. The help test walks this list.
inline constexpr std::array<Parser, 24> kParsers = {{
    {"chat", kDeepseekV4, kDeepseekWithValue, kChatDeepseekAlone},
    {"chat", kInkling2, kInkling2WithValue, kChatInkling2Alone},
    {"chat", kQwen4, kQwen4WithValue, kChatQwen4Alone},
    {"chat", kGlm5Next, kGlm5NextWithValue, kChatGlm5NextAlone},
    {"chat", kGemma4, kGemma4WithValue, kChatGemma4Alone},
    {"chat", kMistral5, kMistral5WithValue, kChatMistral5Alone},
    {"generate", kGptOss, kGenerateGptOssWithValue, kGenerateGptOssAlone},
    {"generate", kDeepseekV4, kGenerateDeepseekWithValue, kGenerateDeepseekAlone},
    {"generate", kInkling2, kGenerateInkling2WithValue, kGenerateInkling2Alone},
    {"generate", kQwen4, kGenerateQwen4WithValue, kGenerateQwen4Alone},
    {"generate", kGlm5Next, kGenerateGlm5NextWithValue, kGenerateGlm5NextAlone},
    {"generate", kGemma4, kGenerateGemma4WithValue, kGenerateGemma4Alone},
    {"generate", kMistral5, kGenerateMistral5WithValue, kGenerateMistral5Alone},
    {"serve", kDeepseekV4, kServeDeepseekWithValue, kServeAlone},
    {"serve", kInkling2, kServeInkling2WithValue, kServeAlone},
    {"serve", kQwen4, kServeQwen4WithValue, kServeAlone},
    {"serve", kGlm5Next, kServeGlm5NextWithValue, kServeAlone},
    {"serve", kGemma4, kServeGemma4WithValue, kServeAlone},
    {"serve", kMistral5, kServeMistral5WithValue, kServeAlone},
    {"models", 0, kModelsWithValue, kModelsAlone},
    {"rm", 0, kRmWithValue, kRmAlone},
    {"pull", 0, kPullWithValue, kPullAlone},
    {"bench", 0, kBenchWithValue, kBenchAlone},
    {"info", 0, kInfoWithValue, {}},
}};

} // namespace macinfer::cli
