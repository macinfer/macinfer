// One prompt in, streamed text out: the text path of `macinfer generate`, without the model
// (design doc: Benchmark against other engines, "Metrics"; Profiling; milestone 3).
//
// run_prompt() does five things:
//   1. In chat mode the prompt becomes a conversation of one user message in the model's
//      chat format: harmony for gpt-oss (chat_format.hpp), DeepSeek-V4's own format
//      (deepseek_chat.hpp). It ends so that the model writes the next message. In raw mode
//      the text goes in as it is.
//   2. The tokenizer turns it into token IDs. Text such as "<|end|>" becomes its added
//      token in both modes, as Hugging Face's tokenizer does by default.
//   3. generate() runs prefill and decode with the model function.
//   4. Each new token goes to the format's parser (chat) or to the streaming decoder (raw).
//      Its text goes to the callback of its channel as soon as it is complete UTF-8.
//   5. With a profile writer, each new token adds a token row: its wall time and the CPU
//      phases during it. The runner adds the segment rows.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "generate/generate.hpp"
#include "profile/profile.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/harmony_parser.hpp"

namespace macinfer::generate {

enum class ChatFormat { Harmony, DeepseekV4 };

struct SessionOptions {
    bool chat = true;
    ChatFormat format = ChatFormat::Harmony;
    std::string system; // instructions for the model; empty for none
    // Harmony: low, medium or high. DeepSeek-V4 in thinking mode: low, high or max.
    std::string reasoning_effort = "medium";
    bool thinking = false;    // DeepSeek-V4 only: thinking mode instead of chat mode
    std::string current_date; // harmony only: YYYY-MM-DD, or empty for today
    GenerateOptions generate;
    profile::Writer* profile = nullptr; // token rows, when set
};

// Where the text goes. A callback that is not set drops its text.
struct SessionOutput {
    std::function<void(std::string_view)> answer;    // the final channel; all text in raw mode
    std::function<void(std::string_view)> reasoning; // the analysis channel, or DeepSeek's <think>
    std::function<void(std::string_view)> other;     // harmony commentary: tool calls and notes
};

struct SessionResult {
    std::vector<std::int32_t> prompt_ids;
    GenerateResult generation;
    std::vector<tokenizer::HarmonyMessage> messages; // harmony chat mode only
    std::string answer;                              // all text sent to output.answer
    std::string reasoning;                           // DeepSeek-V4 chat mode only
};

// The prompt as the model will read it: the conversation in the chat format, or the text
// itself in raw mode.
Result<std::string> render_prompt(std::string_view prompt, const SessionOptions& options);

Result<SessionResult> run_prompt(const tokenizer::BpeTokenizer& tokenizer, const ModelStep& model,
                                 std::string_view prompt, const SessionOptions& options,
                                 const SessionOutput& output = {});

} // namespace macinfer::generate
