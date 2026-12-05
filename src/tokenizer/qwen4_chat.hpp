// The chat format of Qwen 4 (design doc: Repository layout, tokenizer/; milestone 11).
//
// The release ships the format as Python code, encoding_qwen4.py. Each turn is ChatML:
//     <|im_start|>user
//     Hello!<|im_end|>
// The prompt starts with a system turn that names the reasoning effort, "Reasoning effort is
// set to high.", and with tools, the tools' block after it. A client's own system message is a
// turn of its own after that one. An assistant turn always has one think block, then its text,
// then its tool calls:
//     <|im_start|>assistant
//     <think>The user greets me.</think>Hi!<|im_end|>
// The generation prompt is "<|im_start|>assistant\n<think>", and with the effort "off" it
// closes the think block at once: "<think></think>".
//
// Tools. The tools' block lists each tool as one line of JSON, as Python's json.dumps writes
// it. A call is XML-ish text between the control tokens <tool_call> and </tool_call>:
//     <tool_call>
//     <function=get_weather>
//     <parameter=city>
//     Torino
//     </parameter>
//     </function>
//     </tool_call>
// A parameter's value is the string itself, or the JSON of any other value. A tool's result is
// a tool turn. Results that follow the same assistant turn come in the order of its calls,
// when every one names a call of that turn.
//
// Segments. The reference turns each piece of the prompt into tokens on its own, so the BPE
// never merges across two pieces. A piece that the format writes may hold control tokens. A
// piece of message text may not: text that a user pastes, such as "<|im_start|>", stays
// ordinary characters and never becomes a control token. The tests compare the output with the
// release's encoding_qwen4.py, character for character and token for token.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/error.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"

namespace macinfer::tokenizer {

// The control tokens of the format, from tokenizer.json.
inline constexpr std::string_view kQwen4ImStart = "<|im_start|>";
inline constexpr std::string_view kQwen4ImEnd = "<|im_end|>";
inline constexpr std::string_view kQwen4ThinkOpen = "<think>";
inline constexpr std::string_view kQwen4ThinkClose = "</think>";
inline constexpr std::string_view kQwen4ToolCallOpen = "<tool_call>";
inline constexpr std::string_view kQwen4ToolCallClose = "</tool_call>";

struct Qwen4ChatOptions {
    // xhigh, high, low or off. The release's default is high.
    std::string reasoning_effort = "high";
    // The tools, each a JSON object: {"type": "function", "function": {...}} as OpenAI sends
    // it, {"function": {...}}, or the function alone, with its name, description and
    // parameters.
    std::vector<std::string> tools{};
    // Ends the prompt with the start of an assistant turn, so the model writes the next turn.
    bool add_generation_prompt = true;
};

// One segment of a prompt. With `control`, its control tokens become those tokens; without,
// all its text is ordinary characters. `ids`, when not empty, are tokens to use as they are
// instead of the text: the model's own tokens of an earlier answer.
struct Qwen4Piece {
    std::string text;
    bool control = false;
    std::vector<std::int32_t> ids{};
};

// The prompt in segments. A message's `thinking` is the reasoning of an assistant turn, and its
// `tool_calls` come after its text. A developer message is a system turn. A user message with
// `blocks` renders each block as a turn of its own: a text as a user turn and a tool result as
// a tool turn. An unknown effort, an unsupported block and a call whose arguments are not a
// JSON object are errors.
Result<std::vector<Qwen4Piece>> render_qwen4_pieces(std::span<const ChatMessage> messages,
                                                    const Qwen4ChatOptions& options);

// The segments, and for each message the range [first, last) of the segments of an assistant
// turn's body: from after its <think> to its <|im_end|>. That is what the model writes after
// a generation prompt that opens the think block. After a prompt with the effort off, which
// closes the block, the model writes the body without its first token, </think>. So a server
// can put the model's own tokens of an answer in place of the body. The range is empty for the
// other messages.
struct Qwen4Rendered {
    std::vector<Qwen4Piece> pieces;
    std::vector<std::pair<std::size_t, std::size_t>> bodies;
};
Result<Qwen4Rendered> render_qwen4_turns(std::span<const ChatMessage> messages,
                                         const Qwen4ChatOptions& options);

// The same prompt as one string.
Result<std::string> render_qwen4(std::span<const ChatMessage> messages,
                                 const Qwen4ChatOptions& options);

// One tool as the tools' block writes it: {"type": "function", "function": {...}} as Python's
// JSON, from any form that Qwen4ChatOptions::tools takes. Nothing when it is not a JSON object.
std::optional<std::string> qwen4_tool_spec(std::string_view tool);

// The tokens of the segments, each segment on its own, and a segment's ids as they are.
Result<std::vector<std::int32_t>> encode_qwen4_prompt(const BpeTokenizer& tokenizer,
                                                      std::span<const Qwen4Piece> pieces);

} // namespace macinfer::tokenizer
