// The chat format of Inkling-2-Mini (design doc: Repository layout, tokenizer/, milestone 10).
//
// The model card ships the format as a Jinja template, chat_template.jinja. Each message is a
// role token, a content token, the text and <|end_message|>:
//     <|message_user|><|content_text|>Hello<|end_message|>
// An assistant turn holds up to two messages, its thinking and its answer, and then the end
// token <|content_model_end_sampling|>:
//     <|message_model|><|content_thinking|>The user greets me.<|end_message|>
//     <|message_model|><|content_text|>Hi!<|end_message|><|content_model_end_sampling|>
// A system message with the thinking effort, "Thinking effort level: 0.9", comes right
// before the first message that is not a system message. If there is no such message, it
// comes last. The prompt has no generation prompt: the model writes its own <|message_model|>.
//
// Tools (milestone 10, `serve`). The tools come first, in one system message with their
// specs as JSON. A call is a message of the model with the tool's name and a JSON object of
// the name and the arguments. A tool's result is a tool message with the tool's name:
//     <|message_system|>tool_declare<|content_xml|>[{"description":...}]<|end_message|>
//     <|message_model|>get_time<|content_invoke_tool_json|>{"name":"get_time","args":{}}
//     <|end_message|><|content_model_end_sampling|>
//     <|message_tool|>get_time<|content_text|>12:00<|end_message|>
// The template writes this JSON with Python's json.dumps, with no spaces. It sorts every key
// of a tool's spec, and only the top-level keys of a call's arguments.
//
// This file renders system, user, assistant and tool messages. Images and named messages are
// not implemented. The tests compare the output with transformers' apply_chat_template,
// character for character and token for token.
//
// Safe tokens: the template returns one string, and a tokenizer turns the text of every added
// token in it into that token, also inside a user's text. So a pasted file that holds
// "<|message_user|>" starts a fake turn there. The pieces of render_inkling2_pieces() mark the
// added tokens that the template wrote, and encode_inkling2_prompt() makes tokens only of
// those. The DeepSeek-V4 format has the same idea in deepseek_chat.hpp. Inkling keeps its
// own copy, so that the two formats stay apart.
#pragma once

#include <cstddef>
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

// Inkling-2-Mini's added tokens that the format uses. They come from tokenizer.json.
inline constexpr std::string_view kInkling2User = "<|message_user|>";
inline constexpr std::string_view kInkling2Model = "<|message_model|>";
inline constexpr std::string_view kInkling2System = "<|message_system|>";
inline constexpr std::string_view kInkling2Text = "<|content_text|>";
inline constexpr std::string_view kInkling2Thinking = "<|content_thinking|>";
inline constexpr std::string_view kInkling2EndMessage = "<|end_message|>";
// The end of an assistant turn, eos_token_id in generation_config.json.
inline constexpr std::string_view kInkling2EndTurn = "<|content_model_end_sampling|>";
// Tools: a tool's result, a call, and the content token of the tools' specs.
inline constexpr std::string_view kInkling2Tool = "<|message_tool|>";
inline constexpr std::string_view kInkling2ToolJson = "<|content_invoke_tool_json|>";
inline constexpr std::string_view kInkling2Xml = "<|content_xml|>";

struct Inkling2ChatOptions {
    // A name (none, minimal, low, medium, high, xhigh or max) or a number from 0 to 0.99. The
    // template's default is 0.9, the value of "high".
    std::string reasoning_effort = "high";
    // The tools, each a JSON object: {"type": "function", "function": {...}} as OpenAI sends
    // it, or the function alone, with its name, description and parameters.
    std::vector<std::string> tools{};
};

// A part of a rendered prompt. `special` marks an added token that the template wrote. All
// other pieces are text. That includes a client's text that holds the characters of an
// added token.
struct Inkling2Piece {
    std::string text;
    bool special = false;
    // Tokens to use as they are instead of encoding `text`, for example the model's own
    // tokens of an earlier answer. Like a special piece, they end a run of text.
    std::vector<std::int32_t> ids{};
};

// The pieces of a prompt, and for each message the range [first, last) of the pieces of an
// assistant turn's body: its messages and the end token. That is exactly what the model
// writes for the turn, because the prompt has no generation prompt. So a server can put the
// model's own tokens of an answer in place of the body. The range is empty for the other
// messages.
struct Inkling2Rendered {
    std::vector<Inkling2Piece> pieces;
    std::vector<std::pair<std::size_t, std::size_t>> bodies;
};
Result<Inkling2Rendered> render_inkling2_turns(std::span<const ChatMessage> messages,
                                               const Inkling2ChatOptions& options);

// The prompt for the messages, in pieces. A message's `thinking` is the reasoning of an
// assistant turn, and its `tool_calls` come after its text. A user message with `blocks`
// renders each block as a message of its own: a text as a user message, and a tool result as
// a tool message with the name of the call that has its id. A developer message, an
// unsupported block, a message's own `tools` and a call whose arguments are not a JSON object
// are errors.
Result<std::vector<Inkling2Piece>> render_inkling2_pieces(std::span<const ChatMessage> messages,
                                                          const Inkling2ChatOptions& options);

// The same prompt as one string: the text that apply_chat_template returns.
Result<std::string> render_inkling2(std::span<const ChatMessage> messages,
                                    const Inkling2ChatOptions& options);

// The tokens of the pieces. Each special piece becomes its added token, and a piece with ids
// gives its ids. The tokenizer encodes each run of text between them as one string without
// added tokens. So its BPE pieces are the same as in the whole prompt.
Result<std::vector<std::int32_t>> encode_inkling2_prompt(const BpeTokenizer& tokenizer,
                                                         std::span<const Inkling2Piece> pieces);

// One tool's spec as the tools' message writes it: {description, name, parameters, type},
// with every key sorted and the separators "," and ":". `tool` is a JSON object, as in
// Inkling2ChatOptions::tools. A server writes it where a tool result refers to a deferred tool.
Result<std::string> inkling2_tool_spec(std::string_view tool);

// The effort as the prompt writes it: "0" for none or 0, else the number as Python writes a
// float, for example "0.9". Nothing for an unknown name or a number outside 0 to 0.99.
std::optional<std::string> inkling2_effort_text(std::string_view effort);

} // namespace macinfer::tokenizer
