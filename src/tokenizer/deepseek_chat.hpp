// The chat format of DeepSeek-V4 (design doc: Repository layout, tokenizer/).
//
// DeepSeek ships its format as Python code, encode_messages() in encoding/encoding_dsv4.py of
// the model folder, not as a Jinja template. A conversation is one string, and added tokens
// mark the turns:
//     <｜begin▁of▁sentence｜>{system}<｜User｜>{question}<｜Assistant｜></think>{answer}
//     <｜end▁of▁sentence｜><｜User｜>{next question}<｜Assistant｜></think>
// The format has two modes:
//   chat      Each assistant turn starts with </think>: the reasoning block closes at once,
//             and the model writes the answer.
//   thinking  The last assistant turn starts with <think>. The model writes its reasoning,
//             then </think>, then the answer. In thinking mode, a reasoning effort of high or
//             max puts a fixed instruction before everything else.
// By default, the assistant turns before the last user message lose their reasoning
// (drop_thinking). Without that, every turn keeps it, and a conversation only grows at its
// end. A chat that keeps the model's state between turns needs this: it then feeds only the
// tokens of each new turn.
//
// Tools: a system message can carry tool schemas. They follow its text as a "## Tools"
// section with one JSON line per tool. An assistant turn calls tools in a DSML block after its
// answer:
//     \n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n
//     <｜DSML｜parameter name="city" string="true">Rome</｜DSML｜parameter>\n
//     </｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>
// A string argument goes in as it is, and any other argument as JSON. The results come back
// in the next user turn as <tool_result>...</tool_result> blocks, in the order of the calls.
// When any message has tools, every turn keeps its reasoning, as encode_messages() decides.
//
// This file implements system, user and assistant messages, tools, tool calls and tool
// results. Tasks such as <｜action｜>, the developer role and <｜latest_reminder｜> are not
// implemented. The tests compare the output with encode_messages(), character for character.
//
// Safe tokens: encode_messages() returns one string, and a tokenizer turns the text of every
// added token in it into that token, also inside a user's text or a tool result. So a file
// that holds "<｜User｜>" would start a fake turn. The pieces of render_deepseek_v4_pieces()
// mark which added tokens the template wrote, and encode_prompt() makes tokens only of those.
// For text without added tokens, the tokens are the same as the reference's.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/error.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"

namespace macinfer::tokenizer {

// DeepSeek-V4's added tokens that the format uses. They come from tokenizer.json.
inline constexpr std::string_view kDeepseekBos = "<｜begin▁of▁sentence｜>";
inline constexpr std::string_view kDeepseekEos = "<｜end▁of▁sentence｜>";
inline constexpr std::string_view kDeepseekUser = "<｜User｜>";
inline constexpr std::string_view kDeepseekAssistant = "<｜Assistant｜>";
inline constexpr std::string_view kDeepseekThinkStart = "<think>";
inline constexpr std::string_view kDeepseekThinkEnd = "</think>";
// The marker of DSML, the markup of tool calls. It is an added token that is not special, so
// "<｜DSML｜invoke" is the text "<", this token and the text "invoke".
inline constexpr std::string_view kDeepseekDsml = "｜DSML｜";

struct DeepseekChatOptions {
    // Thinking mode. Off is chat mode.
    bool thinking = false;
    // "low", "high" or "max". Only thinking mode uses it, and "low" adds nothing.
    std::string reasoning_effort = "low";
    // Drop the reasoning of the assistant turns before the last user message, as
    // encode_messages() does by default.
    bool drop_thinking = true;
};

// A part of a rendered prompt. `special` marks an added token that the template wrote, such
// as <｜User｜> or ｜DSML｜. All other pieces are text, also when a client's text contains the
// characters of an added token.
struct PromptPiece {
    std::string text;
    bool special = false;
    // Tokens to use as they are instead of encoding `text`, for example the model's own
    // tokens of an earlier answer. Like a special piece, they end a run of text.
    std::vector<std::int32_t> ids{};
};

// The pieces of a prompt, and for each message the range [first, last) of the pieces of an
// assistant turn's body: its reasoning, </think>, answer, tool calls and end token. That is
// exactly what the model writes after the turn's opening tokens, so a server can put the
// model's own tokens of an answer there. The range is empty for other messages, and for a
// turn whose body does not start right after an added token.
struct RenderedPrompt {
    std::vector<PromptPiece> pieces;
    std::vector<std::pair<std::size_t, std::size_t>> bodies;
};
Result<RenderedPrompt> render_deepseek_v4_turns(std::span<const ChatMessage> messages,
                                                const DeepseekChatOptions& options);

// The prompt for the messages, in pieces. When the last message is from the user, the prompt
// ends with <｜Assistant｜> and <think> or </think>, so the model writes the next turn. A
// message's `thinking` is its reasoning. A developer message is an error.
Result<std::vector<PromptPiece>> render_deepseek_v4_pieces(std::span<const ChatMessage> messages,
                                                           const DeepseekChatOptions& options);

// The same prompt as one string: the text that encode_messages() returns.
Result<std::string> render_deepseek_v4(std::span<const ChatMessage> messages,
                                       const DeepseekChatOptions& options);

// The tokens of the pieces. Each special piece becomes its added token, and a piece with ids
// gives its ids. Each run of text between them is encoded as one string without added tokens,
// so its BPE pieces are the same as in the whole prompt.
Result<std::vector<std::int32_t>> encode_prompt(const BpeTokenizer& tokenizer,
                                                std::span<const PromptPiece> pieces);

// True for "low", "high" and "max".
bool is_deepseek_effort(std::string_view effort);

} // namespace macinfer::tokenizer
