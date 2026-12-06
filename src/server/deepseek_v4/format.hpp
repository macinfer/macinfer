// The DeepSeek-V4 family for the shared server of `macinfer serve`: its chat format and its
// output parser (design doc: Architecture; `macinfer serve`).
//
// Thinking and effort. DeepSeek-V4 answers in chat mode or in thinking mode (deepseek_chat.hpp).
// Chat mode is the default. thinking.type enabled or adaptive asks for thinking mode, and
// disabled for chat mode. output_config.effort low, high or max sets the effort of thinking
// mode, and medium becomes high.
//
// Chat Completions (ADR-089). thinking.type works as above. reasoning_effort none asks for chat
// mode. Another effort asks for thinking mode, unless thinking.type says disabled: minimal and
// low become low, medium and high become high, and xhigh and max become max. An earlier answer
// brings its reasoning_content, content and tool_calls. Arguments that are not JSON stay text:
// the format writes them as one parameter, as encoding_dsv4.py does.
//
// The prompt. The format has one system prompt, at the start: render_message() of
// encoding_dsv4.py writes no <｜Assistant｜> after a user turn that a system message follows. So
// the text of each system message joins the system prompt, in order, with a blank line
// between. Claude Code sends the same system messages in every request, so the prompt still
// grows only at its end. Each tool is one line of Python's JSON on the system prompt: the
// function form with name, description and parameters on the Messages API, the whole tool on
// the Chat Completions API. A call's arguments are Python's JSON of their value. Every turn
// keeps its reasoning (ADR-061), so a conversation only grows at its end and the server reads
// only the new part of each request.
//
// The server's own answers go back in place of the client's copies: a body of
// render_deepseek_v4_turns() becomes the model's own tokens of that answer
// (server/shared/answers.hpp). The template writes a thinking answer and a chat answer in other
// ways, so an answer's tokens fit only a request of the same mode: the answer's keys carry the
// mode (OutputParser::answer_tag). The base is the prompt before the first <｜User｜>: the
// system prompt and the tools.
//
// tool_choice. With a named function, the parser writes the opening of its DSML call in place
// of the first token that the model samples after its reasoning, at once in chat mode, and the
// model writes the parameters. With none, the answer ends where the DSML block starts.
//
// The answer. The parser is DeepseekParser, which reads DSML blocks as tool calls. A turn that
// stopped early gets the </think> of open reasoning and the end token, which the format writes.
//
// Only the decode steps use the cache bonus of cache-aware routing (ADR-057). That is the
// runner's part, so this file does not see it.
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "server/shared/format.hpp"
#include "tokenizer/deepseek_chat.hpp"

namespace macinfer::server::deepseek_v4 {

// The thinking mode and the effort of a request, or the error for the client.
std::expected<tokenizer::DeepseekChatOptions, ApiError>
deepseek_options(const shared::MessagesRequest& request);

// The messages as the format writes them: one system message first, with the text of every
// system message and a line for each tool, then the other messages in order, with user turns
// in a row joined. Each call's arguments are Python's JSON. The answer keys follow the
// messages.
struct DeepseekConversation {
    std::vector<tokenizer::ChatMessage> messages;
    std::vector<std::string> answer_keys;
};
DeepseekConversation deepseek_conversation(const shared::MessagesRequest& request);

std::shared_ptr<const shared::ChatFormat> deepseek_format();

// The tokens that open a DSML call of the function `name`, as render_tool_calls() of
// deepseek_chat.cpp writes a call.
Result<std::vector<std::int32_t>> deepseek_call_opening(const tokenizer::BpeTokenizer& tokenizer,
                                                        std::string_view name);

} // namespace macinfer::server::deepseek_v4
