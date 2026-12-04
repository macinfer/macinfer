// The OpenAI Chat Completions API for Inkling-2-Mini: a request in (design doc: Architecture;
// `macinfer serve`, milestone 10, ADR-089).
//
// chat_messages_request() maps a ChatRequest (server/openai.hpp) to the MessagesRequest that
// the Messages API of this server also makes, so both APIs share the prompt tokens, the answer
// memory and the engine:
//   system, developer  a system message in its place, as the template writes one (ADR-083)
//   tools              Inkling2ChatOptions::tools, as functions with a name, description and
//                      parameters
//   user, tool         a user turn of text blocks and tool results; each renders as a user or
//                      tool message of its own
//   assistant          an earlier answer: reasoning_content, content and tool_calls. The
//                      arguments must be a JSON object, as the template writes them.
// The effort: reasoning_effort names one of Inkling's efforts (none, minimal, low, medium,
// high, xhigh or max). thinking.type disabled, as in the DeepSeek API, gives none. Without
// both, the effort is high, as the catalog says (ADR-062).
//
// An OpenAI client often sends an answer back without its reasoning_content. The request then
// asks prompt_tokens() to find the model's own tokens of that answer by its text and calls,
// after the same prompt tokens (answers.hpp), so the second turn still reads only its new part.
//
// The server of DeepSeek-V4 (server/chat_completions.hpp) maps the same API to its own format.
// This copy keeps the two models apart.
#pragma once

#include <cstdint>
#include <expected>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "server/inkling2/request.hpp"
#include "server/openai.hpp"
#include "tokenizer/bpe.hpp"

namespace macinfer::server::inkling2 {

std::expected<MessagesRequest, ApiError> chat_messages_request(const ChatRequest& chat);

// The tokens of a call of the function `name` after its role token: the name,
// <|content_invoke_tool_json|>, and {"name":"NAME","args": in the template's JSON. With
// tool_choice naming a function, the engine writes them where the model starts its first
// message after the reasoning, and the model writes the arguments.
Result<std::vector<std::int32_t>> forced_call_tokens(const tokenizer::BpeTokenizer& tokenizer,
                                                     std::string_view name);

} // namespace macinfer::server::inkling2
