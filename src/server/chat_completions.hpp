// The OpenAI Chat Completions API for DeepSeek-V4: a request in (design doc: Architecture;
// `macinfer serve`, ADR-089).
//
// chat_messages_request() maps a ChatRequest (server/openai.hpp) to the MessagesRequest that
// the Messages API of this server also makes, so both APIs share the prompt tokens, the answer
// memory and the engine:
//   system, developer  their texts join the system prompt in order, with blank lines, as
//                      system messages of the Messages API do (ADR-083)
//   tools              one line of Python's JSON each, in the "## Tools" section
//   user, tool         a user turn: text blocks and tool results, which merge as
//                      merge_tool_messages() of encoding_dsv4.py merges them
//   assistant          an earlier answer: reasoning_content, content and tool_calls
// The effort: reasoning_effort none turns thinking off. minimal and low give low, medium and
// high give high, and xhigh and max give max. thinking.type enabled or disabled, as in the
// DeepSeek API, turns thinking on or off. Without both, the model does not think, as the
// catalog says (ADR-062).
//
// An OpenAI client often sends an answer back without its reasoning_content. The request then
// asks prompt_tokens() to find the model's own tokens of that answer by its text and calls,
// after the same prompt tokens (answers.hpp), so the second turn still reads only its new part.
#pragma once

#include <cstdint>
#include <expected>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "server/anthropic.hpp"
#include "server/openai.hpp"
#include "tokenizer/bpe.hpp"

namespace macinfer::server {

std::expected<MessagesRequest, ApiError> chat_messages_request(const ChatRequest& chat);

// The tokens that open a call of the function `name`: the start of a DSML block and its first
// invoke. With tool_choice naming a function, the engine writes them where the answer starts,
// after the reasoning, and the model writes the arguments.
Result<std::vector<std::int32_t>> forced_call_tokens(const tokenizer::BpeTokenizer& tokenizer,
                                                     std::string_view name);

} // namespace macinfer::server
