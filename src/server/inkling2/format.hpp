// The Inkling-2-Mini family for the shared server of `macinfer serve`: its chat format and its
// output parser (design doc: Architecture; `macinfer serve`, milestone 10).
//
// Effort. Inkling-2-Mini reasons at every effort (ADR-070): none, minimal, low, medium, high,
// xhigh and max (inkling2_chat.hpp). The Anthropic API names low, medium, high and max in
// output_config.effort, and each one becomes the effort of the same name. A client may also
// name Inkling's own efforts. A request whose thinking is disabled gets none. The default is
// high, as the catalog says (ADR-062).
//
// Chat Completions (ADR-089). reasoning_effort names one of Inkling's efforts, and
// thinking.type disabled, as in the DeepSeek API, gives none. System and developer messages
// stay in their places, user and tool messages in a row become one user turn of text blocks
// and tool results, and an earlier answer brings its reasoning_content, content and tool_calls,
// whose arguments must be a JSON object, as the template writes them.
//
// The prompt. The server's own answers go back in place of the client's copies: a body of
// render_inkling2_turns() becomes the model's own tokens of that answer
// (server/shared/answers.hpp). Inkling's prompt has no generation prompt, so the model writes
// its whole turn, from its first <|message_model|> to the end token. The effort is a system
// message of its own, so an answer's tokens fit the request at any effort. The base is the
// prompt before the role token of the first message that is not a system message: the tools,
// the system prompt and the effort.
//
// tool_choice. With a named function, the model writes its reasoning message first. Where it
// then picks the content token of another message, the parser writes the call's name,
// <|content_invoke_tool_json|> and {"name":"NAME","args": in its place, after the role token
// that the model wrote, and the model writes the arguments. A turn that would end without a
// call gets the role token too. With none, the answer ends at <|content_invoke_tool_json|>,
// which starts every call.
//
// The answer. The parser is Inkling2Parser. An answer's kept body is the model's whole turn. A
// turn that stopped early gets the tokens that close it in the template's form.
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "server/shared/format.hpp"

namespace macinfer::server::inkling2 {

// The Inkling effort of a request, or the error for the client.
std::expected<std::string, ApiError> inkling2_effort(const shared::MessagesRequest& request);

std::shared_ptr<const shared::ChatFormat> inkling2_format();

// The tokens of a call of the function `name` after its role token: the name,
// <|content_invoke_tool_json|>, and {"name":"NAME","args": in the template's JSON.
Result<std::vector<std::int32_t>> inkling2_call_opening(const tokenizer::BpeTokenizer& tokenizer,
                                                        std::string_view name);

} // namespace macinfer::server::inkling2
