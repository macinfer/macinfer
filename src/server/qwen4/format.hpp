// The Qwen 4 family for the shared server of `macinfer serve`: its chat format and its output
// parser (design doc: Architecture; `macinfer serve`, milestone 11).
//
// Effort. Qwen 4 reasons at the efforts xhigh, high, low and off (qwen4_chat.hpp). The
// Anthropic API names low, medium, high and max in output_config.effort: low stays low, medium
// and high become high, and max becomes xhigh. A client may also name Qwen's own efforts. A
// request whose thinking is disabled gets off. The default is high, the release's default.
//
// Chat Completions (ADR-089). reasoning_effort none is off, minimal is low, and low, medium,
// high, xhigh and max map as above. System and developer messages stay in their places, user
// and tool messages in a row become one user turn of text blocks and tool results, and an
// earlier answer brings its reasoning_content, content and tool_calls, whose arguments must be
// a JSON object, as the template writes them.
//
// The prompt. The server's own answers go back in place of the client's copies: a body of
// render_qwen4_turns() becomes the model's own tokens of that answer (server/shared/answers.hpp).
// For Chat Completions, an answer without its reasoning still finds its tokens by its text and
// calls after the same prompt tokens. The base is the prompt before the first turn that is not
// a system turn: the effort's system turn with the tools, and the client's system prompt.
//
// tool_choice. With a named function, the parser writes <tool_call>, a newline and
// "<function=NAME>\n" in place of the first token that the model samples after the reasoning,
// as the template writes a call, and the model writes the parameters. With none, the answer
// ends at the model's <tool_call>, which starts every call.
//
// The answer. The parser is Qwen4Parser. An answer's kept body runs from after <think> to
// <|im_end|>, as render_qwen4_turns() marks it. With the effort off, the generation prompt
// closed the think block already, so the body gets </think> first. A turn that stopped early
// gets the tokens that close it, and a last <|endoftext|> becomes <|im_end|>.
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "server/shared/format.hpp"

namespace macinfer::server::qwen4 {

// The Qwen 4 effort of a request, or the error for the client.
std::expected<std::string, ApiError> qwen4_effort(const shared::MessagesRequest& request);

std::shared_ptr<const shared::ChatFormat> qwen4_format();

// The tokens that open a call of the function `name`: <tool_call> and a newline as control
// text, then "<function=NAME>\n".
Result<std::vector<std::int32_t>> qwen4_call_opening(const tokenizer::BpeTokenizer& tokenizer,
                                                     std::string_view name);

} // namespace macinfer::server::qwen4
