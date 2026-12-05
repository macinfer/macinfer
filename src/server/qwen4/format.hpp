// The Qwen 4 family for the shared server of `macinfer serve`: its chat format and its output
// parser (design doc: Architecture; `macinfer serve`, milestone 11).
//
// Effort. Qwen 4 reasons at the efforts xhigh, high, low and off (qwen4_chat.hpp). The
// Anthropic API names low, medium, high and max in output_config.effort: low stays low, medium
// and high become high, and max becomes xhigh. A client may also name Qwen's own efforts. A
// request whose thinking is disabled gets off. The default is high, the release's default.
//
// The prompt. The server's own answers go back in place of the client's copies: a body of
// render_qwen4_turns() becomes the model's own tokens of that answer (server/shared/answers.hpp).
// The base is the prompt before the first turn that is not a system turn: the effort's system
// turn with the tools, and the client's system prompt.
//
// The answer. The parser is Qwen4Parser. An answer's kept body runs from after <think> to
// <|im_end|>, as render_qwen4_turns() marks it. With the effort off, the generation prompt
// closed the think block already, so the body gets </think> first. A turn that stopped early
// gets the tokens that close it, and a last <|endoftext|> becomes <|im_end|>.
#pragma once

#include <expected>
#include <memory>
#include <string>

#include "server/shared/format.hpp"

namespace macinfer::server::qwen4 {

// The Qwen 4 effort of a request, or the error for the client.
std::expected<std::string, ApiError> qwen4_effort(const shared::MessagesRequest& request);

std::shared_ptr<const shared::ChatFormat> qwen4_format();

} // namespace macinfer::server::qwen4
