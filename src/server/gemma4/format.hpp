// The Gemma 4 family for the shared server of `macinfer serve` (design doc: Architecture;
// ADR-095, ADR-101).
//
// Maps Anthropic Messages, OpenAI Chat Completions, and OpenAI Responses requests to Gemma 4's
// chat format (tokenizer/gemma4_chat.hpp) and streaming output parser
// (tokenizer/gemma4_parser.hpp). Thinking defaults to off and is toggled by `thinking` or
// OpenAI `reasoning_effort`.
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "server/shared/format.hpp"
#include "tokenizer/gemma4_chat.hpp"

namespace macinfer::server::gemma4 {

struct Gemma4Effort {
    std::string effort = "high";
    bool thinking = false;
};

std::expected<Gemma4Effort, ApiError> gemma4_effort(const shared::MessagesRequest& request);

std::shared_ptr<const shared::ChatFormat> gemma4_format();

// Tokens that open a forced call of function `name`: "<|tool_call>call:<name>{".
Result<std::vector<std::int32_t>> gemma4_call_opening(const tokenizer::BpeTokenizer& tokenizer,
                                                      std::string_view name);

} // namespace macinfer::server::gemma4
