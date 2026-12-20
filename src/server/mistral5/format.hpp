// The Mistral 5 NemoChonk family for the shared server of `macinfer serve` (design doc:
// Architecture).
//
// Maps Anthropic Messages and OpenAI Chat Completions requests to Mistral 5's Tekken v15 chat
// format (tokenizer/mistral5_chat.hpp) and streaming output parser
// (tokenizer/mistral5_parser.hpp). Supported efforts: low, high, max (default high; medium maps
// to high). Thinking defaults to on and can be disabled with thinking.type == "disabled" or
// reasoning_effort == "none".
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "server/shared/format.hpp"
#include "tokenizer/mistral5_chat.hpp"

namespace macinfer::server::mistral5 {

struct Mistral5Effort {
    std::string effort = "high";
    bool thinking = true;
};

std::expected<Mistral5Effort, ApiError> mistral5_effort(const shared::MessagesRequest& request);

std::shared_ptr<const shared::ChatFormat> mistral5_format();

// Tokens that open a forced call of function `name`: "[TOOL_CALLS]" + name + "[ARGS]".
Result<std::vector<std::int32_t>> mistral5_call_opening(const tokenizer::BpeTokenizer& tokenizer,
                                                        std::string_view name);

} // namespace macinfer::server::mistral5
