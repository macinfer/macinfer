// The GLM-5.3-Flash family for the shared server of `macinfer serve` (design doc: Architecture;
// issue #26 Stage 5).
//
// Maps Anthropic Messages and OpenAI Chat Completions requests to GLM-5.3-Flash's chat format
// (tokenizer/glm5_next_chat.hpp) and streaming output parser (tokenizer/glm5_next_parser.hpp).
// Supported efforts: low, high, max (default max; medium maps to high). Thinking defaults to on
// and can be disabled with thinking.type == "disabled" or reasoning_effort == "none".
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "server/shared/format.hpp"
#include "tokenizer/glm5_next_chat.hpp"

namespace macinfer::server::glm5_next {

struct Glm5NextEffort {
    std::string effort = "max";
    bool thinking = true;
};

std::expected<Glm5NextEffort, ApiError> glm5_next_effort(const shared::MessagesRequest& request);

std::shared_ptr<const shared::ChatFormat> glm5_next_format();

// Tokens that open a forced call of function `name`: "<tool_call>" followed by `name`.
Result<std::vector<std::int32_t>> glm5_next_call_opening(const tokenizer::BpeTokenizer& tokenizer,
                                                         std::string_view name);

} // namespace macinfer::server::glm5_next
