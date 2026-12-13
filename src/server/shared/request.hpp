// The Anthropic Messages API for the shared server: a request in (design doc: Architecture;
// `macinfer serve`).
//
// A client such as Claude Code or DeepSeek Harness sends POST /v1/messages with a JSON body: a
// system text, the whole conversation as messages of content blocks, the tools, and the
// sampling settings. parse_messages_request() turns it into ChatMessages that know no model:
//   system            a system message
//   tools             each tool's function as JSON: name, description and parameters
//   text block        user text, or assistant answer text
//   thinking block    the assistant's reasoning
//   tool_use block    a call: its input object becomes the JSON arguments
//   tool_result block a tool result block of a user message, as one text
// An image or another block becomes the user text "[Unsupported type]", as DeepSeek-V4's
// server writes it. Fields that this server does not use (metadata, cache_control, top_k,
// and the extra fields of some clients) are accepted and ignored. tool_choice works as on the
// OpenAI routes: none, a named tool, and "any" with one tool, which fx's safety reviewer sends
// (ADR-099).
//
// Claude Code. Its billing line at the start of the system prompt stays out of the prompt
// (ADR-085). A system message keeps its place in the conversation (ADR-083). A tool that the
// client marks for later (defer_loading) shows its spec where a tool result refers to it, as
// the format writes the spec (ADR-084). For most formats it then also joins the tools
// (ChatFormat::referenced_tools_join).
//
// The effort and the thinking mode stay as the client sent them: each format maps them to its
// own settings and refuses what its model does not have (format.hpp).
//
// One parser for every family: DeepSeek-V4, Inkling-2-Mini and Qwen 4 (ADR-093).
#pragma once

#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "server/anthropic.hpp"
#include "server/openai.hpp"
#include "tokenizer/chat_format.hpp"

namespace macinfer::server::shared {

class ChatFormat;

struct MessagesRequest {
    std::string model;
    std::vector<tokenizer::ChatMessage> messages; // the system message first, if any
    // Each tool's function as compact JSON: name, description and parameters.
    std::vector<std::string> tools;
    std::optional<std::string> effort; // output_config.effort, as the client sent it
    // thinking.type: true for "enabled" or "adaptive", false for "disabled"; nothing without it.
    std::optional<bool> thinking;
    int max_tokens = 0;
    std::optional<double> temperature;
    std::optional<double> top_p;
    std::vector<std::string> stop_sequences;
    bool stream = false;
    // For each message, the key of the answer that this server wrote, if the client sent back
    // one of its own answers (server::answer_key()). Empty for the other messages.
    std::vector<std::string> answer_keys;
    // Chat Completions (ADR-089): an OpenAI client often sends an answer back without its
    // reasoning. prompt_tokens() then also finds the server's answer by its text and calls,
    // where the prompt before it is the prompt that the model answered.
    bool find_answers_by_text = false;
    // The tool_choice of each API (ADR-089, ADR-099). The format's parser writes the opening
    // of a named function's call (OutputParser::instead_of).
    ToolChoice tool_choice;
};

// `format` writes the spec of a tool that a tool result refers to.
std::expected<MessagesRequest, ApiError> parse_messages_request(std::string_view body,
                                                                const ChatFormat& format);

} // namespace macinfer::server::shared
