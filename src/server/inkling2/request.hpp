// The Anthropic Messages API for Inkling-2-Mini: a request in (design doc: Architecture;
// `macinfer serve`, milestone 10).
//
// A client such as DeepSeek Harness sends POST /v1/messages with a JSON body: a system text,
// the whole conversation as messages of content blocks, the tools, and the sampling settings.
// parse_messages_request() turns it into the ChatMessages that inkling2_chat.hpp renders:
//   system            a system message
//   tools             Inkling2ChatOptions::tools, as functions with a name, description and
//                     parameters
//   text block        user text, or assistant answer text
//   thinking block    the assistant's reasoning
//   tool_use block    a call: its input object becomes the JSON arguments
//   tool_result block a tool message, as one text
// The format has no images. An image or another block becomes the user text
// "[Unsupported type]", as DeepSeek-V4's server writes it. Fields that this server does not use
// (metadata, cache_control, top_k, tool_choice, and the extra fields of some clients) are
// accepted and ignored.
//
// Effort. Inkling-2-Mini reasons at every effort (ADR-070). output_config.effort low, medium,
// high or max becomes the effort of the same name, and the default is high. A request whose
// thinking is disabled gets the effort none.
//
// The server of DeepSeek-V4 (server/anthropic.hpp) maps the same API to its own format. This
// copy keeps the two models apart. Both use the error type, the answer keys and the event
// writer of server/anthropic.hpp, which know no model.
#pragma once

#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "server/anthropic.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/inkling2_chat.hpp"

namespace macinfer::server::inkling2 {

struct MessagesRequest {
    std::string model;
    std::vector<tokenizer::ChatMessage> messages; // the system message first, if any
    tokenizer::Inkling2ChatOptions chat;          // the effort and the tools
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
};

std::expected<MessagesRequest, ApiError> parse_messages_request(std::string_view body);

} // namespace macinfer::server::inkling2
