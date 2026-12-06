// The Anthropic Messages API for DeepSeek-V4: requests in, events out (design doc:
// Architecture; `macinfer serve`).
//
// A client such as DeepSeek Harness sends POST /v1/messages with a JSON body: a system text,
// the whole conversation as messages of content blocks, the tools, and the sampling settings.
// parse_messages_request() turns it into the ChatMessages that deepseek_chat.hpp renders:
//   system            the system message, with the tools on it
//   text block        user text, or assistant answer text
//   thinking block    the assistant's reasoning
//   tool_use block    a call: its input object becomes the JSON arguments
//   tool_result block a result in the user turn, as one text
// Images and other blocks become "[Unsupported type]", as DeepSeek's reference writes them.
// Fields that this server does not use (metadata, cache_control, top_k, tool_choice, and the
// extra fields of some clients) are accepted and ignored.
//
// The answer streams as Server-Sent Events. MessageStream writes them in the order that
// strict clients check: message_start with the usage first, then blocks that each open, get
// deltas and close, then message_delta with the stop reason, then message_stop. A thinking
// block ends with a signature_delta that carries the message id. A client sends the thinking
// block back in the next request, and the server finds its own tokens of that answer by the id
// (see answer_key()). Tool calls go out whole: the parser reads a DSML block only at its end.
#pragma once

#include <cstdint>
#include <expected>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer/chat_format.hpp"
#include "tokenizer/deepseek_chat.hpp"

namespace macinfer::server {

// An error as the API reports it: the HTTP status, and a type such as invalid_request_error.
struct ApiError {
    int status = 400;
    std::string type = "invalid_request_error";
    std::string message;
};
ApiError invalid_request(std::string message);
ApiError api_error(std::string message);        // 500: the engine failed
ApiError overloaded_error(std::string message); // 529: the queue is full
// {"type": "error", "error": {"type": ..., "message": ...}}
std::string error_body(const ApiError& error);

struct MessagesRequest {
    std::string model;
    std::vector<tokenizer::ChatMessage> messages; // the system message first, if any
    tokenizer::DeepseekChatOptions chat;          // thinking mode and effort
    int max_tokens = 0;
    std::optional<double> temperature;
    std::optional<double> top_p;
    std::vector<std::string> stop_sequences;
    bool stream = false;
    // For each message, the key of the answer that this server wrote, if the client sent back
    // one of its own answers (answer_key()). Empty for the other messages.
    std::vector<std::string> answer_keys;
    // Chat Completions (ADR-089): an OpenAI client often sends an answer back without its
    // reasoning. prompt_tokens() then also finds the server's answer by its text and calls,
    // where the prompt before it is the prompt that the model answered.
    bool find_answers_by_text = false;
};

std::expected<MessagesRequest, ApiError> parse_messages_request(std::string_view body);

// The key of an answer of this server: its message id, which the client sends back in the
// thinking block's signature or in the ids of its tool calls. Empty when neither holds it.
std::string answer_key(std::string_view signature, std::span<const std::string> tool_use_ids);

// A new message id, "msg_" and 24 random hex digits.
std::string new_message_id();

// The events of one answer as SSE text, in an order that strict clients accept. Each call
// returns the text to send. It also keeps the blocks, so message() gives the whole answer
// for a request with stream: false.
class MessageStream {
public:
    MessageStream(std::string id, std::string model);

    // message_start: the tokens read for this request and the tokens reused from the cache.
    std::string start(std::int64_t input_tokens, std::int64_t cache_read_tokens);
    std::string reasoning(std::string_view text);
    std::string answer(std::string_view text);
    // Each call as a whole tool_use block: its input in one input_json_delta.
    std::string tool_calls(std::span<const tokenizer::ToolCall> calls);
    // Closes the open block, then message_delta and message_stop. stop_reason is end_turn,
    // tool_use, max_tokens or stop_sequence. An answer without blocks gets an empty text
    // block, because some clients refuse an empty answer and retry.
    std::string finish(std::string_view stop_reason, std::string_view stop_sequence,
                       std::int64_t output_tokens);
    std::string error(const ApiError& error) const;

    static std::string ping();
    // An SSE comment: clients skip it, but it resets their idle timer. It is safe before
    // message_start, where some clients refuse a ping event.
    static std::string keepalive();

    // The id of the n-th tool call: "toolu_", the message id's digits, and n.
    std::string tool_id(std::size_t n) const;
    const std::string& id() const { return id_; }
    // The whole message, as the API returns it for stream: false.
    nlohmann::ordered_json message() const;

private:
    enum class Open { None, Thinking, Text };
    std::string close();
    std::string event(const nlohmann::ordered_json& data) const;

    std::string id_;
    std::string model_;
    Open open_ = Open::None;
    int index_ = -1;
    std::size_t calls_ = 0;
    nlohmann::ordered_json usage_;
    nlohmann::ordered_json content_ = nlohmann::ordered_json::array();
    std::string stop_reason_;
    std::string stop_sequence_;
};

} // namespace macinfer::server
