// The OpenAI Responses API: the parts that know no model (design doc: Architecture;
// `macinfer serve`, ADR-090).
//
// Newer OpenAI tools, Codex among them, send POST /v1/responses instead of
// /v1/chat/completions. The request has the same conversation in another shape: a list of
// input items instead of messages. parse_responses_request() reads it into the ChatRequest of
// server/openai.hpp, so each model maps it with the code of its Chat Completions route. The
// items:
//   message               system, developer, user or assistant text (input_text, output_text
//                         or text parts); image, file and audio parts get 400
//   reasoning             the reasoning of an earlier answer. This server gives its reasoning
//                         back in encrypted_content, with a "macinfer:" prefix, so a client
//                         that keeps that field sends the model's own text back.
//   function_call         a call of an earlier answer, with the call_id that this server wrote
//   function_call_output  the result of one call. An image, file or audio part becomes a
//                         short note, so a tool such as Codex's view_image does not break
//                         the conversation.
//   additional_tools      tools that Codex declares in the history: they join the tools
//   configuration_update  ignored: the request's own reasoning field sets the effort
// compaction, context_compaction and compaction_trigger get 400: this server cannot compact a
// conversation, and Codex compacts with a normal turn for a provider other than OpenAI's.
// Reasoning, assistant messages and calls in a row are one assistant turn. `instructions`
// becomes a system message before the input. Function tools and the function tools of a
// namespace become the request's tools. A namespace's tool keeps its own name, unless another
// tool has that name: then the model sees it as "<namespace>__<name>". A call of a namespace's
// tool goes back to the client with its own name and its namespace. The web_search tool is
// left out, because this server cannot search the web. Other tool types get 400.
//
// The server keeps no responses: store is ignored, and previous_response_id, conversation and
// background get 400. The client sends the whole conversation each time, as Codex does with
// store: false.
//
// ResponseStream writes the answer. With stream: true it writes the Server-Sent Events of the
// API: response.created and response.in_progress, then each output item with its added, delta
// and done events (a reasoning item, a message item, one function_call item per call), and
// response.completed, or response.incomplete when the answer reached max_output_tokens. With
// stream: false it gives the one response object.
#pragma once

#include <cstdint>
#include <expected>
#include <map>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>

#include "server/anthropic.hpp"
#include "server/openai.hpp"
#include "tokenizer/chat_format.hpp"

namespace macinfer::server {

// A tool of a namespace: the namespace and the tool's own name in it.
struct ToolOrigin {
    std::string space;
    std::string name;
};

struct ResponsesRequest {
    // The conversation and the settings, as a Chat Completions request gives them. Each model
    // maps it to its prompt with chat_messages_request().
    ChatRequest chat;
    // Each tool that came in a namespace, by the name that the model sees.
    std::map<std::string, ToolOrigin, std::less<>> origins;
    // include has "reasoning.encrypted_content": the reasoning item carries the reasoning in
    // encrypted_content, so the client sends it back.
    bool encrypted_reasoning = false;
    // The settings that every response object repeats: tool_choice, parallel_tool_calls,
    // max_output_tokens, temperature, top_p and reasoning.
    nlohmann::ordered_json echo = nlohmann::ordered_json::object();
};

std::expected<ResponsesRequest, ApiError> parse_responses_request(std::string_view body);

// The prefix of the reasoning in encrypted_content. A reasoning item without it, for example
// one of OpenAI's servers, gives no reasoning to the prompt.
inline constexpr std::string_view kReasoningPrefix = "macinfer:";

// The events of one answer as SSE text. Each call returns the text to send. It also keeps the
// answer, so response() gives the whole object for a request with stream: false.
class ResponseStream {
public:
    // `message_id` is the engine's "msg_<digits>". The response's id is "resp_<digits>".
    // `created` is the request's time in Unix seconds.
    ResponseStream(std::string message_id, std::string model, std::int64_t created,
                   const ResponsesRequest& request);

    // response.created and response.in_progress. input_tokens are the prompt tokens that the
    // model reads, and cached_tokens the ones that it reuses: usage counts both as
    // input_tokens.
    std::string start(std::int64_t input_tokens, std::int64_t cached_tokens);
    std::string reasoning(std::string_view text);
    std::string answer(std::string_view text);
    // One function_call item for each call.
    std::string tool_calls(std::span<const tokenizer::ToolCall> calls);
    // The end of the open item, then response.completed or response.incomplete.
    std::string finish(std::string_view stop_reason, std::int64_t output_tokens);
    // An error after the stream started: response.failed. Codex retries a failed response
    // unless its code says not to, so a cancelled request (499) gets invalid_prompt, which
    // Codex shows without a retry, and an overload (529) gets server_is_overloaded.
    std::string error(const ApiError& error);
    // While the job waits or the model reads: response.in_progress again. Codex counts only
    // events, not comment lines, against its idle timeout.
    std::string keepalive();

    const std::string& id() const { return id_; }
    // The whole response object, for stream: false.
    nlohmann::ordered_json response() const { return object(status_); }

private:
    enum class Item { None, Reasoning, Message };

    std::string event(std::string_view type, nlohmann::ordered_json fields);
    // response.created and response.in_progress, once.
    std::string begin();
    std::string open(Item item);
    std::string close();
    nlohmann::ordered_json object(std::string_view status) const;

    std::string message_id_;
    std::string digits_; // of the message id
    std::string id_;
    std::string model_;
    std::int64_t created_;
    std::map<std::string, ToolOrigin, std::less<>> origins_;
    bool encrypted_reasoning_;
    nlohmann::ordered_json echo_;

    std::int64_t sequence_ = 0;
    bool begun_ = false;
    Item open_ = Item::None;
    std::string open_id_;
    std::string open_text_;
    std::size_t calls_ = 0;
    nlohmann::ordered_json output_ = nlohmann::ordered_json::array();

    std::string status_ = "in_progress";
    nlohmann::ordered_json error_ = nullptr;
    std::int64_t prompt_tokens_ = 0;
    std::int64_t cached_tokens_ = 0;
    std::int64_t output_tokens_ = 0;
};

} // namespace macinfer::server
