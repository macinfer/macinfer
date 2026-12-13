// The OpenAI Chat Completions API: the parts that know no model (design doc: Architecture;
// `macinfer serve`, ADR-089).
//
// A client that speaks only the OpenAI API sends POST /v1/chat/completions with a JSON body:
// the whole conversation as messages with roles, the tools as functions, and the sampling
// settings. parse_chat_request() reads the body into a ChatRequest. Each family's format maps
// it to its own prompt with chat_request() (server/shared/format.hpp). The messages:
//   system, developer  instructions; the text of a string or of text parts
//   user               the user's text; image, audio and file parts get 400
//   assistant          an earlier answer: its text, its tool_calls with JSON-string
//                      arguments, and its reasoning_content if the client sends it back
//   tool               the result of one call, with the call's tool_call_id
// Settings that the engine cannot honor get 400 in the OpenAI error shape: n above 1,
// logprobs, a response_format other than text, audio, and the legacy functions. Fields that
// change nothing here, such as frequency_penalty, user and metadata, are accepted and ignored.
//
// CompletionStream writes the answer. With stream: true it writes Server-Sent Events of
// chat.completion.chunk objects: the role first, then reasoning_content and content deltas,
// one delta per tool call with its index, the finish_reason, an optional usage chunk, and
// "data: [DONE]". With stream: false it gives one chat.completion object. The reasoning goes
// in reasoning_content, as the DeepSeek API writes it.
#pragma once

#include <cstdint>
#include <expected>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "server/anthropic.hpp"
#include "tokenizer/chat_format.hpp"

namespace macinfer::server {

// One message of a Chat Completions request, before a model maps it to its format.
struct ChatTurn {
    enum class Role { System, Developer, User, Assistant, Tool };
    Role role = Role::User;
    // The text, or the text parts joined by blank lines.
    std::string text;
    // An assistant turn: its reasoning_content (or reasoning), when the client sends it back.
    // Most OpenAI clients leave it out.
    std::optional<std::string> reasoning;
    // An assistant turn: its calls, each with the client's id and the arguments as the JSON
    // text that the client sent.
    std::vector<tokenizer::ToolCall> tool_calls;
    std::string tool_call_id; // a tool message: the call that it answers
};

struct ToolChoice {
    // Auto: the model decides. None: the model writes no call. Function: the model calls the
    // function `name`.
    enum class Mode { Auto, None, Function };
    Mode mode = Mode::Auto;
    std::string name;
    // The client sent "required" (on the Messages API, {"type": "any"}) for a request with one
    // function tool. The mode is then Function, with the name of that tool (ADR-099). A
    // response repeats "required", as the client wrote it.
    bool required = false;
};

// tool_choice "required": the model must call a tool. With exactly one function tool, that is
// the call of that one function, and every format forces it as it forces a named function
// (ADR-099). With no tool or with several tools, nothing: the call of Inkling-2-Mini starts
// with the free text of the function's name, so no format can force "some call" for every
// model (ADR-089).
std::optional<ToolChoice> required_tool_choice(std::span<const std::string> tool_names);

struct ChatRequest {
    std::string model;
    std::vector<ChatTurn> messages;
    // Each function tool as {"name", "description", "parameters"}, in that order, with the
    // keys that the client sent.
    std::vector<nlohmann::ordered_json> tools;
    ToolChoice tool_choice;
    // max_completion_tokens, else max_tokens. Nothing: the answer can run to the end of the
    // context.
    std::optional<int> max_tokens;
    std::optional<double> temperature;
    std::optional<double> top_p;
    std::optional<std::uint64_t> seed;
    std::vector<std::string> stop;
    bool stream = false;
    bool include_usage = false; // stream_options.include_usage
    // reasoning_effort as the client wrote it. Each model checks it against its efforts.
    std::optional<std::string> reasoning_effort;
    // thinking.type of the DeepSeek API: enabled or adaptive is true, disabled is false.
    std::optional<bool> thinking;
};

std::expected<ChatRequest, ApiError> parse_chat_request(std::string_view body);

// The error in the OpenAI shape: {"error": {"message", "type", "param", "code"}}.
std::string openai_error_body(const ApiError& error);

// The id of a call in a Chat Completions answer: "call_", the message id's digits, and n.
std::string chat_call_id(std::string_view message_id, std::size_t n);
// The message id of the answer that holds these calls, from the first id that this server
// wrote, or empty.
std::string chat_answer_key(std::span<const std::string> tool_call_ids);

// The finish_reason of the engine's stop reason: stop, length or tool_calls.
std::string_view finish_reason(std::string_view stop_reason);

// The chunks of one answer as SSE text. Each call returns the text to send. It also keeps the
// answer, so completion() gives the whole object for a request with stream: false.
class CompletionStream {
public:
    // `message_id` is the engine's "msg_<digits>". The completion's id is "chatcmpl-<digits>".
    // `created` is the request's time in Unix seconds.
    CompletionStream(std::string message_id, std::string model, std::int64_t created,
                     bool include_usage);

    // The first chunk, with the role. input_tokens are the prompt tokens that the model reads,
    // and cached_tokens the ones that it reuses: usage counts both as prompt_tokens.
    std::string start(std::int64_t input_tokens, std::int64_t cached_tokens);
    std::string reasoning(std::string_view text);
    std::string answer(std::string_view text);
    // One chunk with a delta for each call: its index, id, name and whole arguments.
    std::string tool_calls(std::span<const tokenizer::ToolCall> calls);
    // The chunk with the finish_reason, the usage chunk when the client asked for it, and
    // "data: [DONE]".
    std::string finish(std::string_view stop_reason, std::int64_t output_tokens);
    // An error after the stream started: {"error": ...} as a data line, then "data: [DONE]".
    std::string error(const ApiError& error) const;
    // An SSE comment: clients skip it, but it resets their idle timer.
    static std::string keepalive();

    const std::string& id() const { return id_; }
    // The whole chat.completion object, for stream: false.
    nlohmann::ordered_json completion() const;

private:
    std::string chunk(nlohmann::ordered_json delta,
                      const nlohmann::ordered_json& finish = nullptr) const;
    nlohmann::ordered_json usage() const;

    std::string message_id_;
    std::string id_;
    std::string model_;
    std::int64_t created_;
    bool include_usage_;
    std::int64_t prompt_tokens_ = 0;
    std::int64_t cached_tokens_ = 0;
    std::int64_t output_tokens_ = 0;
    std::string reasoning_;
    std::string content_;
    nlohmann::ordered_json calls_ = nlohmann::ordered_json::array();
    std::string finish_reason_;
};

} // namespace macinfer::server
