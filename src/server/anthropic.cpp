// The parts of the Anthropic Messages API that know no model (server/anthropic.hpp; design
// doc: Architecture; `macinfer serve`).
#include "server/anthropic.hpp"

#include <random>
#include <vector>

#include "tokenizer/python_json.hpp"

namespace macinfer::server {
namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kMessagePrefix = "msg_";
constexpr std::string_view kToolPrefix = "toolu_";

} // namespace

ApiError invalid_request(std::string message) {
    return {400, "invalid_request_error", std::move(message)};
}

ApiError api_error(std::string message) {
    return {500, "api_error", std::move(message)};
}

ApiError overloaded_error(std::string message) {
    return {529, "overloaded_error", std::move(message)};
}

std::string error_body(const ApiError& error) {
    const Json body = {{"type", "error"},
                       {"error", {{"type", error.type}, {"message", error.message}}}};
    return body.dump(-1, ' ', false, Json::error_handler_t::replace);
}

std::string new_message_id() {
    static constexpr char kHex[] = "0123456789abcdef";
    std::random_device device;
    std::string id(kMessagePrefix);
    for (int i = 0; i < 24; ++i) {
        id += kHex[device() & 0xF];
    }
    return id;
}

std::string answer_key(std::string_view signature, std::span<const std::string> tool_use_ids) {
    if (signature.starts_with(kMessagePrefix)) {
        return std::string(signature);
    }
    for (const std::string& id : tool_use_ids) {
        // "toolu_<digits>_<n>" from MessageStream::tool_id().
        const std::size_t last = id.rfind('_');
        if (id.starts_with(kToolPrefix) && last > kToolPrefix.size()) {
            return std::string(kMessagePrefix) +
                   id.substr(kToolPrefix.size(), last - kToolPrefix.size());
        }
    }
    return {};
}

MessageStream::MessageStream(std::string id, std::string model)
    : id_(std::move(id)), model_(std::move(model)) {}

std::string MessageStream::event(const Json& data) const {
    return "event: " + data["type"].get<std::string>() +
           "\ndata: " + data.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n\n";
}

std::string MessageStream::start(std::int64_t input_tokens, std::int64_t cache_read_tokens) {
    usage_ = {{"input_tokens", input_tokens},
              {"cache_creation_input_tokens", 0},
              {"cache_read_input_tokens", cache_read_tokens},
              {"output_tokens", 0}};
    return event({{"type", "message_start"},
                  {"message",
                   {{"id", id_},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"model", model_},
                    {"content", Json::array()},
                    {"stop_reason", nullptr},
                    {"stop_sequence", nullptr},
                    {"usage", usage_}}}});
}

std::string MessageStream::close() {
    std::string out;
    if (open_ == Open::Thinking) {
        // The signature carries the message id: the client sends it back with the block.
        out += event({{"type", "content_block_delta"},
                      {"index", index_},
                      {"delta", {{"type", "signature_delta"}, {"signature", id_}}}});
        content_.back()["signature"] = id_;
    }
    if (open_ != Open::None) {
        out += event({{"type", "content_block_stop"}, {"index", index_}});
    }
    open_ = Open::None;
    return out;
}

std::string MessageStream::reasoning(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    std::string out;
    if (open_ != Open::Thinking) {
        out += close();
        open_ = Open::Thinking;
        ++index_;
        const Json block = {{"type", "thinking"}, {"thinking", ""}, {"signature", ""}};
        content_.push_back(block);
        out +=
            event({{"type", "content_block_start"}, {"index", index_}, {"content_block", block}});
    }
    content_.back()["thinking"] =
        content_.back()["thinking"].get<std::string>() + std::string(text);
    out += event({{"type", "content_block_delta"},
                  {"index", index_},
                  {"delta", {{"type", "thinking_delta"}, {"thinking", text}}}});
    return out;
}

std::string MessageStream::answer(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    std::string out;
    if (open_ != Open::Text) {
        out += close();
        open_ = Open::Text;
        ++index_;
        const Json block = {{"type", "text"}, {"text", ""}};
        content_.push_back(block);
        out +=
            event({{"type", "content_block_start"}, {"index", index_}, {"content_block", block}});
    }
    content_.back()["text"] = content_.back()["text"].get<std::string>() + std::string(text);
    out += event({{"type", "content_block_delta"},
                  {"index", index_},
                  {"delta", {{"type", "text_delta"}, {"text", text}}}});
    return out;
}

std::string MessageStream::tool_id(std::size_t n) const {
    return std::string(kToolPrefix) + id_.substr(kMessagePrefix.size()) + "_" + std::to_string(n);
}

std::string MessageStream::tool_calls(std::span<const tokenizer::ToolCall> calls) {
    std::string out = close();
    for (const tokenizer::ToolCall& call : calls) {
        ++index_;
        const std::string id = tool_id(calls_++);
        Json input = Json::parse(call.arguments, nullptr, false);
        if (input.is_discarded() || !input.is_object()) {
            input = Json::object(); // the parser gives only objects; this is a safety net
        }
        out += event(
            {{"type", "content_block_start"},
             {"index", index_},
             {"content_block",
              {{"type", "tool_use"}, {"id", id}, {"name", call.name}, {"input", Json::object()}}}});
        out += event({{"type", "content_block_delta"},
                      {"index", index_},
                      {"delta", {{"type", "input_json_delta"}, {"partial_json", input.dump()}}}});
        out += event({{"type", "content_block_stop"}, {"index", index_}});
        content_.push_back(
            {{"type", "tool_use"}, {"id", id}, {"name", call.name}, {"input", input}});
    }
    return out;
}

std::string MessageStream::finish(std::string_view stop_reason, std::string_view stop_sequence,
                                  std::int64_t output_tokens) {
    std::string out = close();
    if (index_ < 0) {
        ++index_;
        const Json block = {{"type", "text"}, {"text", ""}};
        content_.push_back(block);
        out +=
            event({{"type", "content_block_start"}, {"index", index_}, {"content_block", block}});
        out += event({{"type", "content_block_stop"}, {"index", index_}});
    }
    stop_reason_ = stop_reason;
    stop_sequence_ = stop_sequence;
    usage_["output_tokens"] = output_tokens;
    out +=
        event({{"type", "message_delta"},
               {"delta",
                {{"stop_reason", stop_reason},
                 {"stop_sequence", stop_sequence.empty() ? Json(nullptr) : Json(stop_sequence)}}},
               {"usage", {{"output_tokens", output_tokens}}}});
    out += event({{"type", "message_stop"}});
    return out;
}

std::string MessageStream::error(const ApiError& error) const {
    return event(
        {{"type", "error"}, {"error", {{"type", error.type}, {"message", error.message}}}});
}

std::string MessageStream::ping() {
    return "event: ping\ndata: {\"type\":\"ping\"}\n\n";
}

std::string MessageStream::keepalive() {
    return ": keepalive\n\n";
}

Json MessageStream::message() const {
    return {{"id", id_},
            {"type", "message"},
            {"role", "assistant"},
            {"model", model_},
            {"content", content_},
            {"stop_reason", stop_reason_.empty() ? Json(nullptr) : Json(stop_reason_)},
            {"stop_sequence", stop_sequence_.empty() ? Json(nullptr) : Json(stop_sequence_)},
            {"usage", usage_}};
}

} // namespace macinfer::server
