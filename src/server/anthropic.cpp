#include "server/anthropic.hpp"

#include <functional>
#include <map>
#include <random>
#include <vector>

#include "tokenizer/python_json.hpp"

namespace macinfer::server {
namespace {

using Json = nlohmann::ordered_json;
using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using Role = ChatMessage::Role;

constexpr std::string_view kMessagePrefix = "msg_";
constexpr std::string_view kToolPrefix = "toolu_";

// A text or an array of text blocks, as `system` and tool results can be. A block that is not
// text becomes "[Unsupported type]", and the blocks join with blank lines, as
// render_message() of encoding_dsv4.py joins a tool result's parts.
std::string joined_text(const Json& content) {
    if (content.is_string()) {
        return content.get<std::string>();
    }
    if (!content.is_array()) {
        return {};
    }
    std::string out;
    bool first = true;
    for (const Json& block : content) {
        if (!first) {
            out += "\n\n";
        }
        first = false;
        const std::string type = block.is_object() ? block.value("type", "") : "";
        out += type == "text" ? block.value("text", "") : "[Unsupported " + type + "]";
    }
    return out;
}

// Claude Code starts its system prompt with a block such as "x-anthropic-billing-header:
// cc_version=2.1.329.56c; cc_entrypoint=sdk-cli;". The part after the version changes from
// one conversation to the next. So a new conversation differs from the last one at its first
// token, and the checkpoint after the system prompt (ADR-061) never serves it. The block is
// for Anthropic's billing, not for the model, so it stays out of the prompt.
constexpr std::string_view kBillingHeader = "x-anthropic-billing-header:";

std::string system_text(const Json& system) {
    if (!system.is_array()) {
        return joined_text(system);
    }
    Json kept = Json::array();
    for (const Json& block : system) {
        const bool billing = block.is_object() && block.value("type", "") == "text" &&
                             block.value("text", "").starts_with(kBillingHeader);
        if (!billing) {
            kept.push_back(block);
        }
    }
    return joined_text(kept);
}

// A tool of the request as DeepSeek-V4 shows it: the OpenAI function form with name,
// description and parameters, as one line of Python's JSON. The API's own server tools have
// no line.
std::optional<std::string> function_line(const Json& tool) {
    if (!tool.is_object() || !tool.contains("name") || !tool["name"].is_string()) {
        return std::nullopt;
    }
    if (tool.contains("type") && tool["type"] != "custom") {
        return std::nullopt;
    }
    Json function = Json::object();
    function["name"] = tool["name"];
    if (tool.contains("description") && tool["description"].is_string()) {
        function["description"] = tool["description"];
    }
    if (tool.contains("input_schema")) {
        function["parameters"] = tool["input_schema"];
    }
    return tokenizer::python_json(function);
}

// The line of a tool in the system prompt. A tool that the client marks for later
// (defer_loading) is not there: its line comes where a tool result refers to it.
std::optional<std::string> tool_line(const Json& tool) {
    if (!tool.is_object() || tool.value("defer_loading", false)) {
        return std::nullopt;
    }
    return function_line(tool);
}

// The line of each tool of the request by name, deferred tools too.
using ToolLines = std::map<std::string, std::string, std::less<>>;

ToolLines all_tool_lines(const Json& json) {
    ToolLines lines;
    if (json.contains("tools") && json["tools"].is_array()) {
        for (const Json& tool : json["tools"]) {
            if (auto line = function_line(tool)) {
                lines.emplace(tool["name"].get<std::string>(), std::move(*line));
            }
        }
    }
    return lines;
}

// The text of a tool result. Claude Code's ToolSearch tool answers with tool_reference blocks,
// and the client sends each referenced tool with defer_loading. The API puts the definition of
// a referenced tool where the reference stands, so the server does too. The references in a
// row become one <functions> block with a <function>...</function> line for each tool, as the
// description of ToolSearch says. Each line has the encoding of the tool list in the system
// prompt. A result without references gives the same text as joined_text().
std::string tool_result_text(const Json& content, const ToolLines& tools) {
    if (!content.is_array()) {
        return joined_text(content);
    }
    std::vector<std::string> parts;
    std::string functions;
    const auto close_functions = [&] {
        if (!functions.empty()) {
            parts.push_back("<functions>" + functions + "\n</functions>");
            functions.clear();
        }
    };
    for (const Json& block : content) {
        const std::string type = block.is_object() ? block.value("type", "") : "";
        if (type == "tool_reference") {
            const std::string name = block.value("tool_name", "");
            if (const auto tool = tools.find(name); tool != tools.end()) {
                functions += "\n<function>" + tool->second + "</function>";
                continue;
            }
            close_functions();
            parts.push_back("[Unknown tool " + name + "]");
            continue;
        }
        close_functions();
        parts.push_back(type == "text" ? block.value("text", "") : "[Unsupported " + type + "]");
    }
    close_functions();
    std::string out;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        out += (i > 0 ? "\n\n" : "") + parts[i];
    }
    return out;
}

// A user turn's content as blocks: text, tool results and the blocks that the format has no
// place for.
std::vector<ContentBlock> user_blocks(const Json& content, const ToolLines& tools) {
    std::vector<ContentBlock> blocks;
    if (content.is_string()) {
        blocks.push_back({ContentBlock::Kind::Text, content.get<std::string>(), ""});
        return blocks;
    }
    for (const Json& block : content) {
        const std::string type = block.is_object() ? block.value("type", "") : "";
        if (type == "text") {
            blocks.push_back({ContentBlock::Kind::Text, block.value("text", ""), ""});
        } else if (type == "tool_result") {
            blocks.push_back({ContentBlock::Kind::ToolResult,
                              tool_result_text(block.value("content", Json("")), tools),
                              block.value("tool_use_id", "")});
        } else {
            blocks.push_back({ContentBlock::Kind::Unsupported, type, ""});
        }
    }
    return blocks;
}

std::expected<int, ApiError> positive_int(const Json& body, const char* field) {
    if (!body.contains(field) || !body[field].is_number_integer() ||
        body[field].get<long long>() < 1 || body[field].get<long long>() > 1'000'000'000) {
        return std::unexpected(invalid_request(std::string(field) + ": a positive integer"));
    }
    return static_cast<int>(body[field].get<long long>());
}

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

std::expected<MessagesRequest, ApiError> parse_messages_request(std::string_view body) {
    const Json json = Json::parse(body, nullptr, false);
    if (json.is_discarded() || !json.is_object()) {
        return std::unexpected(invalid_request("the body is not a JSON object"));
    }
    MessagesRequest request;
    request.model = json.contains("model") && json["model"].is_string()
                        ? json["model"].get<std::string>()
                        : std::string();
    auto max_tokens = positive_int(json, "max_tokens");
    if (!max_tokens) {
        return std::unexpected(max_tokens.error());
    }
    request.max_tokens = *max_tokens;
    request.stream = json.value("stream", false);
    for (const char* field : {"temperature", "top_p"}) {
        if (json.contains(field) && !json[field].is_null()) {
            if (!json[field].is_number() || json[field].get<double>() < 0) {
                return std::unexpected(
                    invalid_request(std::string(field) + ": a number of 0 or more"));
            }
            (std::string_view(field) == "temperature" ? request.temperature : request.top_p) =
                json[field].get<double>();
        }
    }
    if (json.contains("stop_sequences")) {
        for (const Json& stop : json["stop_sequences"]) {
            if (!stop.is_string() || stop.get<std::string>().empty()) {
                return std::unexpected(invalid_request("stop_sequences: non-empty strings"));
            }
            request.stop_sequences.push_back(stop.get<std::string>());
        }
    }

    // Thinking mode and its effort. DeepSeek-V4 has three efforts: medium becomes high.
    if (json.contains("thinking") && json["thinking"].is_object()) {
        const std::string type = json["thinking"].value("type", "disabled");
        request.chat.thinking = type == "enabled" || type == "adaptive";
    }
    if (json.contains("output_config") && json["output_config"].is_object() &&
        json["output_config"].contains("effort")) {
        const std::string effort = json["output_config"].value("effort", "");
        if (effort == "low" || effort == "high" || effort == "max") {
            request.chat.reasoning_effort = effort;
        } else if (effort == "medium") {
            request.chat.reasoning_effort = "high";
        } else {
            return std::unexpected(
                invalid_request("output_config.effort: low, medium, high or max"));
        }
    }
    // Every turn keeps its reasoning, so a conversation only grows at its end and the server
    // reads only the new part of each request.
    request.chat.drop_thinking = false;

    const ToolLines tools = all_tool_lines(json);
    ChatMessage system{.role = Role::System};
    if (json.contains("system")) {
        system.content = system_text(json["system"]);
    }
    // Claude Code sends a part of its system prompt as a message with the role "system" after
    // the first user turn. The DeepSeek-V4 format has one system prompt, at the start:
    // render_message() of encoding_dsv4.py writes no <｜Assistant｜> after a user turn that a
    // system message follows. So the text of each such message joins the system prompt.
    // Claude Code sends the same text in every request, so the prompt still grows only at its
    // end, and the server reads only the new part.
    if (json.contains("messages") && json["messages"].is_array()) {
        for (const Json& message : json["messages"]) {
            if (!message.is_object() || message.value("role", "") != "system") {
                continue;
            }
            const std::string text = joined_text(message.value("content", Json("")));
            if (!text.empty()) {
                system.content += system.content.empty() ? text : "\n\n" + text;
            }
        }
    }
    if (json.contains("tools") && json["tools"].is_array()) {
        for (const Json& tool : json["tools"]) {
            if (auto line = tool_line(tool)) {
                system.tools.push_back(std::move(*line));
            }
        }
    }
    if (!system.content.empty() || !system.tools.empty()) {
        request.messages.push_back(std::move(system));
        request.answer_keys.emplace_back();
    }

    if (!json.contains("messages") || !json["messages"].is_array() || json["messages"].empty()) {
        return std::unexpected(invalid_request("messages: a non-empty array"));
    }
    for (const Json& message : json["messages"]) {
        const std::string role = message.is_object() ? message.value("role", "") : "";
        const Json content = message.is_object() ? message.value("content", Json("")) : Json("");
        if (role == "user") {
            auto blocks = user_blocks(content, tools);
            // User turns in a row become one, as merge_tool_messages() does.
            if (!request.messages.empty() && request.messages.back().role == Role::User) {
                auto& turn = request.messages.back().blocks;
                turn.insert(turn.end(), blocks.begin(), blocks.end());
            } else {
                request.messages.push_back(
                    ChatMessage{.role = Role::User, .blocks = std::move(blocks)});
                request.answer_keys.emplace_back();
            }
            continue;
        }
        if (role == "system") {
            continue; // Its text is in the system prompt.
        }
        if (role != "assistant") {
            return std::unexpected(
                invalid_request("messages: the role is user, assistant or system"));
        }
        if (!request.messages.empty() && request.messages.back().role == Role::Assistant) {
            return std::unexpected(invalid_request("messages: two assistant turns in a row"));
        }
        ChatMessage turn{.role = Role::Assistant};
        std::string signature;
        std::vector<std::string> tool_ids;
        if (content.is_string()) {
            turn.content = content.get<std::string>();
        }
        for (const Json& block : content.is_array() ? content : Json::array()) {
            const std::string type = block.is_object() ? block.value("type", "") : "";
            if (type == "thinking") {
                turn.thinking += block.value("thinking", "");
                if (signature.empty()) {
                    signature = block.value("signature", "");
                }
            } else if (type == "text") {
                turn.content += block.value("text", "");
            } else if (type == "tool_use") {
                const std::string id = block.value("id", "");
                const Json input = block.value("input", Json::object());
                turn.tool_calls.push_back(
                    {id, block.value("name", ""), tokenizer::python_json(input)});
                tool_ids.push_back(id);
            }
            // redacted_thinking and the API's server blocks have no place in the format.
        }
        request.answer_keys.push_back(answer_key(signature, tool_ids));
        request.messages.push_back(std::move(turn));
    }
    // A request of system messages alone leaves no turn.
    if (request.messages.empty() || request.messages.back().role != Role::User) {
        return std::unexpected(invalid_request(
            "messages: the last message must be the user's; this server does not continue an "
            "assistant turn"));
    }
    return request;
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
