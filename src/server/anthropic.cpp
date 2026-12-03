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

// Safe JSON field lookups. nlohmann::json::value() throws type_error when a key holds null or
// another type, so request parsing reads optional fields through these helpers instead.
std::string_view string_field(const Json& object, const char* key, std::string_view fallback = {}) {
    if (!object.is_object()) {
        return fallback;
    }
    const auto it = object.find(key);
    if (it == object.end() || !it->is_string()) {
        return fallback;
    }
    return it->get_ref<const std::string&>();
}

bool bool_field(const Json& object, const char* key, bool fallback = false) {
    if (!object.is_object()) {
        return fallback;
    }
    const auto it = object.find(key);
    if (it == object.end() || !it->is_boolean()) {
        return fallback;
    }
    return it->get<bool>();
}

const Json* field_ptr(const Json& object, const char* key) {
    if (!object.is_object()) {
        return nullptr;
    }
    const auto it = object.find(key);
    return it == object.end() ? nullptr : &*it;
}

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
        const std::string_view type = string_field(block, "type");
        if (type == "text") {
            out += string_field(block, "text");
        } else {
            out += "[Unsupported ";
            out += type;
            out += ']';
        }
    }
    return out;
}

// Claude Code starts its system prompt with a block such as "x-anthropic-billing-header:
// cc_version=2.1.329.56c; cc_entrypoint=sdk-cli;". The part after the version changes from
// one conversation to the next. So a new conversation differs from the last one at its first
// token, and the checkpoint after the system prompt (ADR-061) never serves it. The block is
// for Anthropic's billing, not for the model, so it stays out of the prompt. If real
// instructions follow the billing line in the same block, only that first line leaves.
constexpr std::string_view kBillingHeader = "x-anthropic-billing-header:";

std::optional<std::string_view> strip_billing_header(std::string_view text) {
    if (!text.starts_with(kBillingHeader)) {
        return text;
    }
    const std::size_t newline = text.find('\n');
    if (newline == std::string_view::npos) {
        return std::nullopt;
    }
    std::string_view rest = text.substr(newline + 1);
    while (!rest.empty() && (rest.front() == '\r' || rest.front() == '\n')) {
        rest.remove_prefix(1);
    }
    if (rest.empty()) {
        return std::nullopt;
    }
    return rest;
}

std::string system_text(const Json& system) {
    if (system.is_string()) {
        const auto kept = strip_billing_header(system.get_ref<const std::string&>());
        return kept ? std::string(*kept) : std::string();
    }
    if (!system.is_array()) {
        return {};
    }
    std::string out;
    bool first = true;
    for (const Json& block : system) {
        const std::string_view type = string_field(block, "type");
        if (type == "text") {
            const auto kept = strip_billing_header(string_field(block, "text"));
            if (!kept) {
                continue;
            }
            if (!first) {
                out += "\n\n";
            }
            first = false;
            out += *kept;
            continue;
        }
        if (!first) {
            out += "\n\n";
        }
        first = false;
        out += "[Unsupported ";
        out += type;
        out += ']';
    }
    return out;
}

// A tool of the request as DeepSeek-V4 shows it: the OpenAI function form with name,
// description and parameters, as one line of Python's JSON. The API's own server tools have
// no line.
std::optional<std::string> function_line(const Json& tool) {
    const std::string_view name = string_field(tool, "name");
    if (name.empty()) {
        return std::nullopt;
    }
    if (const Json* type = field_ptr(tool, "type");
        type != nullptr &&
        (!type->is_string() || type->get_ref<const std::string&>() != "custom")) {
        return std::nullopt;
    }
    Json function = Json::object();
    function["name"] = name;
    if (const Json* description = field_ptr(tool, "description");
        description != nullptr && description->is_string()) {
        function["description"] = *description;
    }
    if (const Json* schema = field_ptr(tool, "input_schema")) {
        function["parameters"] = *schema;
    }
    return tokenizer::python_json(function);
}

// The line of a tool in the system prompt. A tool that the client marks for later
// (defer_loading) is not there: its line comes where a tool result refers to it.
std::optional<std::string> tool_line(const Json& tool) {
    if (!tool.is_object() || bool_field(tool, "defer_loading", false)) {
        return std::nullopt;
    }
    return function_line(tool);
}

// The line of each tool of the request by name, deferred tools too, built on first lookup so
// requests without tool_reference blocks do not serialize deferred tools.
class ToolLineLookup {
public:
    explicit ToolLineLookup(const Json* tools) : tools_(tools) {}

    std::optional<std::string_view> find(std::string_view name) {
        if (name.empty()) {
            return std::nullopt;
        }
        if (!built_) {
            built_ = true;
            if (tools_ != nullptr && tools_->is_array()) {
                for (const Json& tool : *tools_) {
                    if (auto line = function_line(tool)) {
                        lines_.emplace(std::string(string_field(tool, "name")), std::move(*line));
                    }
                }
            }
        }
        const auto it = lines_.find(name);
        if (it == lines_.end()) {
            return std::nullopt;
        }
        return std::string_view(it->second);
    }

private:
    const Json* tools_ = nullptr;
    bool built_ = false;
    std::map<std::string, std::string, std::less<>> lines_;
};

// The text of a tool result. Claude Code's ToolSearch tool answers with tool_reference blocks,
// and the client sends each referenced tool with defer_loading. The API puts the definition of
// a referenced tool where the reference stands, so the server does too. The references in a
// row become one <functions> block with a <function>...</function> line for each tool, as the
// description of ToolSearch says. Each line has the encoding of the tool list in the system
// prompt. A result without references gives the same text as joined_text().
std::string tool_result_text(const Json& content, ToolLineLookup& tools) {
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
        const std::string_view type = string_field(block, "type");
        if (type == "tool_reference") {
            const std::string_view name = string_field(block, "tool_name");
            if (const auto tool = tools.find(name)) {
                functions += "\n<function>";
                functions += *tool;
                functions += "</function>";
                continue;
            }
            close_functions();
            parts.push_back("[Unknown tool " + std::string(name) + "]");
            continue;
        }
        close_functions();
        if (type == "text") {
            parts.emplace_back(string_field(block, "text"));
        } else {
            parts.push_back("[Unsupported " + std::string(type) + "]");
        }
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
std::vector<ContentBlock> user_blocks(const Json& content, ToolLineLookup& tools) {
    std::vector<ContentBlock> blocks;
    if (content.is_string()) {
        blocks.push_back({ContentBlock::Kind::Text, content.get<std::string>(), ""});
        return blocks;
    }
    if (!content.is_array()) {
        return blocks;
    }
    for (const Json& block : content) {
        const std::string_view type = string_field(block, "type");
        if (type == "text") {
            blocks.push_back(
                {ContentBlock::Kind::Text, std::string(string_field(block, "text")), ""});
        } else if (type == "tool_result") {
            const Json* result = field_ptr(block, "content");
            blocks.push_back({ContentBlock::Kind::ToolResult,
                              result != nullptr ? tool_result_text(*result, tools) : std::string(),
                              std::string(string_field(block, "tool_use_id"))});
        } else {
            blocks.push_back({ContentBlock::Kind::Unsupported, std::string(type), ""});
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
    request.stream = bool_field(json, "stream", false);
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
    if (const Json* stops = field_ptr(json, "stop_sequences")) {
        if (!stops->is_null()) {
            if (!stops->is_array()) {
                return std::unexpected(invalid_request("stop_sequences: non-empty strings"));
            }
            for (const Json& stop : *stops) {
                if (!stop.is_string() || stop.get_ref<const std::string&>().empty()) {
                    return std::unexpected(invalid_request("stop_sequences: non-empty strings"));
                }
                request.stop_sequences.push_back(stop.get<std::string>());
            }
        }
    }

    // Thinking mode and its effort. DeepSeek-V4 has three efforts: medium becomes high.
    if (const Json* thinking = field_ptr(json, "thinking");
        thinking != nullptr && thinking->is_object()) {
        const std::string_view type = string_field(*thinking, "type", "disabled");
        request.chat.thinking = type == "enabled" || type == "adaptive";
    }
    if (const Json* output_config = field_ptr(json, "output_config");
        output_config != nullptr && output_config->is_object() &&
        output_config->contains("effort")) {
        const std::string_view effort = string_field(*output_config, "effort");
        if (effort == "low" || effort == "high" || effort == "max") {
            request.chat.reasoning_effort = std::string(effort);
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

    const Json* tools_json = field_ptr(json, "tools");
    ToolLineLookup tools(tools_json);
    ChatMessage system{.role = Role::System};
    if (const Json* system_field = field_ptr(json, "system")) {
        system.content = system_text(*system_field);
    }
    const Json* messages_json = field_ptr(json, "messages");
    if (messages_json == nullptr || !messages_json->is_array() || messages_json->empty()) {
        return std::unexpected(invalid_request("messages: a non-empty array"));
    }
    // Claude Code sends a part of its system prompt as a message with the role "system" after
    // the first user turn. The DeepSeek-V4 format has one system prompt, at the start:
    // render_message() of encoding_dsv4.py writes no <｜Assistant｜> after a user turn that a
    // system message follows. So the text of each such message joins the system prompt.
    // Claude Code sends the same text in every request, so the prompt still grows only at its
    // end, and the server reads only the new part.
    for (const Json& message : *messages_json) {
        if (string_field(message, "role") != "system") {
            continue;
        }
        const Json* content = field_ptr(message, "content");
        const std::string text = content != nullptr ? joined_text(*content) : std::string();
        if (!text.empty()) {
            system.content += system.content.empty() ? text : "\n\n" + text;
        }
    }
    if (tools_json != nullptr && tools_json->is_array()) {
        for (const Json& tool : *tools_json) {
            if (auto line = tool_line(tool)) {
                system.tools.push_back(std::move(*line));
            }
        }
    }
    if (!system.content.empty() || !system.tools.empty()) {
        request.messages.push_back(std::move(system));
        request.answer_keys.emplace_back();
    }

    for (const Json& message : *messages_json) {
        const std::string_view role = string_field(message, "role");
        const Json* content = field_ptr(message, "content");
        if (role == "user") {
            auto blocks = content != nullptr
                              ? user_blocks(*content, tools)
                              : std::vector<ContentBlock>{{ContentBlock::Kind::Text, "", ""}};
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
        if (content != nullptr && content->is_string()) {
            turn.content = content->get<std::string>();
        }
        if (content != nullptr && content->is_array()) {
            for (const Json& block : *content) {
                const std::string_view type = string_field(block, "type");
                if (type == "thinking") {
                    turn.thinking += string_field(block, "thinking");
                    if (signature.empty()) {
                        signature = std::string(string_field(block, "signature"));
                    }
                } else if (type == "text") {
                    turn.content += string_field(block, "text");
                } else if (type == "tool_use") {
                    std::string id(string_field(block, "id"));
                    const Json* input = field_ptr(block, "input");
                    const Json empty_input = Json::object();
                    turn.tool_calls.push_back(
                        {id, std::string(string_field(block, "name")),
                         tokenizer::python_json(input != nullptr ? *input : empty_input)});
                    tool_ids.push_back(std::move(id));
                }
                // redacted_thinking and the API's server blocks have no place in the format.
            }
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
