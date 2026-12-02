#include "server/inkling2/request.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <utility>

namespace macinfer::server::inkling2 {
namespace {

using Json = nlohmann::ordered_json;
using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using Role = ChatMessage::Role;

// A text or an array of text blocks, as `system` and tool results can be. A block that is not
// text becomes "[Unsupported type]", and the blocks join with blank lines, as DeepSeek-V4's
// server joins them.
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

// A tool of the request as the function that the template shows: name, description and
// parameters, as compact JSON. The template sorts the keys and adds the type "function"
// (inkling2_chat.hpp). Tools that the client marks for later (defer_loading) and the API's
// own server tools are not shown.
std::optional<std::string> tool_spec(const Json& tool) {
    if (!tool.is_object() || !tool.contains("name") || !tool["name"].is_string()) {
        return std::nullopt;
    }
    if (tool.value("defer_loading", false)) {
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
    return function.dump();
}

// A user turn's content as blocks: texts and tool results. A block that the format has no
// place for becomes the text "[Unsupported type]".
std::vector<ContentBlock> user_blocks(const Json& content) {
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
                              joined_text(block.value("content", Json(""))),
                              block.value("tool_use_id", "")});
        } else {
            blocks.push_back({ContentBlock::Kind::Text, "[Unsupported " + type + "]", ""});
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

    // The effort: high by default, or the name in output_config.effort. A client that turns
    // thinking off gets none.
    request.chat.reasoning_effort = "high";
    if (json.contains("output_config") && json["output_config"].is_object() &&
        json["output_config"].contains("effort")) {
        const std::string effort = json["output_config"].value("effort", "");
        if (effort != "low" && effort != "medium" && effort != "high" && effort != "max") {
            return std::unexpected(
                invalid_request("output_config.effort: low, medium, high or max"));
        }
        request.chat.reasoning_effort = effort;
    }
    if (json.contains("thinking") && json["thinking"].is_object() &&
        json["thinking"].value("type", "") == "disabled") {
        request.chat.reasoning_effort = "none";
    }
    if (json.contains("tools") && json["tools"].is_array()) {
        for (const Json& tool : json["tools"]) {
            if (auto spec = tool_spec(tool)) {
                request.chat.tools.push_back(std::move(*spec));
            }
        }
    }

    if (json.contains("system")) {
        ChatMessage system{.role = Role::System, .content = joined_text(json["system"])};
        if (!system.content.empty()) {
            request.messages.push_back(std::move(system));
            request.answer_keys.emplace_back();
        }
    }

    if (!json.contains("messages") || !json["messages"].is_array() || json["messages"].empty()) {
        return std::unexpected(invalid_request("messages: a non-empty array"));
    }
    for (const Json& message : json["messages"]) {
        const std::string role = message.is_object() ? message.value("role", "") : "";
        const Json content = message.is_object() ? message.value("content", Json("")) : Json("");
        if (role == "user") {
            auto blocks = user_blocks(content);
            // User turns in a row become one. Each block renders as a message of its own
            // anyway, so this changes no token.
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
        // A system message keeps its place, as in the template. Claude Code puts one after the
        // first user turn and keeps it there in every later request, so the prompt still grows
        // only at its end, and the server reads only the new part.
        if (role == "system") {
            request.messages.push_back(
                ChatMessage{.role = Role::System, .content = joined_text(content)});
            request.answer_keys.emplace_back();
            continue;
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
                if (!input.is_object()) {
                    return std::unexpected(
                        invalid_request("messages: the input of a tool_use block is an object"));
                }
                turn.tool_calls.push_back({id, block.value("name", ""), input.dump()});
                tool_ids.push_back(id);
            }
            // redacted_thinking and the API's server blocks have no place in the format.
        }
        request.answer_keys.push_back(answer_key(signature, tool_ids));
        request.messages.push_back(std::move(turn));
    }
    // System messages can follow the user's turn, but the last other message must be the user's.
    const auto last = std::find_if(request.messages.rbegin(), request.messages.rend(),
                                   [](const ChatMessage& m) { return m.role != Role::System; });
    if (last == request.messages.rend() || last->role != Role::User) {
        return std::unexpected(invalid_request(
            "messages: the last message must be the user's; this server does not continue an "
            "assistant turn"));
    }
    return request;
}

} // namespace macinfer::server::inkling2
