#include "server/inkling2/request.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <utility>
#include <vector>

#include "tokenizer/inkling2_chat.hpp"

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

// Claude Code starts its system prompt with a block such as "x-anthropic-billing-header:
// cc_version=2.1.329.56c; cc_entrypoint=sdk-cli;". The part after the version changes from
// one conversation to the next. So a new conversation differs from the last one at its first
// token, and the checkpoint after the system prompt never serves it. The block is for
// Anthropic's billing, not for the model, so it stays out of the prompt.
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

// A tool of the request as the function that the template shows: name, description and
// parameters, as compact JSON. The template sorts the keys and adds the type "function"
// (inkling2_chat.hpp). The API's own server tools have no function.
std::optional<std::string> function_spec(const Json& tool) {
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
    return function.dump();
}

// The names of the tools that the tool results of the request refer to (tool_reference).
using ToolNames = std::set<std::string, std::less<>>;

ToolNames referenced_tools(const Json& json) {
    ToolNames names;
    if (!json.contains("messages") || !json["messages"].is_array()) {
        return names;
    }
    for (const Json& message : json["messages"]) {
        if (!message.is_object() || message.value("role", "") != "user") {
            continue;
        }
        const Json content = message.value("content", Json(""));
        for (const Json& block : content.is_array() ? content : Json::array()) {
            if (!block.is_object() || block.value("type", "") != "tool_result") {
                continue;
            }
            const Json result = block.value("content", Json(""));
            for (const Json& part : result.is_array() ? result : Json::array()) {
                if (part.is_object() && part.value("type", "") == "tool_reference") {
                    names.insert(part.value("tool_name", ""));
                }
            }
        }
    }
    return names;
}

// A tool of the tools' message. A tool that the client marks for later (defer_loading) joins
// it only when a tool result refers to it. Inkling-2-Mini calls only the tools of that
// message: in a test with Claude Code, it knew the spec of a deferred tool from a tool result
// but wrote calls to another tool. So the prompt changes at its start once, with the first
// reference, and the server reads the whole prompt again for that request.
std::optional<std::string> tool_spec(const Json& tool, const ToolNames& referenced) {
    if (!tool.is_object()) {
        return std::nullopt;
    }
    if (tool.value("defer_loading", false) &&
        (!tool.contains("name") || !tool["name"].is_string() ||
         !referenced.contains(tool["name"].get<std::string>()))) {
        return std::nullopt;
    }
    return function_spec(tool);
}

// The spec of each tool of the request by name, deferred tools too, as the tools' message
// writes one spec.
using ToolSpecs = std::map<std::string, std::string, std::less<>>;

ToolSpecs all_tool_specs(const Json& json) {
    ToolSpecs specs;
    if (json.contains("tools") && json["tools"].is_array()) {
        for (const Json& tool : json["tools"]) {
            const auto function = function_spec(tool);
            if (!function) {
                continue;
            }
            if (auto spec = tokenizer::inkling2_tool_spec(*function)) {
                specs.emplace(tool["name"].get<std::string>(), std::move(*spec));
            }
        }
    }
    return specs;
}

// The text of a tool result. Claude Code's ToolSearch tool answers with tool_reference blocks,
// and the client sends each referenced tool with defer_loading. The API puts the definition of
// a referenced tool where the reference stands, so the server does too. The references in a
// row become one <functions> block with a <function>...</function> line for each tool, as the
// description of ToolSearch says. Each line is the tool's spec as the tools' message writes
// it. A result without references gives the same text as joined_text().
std::string tool_result_text(const Json& content, const ToolSpecs& tools) {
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

// A user turn's content as blocks: texts and tool results. A block that the format has no
// place for becomes the text "[Unsupported type]".
std::vector<ContentBlock> user_blocks(const Json& content, const ToolSpecs& tools) {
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
        const ToolNames referenced = referenced_tools(json);
        for (const Json& tool : json["tools"]) {
            if (auto spec = tool_spec(tool, referenced)) {
                request.chat.tools.push_back(std::move(*spec));
            }
        }
    }

    const ToolSpecs tools = all_tool_specs(json);
    if (json.contains("system")) {
        ChatMessage system{.role = Role::System, .content = system_text(json["system"])};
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
            auto blocks = user_blocks(content, tools);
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
