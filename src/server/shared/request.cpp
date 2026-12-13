// The Anthropic Messages API for the shared server (server/shared/request.hpp; design doc:
// Architecture; `macinfer serve`).
#include "server/shared/request.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <utility>
#include <vector>

#include "server/shared/format.hpp"

namespace macinfer::server::shared {
namespace {

using Json = nlohmann::ordered_json;
using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using Role = ChatMessage::Role;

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
// token, and the checkpoint after the system prompt never serves it. The block is for
// Anthropic's billing, not for the model, so it stays out of the prompt. If real instructions
// follow the billing line in the same block, only that first line leaves.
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

// A tool of the request as the function that a format's tools' message shows: name,
// description and parameters, as compact JSON. The API's own server tools have no function.
std::optional<std::string> function_spec(const Json& tool) {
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
    return function.dump();
}

// The names of the tools that the tool results of the request refer to (tool_reference).
using ToolNames = std::set<std::string, std::less<>>;

ToolNames referenced_tools(const Json& messages) {
    ToolNames names;
    if (!messages.is_array()) {
        return names;
    }
    for (const Json& message : messages) {
        if (string_field(message, "role") != "user") {
            continue;
        }
        const Json* content = field_ptr(message, "content");
        if (content == nullptr || !content->is_array()) {
            continue;
        }
        for (const Json& block : *content) {
            if (string_field(block, "type") != "tool_result") {
                continue;
            }
            const Json* result = field_ptr(block, "content");
            if (result == nullptr || !result->is_array()) {
                continue;
            }
            for (const Json& part : *result) {
                if (string_field(part, "type") == "tool_reference") {
                    const std::string_view name = string_field(part, "tool_name");
                    if (!name.empty()) {
                        names.emplace(name);
                    }
                }
            }
        }
    }
    return names;
}

// A tool of the tools' message. A tool that the client marks for later (defer_loading) joins
// it only when a tool result refers to it. In a test with Claude Code, Inkling-2-Mini knew the
// spec of a deferred tool from a tool result but wrote calls to another tool: a model calls
// the tools of that message. Each time a request refers to a new deferred tool, the start of
// the prompt changes, and the server reads the whole prompt again.
std::optional<std::string> tool_spec(const Json& tool, const ToolNames& referenced) {
    if (!tool.is_object()) {
        return std::nullopt;
    }
    const std::string_view name = string_field(tool, "name");
    if (bool_field(tool, "defer_loading", false) && (name.empty() || !referenced.contains(name))) {
        return std::nullopt;
    }
    return function_spec(tool);
}

// tool_choice of the Messages API (ADR-099), checked against the tools of the tools' message:
//   {"type": "auto"}              the model decides
//   {"type": "none"}              the model writes no call
//   {"type": "tool", "name": X}   the model calls X, when X is a tool of that message
//   {"type": "any"}               the model calls a tool: with one tool, that tool's call
// Before ADR-099 this server ignored tool_choice, so this reader refuses no request. What the
// server cannot force stays auto, as before: "any" with several tools, which no format can
// force for every model (required_tool_choice), a tool that the message does not show, such as
// a deferred tool (ADR-084), and a type that this server does not know. A client that worked
// then still works.
ToolChoice messages_tool_choice(const Json* choice, const std::vector<std::string>& names) {
    ToolChoice out;
    if (choice == nullptr || !choice->is_object()) {
        return out;
    }
    const std::string_view type = string_field(*choice, "type");
    if (type == "none") {
        out.mode = ToolChoice::Mode::None;
    } else if (type == "tool") {
        const std::string_view name = string_field(*choice, "name");
        if (std::ranges::find(names, name) != names.end()) {
            out.mode = ToolChoice::Mode::Function;
            out.name = std::string(name);
        }
    } else if (type == "any") {
        if (auto forced = required_tool_choice(names)) {
            out = std::move(*forced);
        }
    }
    return out;
}

// The spec of each tool of the request by name, deferred tools too, as the tools' message
// writes one spec. Built on first lookup so requests without tool_reference blocks do not
// serialize and re-parse every tool.
class ToolSpecLookup {
public:
    ToolSpecLookup(const Json* tools, const ChatFormat& format) : tools_(tools), format_(&format) {}

    std::optional<std::string_view> find(std::string_view name) {
        if (name.empty()) {
            return std::nullopt;
        }
        if (!built_) {
            built_ = true;
            if (tools_ != nullptr && tools_->is_array()) {
                for (const Json& tool : *tools_) {
                    const auto function = function_spec(tool);
                    if (!function) {
                        continue;
                    }
                    if (auto spec = format_->tool_spec(*function)) {
                        specs_.emplace(std::string(string_field(tool, "name")), std::move(*spec));
                    }
                }
            }
        }
        const auto it = specs_.find(name);
        if (it == specs_.end()) {
            return std::nullopt;
        }
        return std::string_view(it->second);
    }

private:
    const Json* tools_ = nullptr;
    const ChatFormat* format_ = nullptr;
    bool built_ = false;
    std::map<std::string, std::string, std::less<>> specs_;
};

// The text of a tool result. Claude Code's ToolSearch tool answers with tool_reference blocks,
// and the client sends each referenced tool with defer_loading. The API puts the definition of
// a referenced tool where the reference stands, so the server does too. The references in a
// row become one <functions> block with a <function>...</function> line for each tool, as the
// description of ToolSearch says. Each line is the tool's spec as the tools' message writes
// it. A result without references gives the same text as joined_text().
std::string tool_result_text(const Json& content, ToolSpecLookup& tools) {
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

// A user turn's content as blocks: texts and tool results. A block that the format has no
// place for becomes the text "[Unsupported type]".
std::vector<ContentBlock> user_blocks(const Json& content, ToolSpecLookup& tools) {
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
            blocks.push_back(
                {ContentBlock::Kind::Text, "[Unsupported " + std::string(type) + "]", ""});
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

std::expected<MessagesRequest, ApiError> parse_messages_request(std::string_view body,
                                                                const ChatFormat& format) {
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

    // The effort and the thinking mode, as the client sent them: the format checks them.
    if (const Json* output_config = field_ptr(json, "output_config");
        output_config != nullptr && output_config->is_object() &&
        output_config->contains("effort")) {
        const Json& effort = (*output_config)["effort"];
        if (!effort.is_string()) {
            return std::unexpected(invalid_request("output_config.effort: a string"));
        }
        request.effort = effort.get<std::string>();
    }
    if (const Json* thinking = field_ptr(json, "thinking");
        thinking != nullptr && thinking->is_object()) {
        const std::string_view type = string_field(*thinking, "type");
        if (type == "disabled") {
            request.thinking = false;
        } else if (type == "enabled" || type == "adaptive") {
            request.thinking = true;
        }
    }
    const Json* messages_json = field_ptr(json, "messages");
    if (messages_json == nullptr || !messages_json->is_array() || messages_json->empty()) {
        return std::unexpected(invalid_request("messages: a non-empty array"));
    }
    const Json* tools_json = field_ptr(json, "tools");
    std::vector<std::string> tool_names; // the tools that the tools' message shows
    if (tools_json != nullptr && tools_json->is_array()) {
        const ToolNames referenced =
            format.referenced_tools_join() ? referenced_tools(*messages_json) : ToolNames{};
        for (const Json& tool : *tools_json) {
            if (auto spec = tool_spec(tool, referenced)) {
                request.tools.push_back(std::move(*spec));
                tool_names.emplace_back(string_field(tool, "name"));
            }
        }
    }
    request.tool_choice = messages_tool_choice(field_ptr(json, "tool_choice"), tool_names);

    ToolSpecLookup tools(tools_json, format);
    if (const Json* system_field = field_ptr(json, "system")) {
        ChatMessage system{.role = Role::System, .content = system_text(*system_field)};
        if (!system.content.empty()) {
            request.messages.push_back(std::move(system));
            request.answer_keys.emplace_back();
        }
    }

    for (const Json& message : *messages_json) {
        const std::string_view role = string_field(message, "role");
        const Json* content = field_ptr(message, "content");
        if (role == "user") {
            auto blocks = content != nullptr
                              ? user_blocks(*content, tools)
                              : std::vector<ContentBlock>{{ContentBlock::Kind::Text, "", ""}};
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
            std::string text = content != nullptr ? joined_text(*content) : std::string();
            if (!text.empty()) {
                request.messages.push_back(
                    ChatMessage{.role = Role::System, .content = std::move(text)});
                request.answer_keys.emplace_back();
            }
            continue;
        }
        if (role != "assistant") {
            return std::unexpected(
                invalid_request("messages: the role is user, assistant or system"));
        }
        const auto prev = std::find_if(request.messages.rbegin(), request.messages.rend(),
                                       [](const ChatMessage& m) { return m.role != Role::System; });
        if (prev != request.messages.rend() && prev->role == Role::Assistant) {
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
                    if (input != nullptr && !input->is_object()) {
                        return std::unexpected(invalid_request(
                            "messages: the input of a tool_use block is an object"));
                    }
                    turn.tool_calls.push_back({id, std::string(string_field(block, "name")),
                                               input != nullptr ? input->dump() : "{}"});
                    tool_ids.push_back(std::move(id));
                }
                // redacted_thinking and the API's server blocks have no place in the format.
            }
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

} // namespace macinfer::server::shared
