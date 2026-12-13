// The OpenAI Responses API: the request reader and the event writer (design doc:
// Architecture; `macinfer serve`, ADR-090).
#include "server/responses.hpp"

#include <format>
#include <set>

namespace macinfer::server {
namespace {

using Json = nlohmann::ordered_json;
using Role = ChatTurn::Role;

constexpr std::string_view kMessagePrefix = "msg_";

const Json* field_ptr(const Json& object, std::string_view key) {
    if (!object.is_object()) {
        return nullptr;
    }
    const auto it = object.find(key);
    return it == object.end() || it->is_null() ? nullptr : &*it;
}

std::string_view string_field(const Json& object, std::string_view key) {
    const Json* value = field_ptr(object, key);
    return value != nullptr && value->is_string()
               ? std::string_view(value->get_ref<const std::string&>())
               : std::string_view();
}

std::unexpected<ApiError> refuse(std::string message) {
    return std::unexpected(invalid_request(std::move(message)));
}

// The text of a message's content or of a call's output: a string, or an array of parts. The
// text parts join with blank lines, as in a Chat Completions request. This server reads text
// only, so an image, file or audio part of a message gets 400. In a call's output
// (`tool_output`) it becomes a short note instead: the client sends that output again in every
// later request, so a 400 would stop the whole conversation.
std::expected<std::string, ApiError> content_text(const Json* content, std::string_view where,
                                                  bool tool_output) {
    if (content == nullptr) {
        return std::string();
    }
    if (content->is_string()) {
        return content->get<std::string>();
    }
    if (!content->is_array()) {
        return refuse(std::format("{}: a string or an array of text parts", where));
    }
    std::string out;
    for (std::size_t i = 0; i < content->size(); ++i) {
        const Json& part = (*content)[i];
        const std::string_view type = string_field(part, "type");
        std::string_view text;
        if (type == "input_text" || type == "output_text" || type == "text") {
            text = string_field(part, "text");
        } else if (type == "refusal") {
            text = string_field(part, "refusal");
        } else if ((type == "input_image" || type == "input_file" || type == "input_audio") &&
                   tool_output) {
            text = type == "input_image"  ? "(an image: this model reads text only)"
                   : type == "input_file" ? "(a file: this model reads text only)"
                                          : "(audio: this model reads text only)";
        } else if (type == "input_image" || type == "input_file" || type == "input_audio") {
            return refuse(std::format("{}[{}]: {} parts are not supported; this server reads "
                                      "text only",
                                      where, i, type));
        } else {
            return refuse(std::format("{}[{}].type: input_text or output_text", where, i));
        }
        if (i > 0) {
            out += "\n\n";
        }
        out += text;
    }
    return out;
}

// Adds one text to another, with a blank line between, as text parts join.
void join(std::string& to, std::string_view text) {
    if (text.empty()) {
        return;
    }
    if (!to.empty()) {
        to += "\n\n";
    }
    to += text;
}

// The assistant turn that an output item of an earlier answer belongs to: the last turn if it
// is the assistant's, else a new one. Reasoning, messages and calls in a row are one answer.
ChatTurn& assistant_turn(std::vector<ChatTurn>& turns) {
    if (turns.empty() || turns.back().role != Role::Assistant) {
        turns.push_back({.role = Role::Assistant});
    }
    return turns.back();
}

// The reasoning of a reasoning item, if this server wrote it. The text of encrypted_content
// after the prefix is the model's own reasoning. A reasoning_text part is the same text, from
// a client that keeps the content and drops encrypted_content. A summary is not the reasoning,
// so it adds nothing.
std::string reasoning_text(const Json& item) {
    if (const std::string_view sealed = string_field(item, "encrypted_content");
        sealed.starts_with(kReasoningPrefix)) {
        return std::string(sealed.substr(kReasoningPrefix.size()));
    }
    std::string out;
    if (const Json* content = field_ptr(item, "content");
        content != nullptr && content->is_array()) {
        for (const Json& part : *content) {
            if (string_field(part, "type") == "reasoning_text") {
                out += string_field(part, "text");
            }
        }
    }
    return out;
}

// A function tool as the Chat Completions route keeps it: {"name", "description",
// "parameters"}, in that order, so the same tool gives the same prompt on every API.
std::expected<Json, ApiError> function_tool(const Json& tool, std::string_view where) {
    const std::string_view name = string_field(tool, "name");
    if (name.empty()) {
        return refuse(std::string(where) + ".name: a non-empty string");
    }
    Json out = Json::object();
    out["name"] = name;
    if (const Json* description = field_ptr(tool, "description");
        description != nullptr && description->is_string()) {
        out["description"] = *description;
    }
    if (const Json* parameters = field_ptr(tool, "parameters")) {
        if (!parameters->is_object()) {
            return refuse(std::string(where) + ".parameters: a JSON Schema object");
        }
        out["parameters"] = *parameters;
    }
    return out;
}

// The model's name of a namespace's tool when another tool has its own name. Codex groups
// tools in namespaces so that two of them can share a name, for example the tools of two MCP
// servers.
std::string qualified_name(std::string_view space, std::string_view name) {
    return std::format("{}__{}", space, name);
}

bool has_tool(const ResponsesRequest& request, std::string_view name) {
    for (const Json& tool : request.chat.tools) {
        if (tool["name"] == name) {
            return true;
        }
    }
    return false;
}

// The name that the model sees for the tool `name` of the namespace `space` (empty: no
// namespace), or empty when the request has no such tool.
std::string model_name(const ResponsesRequest& request, std::string_view space,
                       std::string_view name) {
    if (space.empty()) {
        return has_tool(request, name) && !request.origins.contains(name) ? std::string(name)
                                                                          : std::string();
    }
    for (const auto& [seen, origin] : request.origins) {
        if (origin.space == space && origin.name == name) {
            return seen;
        }
    }
    return {};
}

// Adds one function tool. `reserved` holds the names of the function tools outside
// namespaces in the same list, which a namespace's tool never takes. `again`: a tool that the
// request has already is skipped, because Codex can repeat tools in additional_tools items.
std::expected<void, ApiError> add_function(ResponsesRequest& request, const Json& tool,
                                           const std::string& where, std::string_view space,
                                           const std::set<std::string, std::less<>>& reserved,
                                           bool again) {
    auto function = function_tool(tool, where);
    if (!function) {
        return std::unexpected(function.error());
    }
    const std::string name = (*function)["name"].get<std::string>();
    if (again && !model_name(request, space, name).empty()) {
        return {};
    }
    std::string seen = name;
    if (!space.empty() && (reserved.contains(name) || has_tool(request, name))) {
        seen = qualified_name(space, name);
    }
    if (has_tool(request, seen)) {
        return refuse(std::format("{}: two tools are named \"{}\"", where, seen));
    }
    if (!space.empty()) {
        request.origins.emplace(seen, ToolOrigin{std::string(space), name});
        (*function)["name"] = seen;
    }
    request.chat.tools.push_back(std::move(*function));
    return {};
}

// Adds a list of tools: the request's tools, or those of an additional_tools item (`again`).
std::expected<void, ApiError> add_tools(const Json& tools, std::string_view where,
                                        ResponsesRequest& request, bool again) {
    if (!tools.is_array()) {
        return refuse(std::string(where) + ": an array");
    }
    std::set<std::string, std::less<>> reserved;
    for (const Json& tool : tools) {
        if (string_field(tool, "type") == "function" && !string_field(tool, "name").empty()) {
            reserved.emplace(string_field(tool, "name"));
        }
    }
    for (std::size_t i = 0; i < tools.size(); ++i) {
        const Json& tool = tools[i];
        const std::string place = std::format("{}[{}]", where, i);
        const std::string_view type = string_field(tool, "type");
        if (type == "function") {
            if (auto added = add_function(request, tool, place, {}, reserved, again); !added) {
                return added;
            }
        } else if (type == "namespace") {
            const std::string_view space = string_field(tool, "name");
            const Json* inner = field_ptr(tool, "tools");
            if (space.empty() || inner == nullptr || !inner->is_array()) {
                return refuse(place + ": a namespace needs a name and an array of tools");
            }
            for (std::size_t j = 0; j < inner->size(); ++j) {
                const std::string at = std::format("{}.tools[{}]", place, j);
                if (string_field((*inner)[j], "type") != "function") {
                    return refuse(at + ".type: function");
                }
                if (auto added = add_function(request, (*inner)[j], at, space, reserved, again);
                    !added) {
                    return added;
                }
            }
        } else if (type == "web_search" || type == "web_search_preview") {
            // Codex offers it in every request. This server cannot search the web, so the
            // model does not see the tool.
            continue;
        } else {
            return refuse(std::format("{}.type: {} tools are not supported; this server runs "
                                      "function tools",
                                      place, type));
        }
    }
    return {};
}

std::expected<void, ApiError> parse_item(const Json& item, std::size_t index,
                                         ResponsesRequest& request) {
    std::vector<ChatTurn>& turns = request.chat.messages;
    const std::string where = std::format("input[{}]", index);
    if (!item.is_object()) {
        return refuse(where + ": an object");
    }
    std::string_view type = string_field(item, "type");
    // A message may leave out its type: {"role": "user", "content": "Hi"}.
    if (type.empty() && field_ptr(item, "role") != nullptr) {
        type = "message";
    }
    if (type == "message") {
        const std::string_view role = string_field(item, "role");
        auto text = content_text(field_ptr(item, "content"), where + ".content", false);
        if (!text) {
            return std::unexpected(text.error());
        }
        if (role == "assistant") {
            join(assistant_turn(turns).text, *text);
            return {};
        }
        ChatTurn turn{.text = std::move(*text)};
        if (role == "system") {
            turn.role = Role::System;
        } else if (role == "developer") {
            turn.role = Role::Developer;
        } else if (role == "user") {
            turn.role = Role::User;
        } else {
            return refuse(where + ".role: system, developer, user or assistant");
        }
        turns.push_back(std::move(turn));
        return {};
    }
    if (type == "reasoning") {
        if (const std::string text = reasoning_text(item); !text.empty()) {
            ChatTurn& turn = assistant_turn(turns);
            std::string reasoning = turn.reasoning.value_or("");
            join(reasoning, text);
            turn.reasoning = std::move(reasoning);
        }
        return {};
    }
    if (type == "function_call") {
        const std::string_view call_id = string_field(item, "call_id");
        const std::string_view name = string_field(item, "name");
        if (call_id.empty() || name.empty()) {
            return refuse(where + ": a function_call needs its call_id and name");
        }
        const Json* arguments = field_ptr(item, "arguments");
        if (arguments != nullptr && !arguments->is_string()) {
            return refuse(where + ".arguments: a JSON object as a string");
        }
        // The name that the model wrote: a namespace's tool can have its namespace in it.
        std::string seen = model_name(request, string_field(item, "namespace"), name);
        if (seen.empty()) {
            seen = name;
        }
        assistant_turn(turns).tool_calls.push_back(
            {std::string(call_id), std::move(seen),
             arguments != nullptr ? arguments->get<std::string>() : "{}"});
        return {};
    }
    if (type == "function_call_output") {
        const std::string_view call_id = string_field(item, "call_id");
        if (call_id.empty()) {
            return refuse(where + ".call_id: the id of the call that this result answers");
        }
        auto text = content_text(field_ptr(item, "output"), where + ".output", true);
        if (!text) {
            return std::unexpected(text.error());
        }
        turns.push_back(
            {.role = Role::Tool, .text = std::move(*text), .tool_call_id = std::string(call_id)});
        return {};
    }
    if (type == "additional_tools") {
        const Json* tools = field_ptr(item, "tools");
        if (tools == nullptr) {
            return {};
        }
        return add_tools(*tools, where + ".tools", request, /*again=*/true);
    }
    if (type == "configuration_update") {
        return {}; // the request's own reasoning field sets the effort
    }
    if (type == "compaction" || type == "context_compaction" || type == "compaction_trigger") {
        return refuse(std::format(
            "{}.type: {}: this server cannot compact a conversation; leave "
            "capabilities.remote_compaction unset in the Codex provider, so Codex compacts with "
            "a normal turn",
            where, type));
    }
    if (type == "item_reference") {
        return refuse(where + ": this server keeps no responses; send the items themselves");
    }
    return refuse(std::format("{}.type: {} items are not supported; this server reads message, "
                              "reasoning, function_call and function_call_output",
                              where, type));
}

std::expected<ToolChoice, ApiError> parse_tool_choice(const Json* choice,
                                                      const std::vector<Json>& tools) {
    ToolChoice out;
    if (choice == nullptr) {
        return out;
    }
    if (choice->is_string()) {
        const std::string& mode = choice->get_ref<const std::string&>();
        if (mode == "auto") {
            return out;
        }
        if (mode == "none") {
            out.mode = ToolChoice::Mode::None;
            return out;
        }
        if (mode == "required") {
            // The safety reviewer of fx sends it with its one decision tool (ADR-099).
            std::vector<std::string> names;
            for (const Json& tool : tools) {
                names.push_back(tool["name"].get<std::string>());
            }
            if (auto forced = required_tool_choice(names)) {
                return *forced;
            }
            return refuse(tools.empty()
                              ? "tool_choice: required needs a function tool in tools"
                              : "tool_choice: required works with one function tool; with "
                                "several, name the function, as in {\"type\": \"function\", "
                                "\"name\": ...}");
        }
        return refuse("tool_choice: auto, none, required, or a named function");
    }
    if (string_field(*choice, "type") != "function") {
        return refuse("tool_choice: auto, none, required, or a named function");
    }
    out.mode = ToolChoice::Mode::Function;
    out.name = std::string(string_field(*choice, "name"));
    for (const Json& tool : tools) {
        if (tool["name"] == out.name) {
            return out;
        }
    }
    return refuse(std::format("tool_choice: the request has no function named \"{}\"", out.name));
}

// The settings that this server cannot honor. Each one gets 400, so a client never takes a
// silent default for what it asked.
std::optional<ApiError> unsupported(const Json& body) {
    if (field_ptr(body, "previous_response_id") != nullptr ||
        field_ptr(body, "conversation") != nullptr) {
        return invalid_request("previous_response_id and conversation: this server keeps no "
                               "responses; send the whole conversation in input");
    }
    if (const Json* background = field_ptr(body, "background");
        background != nullptr && (!background->is_boolean() || background->get<bool>())) {
        return invalid_request("background: not supported; this server answers at once");
    }
    if (field_ptr(body, "prompt") != nullptr) {
        return invalid_request("prompt: stored prompts are not supported");
    }
    if (const Json* text = field_ptr(body, "text")) {
        if (const Json* format = field_ptr(*text, "format");
            format != nullptr && string_field(*format, "type") != "text") {
            return invalid_request(
                "text.format: only text; this server does not constrain the answer to JSON");
        }
    }
    if (const Json* top = field_ptr(body, "top_logprobs");
        top != nullptr && (!top->is_number_integer() || top->get<long long>() != 0)) {
        return invalid_request("top_logprobs: not supported");
    }
    return std::nullopt;
}

} // namespace

std::expected<ResponsesRequest, ApiError> parse_responses_request(std::string_view body) {
    const Json json = Json::parse(body, nullptr, false);
    if (json.is_discarded() || !json.is_object()) {
        return refuse("the body is not a JSON object");
    }
    if (auto error = unsupported(json)) {
        return std::unexpected(std::move(*error));
    }
    ResponsesRequest out;
    ChatRequest& chat = out.chat;
    chat.model = std::string(string_field(json, "model"));

    if (const Json* instructions = field_ptr(json, "instructions")) {
        if (!instructions->is_string()) {
            return refuse("instructions: a string");
        }
        if (!instructions->get_ref<const std::string&>().empty()) {
            chat.messages.push_back(
                {.role = Role::System, .text = instructions->get<std::string>()});
        }
    }
    // The tools first: a call in the input names a tool by the name that the model sees.
    if (const Json* tools = field_ptr(json, "tools")) {
        if (auto added = add_tools(*tools, "tools", out, /*again=*/false); !added) {
            return std::unexpected(added.error());
        }
    }
    const Json* input = field_ptr(json, "input");
    if (input != nullptr && input->is_string()) {
        chat.messages.push_back({.role = Role::User, .text = input->get<std::string>()});
    } else if (input != nullptr && input->is_array() && !input->empty()) {
        for (std::size_t i = 0; i < input->size(); ++i) {
            if (auto parsed = parse_item((*input)[i], i, out); !parsed) {
                return std::unexpected(parsed.error());
            }
        }
    } else {
        return refuse("input: a string or a non-empty array of items");
    }

    auto choice = parse_tool_choice(field_ptr(json, "tool_choice"), chat.tools);
    if (!choice) {
        return std::unexpected(choice.error());
    }
    chat.tool_choice = std::move(*choice);

    if (const Json* limit = field_ptr(json, "max_output_tokens")) {
        if (!limit->is_number_integer() || limit->get<long long>() < 1 ||
            limit->get<long long>() > 1'000'000'000) {
            return refuse("max_output_tokens: a positive integer");
        }
        chat.max_tokens = static_cast<int>(limit->get<long long>());
    }
    for (const char* field : {"temperature", "top_p"}) {
        if (const Json* value = field_ptr(json, field)) {
            if (!value->is_number() || value->get<double>() < 0) {
                return refuse(std::string(field) + ": a number of 0 or more");
            }
            (std::string_view(field) == "temperature" ? chat.temperature : chat.top_p) =
                value->get<double>();
        }
    }
    if (const Json* stream = field_ptr(json, "stream")) {
        if (!stream->is_boolean()) {
            return refuse("stream: true or false");
        }
        chat.stream = stream->get<bool>();
    }
    Json reasoning = {{"effort", nullptr}, {"summary", nullptr}};
    if (const Json* settings = field_ptr(json, "reasoning")) {
        if (const Json* effort = field_ptr(*settings, "effort")) {
            if (!effort->is_string()) {
                return refuse("reasoning.effort: a string");
            }
            chat.reasoning_effort = effort->get<std::string>();
            reasoning["effort"] = *effort;
        }
        if (const Json* summary = field_ptr(*settings, "summary")) {
            reasoning["summary"] = *summary;
        }
    }
    if (const Json* include = field_ptr(json, "include");
        include != nullptr && include->is_array()) {
        for (const Json& name : *include) {
            out.encrypted_reasoning =
                out.encrypted_reasoning || name == "reasoning.encrypted_content";
        }
    }

    Json choice_echo = "auto";
    if (chat.tool_choice.mode == ToolChoice::Mode::None) {
        choice_echo = "none";
    } else if (chat.tool_choice.required) {
        choice_echo = "required";
    } else if (chat.tool_choice.mode == ToolChoice::Mode::Function) {
        choice_echo = {{"type", "function"}, {"name", chat.tool_choice.name}};
    }
    const Json* parallel = field_ptr(json, "parallel_tool_calls");
    out.echo = {{"tool_choice", std::move(choice_echo)},
                {"parallel_tool_calls",
                 parallel != nullptr && parallel->is_boolean() ? parallel->get<bool>() : true},
                {"max_output_tokens", chat.max_tokens ? Json(*chat.max_tokens) : Json(nullptr)},
                {"temperature", chat.temperature ? Json(*chat.temperature) : Json(nullptr)},
                {"top_p", chat.top_p ? Json(*chat.top_p) : Json(nullptr)},
                {"reasoning", std::move(reasoning)}};
    return out;
}

ResponseStream::ResponseStream(std::string message_id, std::string model, std::int64_t created,
                               const ResponsesRequest& request)
    : message_id_(std::move(message_id)), model_(std::move(model)), created_(created),
      origins_(request.origins), encrypted_reasoning_(request.encrypted_reasoning),
      echo_(request.echo) {
    const std::string_view id = message_id_;
    digits_ = std::string(id.starts_with(kMessagePrefix) ? id.substr(kMessagePrefix.size()) : id);
    id_ = "resp_" + digits_;
}

std::string ResponseStream::event(std::string_view type, Json fields) {
    Json data = {{"type", type}, {"sequence_number", sequence_++}};
    for (auto& [key, value] : fields.items()) {
        data[key] = std::move(value);
    }
    return std::format("event: {}\ndata: {}\n\n", type,
                       data.dump(-1, ' ', false, Json::error_handler_t::replace));
}

std::string ResponseStream::begin() {
    if (begun_) {
        return {};
    }
    begun_ = true;
    return event("response.created", {{"response", object("in_progress")}}) +
           event("response.in_progress", {{"response", object("in_progress")}});
}

std::string ResponseStream::open(Item item) {
    if (open_ == item) {
        return {};
    }
    std::string out = close();
    open_ = item;
    open_text_.clear();
    const std::size_t index = output_.size();
    if (item == Item::Reasoning) {
        open_id_ = std::format("rs_{}_{}", digits_, index);
        out += event(
            "response.output_item.added",
            {{"output_index", index},
             {"item", {{"type", "reasoning"}, {"id", open_id_}, {"summary", Json::array()}}}});
    } else {
        open_id_ = std::format("msg_{}_{}", digits_, index);
        out += event("response.output_item.added", {{"output_index", index},
                                                    {"item",
                                                     {{"type", "message"},
                                                      {"id", open_id_},
                                                      {"status", "in_progress"},
                                                      {"role", "assistant"},
                                                      {"content", Json::array()}}}});
        out += event(
            "response.content_part.added",
            {{"item_id", open_id_},
             {"output_index", index},
             {"content_index", 0},
             {"part", {{"type", "output_text"}, {"text", ""}, {"annotations", Json::array()}}}});
    }
    return out;
}

std::string ResponseStream::close() {
    const std::size_t index = output_.size();
    std::string out;
    if (open_ == Item::Reasoning) {
        out += event("response.reasoning_text.done", {{"item_id", open_id_},
                                                      {"output_index", index},
                                                      {"content_index", 0},
                                                      {"text", open_text_}});
        Json item = {
            {"type", "reasoning"},
            {"id", open_id_},
            {"summary", Json::array()},
            {"content", Json::array({{{"type", "reasoning_text"}, {"text", open_text_}}})}};
        if (encrypted_reasoning_) {
            item["encrypted_content"] = std::string(kReasoningPrefix) + open_text_;
        }
        out += event("response.output_item.done", {{"output_index", index}, {"item", item}});
        output_.push_back(std::move(item));
    } else if (open_ == Item::Message) {
        const Json part = {
            {"type", "output_text"}, {"text", open_text_}, {"annotations", Json::array()}};
        out += event("response.output_text.done", {{"item_id", open_id_},
                                                   {"output_index", index},
                                                   {"content_index", 0},
                                                   {"text", open_text_},
                                                   {"logprobs", Json::array()}});
        out += event(
            "response.content_part.done",
            {{"item_id", open_id_}, {"output_index", index}, {"content_index", 0}, {"part", part}});
        Json item = {{"type", "message"},
                     {"id", open_id_},
                     {"status", "completed"},
                     {"role", "assistant"},
                     {"content", Json::array({part})}};
        out += event("response.output_item.done", {{"output_index", index}, {"item", item}});
        output_.push_back(std::move(item));
    }
    open_ = Item::None;
    return out;
}

std::string ResponseStream::start(std::int64_t input_tokens, std::int64_t cached_tokens) {
    // OpenAI counts the reused tokens in input_tokens, and again in cached_tokens.
    prompt_tokens_ = input_tokens + cached_tokens;
    cached_tokens_ = cached_tokens;
    return begin();
}

std::string ResponseStream::reasoning(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    std::string out = begin() + open(Item::Reasoning);
    open_text_ += text;
    out += event("response.reasoning_text.delta", {{"item_id", open_id_},
                                                   {"output_index", output_.size()},
                                                   {"content_index", 0},
                                                   {"delta", text}});
    return out;
}

std::string ResponseStream::answer(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    std::string out = begin() + open(Item::Message);
    open_text_ += text;
    out += event("response.output_text.delta", {{"item_id", open_id_},
                                                {"output_index", output_.size()},
                                                {"content_index", 0},
                                                {"delta", text},
                                                {"logprobs", Json::array()}});
    return out;
}

std::string ResponseStream::tool_calls(std::span<const tokenizer::ToolCall> calls) {
    if (calls.empty()) {
        return {};
    }
    std::string out = begin() + close();
    for (const tokenizer::ToolCall& call : calls) {
        const std::size_t index = output_.size();
        // The call_id of the Chat Completions route, so the answer memory finds the answer by
        // the ids of its calls when the client sends it back.
        const std::string call_id = chat_call_id(message_id_, calls_++);
        const std::string item_id = std::format("fc_{}_{}", digits_, index);
        // The parsers give a JSON object. It goes out compact, and as it is in any other case.
        const Json parsed = Json::parse(call.arguments, nullptr, false);
        const std::string arguments =
            parsed.is_discarded() ? call.arguments
                                  : parsed.dump(-1, ' ', false, Json::error_handler_t::replace);
        Json item = {{"type", "function_call"}, {"id", item_id},   {"call_id", call_id},
                     {"name", call.name},       {"arguments", ""}, {"status", "in_progress"}};
        // A namespace's tool goes back with its own name and its namespace.
        if (const auto origin = origins_.find(call.name); origin != origins_.end()) {
            item["name"] = origin->second.name;
            item["namespace"] = origin->second.space;
        }
        out += event("response.output_item.added", {{"output_index", index}, {"item", item}});
        out += event("response.function_call_arguments.delta",
                     {{"item_id", item_id}, {"output_index", index}, {"delta", arguments}});
        out += event("response.function_call_arguments.done",
                     {{"item_id", item_id}, {"output_index", index}, {"arguments", arguments}});
        item["arguments"] = arguments;
        item["status"] = "completed";
        out += event("response.output_item.done", {{"output_index", index}, {"item", item}});
        output_.push_back(std::move(item));
    }
    return out;
}

std::string ResponseStream::finish(std::string_view stop_reason, std::int64_t output_tokens) {
    output_tokens_ = output_tokens;
    std::string out = begin() + close();
    // The token limit leaves the answer incomplete. Every other end completes it.
    status_ = stop_reason == "max_tokens" ? "incomplete" : "completed";
    out += event(status_ == "completed" ? "response.completed" : "response.incomplete",
                 {{"response", object(status_)}});
    return out;
}

std::string ResponseStream::error(const ApiError& error) {
    status_ = "failed";
    // Codex retries a failed response unless its code says not to. A cancelled request must
    // stay cancelled: invalid_prompt is a code that Codex shows without a retry. An overload
    // gets the code that Codex waits on before it tries again.
    const std::string code = error.status == 499   ? "invalid_prompt"
                             : error.status == 529 ? "server_is_overloaded"
                                                   : error.type;
    error_ = {{"type", error.type}, {"code", code}, {"message", error.message}};
    return begin() + event("response.failed", {{"response", object(status_)}});
}

std::string ResponseStream::keepalive() {
    if (!begun_) {
        return begin();
    }
    return event("response.in_progress", {{"response", object("in_progress")}});
}

Json ResponseStream::object(std::string_view status) const {
    // The response leaves out the request's instructions and tools: the client has them, and
    // the tools of an agent are tens of kilobytes in every event.
    Json out = {{"id", id_},
                {"object", "response"},
                {"created_at", created_},
                {"status", status},
                {"error", status == "failed" ? error_ : Json(nullptr)},
                {"incomplete_details",
                 status == "incomplete" ? Json{{"reason", "max_output_tokens"}} : Json(nullptr)},
                {"model", model_},
                {"output", status == "in_progress" ? Json::array() : output_},
                {"previous_response_id", nullptr},
                {"store", false},
                {"text", {{"format", {{"type", "text"}}}}},
                {"truncation", "disabled"},
                {"metadata", Json::object()}};
    for (const auto& [key, value] : echo_.items()) {
        out[key] = value;
    }
    if (status == "completed" || status == "incomplete") {
        out["usage"] = {{"input_tokens", prompt_tokens_},
                        {"input_tokens_details", {{"cached_tokens", cached_tokens_}}},
                        {"output_tokens", output_tokens_},
                        {"total_tokens", prompt_tokens_ + output_tokens_}};
    } else {
        out["usage"] = nullptr;
    }
    return out;
}

} // namespace macinfer::server
