#include "server/openai.hpp"

#include <format>

namespace macinfer::server {
namespace {

using Json = nlohmann::ordered_json;
using Role = ChatTurn::Role;

constexpr std::string_view kMessagePrefix = "msg_";
constexpr std::string_view kCallPrefix = "call_";
constexpr std::string_view kCompletionPrefix = "chatcmpl-";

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

// The text of a message's content: a string, or an array of parts. Only text parts carry text
// (and refusal parts, in an assistant turn); they join with blank lines, as the Messages API's
// text blocks do. This server reads text only, so an image, audio or file part gets 400.
std::expected<std::string, ApiError> content_text(const Json* content, std::string_view where,
                                                  bool refusals) {
    if (content == nullptr) {
        return std::string();
    }
    if (content->is_string()) {
        return content->get<std::string>();
    }
    if (!content->is_array()) {
        return refuse(std::format("{}.content: a string or an array of text parts", where));
    }
    std::string out;
    for (std::size_t i = 0; i < content->size(); ++i) {
        const Json& part = (*content)[i];
        const std::string_view type = string_field(part, "type");
        std::string_view text;
        if (type == "text") {
            text = string_field(part, "text");
        } else if (type == "refusal" && refusals) {
            text = string_field(part, "refusal");
        } else if (type == "image_url" || type == "input_audio" || type == "file") {
            return refuse(std::format("{}.content[{}]: {} parts are not supported; this server "
                                      "reads text only",
                                      where, i, type));
        } else {
            return refuse(std::format("{}.content[{}]: the part type is text", where, i));
        }
        if (i > 0) {
            out += "\n\n";
        }
        out += text;
    }
    return out;
}

std::expected<std::vector<tokenizer::ToolCall>, ApiError> tool_calls(const Json* calls,
                                                                     std::string_view where) {
    std::vector<tokenizer::ToolCall> out;
    if (calls == nullptr) {
        return out;
    }
    if (!calls->is_array()) {
        return refuse(std::format("{}.tool_calls: an array", where));
    }
    for (std::size_t i = 0; i < calls->size(); ++i) {
        const Json& call = (*calls)[i];
        const std::string place = std::format("{}.tool_calls[{}]", where, i);
        if (const std::string_view type = string_field(call, "type");
            !type.empty() && type != "function") {
            return refuse(place + ".type: function");
        }
        const Json* function = field_ptr(call, "function");
        const std::string_view name = function != nullptr ? string_field(*function, "name") : "";
        if (name.empty()) {
            return refuse(place + ".function.name: a non-empty string");
        }
        const Json* arguments = function != nullptr ? field_ptr(*function, "arguments") : nullptr;
        if (arguments != nullptr && !arguments->is_string()) {
            return refuse(place + ".function.arguments: a JSON object as a string");
        }
        out.push_back({std::string(string_field(call, "id")), std::string(name),
                       arguments != nullptr ? arguments->get<std::string>() : "{}"});
    }
    return out;
}

std::expected<ChatTurn, ApiError> parse_turn(const Json& message, std::size_t index) {
    const std::string where = std::format("messages[{}]", index);
    if (!message.is_object()) {
        return refuse(where + ": an object");
    }
    const std::string_view role = string_field(message, "role");
    ChatTurn turn;
    if (role == "system") {
        turn.role = Role::System;
    } else if (role == "developer") {
        turn.role = Role::Developer;
    } else if (role == "user") {
        turn.role = Role::User;
    } else if (role == "assistant") {
        turn.role = Role::Assistant;
    } else if (role == "tool") {
        turn.role = Role::Tool;
    } else if (role == "function") {
        return refuse(where + ".role: function messages are not supported; send tool messages");
    } else {
        return refuse(where + ".role: system, developer, user, assistant or tool");
    }
    auto text = content_text(field_ptr(message, "content"), where, turn.role == Role::Assistant);
    if (!text) {
        return std::unexpected(text.error());
    }
    turn.text = std::move(*text);
    if (turn.role == Role::Assistant) {
        for (const char* key : {"reasoning_content", "reasoning"}) {
            if (const Json* reasoning = field_ptr(message, key);
                reasoning != nullptr && reasoning->is_string()) {
                turn.reasoning = reasoning->get<std::string>();
                break;
            }
        }
        auto calls = tool_calls(field_ptr(message, "tool_calls"), where);
        if (!calls) {
            return std::unexpected(calls.error());
        }
        turn.tool_calls = std::move(*calls);
        if (field_ptr(message, "function_call") != nullptr) {
            return refuse(where + ".function_call: not supported; send tool_calls");
        }
    }
    if (turn.role == Role::Tool) {
        turn.tool_call_id = std::string(string_field(message, "tool_call_id"));
        if (turn.tool_call_id.empty()) {
            return refuse(where + ".tool_call_id: the id of the call that this result answers");
        }
    }
    return turn;
}

std::expected<Json, ApiError> parse_tool(const Json& tool, std::size_t index) {
    const std::string where = std::format("tools[{}]", index);
    if (string_field(tool, "type") != "function") {
        return refuse(where + ".type: function; this server has no other tools");
    }
    const Json* function = field_ptr(tool, "function");
    const std::string_view name = function != nullptr ? string_field(*function, "name") : "";
    if (name.empty()) {
        return refuse(where + ".function.name: a non-empty string");
    }
    // The order of the Messages API's tools, so the same tool gives the same prompt on both.
    Json out = Json::object();
    out["name"] = name;
    if (const Json* description = field_ptr(*function, "description");
        description != nullptr && description->is_string()) {
        out["description"] = *description;
    }
    if (const Json* parameters = field_ptr(*function, "parameters")) {
        if (!parameters->is_object()) {
            return refuse(where + ".function.parameters: a JSON Schema object");
        }
        out["parameters"] = *parameters;
    }
    return out;
}

std::expected<ToolChoice, ApiError> parse_tool_choice(const Json* choice,
                                                      std::span<const Json> tools) {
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
                                "\"function\": {\"name\": ...}}");
        }
        return refuse("tool_choice: auto, none, required, or a named function");
    }
    const Json* function = field_ptr(*choice, "function");
    if (string_field(*choice, "type") != "function" || function == nullptr) {
        return refuse("tool_choice: auto, none, or a named function");
    }
    out.mode = ToolChoice::Mode::Function;
    out.name = std::string(string_field(*function, "name"));
    for (const Json& tool : tools) {
        if (tool["name"] == out.name) {
            return out;
        }
    }
    return refuse(std::format("tool_choice: the request has no function named \"{}\"", out.name));
}

std::expected<std::optional<int>, ApiError> positive_int(const Json& body, const char* field) {
    const Json* value = field_ptr(body, field);
    if (value == nullptr) {
        return std::nullopt;
    }
    if (!value->is_number_integer() || value->get<long long>() < 1 ||
        value->get<long long>() > 1'000'000'000) {
        return refuse(std::string(field) + ": a positive integer");
    }
    return static_cast<int>(value->get<long long>());
}

// The settings that this server cannot honor. Each one gets 400, so a client never takes a
// silent default for what it asked.
std::optional<ApiError> unsupported(const Json& body) {
    if (const Json* n = field_ptr(body, "n");
        n != nullptr && (!n->is_number_integer() || n->get<long long>() != 1)) {
        return invalid_request("n: this server writes one choice; n must be 1");
    }
    if (const Json* logprobs = field_ptr(body, "logprobs");
        logprobs != nullptr && (!logprobs->is_boolean() || logprobs->get<bool>())) {
        return invalid_request("logprobs: not supported");
    }
    if (const Json* top = field_ptr(body, "top_logprobs");
        top != nullptr && (!top->is_number_integer() || top->get<long long>() != 0)) {
        return invalid_request("top_logprobs: not supported");
    }
    if (const Json* format = field_ptr(body, "response_format");
        format != nullptr && string_field(*format, "type") != "text") {
        return invalid_request(
            "response_format: only text; this server does not constrain the answer to JSON");
    }
    if (field_ptr(body, "audio") != nullptr) {
        return invalid_request("audio: this server writes text only");
    }
    if (const Json* modalities = field_ptr(body, "modalities"); modalities != nullptr) {
        if (!modalities->is_array()) {
            return invalid_request("modalities: an array");
        }
        for (const Json& modality : *modalities) {
            if (modality != "text") {
                return invalid_request("modalities: this server writes text only");
            }
        }
    }
    if (field_ptr(body, "functions") != nullptr || field_ptr(body, "function_call") != nullptr) {
        return invalid_request("functions: not supported; send tools");
    }
    return std::nullopt;
}

} // namespace

std::optional<ToolChoice> required_tool_choice(std::span<const std::string> tool_names) {
    if (tool_names.size() != 1) {
        return std::nullopt;
    }
    return ToolChoice{
        .mode = ToolChoice::Mode::Function, .name = tool_names.front(), .required = true};
}

std::expected<ChatRequest, ApiError> parse_chat_request(std::string_view body) {
    const Json json = Json::parse(body, nullptr, false);
    if (json.is_discarded() || !json.is_object()) {
        return refuse("the body is not a JSON object");
    }
    if (auto error = unsupported(json)) {
        return std::unexpected(std::move(*error));
    }
    ChatRequest request;
    request.model = std::string(string_field(json, "model"));

    const Json* messages = field_ptr(json, "messages");
    if (messages == nullptr || !messages->is_array() || messages->empty()) {
        return refuse("messages: a non-empty array");
    }
    for (std::size_t i = 0; i < messages->size(); ++i) {
        auto turn = parse_turn((*messages)[i], i);
        if (!turn) {
            return std::unexpected(turn.error());
        }
        request.messages.push_back(std::move(*turn));
    }
    if (const Json* tools = field_ptr(json, "tools")) {
        if (!tools->is_array()) {
            return refuse("tools: an array of function tools");
        }
        for (std::size_t i = 0; i < tools->size(); ++i) {
            auto tool = parse_tool((*tools)[i], i);
            if (!tool) {
                return std::unexpected(tool.error());
            }
            request.tools.push_back(std::move(*tool));
        }
    }
    auto choice = parse_tool_choice(field_ptr(json, "tool_choice"), request.tools);
    if (!choice) {
        return std::unexpected(choice.error());
    }
    request.tool_choice = std::move(*choice);

    // max_completion_tokens replaced max_tokens in the API. A client can send either.
    for (const char* field : {"max_tokens", "max_completion_tokens"}) {
        auto limit = positive_int(json, field);
        if (!limit) {
            return std::unexpected(limit.error());
        }
        if (*limit) {
            request.max_tokens = *limit;
        }
    }
    for (const char* field : {"temperature", "top_p"}) {
        if (const Json* value = field_ptr(json, field)) {
            if (!value->is_number() || value->get<double>() < 0) {
                return refuse(std::string(field) + ": a number of 0 or more");
            }
            (std::string_view(field) == "temperature" ? request.temperature : request.top_p) =
                value->get<double>();
        }
    }
    if (const Json* seed = field_ptr(json, "seed")) {
        if (!seed->is_number_integer()) {
            return refuse("seed: an integer");
        }
        // A negative seed keeps its bits: any 64-bit value picks one sequence.
        request.seed = seed->is_number_unsigned()
                           ? seed->get<std::uint64_t>()
                           : static_cast<std::uint64_t>(seed->get<std::int64_t>());
    }
    if (const Json* stop = field_ptr(json, "stop")) {
        const auto add = [&](const Json& value) {
            if (!value.is_string() || value.get_ref<const std::string&>().empty()) {
                return false;
            }
            request.stop.push_back(value.get<std::string>());
            return true;
        };
        bool valid = stop->is_string() ? add(*stop) : stop->is_array();
        if (stop->is_array()) {
            for (const Json& value : *stop) {
                valid = valid && add(value);
            }
        }
        if (!valid) {
            return refuse("stop: a non-empty string or an array of them");
        }
    }
    if (const Json* stream = field_ptr(json, "stream")) {
        if (!stream->is_boolean()) {
            return refuse("stream: true or false");
        }
        request.stream = stream->get<bool>();
    }
    if (const Json* options = field_ptr(json, "stream_options")) {
        const Json* usage = field_ptr(*options, "include_usage");
        request.include_usage = usage != nullptr && usage->is_boolean() && usage->get<bool>();
    }
    if (const Json* effort = field_ptr(json, "reasoning_effort")) {
        if (!effort->is_string()) {
            return refuse("reasoning_effort: a string");
        }
        request.reasoning_effort = effort->get<std::string>();
    }
    if (const Json* thinking = field_ptr(json, "thinking")) {
        const std::string_view type = string_field(*thinking, "type");
        if (type == "enabled" || type == "adaptive") {
            request.thinking = true;
        } else if (type == "disabled") {
            request.thinking = false;
        } else {
            return refuse("thinking.type: enabled or disabled");
        }
    }
    return request;
}

std::string openai_error_body(const ApiError& error) {
    const Json body = {{"error",
                        {{"message", error.message},
                         {"type", error.type},
                         {"param", nullptr},
                         {"code", nullptr}}}};
    return body.dump(-1, ' ', false, Json::error_handler_t::replace);
}

std::string chat_call_id(std::string_view message_id, std::size_t n) {
    const std::string_view digits = message_id.starts_with(kMessagePrefix)
                                        ? message_id.substr(kMessagePrefix.size())
                                        : message_id;
    return std::format("{}{}_{}", kCallPrefix, digits, n);
}

std::string chat_answer_key(std::span<const std::string> tool_call_ids) {
    for (const std::string& id : tool_call_ids) {
        // "call_<digits>_<n>" from chat_call_id().
        const std::size_t last = id.rfind('_');
        if (id.starts_with(kCallPrefix) && last != std::string::npos && last > kCallPrefix.size()) {
            return std::string(kMessagePrefix) +
                   id.substr(kCallPrefix.size(), last - kCallPrefix.size());
        }
    }
    return {};
}

std::string_view finish_reason(std::string_view stop_reason) {
    if (stop_reason == "tool_use") {
        return "tool_calls";
    }
    if (stop_reason == "max_tokens") {
        return "length";
    }
    return "stop"; // end_turn and stop_sequence
}

CompletionStream::CompletionStream(std::string message_id, std::string model, std::int64_t created,
                                   bool include_usage)
    : message_id_(std::move(message_id)), model_(std::move(model)), created_(created),
      include_usage_(include_usage) {
    const std::string_view id = message_id_;
    id_ = std::string(kCompletionPrefix) +
          std::string(id.starts_with(kMessagePrefix) ? id.substr(kMessagePrefix.size()) : id);
}

Json CompletionStream::usage() const {
    return {{"prompt_tokens", prompt_tokens_},
            {"completion_tokens", output_tokens_},
            {"total_tokens", prompt_tokens_ + output_tokens_},
            {"prompt_tokens_details", {{"cached_tokens", cached_tokens_}}}};
}

std::string CompletionStream::chunk(Json delta, const Json& finish) const {
    Json data = {{"id", id_},
                 {"object", "chat.completion.chunk"},
                 {"created", created_},
                 {"model", model_},
                 {"choices", Json::array({{{"index", 0},
                                           {"delta", std::move(delta)},
                                           {"logprobs", nullptr},
                                           {"finish_reason", finish}}})}};
    if (include_usage_) {
        data["usage"] = nullptr; // only the last chunk carries the usage
    }
    return "data: " + data.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n\n";
}

std::string CompletionStream::start(std::int64_t input_tokens, std::int64_t cached_tokens) {
    // OpenAI counts the reused tokens in prompt_tokens, and again in cached_tokens.
    prompt_tokens_ = input_tokens + cached_tokens;
    cached_tokens_ = cached_tokens;
    return chunk({{"role", "assistant"}, {"content", ""}});
}

std::string CompletionStream::reasoning(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    reasoning_ += text;
    return chunk({{"reasoning_content", text}});
}

std::string CompletionStream::answer(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    content_ += text;
    return chunk({{"content", text}});
}

std::string CompletionStream::tool_calls(std::span<const tokenizer::ToolCall> calls) {
    if (calls.empty()) {
        return {};
    }
    Json deltas = Json::array();
    for (const tokenizer::ToolCall& call : calls) {
        const std::size_t index = calls_.size();
        // The parsers give a JSON object. It goes out compact, and as it is in any other case.
        const Json parsed = Json::parse(call.arguments, nullptr, false);
        const std::string arguments =
            parsed.is_discarded() ? call.arguments
                                  : parsed.dump(-1, ' ', false, Json::error_handler_t::replace);
        const Json whole = {{"id", chat_call_id(message_id_, index)},
                            {"type", "function"},
                            {"function", {{"name", call.name}, {"arguments", arguments}}}};
        calls_.push_back(whole);
        Json delta = {{"index", index}};
        for (const auto& [key, value] : whole.items()) {
            delta[key] = value;
        }
        deltas.push_back(std::move(delta));
    }
    return chunk({{"tool_calls", std::move(deltas)}});
}

std::string CompletionStream::finish(std::string_view stop_reason, std::int64_t output_tokens) {
    finish_reason_ = finish_reason(stop_reason);
    output_tokens_ = output_tokens;
    std::string out = chunk(Json::object(), finish_reason_);
    if (include_usage_) {
        const Json data = {
            {"id", id_},       {"object", "chat.completion.chunk"}, {"created", created_},
            {"model", model_}, {"choices", Json::array()},          {"usage", usage()}};
        out += "data: " + data.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n\n";
    }
    out += "data: [DONE]\n\n";
    return out;
}

std::string CompletionStream::error(const ApiError& error) const {
    return "data: " + openai_error_body(error) + "\n\ndata: [DONE]\n\n";
}

std::string CompletionStream::keepalive() {
    return ": keepalive\n\n";
}

Json CompletionStream::completion() const {
    Json message = {{"role", "assistant"}};
    // A turn of calls alone has no content, as OpenAI writes it.
    message["content"] = content_.empty() && !calls_.empty() ? Json(nullptr) : Json(content_);
    if (!reasoning_.empty()) {
        message["reasoning_content"] = reasoning_;
    }
    if (!calls_.empty()) {
        message["tool_calls"] = calls_;
    }
    return {{"id", id_},
            {"object", "chat.completion"},
            {"created", created_},
            {"model", model_},
            {"choices", Json::array({{{"index", 0},
                                      {"message", std::move(message)},
                                      {"logprobs", nullptr},
                                      {"finish_reason", finish_reason_}}})},
            {"usage", usage()}};
}

} // namespace macinfer::server
