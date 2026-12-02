#include "tokenizer/inkling2_chat.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <nlohmann/json.hpp>
#include <utility>

#include "tokenizer/python_json.hpp"

namespace macinfer::tokenizer {
namespace {

using Role = ChatMessage::Role;
using Json = nlohmann::ordered_json;

// The effort names of the template's effort_map, with their numbers.
constexpr std::array<std::pair<std::string_view, double>, 7> kEfforts{{
    {"none", 0.0},
    {"minimal", 0.1},
    {"low", 0.2},
    {"medium", 0.7},
    {"high", 0.9},
    {"xhigh", 0.99},
    {"max", 0.99},
}};

// JSON as the template's tojson filter writes it: Python's json.dumps with ensure_ascii off and
// the separators "," and ":". With sort_keys, every object's keys go in order, at every depth.
// Python escapes the quote, the backslash and the control characters, and keeps the other
// characters as they are. Inkling keeps its own writer: the shared python_json() of DeepSeek-V4
// writes the separators ", " and ": ".
void append_json_string(std::string& out, std::string_view text) {
    static constexpr char kHex[] = "0123456789abcdef";
    out += '"';
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (byte < 0x20) {
                out += "\\u00";
                out += kHex[byte >> 4];
                out += kHex[byte & 0xF];
            } else {
                out += c;
            }
        }
    }
    out += '"';
}

void append_json(std::string& out, const Json& value, bool sort_keys) {
    using Type = Json::value_t;
    switch (value.type()) {
    case Type::null:
        out += "null";
        break;
    case Type::boolean:
        out += value.get<bool>() ? "true" : "false";
        break;
    case Type::number_integer:
        out += std::to_string(value.get<std::int64_t>());
        break;
    case Type::number_unsigned:
        out += std::to_string(value.get<std::uint64_t>());
        break;
    case Type::number_float:
        out += python_float_repr(value.get<double>());
        break;
    case Type::string:
        append_json_string(out, value.get_ref<const std::string&>());
        break;
    case Type::array: {
        out += '[';
        for (std::size_t i = 0; i < value.size(); ++i) {
            if (i > 0) {
                out += ',';
            }
            append_json(out, value[i], sort_keys);
        }
        out += ']';
        break;
    }
    case Type::object: {
        // Python sorts the keys as strings of code points. Bytes of UTF-8 sort the same way.
        std::vector<std::string_view> keys;
        for (const auto& item : value.items()) {
            keys.push_back(item.key());
        }
        if (sort_keys) {
            std::ranges::sort(keys);
        }
        out += '{';
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (i > 0) {
                out += ',';
            }
            append_json_string(out, keys[i]);
            out += ':';
            append_json(out, value.at(std::string(keys[i])), sort_keys);
        }
        out += '}';
        break;
    }
    case Type::binary:
    case Type::discarded:
        out += "null"; // parsed JSON text never holds them
        break;
    }
}

std::string json_text(const Json& value, bool sort_keys) {
    std::string out;
    append_json(out, value, sort_keys);
    return out;
}

// The spec of one tool, {description, name, parameters, type}, with the template's defaults
// for what a tool leaves out.
Result<Json> tool_spec(std::string_view text) {
    const Json tool = Json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (!tool.is_object()) {
        return fail(ErrorCode::InvalidArgument, "a tool must be a JSON object: {}", text);
    }
    const Json& fn = tool.contains("function") ? tool["function"] : tool;
    if (!fn.is_object() || !fn.contains("name") || !fn["name"].is_string()) {
        return fail(ErrorCode::InvalidArgument, "a tool needs a name: {}", text);
    }
    // Jinja's tests: a value that is missing, empty or false takes the default.
    const auto truthy = [](const Json& object, std::string_view key) {
        if (!object.contains(key)) {
            return false;
        }
        const Json& v = object[std::string(key)];
        return !(v.is_null() || (v.is_boolean() && !v.get<bool>()) ||
                 ((v.is_string() || v.is_array() || v.is_object()) && v.empty()) ||
                 (v.is_number() && v.get<double>() == 0.0));
    };
    Json spec = Json::object();
    spec["description"] = truthy(fn, "description") ? fn["description"] : Json("");
    spec["name"] = fn["name"];
    spec["parameters"] = truthy(fn, "parameters") ? fn["parameters"] : Json::object();
    spec["type"] = truthy(tool, "type") ? tool["type"] : Json("function");
    return spec;
}

// The tools' message: the spec of each tool.
Result<std::string> tool_specs(std::span<const std::string> tools) {
    Json specs = Json::array();
    for (const std::string& text : tools) {
        auto spec = tool_spec(text);
        if (!spec) {
            return forward_error(spec);
        }
        specs.push_back(std::move(*spec));
    }
    return json_text(specs, /*sort_keys=*/true);
}

// A call's JSON: {"name":...,"args":{...}}. The top-level keys of the arguments go in order,
// as Jinja's dictsort(case_sensitive=true) gives them. Their values keep their own order.
Result<std::string> call_json(const ToolCall& call) {
    Json args = Json::object();
    if (!call.arguments.empty()) {
        args = Json::parse(call.arguments, nullptr, /*allow_exceptions=*/false);
    }
    if (!args.is_object()) {
        return fail(ErrorCode::InvalidArgument,
                    "the arguments of the call of {} must be a JSON object, got: {}", call.name,
                    call.arguments);
    }
    std::vector<std::string_view> keys;
    for (const auto& item : args.items()) {
        keys.push_back(item.key());
    }
    std::ranges::sort(keys);
    std::string out = "{\"name\":" + json_text(Json(call.name), true) + ",\"args\":{";
    for (std::size_t i = 0; i < keys.size(); ++i) {
        if (i > 0) {
            out += ',';
        }
        append_json_string(out, keys[i]);
        out += ':';
        append_json(out, args.at(std::string(keys[i])), /*sort_keys=*/false);
    }
    return out + "}}";
}

class Pieces {
public:
    void special(std::string_view token) { pieces_.push_back({std::string(token), true}); }
    void text(std::string_view text) {
        if (!text.empty()) {
            pieces_.push_back({std::string(text), false});
        }
    }
    // One message: the role token, the content token, the text and <|end_message|>.
    void message(std::string_view role, std::string_view content, std::string_view text) {
        special(role);
        special(content);
        this->text(text);
        special(kInkling2EndMessage);
    }
    std::size_t size() const { return pieces_.size(); }
    std::vector<Inkling2Piece> take() { return std::move(pieces_); }

private:
    std::vector<Inkling2Piece> pieces_;
};

} // namespace

Result<std::string> inkling2_tool_spec(std::string_view tool) {
    auto spec = tool_spec(tool);
    if (!spec) {
        return forward_error(spec);
    }
    return json_text(*spec, /*sort_keys=*/true);
}

std::optional<std::string> inkling2_effort_text(std::string_view effort) {
    double value = -1.0;
    bool found = false;
    for (const auto& [name, number] : kEfforts) {
        if (effort == name) {
            value = number;
            found = true;
        }
    }
    if (!found) {
        const auto* end = effort.data() + effort.size();
        const auto parsed = std::from_chars(effort.data(), end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
            return std::nullopt;
        }
    }
    if (!(value >= 0.0 && value <= 0.99)) {
        return std::nullopt; // also NaN
    }
    // The template writes 0 as "0" and any other number with Jinja's {{ num }}, Python's repr.
    return value == 0.0 ? std::string("0") : python_float_repr(value);
}

Result<Inkling2Rendered> render_inkling2_turns(std::span<const ChatMessage> messages,
                                               const Inkling2ChatOptions& options) {
    const auto effort = inkling2_effort_text(options.reasoning_effort);
    if (!effort) {
        return fail(ErrorCode::InvalidArgument,
                    "the Inkling effort is none, minimal, low, medium, high, xhigh, max or a "
                    "number from 0 to 0.99, got \"{}\"",
                    options.reasoning_effort);
    }
    Pieces out;
    std::vector<std::pair<std::size_t, std::size_t>> bodies;
    bodies.reserve(messages.size());
    if (!options.tools.empty()) {
        auto specs = tool_specs(options.tools);
        if (!specs) {
            return forward_error(specs);
        }
        out.special(kInkling2System);
        out.text("tool_declare");
        out.special(kInkling2Xml);
        out.text(*specs);
        out.special(kInkling2EndMessage);
    }
    bool effort_written = false;
    const auto write_effort = [&] {
        out.message(kInkling2System, kInkling2Text, "Thinking effort level: " + *effort);
        effort_written = true;
    };
    // A tool message's name: the name of each call with the result's id, as the template finds
    // it in the assistant turns of the whole conversation.
    const auto call_name = [&](std::string_view id) {
        std::string name;
        for (const ChatMessage& turn : messages) {
            for (const ToolCall& call : turn.tool_calls) {
                if (!id.empty() && call.id == id) {
                    name += call.name;
                }
            }
        }
        return name;
    };
    for (const ChatMessage& message : messages) {
        bodies.emplace_back(0, 0);
        if (!message.tools.empty()) {
            return fail(ErrorCode::InvalidArgument,
                        "the Inkling chat format takes its tools in Inkling2ChatOptions::tools");
        }
        if (message.role == Role::Developer) {
            return fail(ErrorCode::Unsupported, "Inkling has no developer messages");
        }
        if ((!message.tool_calls.empty() && message.role != Role::Assistant) ||
            (!message.blocks.empty() && message.role != Role::User)) {
            return fail(ErrorCode::InvalidArgument,
                        "only an assistant message has tool calls, and only a user message has "
                        "blocks");
        }
        if (!effort_written && message.role != Role::System) {
            write_effort();
        }
        if (message.role == Role::System) {
            out.message(kInkling2System, kInkling2Text, message.content);
            continue;
        }
        if (message.role == Role::User) {
            if (message.blocks.empty()) {
                out.message(kInkling2User, kInkling2Text, message.content);
                continue;
            }
            for (const ContentBlock& block : message.blocks) {
                if (block.kind == ContentBlock::Kind::Text) {
                    out.message(kInkling2User, kInkling2Text, block.text);
                } else if (block.kind == ContentBlock::Kind::ToolResult) {
                    out.special(kInkling2Tool);
                    out.text(call_name(block.tool_use_id));
                    out.special(kInkling2Text);
                    out.text(block.text);
                    out.special(kInkling2EndMessage);
                } else {
                    return fail(ErrorCode::Unsupported, "the Inkling chat format has no {} block",
                                block.text);
                }
            }
            continue;
        }
        // An assistant turn: its thinking, its answer, its calls, and the end token. If the
        // turn has thinking or calls, the template leaves an empty answer out.
        const std::size_t first = out.size();
        if (!message.thinking.empty()) {
            out.message(kInkling2Model, kInkling2Thinking, message.thinking);
        }
        if (!message.content.empty() || (message.thinking.empty() && message.tool_calls.empty())) {
            out.message(kInkling2Model, kInkling2Text, message.content);
        }
        for (const ToolCall& call : message.tool_calls) {
            auto json = call_json(call);
            if (!json) {
                return forward_error(json);
            }
            out.special(kInkling2Model);
            out.text(call.name);
            out.special(kInkling2ToolJson);
            out.text(*json);
            out.special(kInkling2EndMessage);
        }
        out.special(kInkling2EndTurn);
        bodies.back() = {first, out.size()};
    }
    if (!effort_written) {
        write_effort();
    }
    return Inkling2Rendered{out.take(), std::move(bodies)};
}

Result<std::vector<Inkling2Piece>> render_inkling2_pieces(std::span<const ChatMessage> messages,
                                                          const Inkling2ChatOptions& options) {
    auto rendered = render_inkling2_turns(messages, options);
    if (!rendered) {
        return forward_error(rendered);
    }
    return std::move(rendered->pieces);
}

Result<std::string> render_inkling2(std::span<const ChatMessage> messages,
                                    const Inkling2ChatOptions& options) {
    auto pieces = render_inkling2_pieces(messages, options);
    if (!pieces) {
        return forward_error(pieces);
    }
    std::string text;
    for (const Inkling2Piece& piece : *pieces) {
        text += piece.text;
    }
    return text;
}

Result<std::vector<std::int32_t>> encode_inkling2_prompt(const BpeTokenizer& tokenizer,
                                                         std::span<const Inkling2Piece> pieces) {
    std::vector<std::int32_t> ids;
    std::string run;
    const auto flush = [&]() -> Status {
        if (run.empty()) {
            return {};
        }
        auto encoded = tokenizer.encode(run, /*allow_special=*/false);
        if (!encoded) {
            return forward_error(encoded);
        }
        ids.insert(ids.end(), encoded->begin(), encoded->end());
        run.clear();
        return {};
    };
    for (const Inkling2Piece& piece : pieces) {
        if (!piece.special && piece.ids.empty()) {
            run += piece.text;
            continue;
        }
        if (auto flushed = flush(); !flushed) {
            return forward_error(flushed);
        }
        if (!piece.ids.empty()) {
            ids.insert(ids.end(), piece.ids.begin(), piece.ids.end());
            continue;
        }
        const auto id = tokenizer.token_id(piece.text);
        if (!id) {
            return fail(ErrorCode::NotFound, "the tokenizer has no added token {}", piece.text);
        }
        ids.push_back(*id);
    }
    if (auto flushed = flush(); !flushed) {
        return forward_error(flushed);
    }
    return ids;
}

} // namespace macinfer::tokenizer
