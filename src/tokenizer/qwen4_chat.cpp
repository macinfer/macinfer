// The chat format of Qwen 4 (tokenizer/qwen4_chat.hpp; design doc: Repository layout,
// tokenizer/). A port of Qwen4ChatEncoder.encode in the release's encoding_qwen4.py.
#include "tokenizer/qwen4_chat.hpp"

#include <algorithm>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <utility>

#include "tokenizer/python_json.hpp"

namespace macinfer::tokenizer {
namespace {

using Json = nlohmann::ordered_json;

// A turn of the reference's message list.
struct Turn {
    enum class Role { System, User, Assistant, Tool };
    Role role = Role::User;
    std::string content;
    std::string reasoning;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id; // a tool turn: the call that it answers
    std::size_t message = 0;  // the index of the message that it comes from
};

class Writer {
public:
    // _sp: a segment that the format writes. Empty text gives no segment.
    void control(std::string_view text) {
        if (!text.empty()) {
            pieces.push_back({std::string(text), true});
        }
    }
    // _dt: a segment of data, with no control tokens.
    void data(std::string_view text) {
        if (!text.empty()) {
            pieces.push_back({std::string(text), false});
        }
    }
    std::vector<Qwen4Piece> pieces;
};

// Python's str.strip() for the ASCII characters that str.isspace() takes: the blank, \t to \r,
// and the separators \x1c to \x1f. Its non-ASCII spaces, such as U+00A0, stay.
std::string strip(std::string_view text) {
    const auto is_space = [](char c) {
        return c == ' ' || (c >= '\t' && c <= '\r') || (c >= '\x1c' && c <= '\x1f');
    };
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && is_space(text[begin])) {
        ++begin;
    }
    while (end > begin && is_space(text[end - 1])) {
        --end;
    }
    return std::string(text.substr(begin, end - begin));
}

// _normalize_tools: every tool as {"type": "function", "function": {...}}.
Result<std::vector<Json>> normalize_tools(std::span<const std::string> tools) {
    std::vector<Json> out;
    for (const std::string& text : tools) {
        Json tool = Json::parse(text, nullptr, false);
        if (tool.is_discarded() || !tool.is_object()) {
            return fail(ErrorCode::InvalidArgument, "a tool is not a JSON object");
        }
        if (tool.value("type", "") == "function" && tool.contains("function")) {
            out.push_back(std::move(tool));
        } else if (tool.contains("function")) {
            out.push_back(Json{{"type", "function"}, {"function", tool["function"]}});
        } else {
            out.push_back(Json{{"type", "function"}, {"function", std::move(tool)}});
        }
    }
    return out;
}

// The reference's message list from the shared messages: a developer message is a system
// turn, and a user message with blocks gives one turn per block.
Result<std::vector<Turn>> to_turns(std::span<const ChatMessage> messages) {
    std::vector<Turn> turns;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const ChatMessage& m = messages[i];
        switch (m.role) {
        case ChatMessage::Role::System:
        case ChatMessage::Role::Developer:
            turns.push_back({.role = Turn::Role::System, .content = m.content, .message = i});
            break;
        case ChatMessage::Role::Assistant:
            turns.push_back({.role = Turn::Role::Assistant,
                             .content = m.content,
                             .reasoning = m.thinking,
                             .tool_calls = m.tool_calls,
                             .message = i});
            break;
        case ChatMessage::Role::User:
            if (m.blocks.empty()) {
                turns.push_back({.role = Turn::Role::User, .content = m.content, .message = i});
                break;
            }
            for (const ContentBlock& block : m.blocks) {
                if (block.kind == ContentBlock::Kind::Text) {
                    turns.push_back(
                        {.role = Turn::Role::User, .content = block.text, .message = i});
                } else if (block.kind == ContentBlock::Kind::ToolResult) {
                    turns.push_back({.role = Turn::Role::Tool,
                                     .content = block.text,
                                     .tool_call_id = block.tool_use_id,
                                     .message = i});
                } else {
                    return fail(ErrorCode::Unsupported, "a {} block is not supported", block.text);
                }
            }
            break;
        }
    }
    return turns;
}

// _reorder_tool_results: a run of tool turns follows the order of the calls of the assistant
// turn before it, when every turn of the run names one of those calls. Otherwise the run keeps
// its order.
void reorder_tool_results(std::vector<Turn>& turns) {
    std::map<std::string, std::size_t> positions; // call id -> place among the calls
    for (std::size_t i = 0; i < turns.size();) {
        if (turns[i].role == Turn::Role::Assistant) {
            positions.clear();
            for (std::size_t c = 0; c < turns[i].tool_calls.size(); ++c) {
                positions.emplace(turns[i].tool_calls[c].id, c); // the first of a repeated id
            }
            ++i;
            continue;
        }
        if (turns[i].role != Turn::Role::Tool) {
            ++i;
            continue;
        }
        std::size_t end = i;
        bool matched = true;
        while (end < turns.size() && turns[end].role == Turn::Role::Tool) {
            matched = matched && positions.contains(turns[end].tool_call_id);
            ++end;
        }
        if (matched) {
            std::stable_sort(turns.begin() + static_cast<std::ptrdiff_t>(i),
                             turns.begin() + static_cast<std::ptrdiff_t>(end),
                             [&](const Turn& a, const Turn& b) {
                                 return positions.at(a.tool_call_id) < positions.at(b.tool_call_id);
                             });
        }
        i = end;
    }
}

void write_tools_block(Writer& w, std::span<const Json> tools) {
    w.control("# Tools\n\n"
              "You may call one or more functions to assist with the user query.\n\n"
              "You are provided with function signatures within <tools></tools> XML tags:\n"
              "<tools>\n");
    for (const Json& tool : tools) {
        w.data(python_json(tool));
        w.control("\n");
    }
    w.control("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    w.control(std::string(kQwen4ToolCallOpen) + "\n");
    w.data("<function={function-name}>\n"
           "<parameter={parameter-name}>\n"
           "{parameter-value}\n"
           "</parameter>\n"
           "</function>\n");
    w.control(kQwen4ToolCallClose);
}

// _tool_call_segments: the call's body is one data segment between the two control tokens.
Status write_tool_call(Writer& w, const ToolCall& call) {
    std::string body = "<function=" + call.name + ">\n";
    const std::string arguments = strip(call.arguments);
    if (!arguments.empty()) {
        // _normalize_arguments: a JSON object, or a list of objects whose keys follow each
        // other in order.
        const Json parsed = Json::parse(arguments, nullptr, false);
        std::vector<const Json*> objects;
        if (!parsed.is_discarded() && parsed.is_object()) {
            objects.push_back(&parsed);
        } else if (!parsed.is_discarded() && parsed.is_array()) {
            for (const Json& item : parsed) {
                objects.push_back(item.is_object() ? &item : nullptr);
            }
        }
        if (objects.empty() && !(parsed.is_array() && parsed.empty())) {
            return fail(ErrorCode::InvalidArgument,
                        "the arguments of a call of {} are not a JSON object", call.name);
        }
        for (const Json* object : objects) {
            if (object == nullptr) {
                return fail(ErrorCode::InvalidArgument,
                            "the arguments of a call of {} list something that is not an object",
                            call.name);
            }
            for (const auto& [key, value] : object->items()) {
                body += "<parameter=" + key + ">\n";
                body += value.is_string() ? value.get<std::string>() : python_json(value);
                body += "\n</parameter>\n";
            }
        }
    }
    body += "</function>\n";
    w.control(std::string(kQwen4ToolCallOpen) + "\n");
    w.data(body);
    w.control(kQwen4ToolCallClose);
    return {};
}

std::string turn_start(std::string_view role) {
    return std::string(kQwen4ImStart) + std::string(role) + "\n";
}

} // namespace

Result<Qwen4Rendered> render_qwen4_turns(std::span<const ChatMessage> messages,
                                         const Qwen4ChatOptions& options) {
    const std::string& effort = options.reasoning_effort;
    if (effort != "xhigh" && effort != "high" && effort != "low" && effort != "off") {
        return fail(ErrorCode::InvalidArgument,
                    "the reasoning effort {} is none of xhigh, high, low and off", effort);
    }
    auto turns = to_turns(messages);
    if (!turns) {
        return forward_error(turns);
    }
    reorder_tool_results(*turns);
    auto tools = normalize_tools(options.tools);
    if (!tools) {
        return forward_error(tools);
    }
    // The effort's system turn comes first. With tools, the tools' block goes into it.
    turns->insert(turns->begin(), Turn{.role = Turn::Role::System,
                                       .content = "Reasoning effort is set to " + effort + "."});

    Writer w;
    std::vector<std::pair<std::size_t, std::size_t>> bodies(messages.size(), {0, 0});
    const std::string end = std::string(kQwen4ImEnd) + "\n";
    for (std::size_t i = 0; i < turns->size(); ++i) {
        const Turn& t = (*turns)[i];
        switch (t.role) {
        case Turn::Role::System:
            w.control(turn_start("system"));
            w.data(t.content);
            if (i == 0 && !tools->empty()) {
                if (!t.content.empty()) {
                    w.control("\n\n");
                }
                write_tools_block(w, *tools);
            }
            w.control(end);
            break;
        case Turn::Role::User:
            w.control(turn_start("user"));
            w.data(t.content);
            w.control(end);
            break;
        case Turn::Role::Tool:
            w.control(turn_start("tool"));
            w.data(t.content);
            w.control("\n" + end);
            break;
        case Turn::Role::Assistant:
            w.control(turn_start("assistant"));
            // One tight think block, and the text with its outer whitespace stripped, so that
            // a turn renders the same way every time the conversation comes back.
            w.control(kQwen4ThinkOpen);
            const std::size_t body_start = w.pieces.size();
            w.data(strip(t.reasoning));
            w.control(kQwen4ThinkClose);
            w.data(strip(t.content));
            for (const ToolCall& call : t.tool_calls) {
                if (auto written = write_tool_call(w, call); !written) {
                    return std::unexpected(written.error());
                }
            }
            w.control(kQwen4ImEnd);
            bodies[t.message] = {body_start, w.pieces.size()};
            w.control("\n");
            break;
        }
    }
    if (options.add_generation_prompt) {
        w.control(turn_start("assistant"));
        w.control(kQwen4ThinkOpen);
        if (effort == "off") {
            w.control(kQwen4ThinkClose);
        }
    }
    return Qwen4Rendered{.pieces = std::move(w.pieces), .bodies = std::move(bodies)};
}

Result<std::vector<Qwen4Piece>> render_qwen4_pieces(std::span<const ChatMessage> messages,
                                                    const Qwen4ChatOptions& options) {
    auto rendered = render_qwen4_turns(messages, options);
    if (!rendered) {
        return forward_error(rendered);
    }
    return std::move(rendered->pieces);
}

std::optional<std::string> qwen4_tool_spec(std::string_view tool) {
    const std::string text(tool);
    auto normalized = normalize_tools(std::span(&text, 1));
    if (!normalized) {
        return std::nullopt;
    }
    return python_json(normalized->front());
}

Result<std::string> render_qwen4(std::span<const ChatMessage> messages,
                                 const Qwen4ChatOptions& options) {
    auto pieces = render_qwen4_pieces(messages, options);
    if (!pieces) {
        return forward_error(pieces);
    }
    std::string out;
    for (const Qwen4Piece& piece : *pieces) {
        out += piece.text;
    }
    return out;
}

Result<std::vector<std::int32_t>> encode_qwen4_prompt(const BpeTokenizer& tokenizer,
                                                      std::span<const Qwen4Piece> pieces) {
    std::vector<std::int32_t> ids;
    for (const Qwen4Piece& piece : pieces) {
        if (!piece.ids.empty()) {
            ids.insert(ids.end(), piece.ids.begin(), piece.ids.end());
            continue;
        }
        auto encoded = tokenizer.encode(piece.text, piece.control);
        if (!encoded) {
            return forward_error(encoded);
        }
        ids.insert(ids.end(), encoded->begin(), encoded->end());
    }
    return ids;
}

} // namespace macinfer::tokenizer
