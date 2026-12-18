// The chat format of Mistral 5 NemoChonk (tokenizer/mistral5_chat.hpp; design doc: Repository
// layout, tokenizer/).
#include "tokenizer/mistral5_chat.hpp"

#include <algorithm>
#include <format>
#include <nlohmann/json.hpp>
#include <unordered_map>
#include <unordered_set>

namespace macinfer::tokenizer {
namespace {

using Json = nlohmann::ordered_json;

bool is_deferred_tool(const Json& obj) {
    const Json& fn =
        obj.contains("function") && obj["function"].is_object() ? obj["function"] : obj;
    return fn.contains("defer_loading") && fn["defer_loading"].is_boolean() &&
           fn["defer_loading"].get<bool>();
}

void push_control(std::vector<Mistral5Piece>& out, std::string_view tag) {
    out.push_back({.text = std::string(tag), .control = true});
}

void push_text(std::vector<Mistral5Piece>& out, std::string text) {
    if (text.empty()) {
        return;
    }
    if (!out.empty() && out.back().ids.empty() && !out.back().control) {
        out.back().text += text;
        return;
    }
    out.push_back({.text = std::move(text), .control = false});
}

// Reorders tool-result blocks into the preceding assistant turn's tool_calls order when every
// tool_use_id is non-empty, unique, and matches a call of that turn (matching v15_chat.jinja).
std::vector<std::size_t> ordered_result_indices(std::span<const ContentBlock> results,
                                                const ChatMessage* prev_assistant) {
    std::vector<std::size_t> order(results.size());
    for (std::size_t i = 0; i < results.size(); ++i) {
        order[i] = i;
    }
    if (prev_assistant == nullptr || prev_assistant->tool_calls.empty()) {
        return order;
    }
    std::unordered_map<std::string_view, std::size_t> call_pos;
    for (std::size_t i = 0; i < prev_assistant->tool_calls.size(); ++i) {
        const std::string_view id = prev_assistant->tool_calls[i].id;
        if (id.empty() || !call_pos.emplace(id, i).second) {
            return order;
        }
    }
    std::unordered_set<std::string_view> seen;
    for (const ContentBlock& block : results) {
        if (block.tool_use_id.empty() || !call_pos.contains(block.tool_use_id) ||
            !seen.insert(block.tool_use_id).second) {
            return order;
        }
    }
    std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
        return call_pos.at(results[a].tool_use_id) < call_pos.at(results[b].tool_use_id);
    });
    return order;
}

Result<std::string> build_tools_json(std::span<const std::string> tools) {
    Json list = Json::array();
    for (const std::string& raw : tools) {
        const Json parsed = Json::parse(raw, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) {
            return fail(ErrorCode::InvalidArgument, "tool definition is not a JSON object");
        }
        if (is_deferred_tool(parsed)) {
            continue;
        }
        const Json& fn = parsed.contains("function") && parsed["function"].is_object()
                             ? parsed["function"]
                             : parsed;
        if (!fn.contains("name") || !fn["name"].is_string()) {
            return fail(ErrorCode::InvalidArgument, "tool definition missing function name");
        }
        Json entry = Json::object();
        entry["type"] = parsed.contains("type") && parsed["type"].is_string()
                            ? parsed["type"].get<std::string>()
                            : std::string("function");
        Json fn_out = Json::object();
        fn_out["name"] = fn["name"];
        fn_out["description"] = fn.contains("description") && !fn["description"].is_null()
                                    ? fn["description"]
                                    : Json("");
        fn_out["parameters"] = fn.contains("parameters") && !fn["parameters"].is_null()
                                   ? fn["parameters"]
                                   : Json::object();
        entry["function"] = std::move(fn_out);
        list.push_back(std::move(entry));
    }
    if (list.empty()) {
        return std::string{};
    }
    return list.dump(-1, ' ', false, Json::error_handler_t::replace);
}

} // namespace

bool is_mistral5_effort(std::string_view effort) {
    return effort == "low" || effort == "high" || effort == "max";
}

std::optional<std::string> mistral5_tool_spec(std::string_view tool) {
    const Json parsed = Json::parse(tool, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        return std::nullopt;
    }
    const Json& fn =
        parsed.contains("function") && parsed["function"].is_object() ? parsed["function"] : parsed;
    Json filtered = Json::object();
    for (const auto& [k, v] : fn.items()) {
        if (k != "defer_loading" && k != "strict") {
            filtered[k] = v;
        }
    }
    return filtered.dump(-1, ' ', false, Json::error_handler_t::replace);
}

Result<Mistral5Rendered> render_mistral5_turns(std::span<const ChatMessage> messages,
                                               const Mistral5ChatOptions& options) {
    if (!is_mistral5_effort(options.reasoning_effort)) {
        return fail(ErrorCode::InvalidArgument,
                    "Mistral 5 reasoning effort must be low, high or max, got \"{}\"",
                    options.reasoning_effort);
    }

    auto tools_json = build_tools_json(options.tools);
    if (!tools_json) {
        return forward_error(tools_json);
    }
    const std::string effort_val =
        options.thinking ? options.reasoning_effort : std::string("none");
    const std::string settings_json = std::format("{{\"reasoning_effort\": \"{}\"}}", effort_val);

    Mistral5Rendered out;
    out.bodies.resize(messages.size(), {0, 0});
    push_control(out.pieces, kMistral5Bos);

    bool emitted_preamble = false;
    const auto emit_preamble = [&] {
        if (emitted_preamble) {
            return;
        }
        if (!tools_json->empty()) {
            push_control(out.pieces, kMistral5ToolsOpen);
            push_text(out.pieces, *tools_json);
            push_control(out.pieces, kMistral5ToolsClose);
        }
        push_control(out.pieces, kMistral5SettingsOpen);
        push_text(out.pieces, settings_json);
        push_control(out.pieces, kMistral5SettingsClose);
        emitted_preamble = true;
    };

    const ChatMessage* last_assistant = nullptr;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const ChatMessage& m = messages[i];
        if (m.role == ChatMessage::Role::System || m.role == ChatMessage::Role::Developer) {
            push_control(out.pieces, kMistral5SystemOpen);
            push_text(out.pieces, m.content);
            push_control(out.pieces, kMistral5SystemClose);
            continue;
        }
        if (m.role == ChatMessage::Role::User) {
            if (m.blocks.empty()) {
                emit_preamble();
                push_control(out.pieces, kMistral5InstOpen);
                push_text(out.pieces, m.content);
                push_control(out.pieces, kMistral5InstClose);
                last_assistant = nullptr;
                continue;
            }
            // Render text blocks as [INST]...[/INST] and consecutive tool-result blocks as
            // [TOOL_RESULTS]...[/TOOL_RESULTS], reordered to match the preceding tool calls.
            std::size_t b = 0;
            while (b < m.blocks.size()) {
                if (m.blocks[b].kind == ContentBlock::Kind::Text) {
                    emit_preamble();
                    std::string joined;
                    while (b < m.blocks.size() && m.blocks[b].kind == ContentBlock::Kind::Text) {
                        if (!joined.empty() && !m.blocks[b].text.empty()) {
                            joined += "\n\n";
                        }
                        joined += m.blocks[b].text;
                        ++b;
                    }
                    push_control(out.pieces, kMistral5InstOpen);
                    push_text(out.pieces, std::move(joined));
                    push_control(out.pieces, kMistral5InstClose);
                    last_assistant = nullptr;
                    continue;
                }
                if (m.blocks[b].kind == ContentBlock::Kind::ToolResult) {
                    const std::size_t start = b;
                    while (b < m.blocks.size() &&
                           m.blocks[b].kind == ContentBlock::Kind::ToolResult) {
                        ++b;
                    }
                    const std::span<const ContentBlock> group(m.blocks.data() + start, b - start);
                    for (const std::size_t idx : ordered_result_indices(group, last_assistant)) {
                        push_control(out.pieces, kMistral5ToolResultsOpen);
                        push_text(out.pieces, group[idx].text);
                        push_control(out.pieces, kMistral5ToolResultsClose);
                    }
                    continue;
                }
                return fail(ErrorCode::InvalidArgument,
                            "unsupported content block kind in Mistral 5 message");
            }
            continue;
        }
        if (m.role == ChatMessage::Role::Assistant) {
            const std::size_t body_first = out.pieces.size();
            if (!m.thinking.empty()) {
                push_control(out.pieces, kMistral5ThinkOpen);
                push_text(out.pieces, m.thinking);
                push_control(out.pieces, kMistral5ThinkClose);
            }
            if (!m.content.empty()) {
                push_text(out.pieces, m.content);
            }
            for (const ToolCall& tc : m.tool_calls) {
                std::string args_str = tc.arguments.empty() ? std::string("{}") : tc.arguments;
                const Json parsed = Json::parse(args_str, nullptr, false);
                if (parsed.is_discarded() || !parsed.is_object()) {
                    return fail(ErrorCode::InvalidArgument,
                                "tool call {} arguments must be a JSON object", tc.name);
                }
                push_control(out.pieces, kMistral5ToolCalls);
                push_text(out.pieces, tc.name);
                push_control(out.pieces, kMistral5Args);
                push_text(out.pieces, parsed.dump(-1, ' ', false, Json::error_handler_t::replace));
            }
            const std::size_t body_last = out.pieces.size();
            out.bodies[i] = {body_first, body_last};
            push_control(out.pieces, kMistral5Eos);
            last_assistant = &m;
            continue;
        }
        return fail(ErrorCode::InvalidArgument, "unsupported message role in Mistral 5");
    }

    if (!emitted_preamble && options.add_generation_prompt) {
        emit_preamble();
    }
    return out;
}

Result<std::vector<Mistral5Piece>> render_mistral5_pieces(std::span<const ChatMessage> messages,
                                                          const Mistral5ChatOptions& options) {
    auto rendered = render_mistral5_turns(messages, options);
    if (!rendered) {
        return forward_error(rendered);
    }
    return std::move(rendered->pieces);
}

Result<std::string> render_mistral5(std::span<const ChatMessage> messages,
                                    const Mistral5ChatOptions& options) {
    auto pieces = render_mistral5_pieces(messages, options);
    if (!pieces) {
        return forward_error(pieces);
    }
    std::string text;
    for (const Mistral5Piece& piece : *pieces) {
        text += piece.text;
    }
    return text;
}

Result<std::vector<std::int32_t>> encode_mistral5_prompt(const BpeTokenizer& tokenizer,
                                                         std::span<const Mistral5Piece> pieces) {
    std::vector<std::int32_t> out;
    for (const Mistral5Piece& piece : pieces) {
        if (!piece.ids.empty()) {
            out.insert(out.end(), piece.ids.begin(), piece.ids.end());
            continue;
        }
        if (piece.control) {
            const auto id = tokenizer.token_id(piece.text);
            if (!id) {
                return fail(ErrorCode::InvalidArgument,
                            "Mistral 5 control token {} not in tokenizer", piece.text);
            }
            out.push_back(*id);
            continue;
        }
        auto ids = tokenizer.encode(piece.text, /*allow_special=*/false);
        if (!ids) {
            return forward_error(ids);
        }
        out.insert(out.end(), ids->begin(), ids->end());
    }
    return out;
}

} // namespace macinfer::tokenizer
