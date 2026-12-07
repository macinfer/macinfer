// The chat format of GLM-5.3-Flash (tokenizer/glm5_next_chat.hpp; design doc: Repository layout,
// tokenizer/).
#include "tokenizer/glm5_next_chat.hpp"

#include <algorithm>
#include <cctype>
#include <format>
#include <nlohmann/json.hpp>
#include <unordered_map>
#include <unordered_set>

#include "tokenizer/python_json.hpp"

namespace macinfer::tokenizer {
namespace {

using Json = nlohmann::ordered_json;

std::string_view trim(std::string_view text) {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) {
        text.remove_prefix(1);
    }
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
        text.remove_suffix(1);
    }
    return text;
}

std::string effort_label(std::string_view effort) {
    if (effort == "low") {
        return "Low";
    }
    if (effort == "high") {
        return "High";
    }
    return "Max";
}

bool is_deferred_tool(const Json& obj) {
    const Json& fn =
        obj.contains("function") && obj["function"].is_object() ? obj["function"] : obj;
    return fn.contains("defer_loading") && fn["defer_loading"].is_boolean() &&
           fn["defer_loading"].get<bool>();
}

void push_piece(std::vector<Glm5NextPiece>& out, std::string text, bool control) {
    if (text.empty()) {
        return;
    }
    if (!out.empty() && out.back().ids.empty() && out.back().control == control) {
        out.back().text += text;
        return;
    }
    out.push_back({.text = std::move(text), .control = control});
}

void append_tool_response(std::vector<Glm5NextPiece>& out, std::string_view text) {
    push_piece(out, "<tool_response>", true);
    push_piece(out, std::string(text), false);
    push_piece(out, "</tool_response>", true);
}

// Reorders tool-result blocks into the preceding assistant turn's tool_calls order when every
// tool_use_id is non-empty, unique, and matches a call of that turn (matching
// chat_template.jinja).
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

} // namespace

bool is_glm5_next_effort(std::string_view effort) {
    return effort == "low" || effort == "high" || effort == "max";
}

std::optional<std::string> glm5_next_tool_spec(std::string_view tool) {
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
    return python_json(filtered);
}

Result<Glm5NextRendered> render_glm5_next_turns(std::span<const ChatMessage> messages,
                                                const Glm5NextChatOptions& options) {
    if (!is_glm5_next_effort(options.reasoning_effort)) {
        return fail(ErrorCode::InvalidArgument,
                    "GLM-5.3-Flash reasoning effort must be low, high or max, got \"{}\"",
                    options.reasoning_effort);
    }

    Glm5NextRendered out;
    out.bodies.resize(messages.size(), {0, 0});

    // Prompt header: [gMASK]<sop><|system|>Reasoning Effort: <Low|High|Max>
    push_piece(out.pieces, std::format("{}{}{}", kGlm5NextGmask, kGlm5NextSop, kGlm5NextSystem),
               true);
    push_piece(out.pieces, "Reasoning Effort: " + effort_label(options.reasoning_effort), false);

    // Optional tools system turn. The text of the template is control text: the tokenizer of the
    // release has added tokens for <tool_call>, <arg_key> and the other tags of the format
    // example, and Hugging Face cuts them out of the whole prompt. Only the tool specs, which
    // come from the client, are data. Each spec keeps its "\n", so the piece boundaries fall
    // where the pre-tokenizer splits the whole prompt.
    if (!options.tools.empty()) {
        out.pieces.push_back({.text = std::string(kGlm5NextSystem), .control = true});
        push_piece(out.pieces,
                   "\n# Tools\n\n"
                   "You may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n"
                   "<tools>\n",
                   true);
        for (const std::string& raw : options.tools) {
            const Json parsed = Json::parse(raw, nullptr, false);
            if (parsed.is_discarded() || !parsed.is_object()) {
                return fail(ErrorCode::InvalidArgument, "tool definition is not a JSON object");
            }
            if (is_deferred_tool(parsed)) {
                continue;
            }
            auto spec = glm5_next_tool_spec(raw);
            if (!spec) {
                return fail(ErrorCode::InvalidArgument, "tool definition is not a JSON object");
            }
            push_piece(out.pieces, *spec + "\n", false);
        }
        push_piece(out.pieces,
                   "</tools>\n\n"
                   "For each function call, output the function name and arguments within the "
                   "following XML format:\n"
                   "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key>"
                   "<arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key>"
                   "<arg_value>{arg-value-2}</arg_value>...</tool_call>",
                   true);
    }

    const ChatMessage* last_assistant = nullptr;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const ChatMessage& m = messages[i];
        if (m.role == ChatMessage::Role::System || m.role == ChatMessage::Role::Developer) {
            out.pieces.push_back({.text = std::string(kGlm5NextSystem), .control = true});
            push_piece(out.pieces, m.content, false);
            continue;
        }
        if (m.role == ChatMessage::Role::User) {
            if (m.blocks.empty()) {
                out.pieces.push_back({.text = std::string(kGlm5NextUser), .control = true});
                push_piece(out.pieces, m.content, false);
                last_assistant = nullptr;
                continue;
            }
            // Group consecutive tool-result blocks under one <|observation|> turn, and render text
            // blocks as <|user|> turns.
            std::size_t b = 0;
            while (b < m.blocks.size()) {
                if (m.blocks[b].kind == ContentBlock::Kind::Text) {
                    out.pieces.push_back({.text = std::string(kGlm5NextUser), .control = true});
                    push_piece(out.pieces, m.blocks[b].text, false);
                    last_assistant = nullptr;
                    ++b;
                    continue;
                }
                if (m.blocks[b].kind == ContentBlock::Kind::ToolResult) {
                    const std::size_t start = b;
                    while (b < m.blocks.size() &&
                           m.blocks[b].kind == ContentBlock::Kind::ToolResult) {
                        ++b;
                    }
                    const std::span<const ContentBlock> group(m.blocks.data() + start, b - start);
                    out.pieces.push_back(
                        {.text = std::string(kGlm5NextObservation), .control = true});
                    for (const std::size_t idx : ordered_result_indices(group, last_assistant)) {
                        append_tool_response(out.pieces, group[idx].text);
                    }
                    continue;
                }
                return fail(ErrorCode::InvalidArgument,
                            "unsupported content block kind in GLM-5.3-Flash message");
            }
            continue;
        }
        if (m.role == ChatMessage::Role::Assistant) {
            // Keep <|assistant|><think> in its own piece so the assistant body starts cleanly
            // after it for AnswerMemory splicing.
            out.pieces.push_back(
                {.text = std::string(kGlm5NextAssistant) + std::string(kGlm5NextThinkOpen),
                 .control = true});
            const std::size_t body_first = out.pieces.size();
            if (!m.thinking.empty()) {
                out.pieces.push_back({.text = m.thinking, .control = false});
            }
            out.pieces.push_back({.text = std::string(kGlm5NextThinkClose), .control = true});
            const std::string_view stripped = trim(m.content);
            if (!stripped.empty()) {
                push_piece(out.pieces, std::string(stripped), false);
            }
            for (const ToolCall& tc : m.tool_calls) {
                const Json args = Json::parse(tc.arguments, nullptr, false);
                if (args.is_discarded() || !args.is_object()) {
                    return fail(ErrorCode::InvalidArgument,
                                "tool call {} arguments must be a JSON object", tc.name);
                }
                push_piece(out.pieces, std::string(kGlm5NextToolCallOpen), true);
                push_piece(out.pieces, tc.name, false);
                for (const auto& [k, v] : args.items()) {
                    push_piece(out.pieces, "<arg_key>", true);
                    push_piece(out.pieces, k, false);
                    push_piece(out.pieces, "</arg_key><arg_value>", true);
                    if (v.is_string()) {
                        push_piece(out.pieces, v.get<std::string>(), false);
                    } else {
                        push_piece(out.pieces, python_json(v), false);
                    }
                    push_piece(out.pieces, "</arg_value>", true);
                }
                push_piece(out.pieces, std::string(kGlm5NextToolCallClose), true);
            }
            const std::size_t body_last = out.pieces.size();
            out.bodies[i] = {body_first, body_last};
            last_assistant = &m;
            continue;
        }
        return fail(ErrorCode::InvalidArgument, "unsupported message role in GLM-5.3-Flash");
    }

    if (options.add_generation_prompt) {
        std::string gen = std::string(kGlm5NextAssistant) + std::string(kGlm5NextThinkOpen);
        if (!options.thinking) {
            gen += kGlm5NextThinkClose;
        }
        out.pieces.push_back({.text = std::move(gen), .control = true});
    }
    return out;
}

Result<std::vector<Glm5NextPiece>> render_glm5_next_pieces(std::span<const ChatMessage> messages,
                                                           const Glm5NextChatOptions& options) {
    auto rendered = render_glm5_next_turns(messages, options);
    if (!rendered) {
        return forward_error(rendered);
    }
    return std::move(rendered->pieces);
}

Result<std::string> render_glm5_next(std::span<const ChatMessage> messages,
                                     const Glm5NextChatOptions& options) {
    auto pieces = render_glm5_next_pieces(messages, options);
    if (!pieces) {
        return forward_error(pieces);
    }
    std::string text;
    for (const Glm5NextPiece& piece : *pieces) {
        text += piece.text;
    }
    return text;
}

Result<std::vector<std::int32_t>> encode_glm5_next_prompt(const BpeTokenizer& tokenizer,
                                                          std::span<const Glm5NextPiece> pieces) {
    std::vector<std::int32_t> out;
    for (const Glm5NextPiece& piece : pieces) {
        if (!piece.ids.empty()) {
            out.insert(out.end(), piece.ids.begin(), piece.ids.end());
            continue;
        }
        auto ids = tokenizer.encode(piece.text, piece.control);
        if (!ids) {
            return forward_error(ids);
        }
        out.insert(out.end(), ids->begin(), ids->end());
    }
    return out;
}

} // namespace macinfer::tokenizer
