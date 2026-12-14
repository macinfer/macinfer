// The chat format of Gemma 4 (tokenizer/gemma4_chat.hpp; design doc: Repository layout,
// tokenizer/; ADR-099).
#include "tokenizer/gemma4_chat.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace macinfer::tokenizer {
namespace {

using json = nlohmann::json;
using Role = ChatMessage::Role;

std::string trim_ws(std::string_view s) {
    std::size_t first = 0;
    while (first < s.size() && std::isspace(static_cast<unsigned char>(s[first])) != 0) {
        ++first;
    }
    std::size_t last = s.size();
    while (last > first && std::isspace(static_cast<unsigned char>(s[last - 1])) != 0) {
        --last;
    }
    return std::string(s.substr(first, last - first));
}

std::string to_upper(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return out;
}

// Mirrors chat_template.jinja's strip_thinking macro.
std::string strip_thinking(std::string_view text) {
    std::string result;
    std::size_t pos = 0;
    while (pos <= text.size()) {
        const std::size_t end = text.find(kGemma4EndChannel, pos);
        const std::string_view part =
            end == std::string_view::npos ? text.substr(pos) : text.substr(pos, end - pos);
        const std::size_t start = part.find(kGemma4StartChannel);
        if (start != std::string_view::npos) {
            result.append(part.substr(0, start));
        } else {
            result.append(part);
        }
        if (end == std::string_view::npos) {
            break;
        }
        pos = end + kGemma4EndChannel.size();
    }
    return trim_ws(result);
}

void push_special(std::vector<Gemma4Piece>& pieces, std::string_view token) {
    pieces.push_back({std::string(token), true});
}

void push_text(std::vector<Gemma4Piece>& pieces, std::string text) {
    if (!text.empty()) {
        pieces.push_back({std::move(text), false});
    }
}

void push_escaped_string(std::vector<Gemma4Piece>& pieces, std::string_view value) {
    push_special(pieces, kGemma4Escape);
    push_text(pieces, std::string(value));
    push_special(pieces, kGemma4Escape);
}

// Mirrors chat_template.jinja's format_argument(argument, escape_keys).
void append_argument(std::vector<Gemma4Piece>& pieces, const json& value, bool escape_keys) {
    if (value.is_null()) {
        push_text(pieces, "null");
    } else if (value.is_string()) {
        push_escaped_string(pieces, value.get<std::string>());
    } else if (value.is_boolean()) {
        push_text(pieces, value.get<bool>() ? "true" : "false");
    } else if (value.is_object()) {
        push_text(pieces, "{");
        bool first = true;
        // nlohmann::json object iterates keys in sorted (std::map) order, matching dictsort.
        for (const auto& [k, v] : value.items()) {
            if (!first) {
                push_text(pieces, ",");
            }
            first = false;
            if (escape_keys) {
                push_escaped_string(pieces, k);
            } else {
                push_text(pieces, k);
            }
            push_text(pieces, ":");
            append_argument(pieces, v, escape_keys);
        }
        push_text(pieces, "}");
    } else if (value.is_array()) {
        push_text(pieces, "[");
        for (std::size_t i = 0; i < value.size(); ++i) {
            append_argument(pieces, value[i], escape_keys);
            if (i + 1 < value.size()) {
                push_text(pieces, ",");
            }
        }
        push_text(pieces, "]");
    } else {
        push_text(pieces, value.dump());
    }
}

void append_parameters(std::vector<Gemma4Piece>& pieces, const json& properties) {
    bool found_first = false;
    for (const auto& [key, value] : properties.items()) {
        if (!value.is_object()) {
            continue;
        }
        if (found_first) {
            push_text(pieces, ",");
        }
        found_first = true;
        push_text(pieces, key + ":{");
        bool add_comma = false;
        if (value.contains("description") && value["description"].is_string() &&
            !value["description"].get<std::string>().empty()) {
            push_text(pieces, "description:");
            push_escaped_string(pieces, value["description"].get<std::string>());
            add_comma = true;
        }
        const std::string type_upper = value.contains("type") && value["type"].is_string()
                                           ? to_upper(value["type"].get<std::string>())
                                           : std::string{};
        if (type_upper == "STRING" && value.contains("enum") && value["enum"].is_array() &&
            !value["enum"].empty()) {
            if (add_comma) {
                push_text(pieces, ",");
            } else {
                add_comma = true;
            }
            push_text(pieces, "enum:");
            append_argument(pieces, value["enum"], true);
        } else if (type_upper == "ARRAY" && value.contains("items") && value["items"].is_object() &&
                   !value["items"].empty()) {
            if (add_comma) {
                push_text(pieces, ",");
            } else {
                add_comma = true;
            }
            push_text(pieces, "items:{");
            bool item_first = false;
            for (const auto& [ik, iv] : value["items"].items()) {
                if (iv.is_null()) {
                    continue;
                }
                if (item_first) {
                    push_text(pieces, ",");
                }
                item_first = true;
                if (ik == "properties") {
                    push_text(pieces, "properties:{");
                    if (iv.is_object()) {
                        append_parameters(pieces, iv);
                    }
                    push_text(pieces, "}");
                } else if (ik == "required" && iv.is_array()) {
                    push_text(pieces, "required:[");
                    bool first_req = true;
                    for (const auto& elem : iv) {
                        if (!elem.is_string()) {
                            continue;
                        }
                        if (!first_req) {
                            push_text(pieces, ",");
                        }
                        first_req = false;
                        push_escaped_string(pieces, elem.get<std::string>());
                    }
                    push_text(pieces, "]");
                } else if (ik == "type") {
                    push_text(pieces, "type:");
                    if (iv.is_string()) {
                        push_escaped_string(pieces, to_upper(iv.get<std::string>()));
                    } else if (iv.is_array()) {
                        json upper = json::array();
                        for (const auto& elem : iv) {
                            if (elem.is_string()) {
                                upper.push_back(to_upper(elem.get<std::string>()));
                            }
                        }
                        append_argument(pieces, upper, true);
                    }
                } else {
                    push_text(pieces, ik + ":");
                    append_argument(pieces, iv, true);
                }
            }
            push_text(pieces, "}");
        }
        if (value.contains("nullable") && value["nullable"].is_boolean() &&
            value["nullable"].get<bool>()) {
            if (add_comma) {
                push_text(pieces, ",");
            } else {
                add_comma = true;
            }
            push_text(pieces, "nullable:true");
        }
        if (type_upper == "OBJECT") {
            if (value.contains("properties") && value["properties"].is_object()) {
                if (add_comma) {
                    push_text(pieces, ",");
                } else {
                    add_comma = true;
                }
                push_text(pieces, "properties:{");
                append_parameters(pieces, value["properties"]);
                push_text(pieces, "}");
            }
            if (value.contains("required") && value["required"].is_array() &&
                !value["required"].empty()) {
                if (add_comma) {
                    push_text(pieces, ",");
                } else {
                    add_comma = true;
                }
                push_text(pieces, "required:[");
                bool first_req = true;
                for (const auto& elem : value["required"]) {
                    if (!elem.is_string()) {
                        continue;
                    }
                    if (!first_req) {
                        push_text(pieces, ",");
                    }
                    first_req = false;
                    push_escaped_string(pieces, elem.get<std::string>());
                }
                push_text(pieces, "]");
            }
        }
        if (add_comma) {
            push_text(pieces, ",");
        }
        push_text(pieces, "type:");
        push_escaped_string(pieces, type_upper);
        push_text(pieces, "}");
    }
}

Status append_tool_declaration(std::vector<Gemma4Piece>& pieces, const std::string& raw_spec) {
    const auto spec = json::parse(raw_spec, nullptr, false);
    if (spec.is_discarded() || !spec.is_object()) {
        return fail(ErrorCode::InvalidArgument, "gemma4 chat: tool spec is not a JSON object");
    }
    const json& fn =
        spec.contains("function") && spec["function"].is_object() ? spec["function"] : spec;
    if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty()) {
        return fail(ErrorCode::InvalidArgument, "gemma4 chat: tool has no function name");
    }
    push_special(pieces, kGemma4StartTool);
    push_text(pieces, "declaration:" + fn["name"].get<std::string>() + "{description:");
    const std::string desc = fn.contains("description") && fn["description"].is_string()
                                 ? fn["description"].get<std::string>()
                                 : std::string{};
    push_escaped_string(pieces, desc);
    if (fn.contains("parameters") && fn["parameters"].is_object() && !fn["parameters"].empty()) {
        const auto& params = fn["parameters"];
        push_text(pieces, ",parameters:{");
        if (params.contains("properties") && params["properties"].is_object() &&
            !params["properties"].empty()) {
            push_text(pieces, "properties:{");
            append_parameters(pieces, params["properties"]);
            push_text(pieces, "},");
        }
        if (params.contains("required") && params["required"].is_array() &&
            !params["required"].empty()) {
            push_text(pieces, "required:[");
            bool first_req = true;
            for (const auto& elem : params["required"]) {
                if (!elem.is_string()) {
                    continue;
                }
                if (!first_req) {
                    push_text(pieces, ",");
                }
                first_req = false;
                push_escaped_string(pieces, elem.get<std::string>());
            }
            push_text(pieces, "],");
        }
        if (params.contains("type") && params["type"].is_string() &&
            !params["type"].get<std::string>().empty()) {
            push_text(pieces, "type:");
            push_escaped_string(pieces, to_upper(params["type"].get<std::string>()));
            push_text(pieces, "}");
        }
    }
    push_text(pieces, "}");
    push_special(pieces, kGemma4EndTool);
    return {};
}

void append_tool_response(std::vector<Gemma4Piece>& pieces, std::string_view tool_name,
                          std::string_view raw_response) {
    // chat_template.jinja treats a string tool message content as a raw string value
    // wrapped in {value:<|"|>...<|"|>}, without parsing it as JSON.
    push_special(pieces, kGemma4StartToolResponse);
    push_text(pieces, "response:" + std::string(tool_name) + "{value:");
    push_escaped_string(pieces, raw_response);
    push_text(pieces, "}");
    push_special(pieces, kGemma4EndToolResponse);
}

// Expands ChatMessage blocks (ToolResult vs Text) into flat messages matching OpenAI/HF roles.
struct FlatMessage {
    std::string role; // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string thinking;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
    std::size_t orig_index = 0;
};

Result<std::vector<FlatMessage>> flatten_messages(std::span<const ChatMessage> messages) {
    std::vector<FlatMessage> out;
    for (std::size_t orig_idx = 0; orig_idx < messages.size(); ++orig_idx) {
        const auto& m = messages[orig_idx];
        if (!m.tools.empty()) {
            return fail(ErrorCode::InvalidArgument,
                        "gemma4 chat: pass tools in Gemma4ChatOptions, not on ChatMessage");
        }
        if (m.role != Role::Assistant && !m.tool_calls.empty()) {
            return fail(ErrorCode::InvalidArgument,
                        "gemma4 chat: only assistant messages can carry tool_calls");
        }
        std::string role = "user";
        if (m.role == Role::System) {
            role = "system";
        } else if (m.role == Role::Developer) {
            role = "developer";
        } else if (m.role == Role::Assistant) {
            role = "assistant";
        }

        if (m.blocks.empty()) {
            out.push_back({role, m.content, m.thinking, m.tool_calls, "", orig_idx});
            continue;
        }
        std::string text_accum;
        bool has_text = false;
        for (const auto& block : m.blocks) {
            if (block.kind == ContentBlock::Kind::Unsupported) {
                return fail(ErrorCode::Unsupported, "gemma4 chat: unsupported content block '{}'",
                            block.text);
            }
            if (block.kind == ContentBlock::Kind::ToolResult) {
                if (has_text) {
                    out.push_back({role, std::move(text_accum), "", {}, "", orig_idx});
                    text_accum.clear();
                    has_text = false;
                }
                out.push_back({"tool", block.text, "", {}, block.tool_use_id, orig_idx});
            } else {
                if (has_text) {
                    text_accum += " ";
                }
                text_accum += block.text;
                has_text = true;
            }
        }
        if (has_text || m.role == Role::Assistant) {
            out.push_back({role, std::move(text_accum), m.thinking, m.tool_calls, "", orig_idx});
        }
    }
    return out;
}

} // namespace

std::optional<std::string> gemma4_tool_spec(std::string_view function) {
    std::vector<Gemma4Piece> pieces;
    if (!append_tool_declaration(pieces, std::string(function))) {
        return std::nullopt;
    }
    std::string out;
    for (const Gemma4Piece& piece : pieces) {
        out += piece.text;
    }
    return out;
}

Result<Gemma4Rendered> render_gemma4_turns(std::span<const ChatMessage> messages,
                                           const Gemma4ChatOptions& options) {
    auto flat_res = flatten_messages(messages);
    if (!flat_res) {
        return forward_error(flat_res);
    }
    const auto& flat = *flat_res;

    Gemma4Rendered rendered;
    rendered.bodies.assign(messages.size(), {0, 0});
    auto& pieces = rendered.pieces;
    push_special(pieces, kGemma4Bos);

    std::size_t loop_start = 0;
    std::string prev_message_type;
    std::string prev_non_tool_role;

    const bool has_first_sys =
        !flat.empty() && (flat[0].role == "system" || flat[0].role == "developer");
    if (options.enable_thinking || !options.tools.empty() || has_first_sys) {
        push_special(pieces, kGemma4StartTurn);
        push_text(pieces, "system\n");
        if (options.enable_thinking) {
            push_special(pieces, kGemma4Think);
            push_text(pieces, "\n");
            prev_message_type = "think";
        }
        if (has_first_sys) {
            push_text(pieces, trim_ws(flat[0].content));
            loop_start = 1;
        }
        if (!options.tools.empty()) {
            for (const auto& tool : options.tools) {
                if (auto status = append_tool_declaration(pieces, tool); !status) {
                    return forward_error(status);
                }
            }
            prev_message_type = "tool";
        }
        push_special(pieces, kGemma4EndTurn);
        push_text(pieces, "\n");
    }
    rendered.base_piece = pieces.size();

    // Pre-scan for last user message index in loop_messages (relative to loop_start).
    std::ptrdiff_t last_user_idx = -1;
    for (std::size_t i = loop_start; i < flat.size(); ++i) {
        if (flat[i].role == "user") {
            last_user_idx = static_cast<std::ptrdiff_t>(i - loop_start);
        }
    }

    for (std::size_t idx = loop_start; idx < flat.size(); ++idx) {
        const auto& msg = flat[idx];
        if (msg.role == "tool") {
            continue;
        }
        prev_message_type.clear();
        const std::string role = msg.role == "assistant" ? "model" : msg.role;
        const bool continue_same = (role == "model" && prev_non_tool_role == "assistant");
        if (!continue_same) {
            push_special(pieces, kGemma4StartTurn);
            push_text(pieces, role + "\n");
        }

        const std::ptrdiff_t rel_idx = static_cast<std::ptrdiff_t>(idx - loop_start);
        const bool thinking_gate =
            (rel_idx > last_user_idx) || (options.preserve_thinking && !msg.tool_calls.empty());
        const bool spliceable = (role == "model") && (msg.thinking.empty() || thinking_gate);
        const std::size_t body_first = pieces.size();
        if (!msg.thinking.empty() && thinking_gate) {
            push_special(pieces, kGemma4StartChannel);
            push_text(pieces, "thought\n" + msg.thinking + "\n");
            push_special(pieces, kGemma4EndChannel);
        }

        if (!msg.tool_calls.empty()) {
            for (const auto& call : msg.tool_calls) {
                const auto args = json::parse(call.arguments, nullptr, false);
                if (args.is_discarded() || (!args.is_object() && !args.is_null())) {
                    return fail(ErrorCode::InvalidArgument,
                                "gemma4 chat: tool call '{}' arguments must be a JSON object",
                                call.name);
                }
                push_special(pieces, kGemma4StartToolCall);
                push_text(pieces, "call:" + call.name + "{");
                if (args.is_object()) {
                    bool first = true;
                    for (const auto& [k, v] : args.items()) {
                        if (!first) {
                            push_text(pieces, ",");
                        }
                        first = false;
                        push_text(pieces, k + ":");
                        append_argument(pieces, v, false);
                    }
                }
                push_text(pieces, "}");
                push_special(pieces, kGemma4EndToolCall);
            }
            prev_message_type = "tool_call";
        }

        bool tr_out = false;
        const std::size_t before_tool_responses = pieces.size();
        if (!msg.tool_calls.empty()) {
            for (std::size_t k = idx + 1; k < flat.size(); ++k) {
                if (flat[k].role != "tool") {
                    break;
                }
                std::string tname = "unknown";
                for (const auto& tc : msg.tool_calls) {
                    if (tc.id == flat[k].tool_call_id) {
                        tname = tc.name;
                    }
                }
                append_tool_response(pieces, tname, flat[k].content);
                tr_out = true;
                prev_message_type = "tool_response";
            }
        }

        const std::string content =
            role == "model" ? strip_thinking(msg.content) : trim_ws(msg.content);
        push_text(pieces, content);
        const bool has_content = !trim_ws(content).empty();
        // Do not splice when a turn has both tool responses and trailing content, because the
        // remembered body covers pre-response tokens together with content.
        if (spliceable && !(tr_out && has_content) && msg.orig_index < rendered.bodies.size()) {
            const std::size_t body_last = tr_out ? before_tool_responses : pieces.size();
            if (body_last > body_first) {
                rendered.bodies[msg.orig_index] = {body_first, body_last};
            }
        }

        std::string next_nt_role;
        bool next_nt_found = false;
        for (std::size_t j = idx + 1; j < flat.size(); ++j) {
            if (flat[j].role != "tool") {
                next_nt_role = flat[j].role;
                next_nt_found = true;
                break;
            }
        }
        const bool continues_into_next =
            (role == "model" && next_nt_role == "assistant" && (msg.tool_calls.empty() || tr_out));

        if (prev_message_type == "tool_call" && !tr_out) {
            push_special(pieces, kGemma4StartToolResponse);
        } else if (continues_into_next) {
            // Leave turn open for the continuation model message.
        } else if (!(tr_out && !has_content && !next_nt_found)) {
            push_special(pieces, kGemma4EndTurn);
            push_text(pieces, "\n");
        }
        prev_non_tool_role = msg.role;
    }

    rendered.reusable_piece = pieces.size();
    if (options.add_generation_prompt) {
        if (prev_message_type != "tool_response" && prev_message_type != "tool_call") {
            push_special(pieces, kGemma4StartTurn);
            push_text(pieces, "model\n");
            rendered.reusable_piece = pieces.size();
            if (!options.enable_thinking) {
                push_special(pieces, kGemma4StartChannel);
                push_text(pieces, "thought\n");
                push_special(pieces, kGemma4EndChannel);
            }
        } else if (prev_message_type == "tool_response" && options.enable_thinking) {
            push_special(pieces, kGemma4StartChannel);
            push_text(pieces, "thought\n");
            rendered.starts_in_thinking = true;
            rendered.reusable_piece = pieces.size();
        } else {
            rendered.reusable_piece = pieces.size();
        }
    }

    return rendered;
}

Result<std::vector<Gemma4Piece>> render_gemma4_pieces(std::span<const ChatMessage> messages,
                                                      const Gemma4ChatOptions& options) {
    auto rendered = render_gemma4_turns(messages, options);
    if (!rendered) {
        return forward_error(rendered);
    }
    return std::move(rendered->pieces);
}

Result<std::string> render_gemma4(std::span<const ChatMessage> messages,
                                  const Gemma4ChatOptions& options) {
    auto pieces = render_gemma4_pieces(messages, options);
    if (!pieces) {
        return forward_error(pieces);
    }
    std::string out;
    for (const auto& p : *pieces) {
        out += p.text;
    }
    return out;
}

Result<std::vector<std::int32_t>> encode_gemma4_prompt(const BpeTokenizer& tokenizer,
                                                       std::span<const Gemma4Piece> pieces) {
    std::vector<std::int32_t> ids;
    std::string run;
    const auto flush_run = [&]() -> Status {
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
    for (const auto& piece : pieces) {
        if (!piece.ids.empty()) {
            if (auto status = flush_run(); !status) {
                return forward_error(status);
            }
            ids.insert(ids.end(), piece.ids.begin(), piece.ids.end());
        } else if (piece.special) {
            if (auto status = flush_run(); !status) {
                return forward_error(status);
            }
            const auto id = tokenizer.token_id(piece.text);
            if (!id) {
                return fail(ErrorCode::Format, "gemma4 chat: tokenizer has no special token '{}'",
                            piece.text);
            }
            ids.push_back(*id);
        } else {
            run += piece.text;
        }
    }
    if (auto status = flush_run(); !status) {
        return forward_error(status);
    }
    return ids;
}

} // namespace macinfer::tokenizer
