#include "tokenizer/deepseek_chat.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <nlohmann/json.hpp>
#include <utility>

#include "tokenizer/python_json.hpp"

namespace macinfer::tokenizer {
namespace {

using Role = ChatMessage::Role;
using Kind = ContentBlock::Kind;

// The instructions that encode_messages() puts at the very start of a prompt in thinking
// mode. "low" has none. The text must stay exactly as DeepSeek wrote it. — is the dash
// that the max text has.
constexpr std::array<std::pair<std::string_view, std::string_view>, 3> kEffortPrompts{{
    {"low", ""},
    {"high",
     "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
     "You MUST be very thorough in your thinking and comprehensively decompose the problem to "
     "resolve the root cause, rigorously stress-testing your logic against all potential paths, "
     "edge cases, and adversarial scenarios.\n"
     "Explicitly write out your entire deliberation process, documenting every intermediate "
     "step, considered alternative, and rejected hypothesis to ensure absolutely no assumption "
     "is left unchecked.\n\n"},
    {"max",
     "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n"
     "You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: "
     "exhaustively decompose the problem into its most fundamental components, trace every "
     "causal chain to its root, and resolve the underlying cause rather than any surface "
     "symptom.\n"
     "Do not stop reasoning until you have independently verified the solution from multiple "
     "angles and are certain that no assumption remains unchecked and no error remains "
     "undiscovered.\n\n"},
}};

// TOOLS_TEMPLATE of encoding_dsv4.py, cut where the tool schemas go. The text must stay
// exactly as DeepSeek wrote it. It holds added tokens (｜DSML｜, <think>, </think>), which
// PromptBuilder::markup() turns into special pieces, as the reference's tokenizer does.
constexpr std::string_view kToolsBefore =
    "## Tools\n"
    "\n"
    "You have access to a set of tools to help answer the user's question. You can invoke "
    "tools by writing a \"<｜DSML｜tool_calls>\" block like the following:\n"
    "\n"
    "<｜DSML｜tool_calls>\n"
    "<｜DSML｜invoke name=\"$TOOL_NAME\">\n"
    "<｜DSML｜parameter name=\"$PARAMETER_NAME\" "
    "string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n"
    "...\n"
    "</｜DSML｜invoke>\n"
    "<｜DSML｜invoke name=\"$TOOL_NAME2\">\n"
    "...\n"
    "</｜DSML｜invoke>\n"
    "</｜DSML｜tool_calls>\n"
    "\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other "
    "types (numbers, booleans, arrays, objects), pass the value in JSON format and set "
    "`string=\"false\"`.\n"
    "\n"
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete "
    "reasoning inside <think>...</think> BEFORE any tool calls or final response.\n"
    "\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n"
    "\n"
    "### Available Tool Schemas\n"
    "\n";
constexpr std::string_view kToolsAfter = "\n"
                                         "\n"
                                         "You MUST strictly follow the above defined tool name "
                                         "and parameter schemas to invoke tool calls.\n";

// The added tokens that the template's own text can hold.
constexpr std::array<std::string_view, 7> kTemplateTokens{
    kDeepseekBos,        kDeepseekEos,      kDeepseekUser, kDeepseekAssistant,
    kDeepseekThinkStart, kDeepseekThinkEnd, kDeepseekDsml,
};

// Builds the pieces of a prompt. markup() is the template's text: each added token in it
// becomes a special piece. text() is a client's text, which stays text whatever it holds.
class PromptBuilder {
public:
    void markup(std::string_view text) {
        while (!text.empty()) {
            std::size_t at = std::string_view::npos;
            std::string_view found;
            for (const std::string_view token : kTemplateTokens) {
                const std::size_t pos = text.find(token);
                if (pos < at) {
                    at = pos;
                    found = token;
                }
            }
            if (at == std::string_view::npos) {
                this->text(text);
                return;
            }
            this->text(text.substr(0, at));
            token(found);
            text.remove_prefix(at + found.size());
        }
    }
    void text(std::string_view text) {
        if (text.empty()) {
            return;
        }
        if (!pieces_.empty() && !pieces_.back().special) {
            pieces_.back().text += text;
        } else {
            pieces_.push_back({std::string(text), false});
        }
    }
    void token(std::string_view token) { pieces_.push_back({std::string(token), true}); }
    std::size_t size() const { return pieces_.size(); }
    // True when the next text starts a new piece: nothing yet, or an added token last.
    bool at_token() const { return pieces_.empty() || pieces_.back().special; }
    std::vector<PromptPiece> take() { return std::move(pieces_); }

private:
    std::vector<PromptPiece> pieces_;
};

// The arguments of a call as DSML parameters, as encode_arguments_to_dsml() writes them: a
// string as it is, with string="true", and any other value as Python's JSON, with
// string="false". Arguments that are not a JSON object become one parameter named
// "arguments" that holds the text. The reference does that for text that is not JSON.
void render_arguments(PromptBuilder& out, std::string_view arguments) {
    auto parsed = nlohmann::ordered_json::parse(arguments, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        parsed = nlohmann::ordered_json::object({{"arguments", std::string(arguments)}});
    }
    bool first = true;
    for (const auto& [key, value] : parsed.items()) {
        if (!first) {
            out.markup("\n");
        }
        first = false;
        out.markup("<｜DSML｜parameter name=\"");
        out.text(key);
        out.markup(value.is_string() ? "\" string=\"true\">" : "\" string=\"false\">");
        out.text(value.is_string() ? value.get_ref<const std::string&>() : python_json(value));
        out.markup("</｜DSML｜parameter>");
    }
}

void render_tool_calls(PromptBuilder& out, std::span<const ToolCall> calls) {
    out.markup("\n\n<｜DSML｜tool_calls>\n");
    for (std::size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) {
            out.markup("\n");
        }
        out.markup("<｜DSML｜invoke name=\"");
        out.text(calls[i].name);
        out.markup("\">\n");
        render_arguments(out, calls[i].arguments);
        out.markup("\n</｜DSML｜invoke>");
    }
    out.markup("\n</｜DSML｜tool_calls>");
}

// The blocks of a user turn, joined by blank lines. Tool results come in the order of the
// last assistant turn's calls, as sort_tool_results_by_call_order() puts them: a result whose
// id is unknown sorts as the first call, the sort keeps equal ones in place, and text blocks
// keep their places.
void render_blocks(PromptBuilder& out, std::span<const ContentBlock> blocks,
                   const std::map<std::string, std::size_t>& call_order) {
    std::vector<const ContentBlock*> results;
    for (const ContentBlock& block : blocks) {
        if (block.kind == Kind::ToolResult) {
            results.push_back(&block);
        }
    }
    if (results.size() > 1 && !call_order.empty()) {
        const auto order = [&](const ContentBlock* block) {
            const auto found = call_order.find(block->tool_use_id);
            return found == call_order.end() ? std::size_t{0} : found->second;
        };
        std::ranges::stable_sort(results, {}, order);
    }
    std::size_t next_result = 0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        if (i > 0) {
            out.markup("\n\n");
        }
        const ContentBlock& block =
            blocks[i].kind == Kind::ToolResult ? *results[next_result++] : blocks[i];
        switch (block.kind) {
        case Kind::Text:
            out.text(block.text);
            break;
        case Kind::ToolResult:
            out.markup("<tool_result>");
            out.text(block.text);
            out.markup("</tool_result>");
            break;
        case Kind::Unsupported:
            out.markup("[Unsupported ");
            out.text(block.text);
            out.markup("]");
            break;
        }
    }
}

} // namespace

bool is_deepseek_effort(std::string_view effort) {
    for (const auto& [name, prompt] : kEffortPrompts) {
        if (name == effort) {
            return true;
        }
    }
    return false;
}

Result<RenderedPrompt> render_deepseek_v4_turns(std::span<const ChatMessage> messages,
                                                const DeepseekChatOptions& options) {
    if (messages.empty()) {
        return fail(ErrorCode::InvalidArgument, "a DeepSeek-V4 prompt needs a message");
    }
    std::string_view effort_prompt;
    bool known_effort = false;
    for (const auto& [name, prompt] : kEffortPrompts) {
        if (name == options.reasoning_effort) {
            effort_prompt = prompt;
            known_effort = true;
        }
    }
    if (!known_effort) {
        return fail(ErrorCode::InvalidArgument,
                    "the reasoning effort of DeepSeek-V4 is low, high or max, got \"{}\"",
                    options.reasoning_effort);
    }
    std::ptrdiff_t last_user = -1;
    bool any_tools = false;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role == Role::Developer) {
            return fail(ErrorCode::Unsupported,
                        "the DeepSeek-V4 format has no developer role here");
        }
        if (messages[i].role == Role::User) {
            last_user = static_cast<std::ptrdiff_t>(i);
        }
        if (!messages[i].tools.empty() && messages[i].role != Role::System) {
            return fail(ErrorCode::InvalidArgument, "only a system message can carry tools");
        }
        any_tools = any_tools || !messages[i].tools.empty();
    }
    // With tools, encode_messages() keeps every turn's reasoning.
    const bool drop_thinking = options.drop_thinking && !any_tools;
    // A turn keeps its reasoning when nothing drops it, or when it comes after the last user
    // message: that turn is the one the model is writing or just wrote.
    const auto keeps_reasoning = [&](std::size_t i) {
        return !drop_thinking || static_cast<std::ptrdiff_t>(i) >= last_user;
    };

    PromptBuilder out;
    std::vector<std::pair<std::size_t, std::size_t>> bodies(messages.size());
    out.token(kDeepseekBos);
    if (options.thinking) {
        out.markup(effort_prompt);
    }
    // The position of each call of the last assistant turn with calls, by id.
    std::map<std::string, std::size_t> call_order;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const ChatMessage& message = messages[i];
        switch (message.role) {
        case Role::System:
            out.text(message.content);
            if (!message.tools.empty()) {
                out.markup("\n\n");
                out.markup(kToolsBefore);
                for (std::size_t t = 0; t < message.tools.size(); ++t) {
                    if (t > 0) {
                        out.markup("\n");
                    }
                    out.text(message.tools[t]);
                }
                out.markup(kToolsAfter);
            }
            break;
        case Role::User:
            out.token(kDeepseekUser);
            if (message.blocks.empty()) {
                out.text(message.content);
            } else {
                render_blocks(out, message.blocks, call_order);
            }
            break;
        case Role::Assistant: {
            const std::size_t first = out.size();
            const bool clean = out.at_token();
            if (options.thinking && keeps_reasoning(i)) {
                out.text(message.thinking);
                out.token(kDeepseekThinkEnd);
            }
            out.text(message.content);
            if (!message.tool_calls.empty()) {
                render_tool_calls(out, message.tool_calls);
                call_order.clear();
                for (std::size_t c = 0; c < message.tool_calls.size(); ++c) {
                    if (!message.tool_calls[c].id.empty()) {
                        call_order[message.tool_calls[c].id] = c;
                    }
                }
            }
            out.token(kDeepseekEos);
            if (clean) {
                bodies[i] = {first, out.size()};
            }
            break;
        }
        case Role::Developer:
            break; // refused above
        }
        // After a user message that an assistant turn follows, or that ends the conversation,
        // the assistant turn opens. Its first token says whether the model reasons first.
        const bool assistant_next =
            i + 1 == messages.size() || messages[i + 1].role == Role::Assistant;
        if (message.role == Role::User && assistant_next) {
            out.token(kDeepseekAssistant);
            out.token(options.thinking && keeps_reasoning(i) ? kDeepseekThinkStart
                                                             : kDeepseekThinkEnd);
        }
    }
    return RenderedPrompt{out.take(), std::move(bodies)};
}

Result<std::vector<PromptPiece>> render_deepseek_v4_pieces(std::span<const ChatMessage> messages,
                                                           const DeepseekChatOptions& options) {
    auto rendered = render_deepseek_v4_turns(messages, options);
    if (!rendered) {
        return forward_error(rendered);
    }
    return std::move(rendered->pieces);
}

Result<std::string> render_deepseek_v4(std::span<const ChatMessage> messages,
                                       const DeepseekChatOptions& options) {
    auto pieces = render_deepseek_v4_pieces(messages, options);
    if (!pieces) {
        return forward_error(pieces);
    }
    std::string out;
    for (const PromptPiece& piece : *pieces) {
        out += piece.text;
    }
    return out;
}

Result<std::vector<std::int32_t>> encode_prompt(const BpeTokenizer& tokenizer,
                                                std::span<const PromptPiece> pieces) {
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
    for (const PromptPiece& piece : pieces) {
        if (!piece.ids.empty()) {
            if (auto flushed = flush(); !flushed) {
                return forward_error(flushed);
            }
            ids.insert(ids.end(), piece.ids.begin(), piece.ids.end());
            continue;
        }
        if (!piece.special) {
            run += piece.text;
            continue;
        }
        if (auto flushed = flush(); !flushed) {
            return forward_error(flushed);
        }
        auto encoded = tokenizer.encode(piece.text, /*allow_special=*/true);
        if (!encoded) {
            return forward_error(encoded);
        }
        if (encoded->size() != 1) {
            return fail(ErrorCode::Format, "\"{}\" is not one added token of this tokenizer",
                        piece.text);
        }
        ids.push_back(encoded->front());
    }
    if (auto flushed = flush(); !flushed) {
        return forward_error(flushed);
    }
    return ids;
}

} // namespace macinfer::tokenizer
