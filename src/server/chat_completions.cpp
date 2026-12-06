#include "server/chat_completions.hpp"

#include <nlohmann/json.hpp>
#include <string>

#include "tokenizer/deepseek_chat.hpp"
#include "tokenizer/python_json.hpp"

namespace macinfer::server {
namespace {

using Json = nlohmann::ordered_json;
using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using Role = ChatMessage::Role;
using In = ChatTurn::Role;

// The DeepSeek-V4 efforts of the OpenAI names. DeepSeek-V4 has three: low, high and max.
std::expected<std::string, ApiError> deepseek_effort(std::string_view effort) {
    if (effort == "minimal" || effort == "low") {
        return "low";
    }
    if (effort == "medium" || effort == "high") {
        return "high";
    }
    if (effort == "xhigh" || effort == "max") {
        return "max";
    }
    return std::unexpected(
        invalid_request("reasoning_effort: none, minimal, low, medium, high, xhigh or max"));
}

} // namespace

std::expected<MessagesRequest, ApiError> chat_messages_request(const ChatRequest& chat) {
    MessagesRequest request;
    request.model = chat.model;
    request.max_tokens = chat.max_tokens.value_or(0);
    request.temperature = chat.temperature;
    request.top_p = chat.top_p;
    request.stop_sequences = chat.stop;
    request.stream = chat.stream;
    request.find_answers_by_text = true;
    // Every turn keeps its reasoning, so a conversation only grows at its end (ADR-061).
    request.chat.drop_thinking = false;

    request.chat.thinking = chat.thinking.value_or(false);
    if (chat.reasoning_effort) {
        if (*chat.reasoning_effort == "none") {
            request.chat.thinking = false;
        } else {
            auto effort = deepseek_effort(*chat.reasoning_effort);
            if (!effort) {
                return std::unexpected(effort.error());
            }
            request.chat.reasoning_effort = std::move(*effort);
            // An effort asks for thinking, unless thinking.type says disabled.
            request.chat.thinking = chat.thinking.value_or(true);
        }
    }

    ChatMessage system{.role = Role::System};
    for (const ChatTurn& turn : chat.messages) {
        if ((turn.role == In::System || turn.role == In::Developer) && !turn.text.empty()) {
            system.content += system.content.empty() ? turn.text : "\n\n" + turn.text;
        }
    }
    for (const Json& tool : chat.tools) {
        system.tools.push_back(tokenizer::python_json(tool));
    }
    if (!system.content.empty() || !system.tools.empty()) {
        request.messages.push_back(std::move(system));
        request.answer_keys.emplace_back();
    }

    for (const ChatTurn& turn : chat.messages) {
        if (turn.role == In::System || turn.role == In::Developer) {
            continue; // its text is in the system prompt
        }
        if (turn.role == In::User || turn.role == In::Tool) {
            ContentBlock block =
                turn.role == In::User
                    ? ContentBlock{ContentBlock::Kind::Text, turn.text, ""}
                    : ContentBlock{ContentBlock::Kind::ToolResult, turn.text, turn.tool_call_id};
            // Tool results and user texts in a row become one user turn.
            if (!request.messages.empty() && request.messages.back().role == Role::User) {
                request.messages.back().blocks.push_back(std::move(block));
            } else {
                request.messages.push_back(ChatMessage{.role = Role::User, .blocks = {block}});
                request.answer_keys.emplace_back();
            }
            continue;
        }
        if (!request.messages.empty() && request.messages.back().role == Role::Assistant) {
            return std::unexpected(invalid_request("messages: two assistant turns in a row"));
        }
        ChatMessage answer{
            .role = Role::Assistant, .content = turn.text, .thinking = turn.reasoning.value_or("")};
        std::vector<std::string> ids;
        for (const tokenizer::ToolCall& call : turn.tool_calls) {
            // Python's JSON of the parsed arguments, as the Messages API writes a tool_use
            // input. Arguments that are not JSON stay text: the format writes them as one
            // parameter, as encoding_dsv4.py does.
            const Json parsed = Json::parse(call.arguments, nullptr, false);
            answer.tool_calls.push_back(
                {call.id, call.name,
                 parsed.is_discarded() ? call.arguments : tokenizer::python_json(parsed)});
            ids.push_back(call.id);
        }
        request.answer_keys.push_back(chat_answer_key(ids));
        request.messages.push_back(std::move(answer));
    }
    if (request.messages.empty() || request.messages.back().role != Role::User) {
        return std::unexpected(invalid_request(
            "messages: the last message must be the user's or a tool result; this server does "
            "not continue an assistant turn"));
    }
    return request;
}

Result<std::vector<std::int32_t>> forced_call_tokens(const tokenizer::BpeTokenizer& tokenizer,
                                                     std::string_view name) {
    // "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"NAME\">\n", as render_tool_calls() of
    // deepseek_chat.cpp writes a call. ｜DSML｜ is an added token, and the name stays text.
    const std::string dsml(tokenizer::kDeepseekDsml);
    const std::vector<tokenizer::PromptPiece> pieces{
        {"\n\n<", false},
        {dsml, true},
        {"tool_calls>\n<", false},
        {dsml, true},
        {"invoke name=\"" + std::string(name) + "\">\n", false},
    };
    return tokenizer::encode_prompt(tokenizer, pieces);
}

} // namespace macinfer::server
