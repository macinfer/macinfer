#include "server/inkling2/chat_completions.hpp"

#include <algorithm>
#include <format>
#include <nlohmann/json.hpp>
#include <string>

#include "tokenizer/inkling2_chat.hpp"

namespace macinfer::server::inkling2 {
namespace {

using Json = nlohmann::ordered_json;
using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using Role = ChatMessage::Role;
using In = ChatTurn::Role;

bool is_inkling_effort(std::string_view effort) {
    for (const std::string_view name :
         {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) {
        if (effort == name) {
            return true;
        }
    }
    return false;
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

    request.chat.reasoning_effort = "high";
    if (chat.reasoning_effort) {
        if (!is_inkling_effort(*chat.reasoning_effort)) {
            return std::unexpected(invalid_request(
                "reasoning_effort: none, minimal, low, medium, high, xhigh or max"));
        }
        request.chat.reasoning_effort = *chat.reasoning_effort;
    }
    if (chat.thinking == false) {
        request.chat.reasoning_effort = "none";
    }
    for (const Json& tool : chat.tools) {
        request.chat.tools.push_back(tool.dump(-1, ' ', false, Json::error_handler_t::replace));
    }

    for (std::size_t i = 0; i < chat.messages.size(); ++i) {
        const ChatTurn& turn = chat.messages[i];
        // A system message keeps its place, as in the template.
        if (turn.role == In::System || turn.role == In::Developer) {
            if (!turn.text.empty()) {
                request.messages.push_back(ChatMessage{.role = Role::System, .content = turn.text});
                request.answer_keys.emplace_back();
            }
            continue;
        }
        if (turn.role == In::User || turn.role == In::Tool) {
            ContentBlock block =
                turn.role == In::User
                    ? ContentBlock{ContentBlock::Kind::Text, turn.text, ""}
                    : ContentBlock{ContentBlock::Kind::ToolResult, turn.text, turn.tool_call_id};
            // User turns in a row become one. Each block renders as a message of its own
            // anyway, so this changes no token.
            if (!request.messages.empty() && request.messages.back().role == Role::User) {
                request.messages.back().blocks.push_back(std::move(block));
            } else {
                request.messages.push_back(ChatMessage{.role = Role::User, .blocks = {block}});
                request.answer_keys.emplace_back();
            }
            continue;
        }
        const auto prev = std::find_if(request.messages.rbegin(), request.messages.rend(),
                                       [](const ChatMessage& m) { return m.role != Role::System; });
        if (prev != request.messages.rend() && prev->role == Role::Assistant) {
            return std::unexpected(invalid_request("messages: two assistant turns in a row"));
        }
        ChatMessage answer{
            .role = Role::Assistant, .content = turn.text, .thinking = turn.reasoning.value_or("")};
        std::vector<std::string> ids;
        for (std::size_t c = 0; c < turn.tool_calls.size(); ++c) {
            const tokenizer::ToolCall& call = turn.tool_calls[c];
            // The template writes the arguments as a JSON object.
            const Json parsed = Json::parse(call.arguments, nullptr, false);
            if (parsed.is_discarded() || !parsed.is_object()) {
                return std::unexpected(invalid_request(std::format(
                    "messages[{}].tool_calls[{}].function.arguments: a JSON object", i, c)));
            }
            answer.tool_calls.push_back({call.id, call.name, parsed.dump()});
            ids.push_back(call.id);
        }
        request.answer_keys.push_back(chat_answer_key(ids));
        request.messages.push_back(std::move(answer));
    }
    // System messages can follow the user's turn, but the last other message must be the
    // user's or a tool result.
    const auto last = std::find_if(request.messages.rbegin(), request.messages.rend(),
                                   [](const ChatMessage& m) { return m.role != Role::System; });
    if (last == request.messages.rend() || last->role != Role::User) {
        return std::unexpected(invalid_request(
            "messages: the last message must be the user's or a tool result; this server does "
            "not continue an assistant turn"));
    }
    return request;
}

Result<std::vector<std::int32_t>> forced_call_tokens(const tokenizer::BpeTokenizer& tokenizer,
                                                     std::string_view name) {
    // As the template writes a call: NAME<|content_invoke_tool_json|>{"name":"NAME","args":
    // with no spaces. The role token before it is the model's.
    const std::vector<tokenizer::Inkling2Piece> pieces{
        {std::string(name), false},
        {std::string(tokenizer::kInkling2ToolJson), true},
        {"{\"name\":" + Json(std::string(name)).dump() + ",\"args\":", false},
    };
    return tokenizer::encode_inkling2_prompt(tokenizer, pieces);
}

} // namespace macinfer::server::inkling2
