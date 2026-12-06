// The DeepSeek-V4 family for the shared server (server/deepseek_v4/format.hpp; design doc:
// Architecture; `macinfer serve`).
#include "server/deepseek_v4/format.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <span>
#include <utility>

#include "tokenizer/deepseek_parser.hpp"
#include "tokenizer/python_json.hpp"

namespace macinfer::server::deepseek_v4 {
namespace {

using Json = nlohmann::ordered_json;
using shared::MessagesRequest;
using shared::OutputParser;
using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using tokenizer::DeepseekParser;
using Role = ChatMessage::Role;
using In = ChatTurn::Role;

// Python's JSON of a JSON text, or the text itself when it is not JSON.
std::string python_line(std::string_view text) {
    const Json parsed = Json::parse(text, nullptr, false);
    return parsed.is_discarded() ? std::string(text) : tokenizer::python_json(parsed);
}

class DeepseekOutput final : public OutputParser {
public:
    DeepseekOutput(DeepseekParser parser, bool thinking, std::int32_t think_end, std::int32_t eos,
                   std::vector<std::int32_t> call_opening)
        : parser_(std::move(parser)), thinking_(thinking), think_end_(think_end), eos_(eos),
          call_opening_(std::move(call_opening)) {}

    Result<Step> push(std::int32_t token) override {
        const bool in_call = parser_.part() == DeepseekParser::Part::ToolCalls;
        auto step = parser_.push(token);
        if (!step) {
            return forward_error(step);
        }
        Step out = convert(std::move(*step));
        // The parser keeps a DSML block's text, so no text of the call has gone out.
        out.call_started = !in_call && parser_.part() == DeepseekParser::Part::ToolCalls;
        return out;
    }

    std::vector<std::int32_t> instead_of(std::int32_t /*sampled*/) override {
        // Once the reasoning is closed, at once in chat mode.
        if (call_opening_.empty() || !parser_.reasoning_closed()) {
            return {};
        }
        return std::exchange(call_opening_, {});
    }

    Step finish() override { return convert(parser_.finish()); }
    const std::string& reasoning() const override { return parser_.reasoning(); }
    const std::string& answer() const override { return parser_.answer(); }
    const std::vector<tokenizer::ToolCall>& tool_calls() const override {
        return parser_.tool_calls();
    }
    bool malformed_tool_calls() const override { return parser_.malformed_tool_calls(); }

    std::vector<std::int32_t> answer_body(std::span<const std::int32_t> generated,
                                          bool done) const override {
        std::vector<std::int32_t> body(generated.begin(), generated.end());
        if (!done) {
            if (thinking_ && !parser_.reasoning_closed() && think_end_ >= 0) {
                body.push_back(think_end_);
            }
            body.push_back(eos_);
        }
        return body;
    }

    std::size_t prompt_tokens_in_body() const override { return 0; }

    std::string answer_tag() const override {
        return thinking_ ? "\x1fthinking"
                         : "\x1f"
                           "chat";
    }

private:
    static Step convert(DeepseekParser::Step step) {
        Step out;
        out.part = step.part == DeepseekParser::Part::Reasoning ? Part::Reasoning
                   : step.part == DeepseekParser::Part::Answer  ? Part::Answer
                                                                : Part::Other;
        out.text = std::move(step.text);
        out.done = step.done;
        out.tool_calls = std::move(step.tool_calls);
        out.stop_sequence = std::move(step.stop_sequence);
        return out;
    }

    DeepseekParser parser_;
    bool thinking_;
    std::int32_t think_end_;
    std::int32_t eos_;
    std::vector<std::int32_t> call_opening_; // a named function's, until it is written
};

// The DeepSeek-V4 effort of an OpenAI name. DeepSeek-V4 has three: low, high and max.
std::expected<std::string, ApiError> chat_effort(std::string_view effort) {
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

DeepseekConversation deepseek_conversation(const MessagesRequest& request) {
    DeepseekConversation out;
    ChatMessage system{.role = Role::System};
    for (const ChatMessage& message : request.messages) {
        if (message.role == Role::System && !message.content.empty()) {
            system.content += system.content.empty() ? message.content : "\n\n" + message.content;
        }
    }
    for (const std::string& tool : request.tools) {
        system.tools.push_back(python_line(tool));
    }
    if (!system.content.empty() || !system.tools.empty()) {
        out.messages.push_back(std::move(system));
        out.answer_keys.emplace_back();
    }
    for (std::size_t i = 0; i < request.messages.size(); ++i) {
        const ChatMessage& message = request.messages[i];
        if (message.role == Role::System) {
            continue; // its text is in the system prompt
        }
        // User turns that only a system message kept apart become one, as merge_tool_messages()
        // of encoding_dsv4.py joins user turns in a row.
        if (message.role == Role::User && !out.messages.empty() &&
            out.messages.back().role == Role::User) {
            auto& blocks = out.messages.back().blocks;
            blocks.insert(blocks.end(), message.blocks.begin(), message.blocks.end());
            continue;
        }
        ChatMessage turn = message;
        for (tokenizer::ToolCall& call : turn.tool_calls) {
            call.arguments = python_line(call.arguments);
        }
        out.messages.push_back(std::move(turn));
        out.answer_keys.push_back(i < request.answer_keys.size() ? request.answer_keys[i] : "");
    }
    return out;
}

namespace {

class DeepseekFormat final : public shared::ChatFormat {
public:
    std::optional<std::string> tool_spec(std::string_view function) const override {
        return python_line(function);
    }

    // A deferred tool's line shows only where a tool result refers to it (ADR-084).
    bool referenced_tools_join() const override { return false; }

    std::expected<void, ApiError> check(const MessagesRequest& request) const override {
        if (auto options = deepseek_options(request); !options) {
            return std::unexpected(options.error());
        }
        return {};
    }

    std::expected<MessagesRequest, ApiError> chat_request(const ChatRequest& chat) const override {
        MessagesRequest request;
        request.model = chat.model;
        request.max_tokens = chat.max_tokens.value_or(0);
        request.temperature = chat.temperature;
        request.top_p = chat.top_p;
        request.stop_sequences = chat.stop;
        request.stream = chat.stream;
        request.find_answers_by_text = true;
        request.tool_choice = chat.tool_choice;

        bool thinking = chat.thinking.value_or(false);
        if (chat.reasoning_effort) {
            if (*chat.reasoning_effort == "none") {
                thinking = false;
            } else {
                auto effort = chat_effort(*chat.reasoning_effort);
                if (!effort) {
                    return std::unexpected(effort.error());
                }
                request.effort = std::move(*effort);
                // An effort asks for thinking, unless thinking.type says disabled.
                thinking = chat.thinking.value_or(true);
            }
        }
        request.thinking = thinking;
        // The whole tool, as the client sent it, becomes its line (deepseek_conversation()).
        for (const Json& tool : chat.tools) {
            request.tools.push_back(tool.dump(-1, ' ', false, Json::error_handler_t::replace));
        }

        for (const ChatTurn& turn : chat.messages) {
            if (turn.role == In::System || turn.role == In::Developer) {
                if (!turn.text.empty()) {
                    request.messages.push_back(
                        ChatMessage{.role = Role::System, .content = turn.text});
                    request.answer_keys.emplace_back();
                }
                continue;
            }
            if (turn.role == In::User || turn.role == In::Tool) {
                ContentBlock block = turn.role == In::User
                                         ? ContentBlock{ContentBlock::Kind::Text, turn.text, ""}
                                         : ContentBlock{ContentBlock::Kind::ToolResult, turn.text,
                                                        turn.tool_call_id};
                // Tool results and user texts in a row become one user turn.
                const auto prev =
                    std::find_if(request.messages.rbegin(), request.messages.rend(),
                                 [](const ChatMessage& m) { return m.role != Role::System; });
                if (prev != request.messages.rend() && prev->role == Role::User) {
                    prev->blocks.push_back(std::move(block));
                } else {
                    request.messages.push_back(ChatMessage{.role = Role::User, .blocks = {block}});
                    request.answer_keys.emplace_back();
                }
                continue;
            }
            const auto prev =
                std::find_if(request.messages.rbegin(), request.messages.rend(),
                             [](const ChatMessage& m) { return m.role != Role::System; });
            if (prev != request.messages.rend() && prev->role == Role::Assistant) {
                return std::unexpected(invalid_request("messages: two assistant turns in a row"));
            }
            ChatMessage answer{.role = Role::Assistant,
                               .content = turn.text,
                               .thinking = turn.reasoning.value_or("")};
            std::vector<std::string> ids;
            for (const tokenizer::ToolCall& call : turn.tool_calls) {
                answer.tool_calls.push_back({call.id, call.name, call.arguments});
                ids.push_back(call.id);
            }
            request.answer_keys.push_back(chat_answer_key(ids));
            request.messages.push_back(std::move(answer));
        }
        const auto last = std::find_if(request.messages.rbegin(), request.messages.rend(),
                                       [](const ChatMessage& m) { return m.role != Role::System; });
        if (last == request.messages.rend() || last->role != Role::User) {
            return std::unexpected(invalid_request(
                "messages: the last message must be the user's or a tool result; this server "
                "does not continue an assistant turn"));
        }
        return request;
    }

    Result<shared::PromptTokens> prompt_tokens(const MessagesRequest& request,
                                               const tokenizer::BpeTokenizer& tokenizer,
                                               const shared::AnswerMemory& answers) const override {
        auto options = deepseek_options(request);
        if (!options) {
            return fail(ErrorCode::InvalidArgument, "{}", options.error().message);
        }
        const DeepseekConversation conversation = deepseek_conversation(request);
        auto rendered = tokenizer::render_deepseek_v4_turns(conversation.messages, *options);
        if (!rendered) {
            return forward_error(rendered);
        }
        const std::span<const tokenizer::PromptPiece> pieces(rendered->pieces);
        // The base ends at the first user token: the system prompt and the tools come before
        // it.
        const auto first_user = std::ranges::find_if(pieces, [](const tokenizer::PromptPiece& p) {
            return p.special && p.text == tokenizer::kDeepseekUser;
        });
        const auto split = static_cast<std::size_t>(first_user - pieces.begin());
        const std::string tag = options->thinking ? "\x1fthinking"
                                                  : "\x1f"
                                                    "chat";

        // The pieces go into tokens from the first to the last, so the tokens before each
        // answer are known when its turn comes: find_after() needs their hash. Each cut lies
        // at an added token (the first user token, and both ends of an answer's body), where
        // encode_prompt() ends a run of text anyway, so the parts give the same tokens as one
        // call.
        shared::PromptTokens out;
        shared::TokenHash hash;
        std::size_t done = 0; // the pieces in out.tokens
        const auto encode_until = [&](std::size_t end) -> Status {
            while (done < end) {
                const std::size_t stop = done < split && split < end ? split : end;
                auto ids = tokenizer::encode_prompt(tokenizer, pieces.subspan(done, stop - done));
                if (!ids) {
                    return forward_error(ids);
                }
                hash.add(*ids);
                out.tokens.insert(out.tokens.end(), ids->begin(), ids->end());
                done = stop;
                if (done == split) {
                    out.base = out.tokens.size();
                }
            }
            return {};
        };
        for (std::size_t i = 0; i < conversation.messages.size(); ++i) {
            const auto [first, last] = rendered->bodies[i];
            if (first == last) {
                continue;
            }
            if (auto encoded = encode_until(first); !encoded) {
                return forward_error(encoded);
            }
            const ChatMessage& turn = conversation.messages[i];
            auto body =
                answers.find(conversation.answer_keys[i], shared::canonical_answer(turn) + tag);
            if (!body && request.find_answers_by_text) {
                body = answers.find_after(shared::visible_answer(turn) + tag, hash.value());
            }
            if (!body) {
                continue; // encode_until() encodes the client's copy of the turn
            }
            hash.add(*body);
            out.tokens.insert(out.tokens.end(), body->begin(), body->end());
            done = last;
            ++out.spliced;
        }
        if (auto encoded = encode_until(pieces.size()); !encoded) {
            return forward_error(encoded);
        }
        return out;
    }

    Result<std::unique_ptr<OutputParser>>
    parser(const MessagesRequest& request,
           const tokenizer::BpeTokenizer& tokenizer) const override {
        auto options = deepseek_options(request);
        if (!options) {
            return fail(ErrorCode::InvalidArgument, "{}", options.error().message);
        }
        auto parser =
            DeepseekParser::create(tokenizer, options->thinking,
                                   {.tool_calls = true, .stop_sequences = request.stop_sequences});
        if (!parser) {
            return forward_error(parser);
        }
        const auto think_end = tokenizer.token_id(tokenizer::kDeepseekThinkEnd);
        const auto eos = tokenizer.token_id(tokenizer::kDeepseekEos);
        if (!eos) {
            return fail(ErrorCode::NotFound, "the tokenizer is not DeepSeek-V4's");
        }
        std::vector<std::int32_t> opening;
        if (request.tool_choice.mode == ToolChoice::Mode::Function) {
            auto made = deepseek_call_opening(tokenizer, request.tool_choice.name);
            if (!made) {
                return forward_error(made);
            }
            opening = std::move(*made);
        }
        return std::unique_ptr<OutputParser>(
            new DeepseekOutput(std::move(*parser), options->thinking, think_end.value_or(-1), *eos,
                               std::move(opening)));
    }
};

} // namespace

std::expected<tokenizer::DeepseekChatOptions, ApiError>
deepseek_options(const MessagesRequest& request) {
    tokenizer::DeepseekChatOptions options;
    options.thinking = request.thinking.value_or(false);
    if (request.effort) {
        const std::string& effort = *request.effort;
        if (effort == "low" || effort == "high" || effort == "max") {
            options.reasoning_effort = effort;
        } else if (effort == "medium") {
            options.reasoning_effort = "high";
        } else {
            return std::unexpected(
                invalid_request("output_config.effort: low, medium, high or max"));
        }
    }
    // Every turn keeps its reasoning, so a conversation only grows at its end (ADR-061).
    options.drop_thinking = false;
    return options;
}

std::shared_ptr<const shared::ChatFormat> deepseek_format() {
    return std::make_shared<DeepseekFormat>();
}

Result<std::vector<std::int32_t>> deepseek_call_opening(const tokenizer::BpeTokenizer& tokenizer,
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

} // namespace macinfer::server::deepseek_v4
