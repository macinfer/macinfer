// The Gemma 4 family for the shared server (server/gemma4/format.hpp; design doc:
// Architecture; ADR-095, ADR-101).
#include "server/gemma4/format.hpp"

#include <algorithm>
#include <format>
#include <nlohmann/json.hpp>
#include <utility>

#include "tokenizer/gemma4_chat.hpp"
#include "tokenizer/gemma4_parser.hpp"

namespace macinfer::server::gemma4 {
namespace {

using Json = nlohmann::ordered_json;
using shared::MessagesRequest;
using shared::OutputParser;
using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using tokenizer::Gemma4Parser;
using Role = ChatMessage::Role;
using In = ChatTurn::Role;

class Gemma4Output final : public OutputParser {
public:
    Gemma4Output(Gemma4Parser parser, bool thinking, std::int32_t start_channel_id,
                 std::int32_t end_channel_id, std::size_t prompt_suffix_tokens,
                 std::vector<std::int32_t> call_opening)
        : parser_(std::move(parser)), thinking_(thinking), start_channel_id_(start_channel_id),
          end_channel_id_(end_channel_id), prompt_suffix_tokens_(prompt_suffix_tokens),
          call_opening_(std::move(call_opening)) {}

    Result<Step> push(std::int32_t token) override {
        const bool in_call = parser_.place() == Gemma4Parser::Place::InToolCall;
        const bool in_thinking = parser_.place() == Gemma4Parser::Place::InThinking;
        auto step = parser_.push(token);
        if (!step) {
            return forward_error(step);
        }
        if (in_thinking && parser_.place() == Gemma4Parser::Place::Answer) {
            saw_thinking_close_ = true;
        }
        Step out = convert(std::move(*step));
        out.call_started = !in_call && parser_.place() == Gemma4Parser::Place::InToolCall;
        return out;
    }

    std::vector<std::int32_t> instead_of(std::int32_t sampled) override {
        if (call_opening_.empty() || parser_.place() != Gemma4Parser::Place::Answer) {
            return {};
        }
        // In thinking mode, let the model enter <|channel>thought first if it chooses to.
        if (thinking_ && !saw_thinking_close_ && start_channel_id_ >= 0 &&
            sampled == start_channel_id_) {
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
        if (parser_.malformed_tool_calls() ||
            parser_.place() == Gemma4Parser::Place::InChannelHeader ||
            parser_.place() == Gemma4Parser::Place::InToolCall) {
            return {};
        }
        // Gemma 4 strips thinking from prior turns when preserve_thinking is false. Keep only
        // the tokens after the last <channel|> so spliced history matches chat_template.jinja.
        std::size_t start = 0;
        if (thinking_ && end_channel_id_ >= 0) {
            for (std::size_t i = generated.size(); i-- > 0;) {
                if (generated[i] == end_channel_id_) {
                    start = i + 1;
                    break;
                }
            }
            if (start == 0 && parser_.place() == Gemma4Parser::Place::InThinking) {
                return {};
            }
        }
        std::size_t end = generated.size();
        if (done && end > start && parser_.is_turn_end(generated[end - 1])) {
            --end;
        }
        std::vector<std::int32_t> body(generated.begin() + static_cast<std::ptrdiff_t>(start),
                                       generated.begin() + static_cast<std::ptrdiff_t>(end));
        if (!done) {
            const auto closing = parser_.closing_tokens();
            body.insert(body.end(), closing.begin(), closing.end());
        }
        return body;
    }

    std::size_t prompt_tokens_in_body() const override { return prompt_suffix_tokens_; }

    std::string answer_tag() const override {
        return thinking_ ? "\x1fthinking"
                         : "\x1f"
                           "chat";
    }

private:
    static Step convert(Gemma4Parser::Step step) {
        Step out;
        out.part = step.part == Gemma4Parser::Part::Reasoning ? Part::Reasoning
                   : step.part == Gemma4Parser::Part::Answer  ? Part::Answer
                                                              : Part::Other;
        out.text = std::move(step.text);
        out.done = step.done;
        out.tool_calls = std::move(step.tool_calls);
        out.stop_sequence = std::move(step.stop_sequence);
        return out;
    }

    Gemma4Parser parser_;
    bool thinking_ = false;
    bool saw_thinking_close_ = false;
    std::int32_t start_channel_id_ = -1;
    std::int32_t end_channel_id_ = -1;
    std::size_t prompt_suffix_tokens_ = 0;
    std::vector<std::int32_t> call_opening_;
};

bool is_chat_effort(std::string_view effort) {
    for (const std::string_view name :
         {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) {
        if (effort == name) {
            return true;
        }
    }
    return false;
}

class Gemma4Format final : public shared::ChatFormat {
public:
    std::optional<std::string> tool_spec(std::string_view function) const override {
        return tokenizer::gemma4_tool_spec(function);
    }

    std::expected<void, ApiError> check(const MessagesRequest& request) const override {
        if (auto effort = gemma4_effort(request); !effort) {
            return std::unexpected(effort.error());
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
        request.thinking = chat.thinking;
        if (chat.reasoning_effort) {
            const std::string& effort = *chat.reasoning_effort;
            if (!is_chat_effort(effort)) {
                return std::unexpected(invalid_request(
                    "reasoning_effort: none, minimal, low, medium, high, xhigh or max"));
            }
            if (effort == "none") {
                request.thinking = false;
            } else {
                request.thinking = true;
                request.effort = "high";
            }
        }
        for (const Json& tool : chat.tools) {
            request.tools.push_back(tool.dump(-1, ' ', false, Json::error_handler_t::replace));
        }

        for (std::size_t i = 0; i < chat.messages.size(); ++i) {
            const ChatTurn& turn = chat.messages[i];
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
                if (!request.messages.empty() && request.messages.back().role == Role::User) {
                    request.messages.back().blocks.push_back(std::move(block));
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
            for (std::size_t c = 0; c < turn.tool_calls.size(); ++c) {
                const tokenizer::ToolCall& call = turn.tool_calls[c];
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
        auto effort = gemma4_effort(request);
        if (!effort) {
            return fail(ErrorCode::InvalidArgument, "{}", effort.error().message);
        }
        const tokenizer::Gemma4ChatOptions chat_opts{
            .enable_thinking = effort->thinking,
            .preserve_thinking = false,
            .add_generation_prompt = true,
            .tools = request.tools,
        };
        auto rendered = tokenizer::render_gemma4_turns(request.messages, chat_opts);
        if (!rendered) {
            return forward_error(rendered);
        }
        const std::span<const tokenizer::Gemma4Piece> pieces(rendered->pieces);
        const std::size_t split = std::min(rendered->base_piece, pieces.size());
        const std::string tag = effort->thinking ? "\x1fthinking"
                                                 : "\x1f"
                                                   "chat";

        shared::PromptTokens out;
        shared::TokenHash hash;
        std::size_t done = 0;
        const auto encode_until = [&](std::size_t end) -> Status {
            while (done < end) {
                const std::size_t stop = done < split && split < end ? split : end;
                auto ids =
                    tokenizer::encode_gemma4_prompt(tokenizer, pieces.subspan(done, stop - done));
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
        for (std::size_t i = 0; i < request.messages.size(); ++i) {
            const auto [first, last] = rendered->bodies[i];
            if (first == last) {
                continue;
            }
            if (auto encoded = encode_until(first); !encoded) {
                return forward_error(encoded);
            }
            const std::string id = i < request.answer_keys.size() ? request.answer_keys[i] : "";
            auto body = answers.find(id, shared::canonical_answer(request.messages[i]) + tag);
            if (!body && request.find_answers_by_text) {
                body = answers.find_after(shared::visible_answer(request.messages[i]) + tag,
                                          hash.value());
            }
            if (!body || body->empty()) {
                continue;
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
        auto effort = gemma4_effort(request);
        if (!effort) {
            return fail(ErrorCode::InvalidArgument, "{}", effort.error().message);
        }
        const tokenizer::Gemma4ChatOptions chat_opts{
            .enable_thinking = effort->thinking,
            .preserve_thinking = false,
            .add_generation_prompt = true,
            .tools = request.tools,
        };
        auto rendered = tokenizer::render_gemma4_turns(request.messages, chat_opts);
        if (!rendered) {
            return forward_error(rendered);
        }
        auto parser =
            Gemma4Parser::create(tokenizer, {.stop_sequences = request.stop_sequences,
                                             .start_in_thinking = rendered->starts_in_thinking});
        if (!parser) {
            return forward_error(parser);
        }
        std::size_t suffix_tokens = 0;
        if (rendered->reusable_piece < rendered->pieces.size()) {
            const std::span<const tokenizer::Gemma4Piece> pieces(rendered->pieces);
            auto tail = tokenizer::encode_gemma4_prompt(tokenizer,
                                                        pieces.subspan(rendered->reusable_piece));
            if (!tail) {
                return forward_error(tail);
            }
            suffix_tokens = tail->size();
        }
        std::vector<std::int32_t> opening;
        if (request.tool_choice.mode == ToolChoice::Mode::Function) {
            auto made = gemma4_call_opening(tokenizer, request.tool_choice.name);
            if (!made) {
                return forward_error(made);
            }
            opening = std::move(*made);
        }
        const std::int32_t start_channel =
            tokenizer.token_id(tokenizer::kGemma4StartChannel).value_or(-1);
        const std::int32_t end_channel =
            tokenizer.token_id(tokenizer::kGemma4EndChannel).value_or(-1);
        return std::unique_ptr<OutputParser>(new Gemma4Output(std::move(*parser), effort->thinking,
                                                              start_channel, end_channel,
                                                              suffix_tokens, std::move(opening)));
    }
};

} // namespace

std::expected<Gemma4Effort, ApiError> gemma4_effort(const shared::MessagesRequest& request) {
    Gemma4Effort out;
    if (request.thinking.has_value()) {
        out.thinking = *request.thinking;
    }
    if (!request.effort) {
        return out;
    }
    const std::string& effort = *request.effort;
    if (effort == "low" || effort == "medium" || effort == "high" || effort == "max") {
        if (!request.thinking.has_value()) {
            out.thinking = true;
        }
        out.effort = "high";
        return out;
    }
    return std::unexpected(invalid_request("output_config.effort: low, medium, high or max"));
}

std::shared_ptr<const shared::ChatFormat> gemma4_format() {
    return std::make_shared<Gemma4Format>();
}

Result<std::vector<std::int32_t>> gemma4_call_opening(const tokenizer::BpeTokenizer& tokenizer,
                                                      std::string_view name) {
    const std::vector<tokenizer::Gemma4Piece> pieces{
        {.text = std::string(tokenizer::kGemma4StartToolCall), .special = true},
        {.text = "call:" + std::string(name) + "{", .special = false},
    };
    return tokenizer::encode_gemma4_prompt(tokenizer, pieces);
}

} // namespace macinfer::server::gemma4
