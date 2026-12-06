// The Inkling-2-Mini family for the shared server (server/inkling2/format.hpp; design doc:
// Architecture; `macinfer serve`, milestone 10).
#include "server/inkling2/format.hpp"

#include <algorithm>
#include <format>
#include <nlohmann/json.hpp>
#include <span>
#include <utility>

#include "tokenizer/inkling2_chat.hpp"
#include "tokenizer/inkling2_parser.hpp"

namespace macinfer::server::inkling2 {
namespace {

using Json = nlohmann::ordered_json;
using shared::MessagesRequest;
using shared::OutputParser;
using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using tokenizer::Inkling2Parser;
using Role = ChatMessage::Role;
using In = ChatTurn::Role;

// The format's tokens that tool_choice looks for.
struct CallIds {
    std::int32_t model = -1;     // <|message_model|>
    std::int32_t thinking = -1;  // <|content_thinking|>
    std::int32_t tool_json = -1; // <|content_invoke_tool_json|>
    std::int32_t end_turn = -1;  // <|content_model_end_sampling|>
};

class Inkling2Output final : public OutputParser {
public:
    Inkling2Output(Inkling2Parser parser, CallIds ids, std::vector<std::int32_t> forced_call)
        : parser_(std::move(parser)), ids_(ids), forced_call_(std::move(forced_call)) {}

    Result<Step> push(std::int32_t token) override {
        auto step = parser_.push(token);
        if (!step) {
            return forward_error(step);
        }
        last_ = token;
        Step out = convert(std::move(*step));
        // The call's name and JSON follow this token, and they are the part Other.
        out.call_started = token == ids_.tool_json;
        return out;
    }

    std::vector<std::int32_t> instead_of(std::int32_t sampled) override {
        if (forced_call_.empty()) {
            return {};
        }
        // The model wrote the role token of a message, and that message is not its reasoning:
        // the call goes in after the role token.
        const bool after_role =
            last_ == ids_.model && parser_.place() == Inkling2Parser::Place::InHeader;
        if (after_role && sampled != ids_.thinking) {
            return std::exchange(forced_call_, {});
        }
        // The turn would end without a call: the call gets its role token too.
        if (parser_.place() == Inkling2Parser::Place::BetweenMessages && sampled == ids_.end_turn) {
            std::vector<std::int32_t> out{ids_.model};
            out.insert(out.end(), forced_call_.begin(), forced_call_.end());
            forced_call_.clear();
            return out;
        }
        return {};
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
            const auto closing = parser_.closing_tokens();
            body.insert(body.end(), closing.begin(), closing.end());
        }
        return body;
    }

    // The prompt has no generation prompt, so the body repeats none of its tokens.
    std::size_t prompt_tokens_in_body() const override { return 0; }

private:
    static Step convert(Inkling2Parser::Step step) {
        Step out;
        out.part = step.part == Inkling2Parser::Part::Reasoning ? Part::Reasoning
                   : step.part == Inkling2Parser::Part::Answer  ? Part::Answer
                                                                : Part::Other;
        out.text = std::move(step.text);
        out.done = step.done;
        out.tool_calls = std::move(step.tool_calls);
        out.stop_sequence = std::move(step.stop_sequence);
        return out;
    }

    Inkling2Parser parser_;
    CallIds ids_;
    std::vector<std::int32_t> forced_call_; // a named function's, until it is written
    std::int32_t last_ = -1;                // the last token that push() read
};

bool is_inkling_effort(std::string_view effort) {
    for (const std::string_view name :
         {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) {
        if (effort == name) {
            return true;
        }
    }
    return false;
}

class Inkling2Format final : public shared::ChatFormat {
public:
    std::optional<std::string> tool_spec(std::string_view function) const override {
        auto spec = tokenizer::inkling2_tool_spec(function);
        if (!spec) {
            return std::nullopt;
        }
        return std::move(*spec);
    }

    std::expected<void, ApiError> check(const MessagesRequest& request) const override {
        if (auto effort = inkling2_effort(request); !effort) {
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
        if (chat.reasoning_effort) {
            if (!is_inkling_effort(*chat.reasoning_effort)) {
                return std::unexpected(invalid_request(
                    "reasoning_effort: none, minimal, low, medium, high, xhigh or max"));
            }
            request.effort = *chat.reasoning_effort;
        }
        // thinking.type disabled gives none (inkling2_effort()).
        request.thinking = chat.thinking;
        for (const Json& tool : chat.tools) {
            request.tools.push_back(tool.dump(-1, ' ', false, Json::error_handler_t::replace));
        }

        for (std::size_t i = 0; i < chat.messages.size(); ++i) {
            const ChatTurn& turn = chat.messages[i];
            // A system message keeps its place, as in the template.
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
                "messages: the last message must be the user's or a tool result; this server "
                "does not continue an assistant turn"));
        }
        return request;
    }

    Result<shared::PromptTokens> prompt_tokens(const MessagesRequest& request,
                                               const tokenizer::BpeTokenizer& tokenizer,
                                               const shared::AnswerMemory& answers) const override {
        auto effort = inkling2_effort(request);
        if (!effort) {
            return fail(ErrorCode::InvalidArgument, "{}", effort.error().message);
        }
        auto rendered = tokenizer::render_inkling2_turns(
            request.messages, {.reasoning_effort = *effort, .tools = request.tools});
        if (!rendered) {
            return forward_error(rendered);
        }
        const std::span<const tokenizer::Inkling2Piece> pieces(rendered->pieces);
        // The base ends at the role token of the first message that is not a system message.
        const auto first_turn = std::ranges::find_if(pieces, [](const tokenizer::Inkling2Piece& p) {
            return p.special &&
                   (p.text == tokenizer::kInkling2User || p.text == tokenizer::kInkling2Model ||
                    p.text == tokenizer::kInkling2Tool);
        });
        const auto split = static_cast<std::size_t>(first_turn - pieces.begin());

        // The pieces go into tokens from the first to the last, so the tokens before each
        // answer are known when its turn comes: find_after() needs their hash. Each cut lies
        // at an added token (the role token of the first turn, and both ends of an answer's
        // body), where encode_inkling2_prompt() ends a run of text anyway, so the parts give
        // the same tokens as one call.
        shared::PromptTokens out;
        shared::TokenHash hash;
        std::size_t done = 0; // the pieces in out.tokens
        const auto encode_until = [&](std::size_t end) -> Status {
            while (done < end) {
                const std::size_t stop = done < split && split < end ? split : end;
                auto ids =
                    tokenizer::encode_inkling2_prompt(tokenizer, pieces.subspan(done, stop - done));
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
            auto body = answers.find(id, shared::canonical_answer(request.messages[i]));
            if (!body && request.find_answers_by_text) {
                body =
                    answers.find_after(shared::visible_answer(request.messages[i]), hash.value());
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
        auto parser = Inkling2Parser::create(tokenizer, {.stop_sequences = request.stop_sequences});
        if (!parser) {
            return forward_error(parser);
        }
        CallIds ids;
        ids.model = tokenizer.token_id(tokenizer::kInkling2Model).value_or(-1);
        ids.thinking = tokenizer.token_id(tokenizer::kInkling2Thinking).value_or(-1);
        ids.tool_json = tokenizer.token_id(tokenizer::kInkling2ToolJson).value_or(-1);
        ids.end_turn = tokenizer.token_id(tokenizer::kInkling2EndTurn).value_or(-1);
        std::vector<std::int32_t> forced;
        if (request.tool_choice.mode == ToolChoice::Mode::Function) {
            auto made = inkling2_call_opening(tokenizer, request.tool_choice.name);
            if (!made) {
                return forward_error(made);
            }
            forced = std::move(*made);
        }
        return std::unique_ptr<OutputParser>(
            new Inkling2Output(std::move(*parser), ids, std::move(forced)));
    }
};

} // namespace

std::expected<std::string, ApiError> inkling2_effort(const MessagesRequest& request) {
    if (request.thinking.has_value() && !*request.thinking) {
        return "none";
    }
    if (!request.effort) {
        return "high";
    }
    if (!is_inkling_effort(*request.effort)) {
        return std::unexpected(invalid_request(
            "output_config.effort: low, medium, high or max, or Inkling's none, minimal and "
            "xhigh"));
    }
    return *request.effort;
}

std::shared_ptr<const shared::ChatFormat> inkling2_format() {
    return std::make_shared<Inkling2Format>();
}

Result<std::vector<std::int32_t>> inkling2_call_opening(const tokenizer::BpeTokenizer& tokenizer,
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
