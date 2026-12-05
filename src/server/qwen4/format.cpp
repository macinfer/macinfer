// The Qwen 4 family for the shared server (server/qwen4/format.hpp; design doc: Architecture;
// `macinfer serve`, milestone 11).
#include "server/qwen4/format.hpp"

#include <algorithm>
#include <format>
#include <nlohmann/json.hpp>
#include <utility>

#include "tokenizer/qwen4_chat.hpp"
#include "tokenizer/qwen4_parser.hpp"

namespace macinfer::server::qwen4 {
namespace {

using Json = nlohmann::ordered_json;
using shared::MessagesRequest;
using shared::OutputParser;
using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using tokenizer::Qwen4Parser;
using Role = ChatMessage::Role;
using In = ChatTurn::Role;

class Qwen4Output final : public OutputParser {
public:
    Qwen4Output(Qwen4Parser parser, bool starts_in_reasoning, std::int32_t think_close,
                std::int32_t end_of_text, std::vector<std::int32_t> call_opening)
        : parser_(std::move(parser)), starts_in_reasoning_(starts_in_reasoning),
          think_close_(think_close), end_of_text_(end_of_text),
          call_opening_(std::move(call_opening)) {}

    Result<Step> push(std::int32_t token) override {
        const bool in_call = parser_.place() == Qwen4Parser::Place::Call;
        auto step = parser_.push(token);
        if (!step) {
            return forward_error(step);
        }
        Step out = convert(std::move(*step));
        out.call_started = !in_call && parser_.place() == Qwen4Parser::Place::Call;
        return out;
    }

    std::vector<std::int32_t> instead_of(std::int32_t /*sampled*/) override {
        // The first token of the answer, after the reasoning: whatever the model picked, a
        // word, the end of its turn or a call of another function.
        if (call_opening_.empty() || parser_.place() != Qwen4Parser::Place::Answer) {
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
        std::vector<std::int32_t> body;
        if (!starts_in_reasoning_) {
            body.push_back(think_close_); // the generation prompt wrote it
        }
        body.insert(body.end(), generated.begin(), generated.end());
        if (done && !body.empty() && body.back() == end_of_text_) {
            body.pop_back(); // closing_tokens() puts <|im_end|> in its place
        }
        const auto closing = parser_.closing_tokens();
        body.insert(body.end(), closing.begin(), closing.end());
        return body;
    }

    std::size_t prompt_tokens_in_body() const override {
        return starts_in_reasoning_ ? 0 : 1; // the </think> of the generation prompt
    }

private:
    static Step convert(Qwen4Parser::Step step) {
        Step out;
        out.part = step.part == Qwen4Parser::Part::Reasoning ? Part::Reasoning
                   : step.part == Qwen4Parser::Part::Answer  ? Part::Answer
                                                             : Part::Other;
        out.text = std::move(step.text);
        out.done = step.done;
        out.tool_calls = std::move(step.tool_calls);
        out.stop_sequence = std::move(step.stop_sequence);
        return out;
    }

    Qwen4Parser parser_;
    bool starts_in_reasoning_;
    std::int32_t think_close_;
    std::int32_t end_of_text_;
    std::vector<std::int32_t> call_opening_; // a named function's, until it is written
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

class Qwen4Format final : public shared::ChatFormat {
public:
    std::optional<std::string> tool_spec(std::string_view function) const override {
        return tokenizer::qwen4_tool_spec(function);
    }

    std::expected<void, ApiError> check(const MessagesRequest& request) const override {
        if (auto effort = qwen4_effort(request); !effort) {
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
            const std::string& effort = *chat.reasoning_effort;
            if (!is_chat_effort(effort)) {
                return std::unexpected(invalid_request(
                    "reasoning_effort: none, minimal, low, medium, high, xhigh or max"));
            }
            request.effort = effort == "none" ? "off" : effort == "minimal" ? "low" : effort;
        }
        request.thinking = chat.thinking;
        for (const Json& tool : chat.tools) {
            request.tools.push_back(tool.dump(-1, ' ', false, Json::error_handler_t::replace));
        }

        for (std::size_t i = 0; i < chat.messages.size(); ++i) {
            const ChatTurn& turn = chat.messages[i];
            // A system message keeps its place, as on the Messages API (ADR-083).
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
                // User turns in a row become one, as a user message of the Messages API holds
                // its tool results and text. Each block renders as a turn of its own anyway,
                // so this changes no token.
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
                // The template writes each argument as a parameter of the call.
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
        auto effort = qwen4_effort(request);
        if (!effort) {
            return fail(ErrorCode::InvalidArgument, "{}", effort.error().message);
        }
        auto rendered = tokenizer::render_qwen4_turns(
            request.messages, {.reasoning_effort = *effort, .tools = request.tools});
        if (!rendered) {
            return forward_error(rendered);
        }
        const std::span<const tokenizer::Qwen4Piece> pieces(rendered->pieces);
        // The base ends at the start of the first turn that is not a system turn.
        const auto first_turn = std::ranges::find_if(pieces, [](const tokenizer::Qwen4Piece& p) {
            if (!p.control || !p.text.starts_with(tokenizer::kQwen4ImStart)) {
                return false;
            }
            const std::string_view role =
                std::string_view(p.text).substr(tokenizer::kQwen4ImStart.size());
            return !role.starts_with("system");
        });
        const auto split = static_cast<std::size_t>(first_turn - pieces.begin());

        // The pieces go into tokens from the first to the last, so the tokens before each
        // answer are known when its turn comes: find_after() needs their hash. Each segment
        // becomes tokens on its own, so the parts give the same tokens as one call.
        shared::PromptTokens out;
        shared::TokenHash hash;
        std::size_t done = 0; // the pieces in out.tokens
        const auto encode_until = [&](std::size_t end) -> Status {
            while (done < end) {
                const std::size_t stop = done < split && split < end ? split : end;
                auto ids =
                    tokenizer::encode_qwen4_prompt(tokenizer, pieces.subspan(done, stop - done));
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
        auto effort = qwen4_effort(request);
        if (!effort) {
            return fail(ErrorCode::InvalidArgument, "{}", effort.error().message);
        }
        const bool reasoning = *effort != "off";
        auto parser = Qwen4Parser::create(tokenizer, {.starts_in_reasoning = reasoning,
                                                      .stop_sequences = request.stop_sequences});
        if (!parser) {
            return forward_error(parser);
        }
        const auto think_close = tokenizer.token_id(tokenizer::kQwen4ThinkClose);
        const auto end_of_text = tokenizer.token_id("<|endoftext|>");
        if (!think_close || !end_of_text) {
            return fail(ErrorCode::NotFound, "the tokenizer is not Qwen 4's");
        }
        std::vector<std::int32_t> opening;
        if (request.tool_choice.mode == ToolChoice::Mode::Function) {
            auto made = qwen4_call_opening(tokenizer, request.tool_choice.name);
            if (!made) {
                return forward_error(made);
            }
            opening = std::move(*made);
        }
        return std::unique_ptr<OutputParser>(new Qwen4Output(
            std::move(*parser), reasoning, *think_close, *end_of_text, std::move(opening)));
    }
};

} // namespace

std::expected<std::string, ApiError> qwen4_effort(const MessagesRequest& request) {
    if (request.thinking.has_value() && !*request.thinking) {
        return "off";
    }
    if (!request.effort) {
        return "high";
    }
    const std::string& effort = *request.effort;
    if (effort == "low" || effort == "high" || effort == "xhigh" || effort == "off") {
        return effort;
    }
    if (effort == "medium") {
        return "high";
    }
    if (effort == "max") {
        return "xhigh";
    }
    return std::unexpected(invalid_request(
        "output_config.effort: low, medium, high or max, or Qwen 4's xhigh and off"));
}

std::shared_ptr<const shared::ChatFormat> qwen4_format() {
    return std::make_shared<Qwen4Format>();
}

Result<std::vector<std::int32_t>> qwen4_call_opening(const tokenizer::BpeTokenizer& tokenizer,
                                                     std::string_view name) {
    // As write_tool_call() of the template writes a call.
    const std::vector<tokenizer::Qwen4Piece> pieces{
        {.text = std::string(tokenizer::kQwen4ToolCallOpen) + "\n", .control = true},
        {.text = "<function=" + std::string(name) + ">\n", .control = false},
    };
    return tokenizer::encode_qwen4_prompt(tokenizer, pieces);
}

} // namespace macinfer::server::qwen4
