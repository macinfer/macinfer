// The GLM-5.3-Flash family for the shared server (server/glm5_next/format.hpp; design doc:
// Architecture; issue #26 Stage 5).
#include "server/glm5_next/format.hpp"

#include <algorithm>
#include <format>
#include <nlohmann/json.hpp>
#include <utility>

#include "tokenizer/glm5_next_chat.hpp"
#include "tokenizer/glm5_next_parser.hpp"

namespace macinfer::server::glm5_next {
namespace {

using Json = nlohmann::ordered_json;
using shared::MessagesRequest;
using shared::OutputParser;
using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using tokenizer::Glm5NextParser;
using Role = ChatMessage::Role;
using In = ChatTurn::Role;

class Glm5NextOutput final : public OutputParser {
public:
    Glm5NextOutput(Glm5NextParser parser, const tokenizer::BpeTokenizer& tokenizer,
                   bool starts_in_reasoning, std::vector<std::int32_t> think_close,
                   std::vector<std::int32_t> stop_ids, std::vector<std::int32_t> call_opening)
        : parser_(std::move(parser)), tokenizer_(&tokenizer),
          starts_in_reasoning_(starts_in_reasoning), think_close_(std::move(think_close)),
          stop_ids_(std::move(stop_ids)), call_opening_(std::move(call_opening)) {}

    Result<Step> push(std::int32_t token) override {
        auto step = parser_.push(token);
        if (!step) {
            return forward_error(step);
        }
        return convert(std::move(*step));
    }

    std::vector<std::int32_t> instead_of(std::int32_t /*sampled*/) override {
        if (call_opening_.empty() || parser_.place() != Glm5NextParser::Place::Answer) {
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
            body.insert(body.end(), think_close_.begin(), think_close_.end());
        }
        body.insert(body.end(), generated.begin(), generated.end());
        if (done && !body.empty() && std::ranges::contains(stop_ids_, body.back())) {
            body.pop_back();
        }
        const auto closing = parser_.closing_tokens(*tokenizer_);
        body.insert(body.end(), closing.begin(), closing.end());
        return body;
    }

    std::size_t prompt_tokens_in_body() const override {
        return starts_in_reasoning_ ? 0 : think_close_.size();
    }

private:
    static Step convert(Glm5NextParser::Step step) {
        Step out;
        out.part = step.part == Glm5NextParser::Part::Reasoning ? Part::Reasoning
                   : step.part == Glm5NextParser::Part::Answer  ? Part::Answer
                                                                : Part::Other;
        out.text = std::move(step.text);
        out.done = step.done;
        out.tool_calls = std::move(step.tool_calls);
        out.stop_sequence = std::move(step.stop_sequence);
        out.call_started = step.call_started;
        return out;
    }

    Glm5NextParser parser_;
    const tokenizer::BpeTokenizer* tokenizer_;
    bool starts_in_reasoning_;
    std::vector<std::int32_t> think_close_;
    std::vector<std::int32_t> stop_ids_;
    std::vector<std::int32_t> call_opening_;
};

bool is_chat_effort(std::string_view effort) {
    for (const std::string_view name : {"none", "minimal", "low", "medium", "high", "max"}) {
        if (effort == name) {
            return true;
        }
    }
    return false;
}

class Glm5NextFormat final : public shared::ChatFormat {
public:
    std::optional<std::string> tool_spec(std::string_view function) const override {
        return tokenizer::glm5_next_tool_spec(function);
    }

    std::expected<void, ApiError> check(const MessagesRequest& request) const override {
        if (auto effort = glm5_next_effort(request); !effort) {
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
                return std::unexpected(
                    invalid_request("reasoning_effort: none, minimal, low, medium, high or max"));
            }
            if (effort == "none") {
                request.thinking = false;
            } else {
                request.effort = effort == "minimal" ? "low" : effort == "medium" ? "high" : effort;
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
        auto effort = glm5_next_effort(request);
        if (!effort) {
            return fail(ErrorCode::InvalidArgument, "{}", effort.error().message);
        }
        auto rendered =
            tokenizer::render_glm5_next_turns(request.messages, {.reasoning_effort = effort->effort,
                                                                 .thinking = effort->thinking,
                                                                 .tools = request.tools});
        if (!rendered) {
            return forward_error(rendered);
        }
        const std::span<const tokenizer::Glm5NextPiece> pieces(rendered->pieces);
        const auto first_turn = std::ranges::find_if(pieces, [](const tokenizer::Glm5NextPiece& p) {
            return p.control && (p.text.starts_with(tokenizer::kGlm5NextUser) ||
                                 p.text.starts_with(tokenizer::kGlm5NextAssistant) ||
                                 p.text.starts_with(tokenizer::kGlm5NextObservation));
        });
        const auto split = static_cast<std::size_t>(first_turn - pieces.begin());

        shared::PromptTokens out;
        shared::TokenHash hash;
        std::size_t done = 0;
        const auto encode_until = [&](std::size_t end) -> Status {
            while (done < end) {
                const std::size_t stop = done < split && split < end ? split : end;
                auto ids = tokenizer::encode_glm5_next_prompt(tokenizer,
                                                              pieces.subspan(done, stop - done));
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
        auto effort = glm5_next_effort(request);
        if (!effort) {
            return fail(ErrorCode::InvalidArgument, "{}", effort.error().message);
        }
        // The tool schemas tell a string argument such as "42" from the number 42.
        auto parser = Glm5NextParser::create(
            tokenizer, {.starts_in_reasoning = effort->thinking,
                        .stop_sequences = request.stop_sequences,
                        .string_arguments = tokenizer::glm5_next_string_arguments(request.tools)});
        if (!parser) {
            return forward_error(parser);
        }
        auto think_close = tokenizer.encode(tokenizer::kGlm5NextThinkClose, true);
        if (!think_close) {
            return forward_error(think_close);
        }
        std::vector<std::int32_t> stop_ids;
        for (const std::string_view tag : {tokenizer::kGlm5NextEndOfText, tokenizer::kGlm5NextUser,
                                           tokenizer::kGlm5NextObservation}) {
            if (auto id = tokenizer.token_id(tag)) {
                stop_ids.push_back(*id);
            }
        }
        std::vector<std::int32_t> opening;
        if (request.tool_choice.mode == ToolChoice::Mode::Function) {
            auto made = glm5_next_call_opening(tokenizer, request.tool_choice.name);
            if (!made) {
                return forward_error(made);
            }
            opening = std::move(*made);
        }
        return std::unique_ptr<OutputParser>(
            new Glm5NextOutput(std::move(*parser), tokenizer, effort->thinking,
                               std::move(*think_close), std::move(stop_ids), std::move(opening)));
    }
};

} // namespace

std::expected<Glm5NextEffort, ApiError> glm5_next_effort(const shared::MessagesRequest& request) {
    Glm5NextEffort out;
    if (request.thinking.has_value() && !*request.thinking) {
        out.thinking = false;
    }
    if (!request.effort) {
        return out;
    }
    const std::string& effort = *request.effort;
    if (effort == "low" || effort == "high" || effort == "max") {
        out.effort = effort;
        return out;
    }
    if (effort == "medium") {
        out.effort = "high";
        return out;
    }
    return std::unexpected(invalid_request("output_config.effort: low, medium, high or max"));
}

std::shared_ptr<const shared::ChatFormat> glm5_next_format() {
    return std::make_shared<Glm5NextFormat>();
}

Result<std::vector<std::int32_t>> glm5_next_call_opening(const tokenizer::BpeTokenizer& tokenizer,
                                                         std::string_view name) {
    const std::vector<tokenizer::Glm5NextPiece> pieces{
        {.text = std::string(tokenizer::kGlm5NextToolCallOpen), .control = true},
        {.text = std::string(name), .control = false},
    };
    return tokenizer::encode_glm5_next_prompt(tokenizer, pieces);
}

} // namespace macinfer::server::glm5_next
