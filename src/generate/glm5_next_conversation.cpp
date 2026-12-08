// Multi-turn conversation for GLM-5.3-Flash (generate/glm5_next_conversation.hpp; design doc:
// Repository layout, generate/).
#include "generate/glm5_next_conversation.hpp"

#include <algorithm>
#include <optional>

#include "tokenizer/glm5_next_parser.hpp"

namespace macinfer::generate {

using tokenizer::ChatMessage;
using tokenizer::Glm5NextParser;
using tokenizer::Glm5NextPiece;

Result<Glm5NextConversation> Glm5NextConversation::create(const tokenizer::BpeTokenizer& tokenizer,
                                                          ModelStep model,
                                                          std::function<void()> reset_model,
                                                          Glm5NextConversationOptions options) {
    if (!tokenizer::is_glm5_next_effort(options.reasoning_effort)) {
        return fail(ErrorCode::InvalidArgument,
                    "GLM-5.3-Flash effort is low, high or max, got \"{}\"",
                    options.reasoning_effort);
    }
    const auto eot = tokenizer.token_id(tokenizer::kGlm5NextEndOfText);
    if (!eot) {
        return fail(ErrorCode::InvalidArgument, "a conversation needs GLM-5.3-Flash's tokenizer");
    }
    if (!std::ranges::contains(options.generate.stop_tokens, *eot)) {
        return fail(ErrorCode::InvalidArgument,
                    "a conversation must stop at {}, or a turn never ends",
                    tokenizer::kGlm5NextEndOfText);
    }
    // The parser also ends a turn at <|user|> and <|observation|>. If generation goes on past
    // them, the next token reaches a finished parser and breaks the conversation. So they are
    // stop tokens even when generation_config.json leaves them out.
    for (const std::string_view tag : {tokenizer::kGlm5NextUser, tokenizer::kGlm5NextObservation}) {
        if (const auto id = tokenizer.token_id(tag);
            id && !std::ranges::contains(options.generate.stop_tokens, *id)) {
            options.generate.stop_tokens.push_back(*id);
        }
    }
    if (options.generate.max_new_tokens < 1) {
        return fail(ErrorCode::InvalidArgument, "a turn needs at least one new token");
    }
    if (options.max_context < 0) {
        return fail(ErrorCode::InvalidArgument, "max_context is 0 for no limit, or positive");
    }
    return Glm5NextConversation(tokenizer, std::move(model), std::move(reset_model),
                                std::move(options));
}

Result<std::vector<Glm5NextPiece>>
Glm5NextConversation::render(std::span<const ChatMessage> messages, bool generation_prompt) const {
    return tokenizer::render_glm5_next_pieces(messages,
                                              {.reasoning_effort = options_.reasoning_effort,
                                               .thinking = options_.thinking,
                                               .add_generation_prompt = generation_prompt});
}

Result<Glm5NextTurn> Glm5NextConversation::say(std::string_view text, const SessionOutput& output,
                                               const std::function<bool()>& stop) {
    if (broken_) {
        return fail(ErrorCode::InvalidArgument,
                    "the conversation stopped at an error; reset it to go on");
    }
    std::vector<ChatMessage> after = messages_;
    if (after.empty() && !options_.system.empty()) {
        after.push_back({.role = ChatMessage::Role::System, .content = options_.system});
    }
    after.push_back({.role = ChatMessage::Role::User, .content = std::string(text)});
    auto after_pieces = render(after, true);
    if (!after_pieces) {
        return forward_error(after_pieces);
    }
    std::size_t known = 0;
    if (!messages_.empty()) {
        auto before = render(messages_, false);
        if (!before) {
            return forward_error(before);
        }
        const auto same = [](const Glm5NextPiece& a, const Glm5NextPiece& b) {
            return a.control == b.control && a.text == b.text;
        };
        if (before->size() > after_pieces->size() ||
            !std::equal(before->begin(), before->end(), after_pieces->begin(), same)) {
            return fail(ErrorCode::Unsupported,
                        "the chat format changed an earlier turn, so the new tokens are unknown");
        }
        known = before->size();
    }
    auto ids =
        tokenizer::encode_glm5_next_prompt(*tokenizer_, std::span(*after_pieces).subspan(known));
    if (!ids) {
        return forward_error(ids);
    }

    Glm5NextTurn result;
    result.fed.assign(context_.begin() + static_cast<std::ptrdiff_t>(fed_), context_.end());
    result.fed.insert(result.fed.end(), ids->begin(), ids->end());

    auto parser = Glm5NextParser::create(*tokenizer_, {.starts_in_reasoning = options_.thinking});
    if (!parser) {
        return forward_error(parser);
    }
    const auto send = [&](const Glm5NextParser::Step& step) {
        const auto& sink = step.part == Glm5NextParser::Part::Answer      ? output.answer
                           : step.part == Glm5NextParser::Part::Reasoning ? output.reasoning
                                                                          : output.other;
        if (sink && !step.text.empty()) {
            sink(step.text);
        }
    };

    GenerateOptions step_opts = options_.generate;
    if (options_.max_context > 0) {
        const auto used = static_cast<std::int64_t>(fed_ + result.fed.size());
        constexpr std::int64_t kClosingReserve = 2; // room for closing tags if cut early
        const std::int64_t left = options_.max_context - used - kClosingReserve;
        if (left < 1) {
            return fail(ErrorCode::InvalidArgument, "context is full ({} of {} tokens)", used,
                        options_.max_context);
        }
        step_opts.max_new_tokens =
            static_cast<int>(std::min<std::int64_t>(step_opts.max_new_tokens, left));
    }
    result.max_new_tokens = step_opts.max_new_tokens;

    std::optional<Error> failure;
    const OnToken on_token = [&](std::int32_t token) {
        auto step = parser->push(token);
        if (!step) {
            failure = step.error();
            return false;
        }
        send(*step);
        return !(stop && stop());
    };

    auto gen = generate(model_, result.fed, step_opts, on_token);
    if (!gen) {
        broken_ = true;
        return forward_error(gen);
    }
    if (failure) {
        broken_ = true;
        return std::unexpected(*failure);
    }
    send(parser->finish());

    // Keep context_ aligned with what the model already read.
    // generate() fed result.fed and all generated tokens except the last sampled token.
    context_.insert(context_.end(), ids->begin(), ids->end());
    fed_ += result.fed.size();
    std::span<const std::int32_t> generated(gen->tokens);
    const bool ended_on_stop =
        !generated.empty() && std::ranges::contains(step_opts.stop_tokens, generated.back());
    if (generated.size() > 1) {
        fed_ += generated.size() - 1;
    }
    const std::size_t keep_count = ended_on_stop ? generated.size() - 1 : generated.size();
    context_.insert(context_.end(), generated.begin(),
                    generated.begin() + static_cast<std::ptrdiff_t>(keep_count));
    // A turn can end on a stop token inside <think> or <tool_call>. The closing tags then go
    // into the context as well, as the server's answer body does, so the context matches the
    // closed turn that messages_ renders.
    const auto closing = parser->closing_tokens(*tokenizer_);
    context_.insert(context_.end(), closing.begin(), closing.end());

    messages_ = std::move(after);
    messages_.push_back({.role = ChatMessage::Role::Assistant,
                         .content = parser->answer(),
                         .thinking = parser->reasoning(),
                         .tool_calls = parser->tool_calls()});
    result.reasoning = parser->reasoning();
    result.answer = parser->answer();
    result.tool_calls = parser->tool_calls();
    result.generation = std::move(*gen);
    return result;
}

void Glm5NextConversation::reset() {
    messages_.clear();
    context_.clear();
    fed_ = 0;
    broken_ = false;
    if (reset_model_) {
        reset_model_();
    }
}

} // namespace macinfer::generate
