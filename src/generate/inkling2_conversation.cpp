#include "generate/inkling2_conversation.hpp"

#include <algorithm>
#include <optional>

#include "tokenizer/inkling2_parser.hpp"

namespace macinfer::generate {

using tokenizer::ChatMessage;
using tokenizer::Inkling2Parser;
using tokenizer::Inkling2Piece;

Result<Inkling2Conversation> Inkling2Conversation::create(const tokenizer::BpeTokenizer& tokenizer,
                                                          ModelStep model,
                                                          std::function<void()> reset_model,
                                                          Inkling2ConversationOptions options) {
    if (!tokenizer::inkling2_effort_text(options.reasoning_effort)) {
        return fail(ErrorCode::InvalidArgument,
                    "the Inkling effort is none, minimal, low, medium, high, xhigh, max or a "
                    "number from 0 to 0.99, got \"{}\"",
                    options.reasoning_effort);
    }
    const auto end_turn = tokenizer.token_id(tokenizer::kInkling2EndTurn);
    if (!end_turn) {
        return fail(ErrorCode::InvalidArgument, "a conversation needs Inkling-2-Mini's tokenizer");
    }
    if (!std::ranges::contains(options.generate.stop_tokens, *end_turn)) {
        return fail(ErrorCode::InvalidArgument,
                    "a conversation must stop at {}, or a turn never ends",
                    tokenizer::kInkling2EndTurn);
    }
    if (options.generate.max_new_tokens < 1) {
        return fail(ErrorCode::InvalidArgument, "a turn needs at least one new token");
    }
    if (options.max_context < 0) {
        return fail(ErrorCode::InvalidArgument, "max_context is 0 for no limit, or positive");
    }
    return Inkling2Conversation(tokenizer, std::move(model), std::move(reset_model),
                                std::move(options));
}

Result<std::vector<Inkling2Piece>>
Inkling2Conversation::render(std::span<const ChatMessage> messages) const {
    return tokenizer::render_inkling2_pieces(messages,
                                             {.reasoning_effort = options_.reasoning_effort});
}

Result<Inkling2Turn> Inkling2Conversation::say(std::string_view text, const SessionOutput& output,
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
    auto after_pieces = render(after);
    if (!after_pieces) {
        return forward_error(after_pieces);
    }
    // The first turn reads all of its pieces. A later turn reads the pieces after those of
    // the conversation before it, which must be the same.
    std::size_t known = 0;
    if (!messages_.empty()) {
        auto before = render(messages_);
        if (!before) {
            return forward_error(before);
        }
        const auto same = [](const Inkling2Piece& a, const Inkling2Piece& b) {
            return a.special == b.special && a.text == b.text;
        };
        if (before->size() > after_pieces->size() ||
            !std::equal(before->begin(), before->end(), after_pieces->begin(), same)) {
            return fail(ErrorCode::Unsupported,
                        "the chat format changed an earlier turn, so the new tokens are unknown");
        }
        known = before->size();
    }
    auto ids =
        tokenizer::encode_inkling2_prompt(*tokenizer_, std::span(*after_pieces).subspan(known));
    if (!ids) {
        return forward_error(ids);
    }

    Inkling2Turn result;
    result.fed.assign(context_.begin() + static_cast<std::ptrdiff_t>(fed_), context_.end());
    result.fed.insert(result.fed.end(), ids->begin(), ids->end());
    auto parser = Inkling2Parser::create(*tokenizer_);
    if (!parser) {
        return forward_error(parser);
    }
    const auto send = [&](const Inkling2Parser::Step& step) {
        const auto& sink = step.part == Inkling2Parser::Part::Answer      ? output.answer
                           : step.part == Inkling2Parser::Part::Reasoning ? output.reasoning
                                                                          : output.other;
        if (sink && !step.text.empty()) {
            sink(step.text);
        }
    };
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

    // A turn of n new tokens adds them to the context, and a turn that stops early also adds
    // its closing tokens (<|content_text|>, <|end_message|> and the end token at most). The
    // cut keeps room for those, so the context never holds more positions than the caches.
    GenerateOptions generate_options = options_.generate;
    if (options_.max_context > 0) {
        constexpr std::int64_t kClosing = 3;
        const auto used = static_cast<std::int64_t>(fed_ + result.fed.size());
        const std::int64_t left = options_.max_context - used - kClosing;
        if (left < 1) {
            return fail(ErrorCode::InvalidArgument,
                        "the context of {} positions is full: the conversation and the new "
                        "message need {}",
                        options_.max_context, used);
        }
        generate_options.max_new_tokens =
            static_cast<int>(std::min<std::int64_t>(generate_options.max_new_tokens, left));
    }
    result.max_new_tokens = generate_options.max_new_tokens;

    // Until the turn ends cleanly, the model's position and the context can disagree.
    broken_ = true;
    auto generated = generate(model_, result.fed, generate_options, on_token);
    if (!generated) {
        return forward_error(generated);
    }
    if (failure) {
        return std::unexpected(*failure);
    }
    // The model read the fed tokens and every new token but the last one.
    context_.insert(context_.end(), ids->begin(), ids->end());
    context_.insert(context_.end(), generated->tokens.begin(), generated->tokens.end());
    fed_ = generated->tokens.empty() ? context_.size() : context_.size() - 1;
    if (!parser->done()) {
        send(parser->finish());
        const auto closing = parser->closing_tokens();
        context_.insert(context_.end(), closing.begin(), closing.end());
    }
    messages_ = std::move(after);
    messages_.push_back({.role = ChatMessage::Role::Assistant,
                         .content = parser->answer(),
                         .thinking = parser->reasoning()});
    broken_ = false;

    result.generation = std::move(*generated);
    result.reasoning = parser->reasoning();
    result.answer = parser->answer();
    return result;
}

void Inkling2Conversation::reset() {
    messages_.clear();
    context_.clear();
    fed_ = 0;
    broken_ = false;
    if (reset_model_) {
        reset_model_();
    }
}

} // namespace macinfer::generate
