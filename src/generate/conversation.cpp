#include "generate/conversation.hpp"

#include <algorithm>
#include <optional>

#include "tokenizer/deepseek_chat.hpp"
#include "tokenizer/deepseek_parser.hpp"

namespace macinfer::generate {

using tokenizer::ChatMessage;

Result<Conversation> Conversation::create(const tokenizer::BpeTokenizer& tokenizer, ModelStep model,
                                          std::function<void()> reset_model,
                                          ConversationOptions options) {
    if (!tokenizer::is_deepseek_effort(options.reasoning_effort)) {
        return fail(ErrorCode::InvalidArgument,
                    "the reasoning effort of DeepSeek-V4 is low, high or max, got \"{}\"",
                    options.reasoning_effort);
    }
    const auto think_end = tokenizer.token_id(tokenizer::kDeepseekThinkEnd);
    const auto eos = tokenizer.token_id(tokenizer::kDeepseekEos);
    if (!think_end || !eos) {
        return fail(ErrorCode::InvalidArgument, "a conversation needs DeepSeek-V4's tokenizer");
    }
    if (!std::ranges::contains(options.generate.stop_tokens, *eos)) {
        return fail(ErrorCode::InvalidArgument,
                    "a conversation must stop at {}, or a turn never ends",
                    tokenizer::kDeepseekEos);
    }
    if (options.generate.max_new_tokens < 1) {
        return fail(ErrorCode::InvalidArgument, "a turn needs at least one new token");
    }
    return Conversation(tokenizer, std::move(model), std::move(reset_model), std::move(options),
                        *think_end, *eos);
}

Result<std::string> Conversation::render(std::span<const ChatMessage> messages) const {
    return tokenizer::render_deepseek_v4(messages, {.thinking = options_.thinking,
                                                    .reasoning_effort = options_.reasoning_effort,
                                                    .drop_thinking = false});
}

Result<TurnResult> Conversation::say(std::string_view text, const SessionOutput& output,
                                     const std::function<bool()>& stop) {
    if (broken_) {
        return fail(ErrorCode::InvalidArgument,
                    "the conversation stopped at an error; reset it to go on");
    }
    std::vector<ChatMessage> after = messages_;
    if (after.empty() && !options_.system.empty()) {
        after.push_back({ChatMessage::Role::System, options_.system, ""});
    }
    after.push_back({ChatMessage::Role::User, std::string(text), ""});
    std::string before_text;
    if (!messages_.empty()) {
        auto rendered = render(messages_);
        if (!rendered) {
            return forward_error(rendered);
        }
        before_text = std::move(*rendered);
    }
    auto after_text = render(after);
    if (!after_text) {
        return forward_error(after_text);
    }
    if (!after_text->starts_with(before_text)) {
        return fail(ErrorCode::Unsupported,
                    "the chat format changed an earlier turn, so the new tokens are unknown");
    }
    auto ids = tokenizer_->encode(std::string_view(*after_text).substr(before_text.size()), true);
    if (!ids) {
        return forward_error(ids);
    }

    TurnResult result;
    result.fed.assign(context_.begin() + static_cast<std::ptrdiff_t>(fed_), context_.end());
    result.fed.insert(result.fed.end(), ids->begin(), ids->end());
    auto parser = tokenizer::DeepseekParser::create(*tokenizer_, options_.thinking);
    if (!parser) {
        return forward_error(parser);
    }
    const auto send = [&](const tokenizer::DeepseekParser::Step& step) {
        const auto& sink =
            step.part == tokenizer::DeepseekParser::Part::Answer ? output.answer : output.reasoning;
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

    // Until the turn ends cleanly, the model's position and the context can disagree.
    broken_ = true;
    auto generated = generate(model_, result.fed, options_.generate, on_token);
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
        if (options_.thinking && !parser->reasoning_closed()) {
            context_.push_back(think_end_);
        }
        context_.push_back(eos_);
    }
    messages_ = std::move(after);
    messages_.push_back({ChatMessage::Role::Assistant, parser->answer(), parser->reasoning()});
    broken_ = false;

    result.generation = std::move(*generated);
    result.reasoning = parser->reasoning();
    result.answer = parser->answer();
    return result;
}

void Conversation::reset() {
    messages_.clear();
    context_.clear();
    fed_ = 0;
    broken_ = false;
    if (reset_model_) {
        reset_model_();
    }
}

} // namespace macinfer::generate
