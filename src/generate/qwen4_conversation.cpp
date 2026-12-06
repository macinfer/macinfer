// A chat of many turns with Qwen 4 (generate/qwen4_conversation.hpp; design doc: Repository
// layout, generate/). A copy of the Inkling-2-Mini conversation with Qwen 4's format.
#include "generate/qwen4_conversation.hpp"

#include <algorithm>
#include <optional>

#include "tokenizer/qwen4_parser.hpp"

namespace macinfer::generate {

using tokenizer::ChatMessage;
using tokenizer::Qwen4Parser;
using tokenizer::Qwen4Piece;

Result<Qwen4Conversation> Qwen4Conversation::create(const tokenizer::BpeTokenizer& tokenizer,
                                                    ModelStep model,
                                                    std::function<void()> reset_model,
                                                    Qwen4ConversationOptions options) {
    const std::string& effort = options.reasoning_effort;
    if (effort != "xhigh" && effort != "high" && effort != "low" && effort != "off") {
        return fail(ErrorCode::InvalidArgument,
                    "the Qwen 4 effort is xhigh, high, low or off, got \"{}\"", effort);
    }
    const auto im_end = tokenizer.token_id(tokenizer::kQwen4ImEnd);
    const auto end_of_text = tokenizer.token_id("<|endoftext|>");
    if (!im_end || !end_of_text) {
        return fail(ErrorCode::InvalidArgument, "a conversation needs Qwen 4's tokenizer");
    }
    if (!std::ranges::contains(options.generate.stop_tokens, *im_end)) {
        return fail(ErrorCode::InvalidArgument,
                    "a conversation must stop at {}, or a turn never ends", tokenizer::kQwen4ImEnd);
    }
    if (options.generate.max_new_tokens < 1) {
        return fail(ErrorCode::InvalidArgument, "a turn needs at least one new token");
    }
    if (options.max_context < 0) {
        return fail(ErrorCode::InvalidArgument, "max_context is 0 for no limit, or positive");
    }
    // The template writes "\n" after <|im_end|> as a segment of its own.
    auto newline = tokenizer.encode("\n", true);
    if (!newline) {
        return forward_error(newline);
    }
    return Qwen4Conversation(tokenizer, std::move(model), std::move(reset_model),
                             std::move(options), *end_of_text, std::move(*newline));
}

Result<std::vector<Qwen4Piece>> Qwen4Conversation::render(std::span<const ChatMessage> messages,
                                                          bool generation_prompt) const {
    return tokenizer::render_qwen4_pieces(messages, {.reasoning_effort = options_.reasoning_effort,
                                                     .add_generation_prompt = generation_prompt});
}

Result<Qwen4Turn> Qwen4Conversation::say(std::string_view text, const SessionOutput& output,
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
    // The first turn reads all of its segments. A later turn reads the segments after those
    // of the conversation before it, which must be the same.
    std::size_t known = 0;
    if (!messages_.empty()) {
        auto before = render(messages_, false);
        if (!before) {
            return forward_error(before);
        }
        const auto same = [](const Qwen4Piece& a, const Qwen4Piece& b) {
            return a.control == b.control && a.text == b.text;
        };
        if (before->size() > after_pieces->size() ||
            !std::equal(before->begin(), before->end(), after_pieces->begin(), same)) {
            return fail(ErrorCode::Unsupported,
                        "the chat format changed an earlier turn, so the new tokens are unknown");
        }
        known = before->size();
    }
    auto ids = tokenizer::encode_qwen4_prompt(*tokenizer_, std::span(*after_pieces).subspan(known));
    if (!ids) {
        return forward_error(ids);
    }

    Qwen4Turn result;
    result.fed.assign(context_.begin() + static_cast<std::ptrdiff_t>(fed_), context_.end());
    result.fed.insert(result.fed.end(), ids->begin(), ids->end());
    // Every effort but off ends the prompt inside the think block.
    auto parser = Qwen4Parser::create(*tokenizer_,
                                      {.starts_in_reasoning = options_.reasoning_effort != "off"});
    if (!parser) {
        return forward_error(parser);
    }
    const auto send = [&](const Qwen4Parser::Step& step) {
        const auto& sink = step.part == Qwen4Parser::Part::Answer      ? output.answer
                           : step.part == Qwen4Parser::Part::Reasoning ? output.reasoning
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
    // its closing tokens (</think> and <|im_end|> at most) and the "\n" after them. The cut
    // keeps room for those, so the context never holds more positions than the caches.
    GenerateOptions generate_options = options_.generate;
    if (options_.max_context > 0) {
        const auto used = static_cast<std::int64_t>(fed_ + result.fed.size());
        const auto closing = static_cast<std::int64_t>(2 + newline_.size());
        const std::int64_t left = options_.max_context - used - closing;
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
    // The model read the fed tokens and every new token but the last one. A last
    // <|endoftext|> has no place in the format, and closing_tokens() puts <|im_end|> there.
    std::span<const std::int32_t> tokens = generated->tokens;
    bool last_unread = !tokens.empty();
    if (!tokens.empty() && tokens.back() == end_of_text_) {
        tokens = tokens.first(tokens.size() - 1);
        last_unread = false;
    }
    context_.insert(context_.end(), ids->begin(), ids->end());
    context_.insert(context_.end(), tokens.begin(), tokens.end());
    fed_ = last_unread ? context_.size() - 1 : context_.size();
    if (!parser->done()) {
        send(parser->finish());
    }
    const auto closing = parser->closing_tokens();
    context_.insert(context_.end(), closing.begin(), closing.end());
    context_.insert(context_.end(), newline_.begin(), newline_.end());
    messages_ = std::move(after);
    messages_.push_back({.role = ChatMessage::Role::Assistant,
                         .content = parser->answer(),
                         .thinking = parser->reasoning(),
                         .tool_calls = parser->tool_calls()});
    broken_ = false;

    result.generation = std::move(*generated);
    result.reasoning = parser->reasoning();
    result.answer = parser->answer();
    result.tool_calls = parser->tool_calls();
    return result;
}

void Qwen4Conversation::reset() {
    messages_.clear();
    context_.clear();
    fed_ = 0;
    broken_ = false;
    if (reset_model_) {
        reset_model_();
    }
}

} // namespace macinfer::generate
