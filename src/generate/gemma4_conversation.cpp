// Multi-turn conversation for Gemma 4 (generate/gemma4_conversation.hpp; design doc: Repository
// layout, generate/).
#include "generate/gemma4_conversation.hpp"

#include <algorithm>
#include <optional>

#include "tokenizer/gemma4_chat.hpp"
#include "tokenizer/gemma4_parser.hpp"

namespace macinfer::generate {

using tokenizer::ChatMessage;
using tokenizer::Gemma4Parser;
using tokenizer::Gemma4Piece;

Result<Gemma4Conversation> Gemma4Conversation::create(const tokenizer::BpeTokenizer& tokenizer,
                                                      ModelStep model,
                                                      std::function<void()> reset_model,
                                                      Gemma4ConversationOptions options) {
    const auto end_turn = tokenizer.token_id(tokenizer::kGemma4EndTurn);
    if (!end_turn) {
        return fail(ErrorCode::InvalidArgument, "a conversation needs Gemma 4's tokenizer");
    }
    if (!std::ranges::contains(options.generate.stop_tokens, *end_turn)) {
        options.generate.stop_tokens.push_back(*end_turn);
    }
    for (const std::string_view tag :
         {tokenizer::kGemma4Eos, tokenizer::kGemma4StartToolResponse}) {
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
    return Gemma4Conversation(tokenizer, std::move(model), std::move(reset_model),
                              std::move(options));
}

Result<Gemma4Turn> Gemma4Conversation::say(std::string_view text, const SessionOutput& output,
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

    std::vector<Gemma4Piece> delta_pieces;
    if (messages_.empty()) {
        auto rendered = tokenizer::render_gemma4_pieces(
            after, {.enable_thinking = options_.thinking, .add_generation_prompt = true});
        if (!rendered) {
            return forward_error(rendered);
        }
        delta_pieces = std::move(*rendered);
    } else {
        // Close the previous model turn and append only the new user turn + model opener so
        // the KV cache from earlier turns stays intact without re-prefilling.
        delta_pieces.push_back({std::string(tokenizer::kGemma4EndTurn), true});
        delta_pieces.push_back({"\n", false});
        delta_pieces.push_back({std::string(tokenizer::kGemma4StartTurn), true});
        delta_pieces.push_back({"user\n", false});
        if (!text.empty()) {
            delta_pieces.push_back({std::string(text), false});
        }
        delta_pieces.push_back({std::string(tokenizer::kGemma4EndTurn), true});
        delta_pieces.push_back({"\n", false});
        delta_pieces.push_back({std::string(tokenizer::kGemma4StartTurn), true});
        delta_pieces.push_back({"model\n", false});
        if (!options_.thinking) {
            delta_pieces.push_back({std::string(tokenizer::kGemma4StartChannel), true});
            delta_pieces.push_back({"thought\n", false});
            delta_pieces.push_back({std::string(tokenizer::kGemma4EndChannel), true});
        }
    }
    auto ids = tokenizer::encode_gemma4_prompt(*tokenizer_, delta_pieces);
    if (!ids) {
        return forward_error(ids);
    }

    Gemma4Turn result;
    result.fed.assign(context_.begin() + static_cast<std::ptrdiff_t>(fed_), context_.end());
    result.fed.insert(result.fed.end(), ids->begin(), ids->end());

    auto parser = Gemma4Parser::create(*tokenizer_);
    if (!parser) {
        return forward_error(parser);
    }
    const auto send = [&](const Gemma4Parser::Step& step) {
        const auto& sink = step.part == Gemma4Parser::Part::Answer      ? output.answer
                           : step.part == Gemma4Parser::Part::Reasoning ? output.reasoning
                                                                        : output.other;
        if (sink && !step.text.empty()) {
            sink(step.text);
        }
    };

    GenerateOptions step_opts = options_.generate;
    if (options_.max_context > 0) {
        const auto used = static_cast<std::int64_t>(fed_ + result.fed.size());
        constexpr std::int64_t kClosingReserve = 2;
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
    const auto closing = parser->closing_tokens();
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

void Gemma4Conversation::reset() {
    messages_.clear();
    context_.clear();
    fed_ = 0;
    broken_ = false;
    if (reset_model_) {
        reset_model_();
    }
}

} // namespace macinfer::generate
