// Multi-turn conversation for Mistral 5 NemoChonk (generate/mistral5_conversation.hpp; design doc:
// Repository layout, generate/).
#include "generate/mistral5_conversation.hpp"

#include <algorithm>
#include <array>
#include <optional>

#include "tokenizer/mistral5_parser.hpp"

namespace macinfer::generate {

using tokenizer::ChatMessage;
using tokenizer::Mistral5Parser;
using tokenizer::Mistral5Piece;

Result<Mistral5Conversation> Mistral5Conversation::create(const tokenizer::BpeTokenizer& tokenizer,
                                                          ModelStep model,
                                                          std::function<void()> reset_model,
                                                          Mistral5ConversationOptions options) {
    if (!tokenizer::is_mistral5_effort(options.reasoning_effort)) {
        return fail(ErrorCode::InvalidArgument, "Mistral 5 effort is low, high or max, got \"{}\"",
                    options.reasoning_effort);
    }
    const auto eos = tokenizer.token_id(tokenizer::kMistral5Eos);
    if (!eos) {
        return fail(ErrorCode::InvalidArgument,
                    "a conversation needs Mistral 5's Tekken tokenizer");
    }
    if (!std::ranges::contains(options.generate.stop_tokens, *eos)) {
        return fail(ErrorCode::InvalidArgument,
                    "a conversation must stop at {}, or a turn never ends",
                    tokenizer::kMistral5Eos);
    }
    for (const std::string_view tag :
         {tokenizer::kMistral5InstOpen, tokenizer::kMistral5ToolResultsOpen}) {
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
    return Mistral5Conversation(tokenizer, std::move(model), std::move(reset_model),
                                std::move(options), *eos);
}

Result<std::vector<Mistral5Piece>>
Mistral5Conversation::render(std::span<const ChatMessage> messages, bool generation_prompt) const {
    return tokenizer::render_mistral5_pieces(messages,
                                             {.reasoning_effort = options_.reasoning_effort,
                                              .thinking = options_.thinking,
                                              .add_generation_prompt = generation_prompt});
}

Result<Mistral5Turn> Mistral5Conversation::say(std::string_view text, const SessionOutput& output,
                                               const std::function<bool()>& stop) {
    if (broken_) {
        return fail(ErrorCode::InvalidArgument,
                    "the conversation stopped at an error; reset it to go on");
    }
    ChatMessage user_msg{.role = ChatMessage::Role::User, .content = std::string(text)};
    Result<std::vector<std::int32_t>> ids;
    if (messages_.empty()) {
        std::vector<ChatMessage> first_turn;
        first_turn.reserve(2);
        if (!options_.system.empty()) {
            first_turn.push_back({.role = ChatMessage::Role::System, .content = options_.system});
        }
        first_turn.push_back(user_msg);
        auto first_pieces = render(first_turn, true);
        if (!first_pieces) {
            return forward_error(first_pieces);
        }
        ids = tokenizer::encode_mistral5_prompt(*tokenizer_, *first_pieces);
    } else {
        // After turn 1 the preamble ([MODEL_SETTINGS]) is already in context_, and the prior
        // assistant turn ended with </s>, so a new user message always appends [INST] text [/INST].
        const std::array<Mistral5Piece, 3> delta = {{
            {.text = std::string(tokenizer::kMistral5InstOpen), .control = true},
            {.text = std::string(text), .control = false},
            {.text = std::string(tokenizer::kMistral5InstClose), .control = true},
        }};
        ids = tokenizer::encode_mistral5_prompt(*tokenizer_, delta);
    }
    if (!ids) {
        return forward_error(ids);
    }

    Mistral5Turn result;
    result.fed.assign(context_.begin() + static_cast<std::ptrdiff_t>(fed_), context_.end());
    result.fed.insert(result.fed.end(), ids->begin(), ids->end());

    auto parser = Mistral5Parser::create(*tokenizer_);
    if (!parser) {
        return forward_error(parser);
    }
    const auto send = [&](const Mistral5Parser::Step& step) {
        const auto& sink = step.part == Mistral5Parser::Part::Answer      ? output.answer
                           : step.part == Mistral5Parser::Part::Reasoning ? output.reasoning
                                                                          : output.other;
        if (sink && !step.text.empty()) {
            sink(step.text);
        }
    };

    GenerateOptions step_opts = options_.generate;
    if (options_.max_context > 0) {
        const auto used = static_cast<std::int64_t>(fed_ + result.fed.size());
        constexpr std::int64_t kClosingReserve = 2; // room for [/THINK] + </s> if cut early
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

    // Keep context_ aligned with what the model already read. Mistral v15 closes every assistant
    // turn with </s> before the next [INST], so </s> stays in context_ and feeds into the model
    // at the start of the next turn.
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
    const auto closing = parser->closing_tokens(*tokenizer_);
    context_.insert(context_.end(), closing.begin(), closing.end());
    context_.push_back(eos_id_);

    if (messages_.empty() && !options_.system.empty()) {
        messages_.push_back({.role = ChatMessage::Role::System, .content = options_.system});
    }
    messages_.push_back(std::move(user_msg));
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

void Mistral5Conversation::reset() {
    messages_.clear();
    context_.clear();
    fed_ = 0;
    broken_ = false;
    if (reset_model_) {
        reset_model_();
    }
}

} // namespace macinfer::generate
