#include "generate/session.hpp"

#include <chrono>
#include <optional>

#include "core/trace.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/deepseek_chat.hpp"
#include "tokenizer/deepseek_parser.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace macinfer::generate {

Result<std::string> render_prompt(std::string_view prompt, const SessionOptions& options) {
    if (!options.chat) {
        return std::string(prompt);
    }
    using tokenizer::ChatMessage;
    std::vector<ChatMessage> messages;
    if (!options.system.empty()) {
        messages.push_back({ChatMessage::Role::System, options.system, ""});
    }
    messages.push_back({ChatMessage::Role::User, std::string(prompt), ""});
    if (options.format == ChatFormat::DeepseekV4) {
        return tokenizer::render_deepseek_v4(
            messages, {.thinking = options.thinking, .reasoning_effort = options.reasoning_effort});
    }
    tokenizer::HarmonyOptions harmony;
    harmony.current_date =
        options.current_date.empty() ? tokenizer::today_iso_date() : options.current_date;
    harmony.reasoning_effort = options.reasoning_effort;
    harmony.add_generation_prompt = true;
    return tokenizer::render_harmony(messages, harmony);
}

Result<SessionResult> run_prompt(const tokenizer::BpeTokenizer& tokenizer, const ModelStep& model,
                                 std::string_view prompt, const SessionOptions& options,
                                 const SessionOutput& output) {
    auto text = render_prompt(prompt, options);
    if (!text) {
        return forward_error(text);
    }
    auto ids = tokenizer.encode(*text, /*allow_special=*/true);
    if (!ids) {
        return forward_error(ids);
    }
    SessionResult result;
    result.prompt_ids = std::move(*ids);

    // Chat mode reads the chat format. Raw mode only turns tokens into text.
    std::optional<tokenizer::HarmonyParser> parser;
    std::optional<tokenizer::DeepseekParser> deepseek;
    if (options.chat && options.format == ChatFormat::Harmony) {
        auto created = tokenizer::HarmonyParser::create(tokenizer, "assistant");
        if (!created) {
            return forward_error(created);
        }
        parser.emplace(std::move(*created));
    } else if (options.chat) {
        auto created = tokenizer::DeepseekParser::create(tokenizer, options.thinking);
        if (!created) {
            return forward_error(created);
        }
        deepseek.emplace(std::move(*created));
    }
    tokenizer::StreamDecoder decoder(tokenizer, /*skip_special=*/true);
    const auto emit = [&](const std::function<void(std::string_view)>& sink, std::string_view piece,
                          bool is_answer) {
        if (piece.empty()) {
            return;
        }
        if (is_answer) {
            result.answer += piece;
        }
        if (sink) {
            sink(piece);
        }
    };

    using Clock = std::chrono::steady_clock;
    auto last_time = Clock::now();
    auto last_phases = trace::totals();
    std::int64_t index = 0;
    std::optional<Error> failure; // the first error inside the token callback

    const OnToken on_token = [&](std::int32_t token) {
        if (options.profile != nullptr) {
            const auto now = Clock::now();
            const auto phases = trace::totals();
            const profile::TokenRow row{.token = index,
                                        .token_id = token,
                                        .wall_s =
                                            std::chrono::duration<double>(now - last_time).count(),
                                        .cpu = phases - last_phases};
            if (auto written = options.profile->write(row); !written) {
                failure = written.error();
                return false;
            }
            last_time = now;
            last_phases = phases;
        }
        ++index;
        if (deepseek) {
            auto step = deepseek->push(token);
            if (!step) {
                failure = step.error();
                return false;
            }
            const bool answer = step->part == tokenizer::DeepseekParser::Part::Answer;
            emit(answer ? output.answer : output.reasoning, step->text, answer);
            return true;
        }
        if (!parser) {
            auto piece = decoder.push(token);
            if (!piece) {
                failure = piece.error();
                return false;
            }
            emit(output.answer, *piece, true);
            return true;
        }
        auto step = parser->push(token);
        if (!step) {
            failure = step.error();
            return false;
        }
        const std::string& channel = parser->messages().back().channel;
        if (channel == "final") {
            emit(output.answer, step->text, true);
        } else if (channel == "analysis") {
            emit(output.reasoning, step->text, false);
        } else {
            emit(output.other, step->text, false);
        }
        return true;
    };

    auto generated = generate(model, result.prompt_ids, options.generate, on_token);
    if (!generated) {
        return forward_error(generated);
    }
    if (failure) {
        return std::unexpected(*failure);
    }
    result.generation = std::move(*generated);
    if (deepseek) {
        // The output can stop inside a character, at the token limit.
        if (!deepseek->done()) {
            const auto rest = deepseek->finish();
            const bool answer = rest.part == tokenizer::DeepseekParser::Part::Answer;
            emit(answer ? output.answer : output.reasoning, rest.text, answer);
        }
        result.reasoning = deepseek->reasoning();
    } else if (parser) {
        result.messages = parser->messages();
    } else {
        emit(output.answer, decoder.finish(), true);
    }
    return result;
}

} // namespace macinfer::generate
