// Reads Mistral 5 (Tekken v15) output one token at a time (tokenizer/mistral5_parser.hpp;
// design doc: Repository layout, tokenizer/).
#include "tokenizer/mistral5_parser.hpp"

#include <algorithm>
#include <cctype>
#include <nlohmann/json.hpp>

#include "tokenizer/mistral5_chat.hpp"

namespace macinfer::tokenizer {
namespace {

using Json = nlohmann::ordered_json;

std::string_view trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())) != 0) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())) != 0) {
        s.remove_suffix(1);
    }
    return s;
}

std::size_t stop_hold_length(std::string_view text, std::span<const std::string> stops) {
    std::size_t hold = 0;
    for (const std::string& stop : stops) {
        if (stop.empty()) {
            continue;
        }
        const std::size_t max_len = std::min(text.size(), stop.size() - 1);
        for (std::size_t len = max_len; len > hold; --len) {
            if (text.ends_with(std::string_view(stop).substr(0, len))) {
                hold = len;
                break;
            }
        }
    }
    return hold;
}

} // namespace

Result<Mistral5Parser> Mistral5Parser::create(const BpeTokenizer& tokenizer,
                                              Mistral5ParseOptions options) {
    const auto need = [&](std::string_view tag) -> Result<std::int32_t> {
        const auto id = tokenizer.token_id(tag);
        if (!id) {
            return fail(ErrorCode::InvalidArgument,
                        "Mistral 5 parser needs {} in the tokenizer vocabulary", tag);
        }
        return *id;
    };
    ControlIds ids;
    if (auto id = need(kMistral5Eos)) {
        ids.eos = *id;
    } else {
        return forward_error(id);
    }
    if (auto id = tokenizer.token_id(kMistral5InstOpen)) {
        ids.inst_open = *id;
    }
    if (auto id = tokenizer.token_id(kMistral5ToolResultsOpen)) {
        ids.tool_results_open = *id;
    }
    if (auto id = need(kMistral5ThinkOpen)) {
        ids.think_open = *id;
    } else {
        return forward_error(id);
    }
    if (auto id = need(kMistral5ThinkClose)) {
        ids.think_close = *id;
    } else {
        return forward_error(id);
    }
    if (auto id = need(kMistral5ToolCalls)) {
        ids.tool_calls = *id;
    } else {
        return forward_error(id);
    }
    if (auto id = need(kMistral5Args)) {
        ids.args = *id;
    } else {
        return forward_error(id);
    }
    return Mistral5Parser(tokenizer, ids, std::move(options));
}

bool Mistral5Parser::is_stop_id(std::int32_t token) const {
    return token == ids_.eos || (ids_.inst_open >= 0 && token == ids_.inst_open) ||
           (ids_.tool_results_open >= 0 && token == ids_.tool_results_open);
}

void Mistral5Parser::emit_answer(Step& step, std::string_view text) {
    if (text.empty()) {
        return;
    }
    if (options_.stop_sequences.empty()) {
        answer_.append(text);
        step.part = Part::Answer;
        step.text.append(text);
        return;
    }
    stop_held_.append(text);
    std::size_t best_pos = std::string::npos;
    std::string_view best_stop;
    for (const std::string& stop : options_.stop_sequences) {
        if (stop.empty()) {
            continue;
        }
        const std::size_t pos = stop_held_.find(stop);
        if (pos != std::string::npos &&
            (pos < best_pos || (pos == best_pos && stop.size() > best_stop.size()))) {
            best_pos = pos;
            best_stop = stop;
        }
    }
    if (best_pos != std::string::npos) {
        const std::string_view before(stop_held_.data(), best_pos);
        answer_.append(before);
        step.part = Part::Answer;
        step.text.append(before);
        step.done = true;
        step.stop_sequence = std::string(best_stop);
        stop_held_.clear();
        done_ = true;
        return;
    }
    const std::size_t keep = stop_hold_length(stop_held_, options_.stop_sequences);
    const std::size_t emit = stop_held_.size() - keep;
    if (emit > 0) {
        const std::string_view ready(stop_held_.data(), emit);
        answer_.append(ready);
        step.part = Part::Answer;
        step.text.append(ready);
        stop_held_.erase(0, emit);
    }
}

void Mistral5Parser::flush_stop_hold(Step& step) {
    if (stop_held_.empty()) {
        return;
    }
    answer_.append(stop_held_);
    step.part = Part::Answer;
    step.text.append(stop_held_);
    stop_held_.clear();
}

void Mistral5Parser::finish_call(Step& step) {
    if (place_ != Place::CallName && place_ != Place::CallArgs) {
        return;
    }
    const std::string_view name = trim(call_name_);
    const std::string_view args_raw = trim(call_args_);
    if (name.empty() || place_ != Place::CallArgs) {
        malformed_ = true;
    } else {
        const std::string args_str = args_raw.empty() ? std::string("{}") : std::string(args_raw);
        const Json parsed = Json::parse(args_str, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) {
            malformed_ = true;
        } else {
            ToolCall tc{
                .id = {},
                .name = std::string(name),
                .arguments = parsed.dump(-1, ' ', false, Json::error_handler_t::replace),
            };
            tool_calls_.push_back(tc);
            step.tool_calls.push_back(std::move(tc));
        }
    }
    call_name_.clear();
    call_args_.clear();
}

Result<Mistral5Parser::Step> Mistral5Parser::push(std::int32_t token) {
    if (done_) {
        return fail(ErrorCode::InvalidArgument, "token {} arrived after the turn ended", token);
    }
    Step step;
    if (is_stop_id(token)) {
        const std::string tail = decoder_.finish();
        if (!tail.empty()) {
            if (place_ == Place::Reasoning) {
                reasoning_.append(tail);
                step.part = Part::Reasoning;
                step.text.append(tail);
            } else if (place_ == Place::CallName) {
                call_name_.append(tail);
            } else if (place_ == Place::CallArgs) {
                call_args_.append(tail);
            } else {
                emit_answer(step, tail);
            }
        }
        if (place_ == Place::CallName || place_ == Place::CallArgs) {
            finish_call(step);
        } else {
            flush_stop_hold(step);
        }
        done_ = true;
        step.done = true;
        return step;
    }

    if (token == ids_.think_open && place_ == Place::Start) {
        place_ = Place::Reasoning;
        step.part = Part::Reasoning;
        return step;
    }
    if (token == ids_.think_close && place_ == Place::Reasoning) {
        const std::string tail = decoder_.finish();
        if (!tail.empty()) {
            reasoning_.append(tail);
            step.part = Part::Reasoning;
            step.text.append(tail);
        }
        place_ = Place::Answer;
        return step;
    }
    if (token == ids_.tool_calls && place_ != Place::Reasoning) {
        const std::string tail = decoder_.finish();
        if (!tail.empty()) {
            if (place_ == Place::CallName) {
                call_name_.append(tail);
            } else if (place_ == Place::CallArgs) {
                call_args_.append(tail);
            } else {
                emit_answer(step, tail);
                if (step.done) {
                    return step;
                }
            }
        }
        if (place_ == Place::CallName || place_ == Place::CallArgs) {
            finish_call(step);
        } else {
            flush_stop_hold(step);
        }
        place_ = Place::CallName;
        step.call_started = true;
        if (step.text.empty()) {
            step.part = Part::Other;
        }
        return step;
    }
    if (token == ids_.args && place_ == Place::CallName) {
        const std::string tail = decoder_.finish();
        if (!tail.empty()) {
            call_name_.append(tail);
        }
        place_ = Place::CallArgs;
        step.part = Part::Other;
        return step;
    }

    auto piece = decoder_.push(token);
    if (!piece) {
        return forward_error(piece);
    }
    if (place_ == Place::Start) {
        place_ = Place::Answer;
    }
    if (place_ == Place::Reasoning) {
        reasoning_.append(*piece);
        step.part = Part::Reasoning;
        step.text = std::move(*piece);
    } else if (place_ == Place::Answer) {
        emit_answer(step, *piece);
    } else if (place_ == Place::CallName) {
        call_name_.append(*piece);
        step.part = Part::Other;
    } else if (place_ == Place::CallArgs) {
        call_args_.append(*piece);
        step.part = Part::Other;
    }
    return step;
}

Mistral5Parser::Step Mistral5Parser::finish() {
    Step step;
    if (done_) {
        return step;
    }
    const std::string tail = decoder_.finish();
    if (!tail.empty()) {
        if (place_ == Place::Reasoning) {
            reasoning_.append(tail);
            step.part = Part::Reasoning;
            step.text.append(tail);
        } else if (place_ == Place::CallName) {
            call_name_.append(tail);
        } else if (place_ == Place::CallArgs) {
            call_args_.append(tail);
        } else {
            emit_answer(step, tail);
        }
    }
    if (place_ == Place::CallName || place_ == Place::CallArgs) {
        finish_call(step);
    } else {
        flush_stop_hold(step);
    }
    done_ = true;
    return step;
}

std::vector<std::int32_t> Mistral5Parser::closing_tokens(const BpeTokenizer& tokenizer) const {
    if (place_ == Place::Reasoning) {
        if (const auto id = tokenizer.token_id(kMistral5ThinkClose)) {
            return {*id};
        }
    }
    return {};
}

} // namespace macinfer::tokenizer
