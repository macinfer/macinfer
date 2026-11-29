#include "tokenizer/inkling2_parser.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <string_view>
#include <utility>

#include "tokenizer/inkling2_chat.hpp"

namespace macinfer::tokenizer {
namespace {

// The length of the longest end of `text` that is the start of `stop`, at most `most`.
std::size_t open_start(std::string_view text, std::string_view stop, std::size_t most) {
    for (std::size_t n = std::min(most, text.size()); n > 0; --n) {
        if (stop.starts_with(text.substr(text.size() - n))) {
            return n;
        }
    }
    return 0;
}

} // namespace

Result<Inkling2Parser> Inkling2Parser::create(const BpeTokenizer& tokenizer,
                                              Inkling2ParseOptions options) {
    Ids ids;
    for (auto [token, id] :
         {std::pair{kInkling2Model, &ids.model}, std::pair{kInkling2Text, &ids.text},
          std::pair{kInkling2Thinking, &ids.thinking},
          std::pair{kInkling2EndMessage, &ids.end_message},
          std::pair{kInkling2EndTurn, &ids.end_turn},
          std::pair{kInkling2ToolJson, &ids.tool_json}}) {
        const auto found = tokenizer.token_id(token);
        if (!found) {
            return fail(ErrorCode::NotFound, "the tokenizer has no {}", token);
        }
        *id = *found;
    }
    for (const std::string& stop : options.stop_sequences) {
        if (stop.empty()) {
            return fail(ErrorCode::InvalidArgument, "a stop sequence must not be empty");
        }
    }
    return Inkling2Parser(tokenizer, ids, std::move(options));
}

void Inkling2Parser::add(Step& step, std::string text) {
    if (part_ != Part::Answer || options_.stop_sequences.empty()) {
        put(step, std::move(text));
        return;
    }
    held_ += text;
    // A full stop sequence ends the turn. The answer stops before it.
    std::size_t first = std::string::npos;
    const std::string* which = nullptr;
    for (const std::string& stop : options_.stop_sequences) {
        if (const std::size_t at = held_.find(stop); at < first) {
            first = at;
            which = &stop;
        }
    }
    if (which != nullptr) {
        put(step, held_.substr(0, first));
        held_.clear();
        place_ = Place::Done;
        step.done = true;
        step.stop_sequence = *which;
        return;
    }
    // Keep the end that can still grow into a stop sequence.
    std::size_t keep = 0;
    for (const std::string& stop : options_.stop_sequences) {
        keep = std::max(keep, open_start(held_, stop, stop.size() - 1));
    }
    if (held_.size() > keep) {
        put(step, held_.substr(0, held_.size() - keep));
        held_.erase(0, held_.size() - keep);
    }
}

void Inkling2Parser::flush(Step& step) {
    if (!held_.empty()) {
        put(step, std::exchange(held_, {}));
    }
}

void Inkling2Parser::put(Step& step, std::string text) {
    step.part = part_;
    if (part_ == Part::Reasoning) {
        reasoning_ += text;
    } else if (part_ == Part::Answer) {
        answer_ += text;
    } else if (place_ == Place::InHeader) {
        header_ += text;
    } else if (in_call_) {
        call_text_ += text;
    }
    step.text += text;
}

void Inkling2Parser::end_call(Step& step) {
    in_call_ = false;
    const auto json = nlohmann::ordered_json::parse(call_text_, nullptr, false);
    call_text_.clear();
    if (!json.is_object() || !json.contains("args") || !json["args"].is_object()) {
        malformed_ = true;
        return;
    }
    // The template writes the name twice: in the header and in the JSON. The JSON's wins.
    ToolCall call;
    call.name = json.contains("name") && json["name"].is_string() ? json["name"].get<std::string>()
                                                                  : header_;
    call.arguments = json["args"].dump();
    if (call.name.empty()) {
        malformed_ = true;
        return;
    }
    tool_calls_.push_back(call);
    step.tool_calls.push_back(std::move(call));
}

Result<Inkling2Parser::Step> Inkling2Parser::push(std::int32_t token) {
    Step step;
    step.part = part_;
    if (place_ == Place::Done) {
        return fail(ErrorCode::InvalidArgument, "token {} after the end of the turn", token);
    }
    if (token == ids_.end_turn) {
        add(step, decoder_.finish());
        if (place_ == Place::Done) {
            return step; // a stop sequence
        }
        flush(step);
        if (in_call_) {
            in_call_ = false;
            malformed_ = true; // the call has no <|end_message|>
        }
        place_ = Place::Done;
        step.done = true;
        return step;
    }
    if (token == ids_.end_message) {
        // The held-back bytes belong to the message that ends.
        add(step, decoder_.finish());
        if (place_ == Place::Done) {
            return step;
        }
        flush(step);
        if (in_call_) {
            end_call(step);
        }
        place_ = Place::BetweenMessages;
        return step;
    }
    if (token == ids_.model && place_ != Place::InMessage) {
        // A new message starts. Text up to its content token is its header.
        add(step, decoder_.finish());
        if (place_ == Place::Done) {
            return step;
        }
        flush(step);
        place_ = Place::InHeader;
        part_ = Part::Other;
        header_.clear();
        step.part = part_;
        return step;
    }
    if (place_ == Place::InHeader) {
        if (token == ids_.thinking || token == ids_.text) {
            part_ = token == ids_.thinking ? Part::Reasoning : Part::Answer;
            place_ = Place::InMessage;
            step.part = part_;
            return step;
        }
        if (tokenizer_->is_special(token)) {
            // Another content token, for example a tool call: its text is Other.
            add(step, decoder_.finish()); // the header's last bytes
            place_ = Place::InMessage;
            in_call_ = token == ids_.tool_json;
            call_text_.clear();
            return step;
        }
    }
    if (place_ == Place::BetweenMessages) {
        part_ = Part::Answer; // text outside a message
    }
    auto text = decoder_.push(token);
    if (!text) {
        return forward_error(text);
    }
    add(step, std::move(*text));
    return step;
}

Inkling2Parser::Step Inkling2Parser::finish() {
    Step step;
    if (place_ == Place::Done) {
        return step;
    }
    add(step, decoder_.finish());
    if (place_ != Place::Done) {
        flush(step);
    }
    if (in_call_) {
        in_call_ = false;
        malformed_ = true; // the output stopped inside the call
    }
    return step;
}

std::vector<std::int32_t> Inkling2Parser::closing_tokens() const {
    switch (place_) {
    case Place::InHeader:
        return {ids_.text, ids_.end_message, ids_.end_turn};
    case Place::InMessage:
        return {ids_.end_message, ids_.end_turn};
    case Place::BetweenMessages:
        return {ids_.end_turn};
    case Place::Done:
        return {};
    }
    return {};
}

} // namespace macinfer::tokenizer
