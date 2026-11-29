#include "tokenizer/harmony_parser.hpp"

#include <array>
#include <sstream>

namespace macinfer::tokenizer {
namespace {

constexpr std::string_view kChannel = "<|channel|>";
constexpr std::string_view kConstrain = "<|constrain|>";

std::vector<std::string> words(std::string_view text) {
    std::istringstream in{std::string(text)};
    std::vector<std::string> out;
    for (std::string word; in >> word;) {
        out.push_back(word);
    }
    return out;
}

// A "to=recipient" word gives the recipient; returns false for any other word.
bool take_recipient(const std::string& word, HarmonyMessage& message) {
    if (!word.starts_with("to=")) {
        return false;
    }
    message.recipient = word.substr(3);
    return true;
}

} // namespace

Result<HarmonyParser> HarmonyParser::create(const BpeTokenizer& tokenizer,
                                            std::optional<std::string> role) {
    SpecialIds ids{};
    const std::array<std::pair<const char*, std::int32_t*>, 7> wanted{{
        {"<|start|>", &ids.start},
        {"<|channel|>", &ids.channel},
        {"<|constrain|>", &ids.constrain},
        {"<|message|>", &ids.message},
        {"<|end|>", &ids.end},
        {"<|return|>", &ids.return_},
        {"<|call|>", &ids.call},
    }};
    for (const auto& [name, id] : wanted) {
        const auto found = tokenizer.token_id(name);
        if (!found || !tokenizer.is_special(*found)) {
            return fail(ErrorCode::Unsupported, "the tokenizer has no harmony token {}", name);
        }
        *id = *found;
    }
    HarmonyParser parser(tokenizer, ids);
    if (role) {
        parser.begin_message(std::move(*role));
    }
    return parser;
}

void HarmonyParser::begin_message(std::string role) {
    messages_.emplace_back().role = std::move(role);
    header_.clear();
    decoder_ = StreamDecoder(*tokenizer_);
    state_ = State::Header;
}

// The header text has up to three parts: "role words<|channel|>channel words<|constrain|>type".
// Role words: the role, when the prompt did not give it, and "to=recipient".
// Channel words: the channel name, "to=recipient", and a content type such as "json".
Status HarmonyParser::finish_header() {
    HarmonyMessage& message = messages_.back();
    std::string_view rest = header_;
    std::string_view role_part = rest;
    std::string_view channel_part;
    std::string_view constrain_part;
    if (const auto at = rest.find(kConstrain); at != std::string_view::npos) {
        constrain_part = rest.substr(at + kConstrain.size());
        rest = rest.substr(0, at);
        role_part = rest;
    }
    if (const auto at = rest.find(kChannel); at != std::string_view::npos) {
        channel_part = rest.substr(at + kChannel.size());
        role_part = rest.substr(0, at);
    }

    for (const auto& word : words(role_part)) {
        if (!take_recipient(word, message)) {
            if (!message.role.empty()) {
                return fail(ErrorCode::Format,
                            "harmony header: unexpected word \"{}\" after role {}", word,
                            message.role);
            }
            message.role = word;
        }
    }
    if (message.role.empty()) {
        return fail(ErrorCode::Format, "harmony header has no role");
    }
    for (const auto& word : words(channel_part)) {
        if (take_recipient(word, message)) {
            continue;
        }
        if (message.channel.empty()) {
            message.channel = word;
        } else {
            message.content_type = word;
        }
    }
    if (const auto type = words(constrain_part); !type.empty()) {
        message.content_type = type.front();
    }
    return {};
}

Status HarmonyParser::fail_on(std::int32_t id, const char* where) {
    state_ = State::Failed;
    const std::array<std::int32_t, 1> one{id};
    const auto text = tokenizer_->decode(one);
    return fail(ErrorCode::Format, "harmony: unexpected token {} ({}) {}", id,
                text ? *text : std::string("?"), where);
}

Result<HarmonyParser::Step> HarmonyParser::push(std::int32_t id) {
    Step step;
    switch (state_) {
    case State::Failed:
        return fail(ErrorCode::InvalidArgument, "harmony: the parser failed earlier");
    case State::Done:
        return forward_error(fail_on(id, "after the end of the turn"));

    case State::BetweenMessages:
        if (id != ids_.start) {
            return forward_error(fail_on(id, "between messages, where <|start|> must come"));
        }
        begin_message({});
        return step;

    case State::Header: {
        if (id == ids_.message) {
            if (auto ok = finish_header(); !ok) {
                state_ = State::Failed;
                return forward_error(ok);
            }
            state_ = State::Content;
            return step;
        }
        if (id == ids_.channel) {
            header_ += kChannel;
            return step;
        }
        if (id == ids_.constrain) {
            header_ += ' ';
            header_ += kConstrain;
            return step;
        }
        if (tokenizer_->is_special(id)) {
            return forward_error(fail_on(id, "in a message header"));
        }
        const std::array<std::int32_t, 1> one{id};
        auto text = tokenizer_->decode(one);
        if (!text) {
            state_ = State::Failed;
            return forward_error(text);
        }
        header_ += *text;
        return step;
    }

    case State::Content: {
        HarmonyMessage& message = messages_.back();
        if (id == ids_.end || id == ids_.return_ || id == ids_.call) {
            step.text = decoder_.finish();
            message.content += step.text;
            message.end = id == ids_.end       ? HarmonyMessage::End::End
                          : id == ids_.return_ ? HarmonyMessage::End::Return
                                               : HarmonyMessage::End::Call;
            step.message_done = true;
            step.turn_done = id != ids_.end;
            state_ = step.turn_done ? State::Done : State::BetweenMessages;
            return step;
        }
        if (tokenizer_->is_special(id)) {
            return forward_error(fail_on(id, "in message content"));
        }
        auto text = decoder_.push(id);
        if (!text) {
            state_ = State::Failed;
            return forward_error(text);
        }
        step.text = std::move(*text);
        message.content += step.text;
        return step;
    }
    }
    return step;
}

} // namespace macinfer::tokenizer
