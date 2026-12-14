// Streaming output parser for Gemma 4 (tokenizer/gemma4_parser.hpp; design doc: Repository
// layout, tokenizer/; ADR-099).
#include "tokenizer/gemma4_parser.hpp"

#include <algorithm>
#include <cctype>
#include <format>
#include <nlohmann/json.hpp>
#include <optional>
#include <string_view>

#include "tokenizer/gemma4_chat.hpp"

namespace macinfer::tokenizer {
namespace {

// Converts Gemma 4's tool-call object syntax (unquoted keys, <|"|> string delimiters) into
// strict JSON so nlohmann::json can parse and validate it cleanly.
std::optional<std::string> gemma4_object_to_json(std::string_view src) {
    std::string out;
    out.reserve(src.size() + 16);
    std::size_t i = 0;
    bool in_string = false;
    while (i < src.size()) {
        if (src.substr(i).starts_with(kGemma4Escape)) {
            out.push_back('"');
            in_string = !in_string;
            i += kGemma4Escape.size();
            continue;
        }
        if (in_string) {
            const char c = src[i++];
            if (c == '"' || c == '\\') {
                out.push_back('\\');
                out.push_back(c);
            } else if (c == '\n') {
                out += "\\n";
            } else if (c == '\r') {
                out += "\\r";
            } else if (c == '\t') {
                out += "\\t";
            } else if (static_cast<unsigned char>(c) < 0x20u) {
                out += std::format("\\u{:04x}", static_cast<unsigned char>(c));
            } else {
                out.push_back(c);
            }
            continue;
        }
        const char c = src[i];
        if (c == '{' || c == '}' || c == '[' || c == ']' || c == ',' || c == ':' ||
            std::isspace(static_cast<unsigned char>(c)) != 0) {
            out.push_back(c);
            ++i;
            continue;
        }
        // Unquoted identifier: either a bare object key (followed by ':') or a JSON literal
        // (true, false, null) or number.
        const std::size_t start = i;
        while (i < src.size()) {
            const char ch = src[i];
            if (ch == ':' || ch == ',' || ch == '}' || ch == ']' ||
                std::isspace(static_cast<unsigned char>(ch)) != 0 ||
                src.substr(i).starts_with(kGemma4Escape)) {
                break;
            }
            ++i;
        }
        const std::string_view token = src.substr(start, i - start);
        std::size_t peek = i;
        while (peek < src.size() && std::isspace(static_cast<unsigned char>(src[peek])) != 0) {
            ++peek;
        }
        if (peek < src.size() && src[peek] == ':') {
            out.push_back('"');
            out.append(token);
            out.push_back('"');
        } else {
            out.append(token);
        }
    }
    if (in_string) {
        return std::nullopt;
    }
    return out;
}

} // namespace

Result<Gemma4Parser> Gemma4Parser::create(const BpeTokenizer& tokenizer,
                                          Gemma4ParseOptions options) {
    for (const auto& stop : options.stop_sequences) {
        if (stop.empty()) {
            return fail(ErrorCode::InvalidArgument, "gemma4 parser: empty stop sequence");
        }
    }
    const auto require = [&](std::string_view tok) -> Result<std::int32_t> {
        const auto id = tokenizer.token_id(tok);
        if (!id) {
            return fail(ErrorCode::Format, "gemma4 parser: tokenizer has no token '{}'", tok);
        }
        return *id;
    };
    auto eos = require(kGemma4Eos);
    auto end_turn = require(kGemma4EndTurn);
    auto start_ch = require(kGemma4StartChannel);
    auto end_ch = require(kGemma4EndChannel);
    auto start_tc = require(kGemma4StartToolCall);
    auto end_tc = require(kGemma4EndToolCall);
    auto start_tr = require(kGemma4StartToolResponse);
    auto esc = require(kGemma4Escape);
    if (!eos) {
        return forward_error(eos);
    }
    if (!end_turn) {
        return forward_error(end_turn);
    }
    if (!start_ch) {
        return forward_error(start_ch);
    }
    if (!end_ch) {
        return forward_error(end_ch);
    }
    if (!start_tc) {
        return forward_error(start_tc);
    }
    if (!end_tc) {
        return forward_error(end_tc);
    }
    if (!start_tr) {
        return forward_error(start_tr);
    }
    if (!esc) {
        return forward_error(esc);
    }
    const Ids ids{*eos, *end_turn, *start_ch, *end_ch, *start_tc, *end_tc, *start_tr, *esc};
    return Gemma4Parser(tokenizer, ids, std::move(options));
}

void Gemma4Parser::add_answer(Step& step, std::string text) {
    if (text.empty()) {
        return;
    }
    if (options_.stop_sequences.empty()) {
        step.part = Part::Answer;
        step.text += text;
        answer_ += text;
        return;
    }
    held_ += text;
    std::size_t best_pos = std::string::npos;
    std::string best_stop;
    for (const auto& stop : options_.stop_sequences) {
        const std::size_t pos = held_.find(stop);
        if (pos != std::string::npos && pos < best_pos) {
            best_pos = pos;
            best_stop = stop;
        }
    }
    if (best_pos != std::string::npos) {
        const std::string emit = held_.substr(0, best_pos);
        held_.clear();
        step.part = Part::Answer;
        step.text += emit;
        answer_ += emit;
        step.done = true;
        step.stop_sequence = std::move(best_stop);
        place_ = Place::Done;
        return;
    }
    // Hold back the longest suffix that could start a stop sequence.
    std::size_t keep = 0;
    for (const auto& stop : options_.stop_sequences) {
        const std::size_t max_len = std::min(held_.size(), stop.size() - 1);
        for (std::size_t len = max_len; len > keep; --len) {
            if (held_.ends_with(std::string_view(stop).substr(0, len))) {
                keep = len;
                break;
            }
        }
    }
    const std::size_t ready = held_.size() - keep;
    if (ready > 0) {
        const std::string emit = held_.substr(0, ready);
        held_.erase(0, ready);
        step.part = Part::Answer;
        step.text += emit;
        answer_ += emit;
    }
}

void Gemma4Parser::flush_answer(Step& step) {
    if (!held_.empty()) {
        step.part = Part::Answer;
        step.text += held_;
        answer_ += held_;
        held_.clear();
    }
}

void Gemma4Parser::end_tool_call(Step& step) {
    call_text_ += decoder_.finish();
    const std::string_view sv = call_text_;
    if (!sv.starts_with("call:")) {
        malformed_ = true;
        call_text_.clear();
        return;
    }
    const std::size_t brace = sv.find('{', 5);
    if (brace == std::string_view::npos || brace == 5 || sv.back() != '}') {
        malformed_ = true;
        call_text_.clear();
        return;
    }
    const std::string name(sv.substr(5, brace - 5));
    const auto json_str = gemma4_object_to_json(sv.substr(brace));
    if (!json_str) {
        malformed_ = true;
        call_text_.clear();
        return;
    }
    const auto parsed = nlohmann::ordered_json::parse(*json_str, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        malformed_ = true;
        call_text_.clear();
        return;
    }
    ToolCall call{.id = "", .name = name, .arguments = parsed.dump()};
    tool_calls_.push_back(call);
    step.tool_calls.push_back(std::move(call));
    call_text_.clear();
}

Result<Gemma4Parser::Step> Gemma4Parser::push(std::int32_t token) {
    if (place_ == Place::Done) {
        return fail(ErrorCode::InvalidArgument, "gemma4 parser: token after end of turn");
    }
    Step step;
    if (token == ids_.end_turn || token == ids_.eos || token == ids_.start_tool_response) {
        const std::string tail = decoder_.finish();
        if (place_ == Place::InThinking) {
            step.part = Part::Reasoning;
            step.text += tail;
            reasoning_ += tail;
        } else if (place_ == Place::InToolCall) {
            malformed_ = true;
            call_text_.clear();
        } else if (place_ == Place::Answer) {
            add_answer(step, tail);
            if (!step.done) {
                flush_answer(step);
            }
        }
        step.done = true;
        place_ = Place::Done;
        return step;
    }
    if (token == ids_.start_channel) {
        const std::string tail = decoder_.finish();
        if (place_ == Place::Answer) {
            add_answer(step, tail);
            if (step.done) {
                return step;
            }
            flush_answer(step);
        }
        header_.clear();
        place_ = Place::InChannelHeader;
        return step;
    }
    if (token == ids_.end_channel) {
        const std::string tail = decoder_.finish();
        if (place_ == Place::InThinking) {
            step.part = Part::Reasoning;
            step.text += tail;
            reasoning_ += tail;
        }
        header_.clear();
        place_ = Place::Answer;
        return step;
    }
    if (token == ids_.start_tool_call) {
        const std::string tail = decoder_.finish();
        if (place_ == Place::Answer) {
            add_answer(step, tail);
            if (step.done) {
                return step;
            }
            flush_answer(step);
        }
        call_text_.clear();
        place_ = Place::InToolCall;
        return step;
    }
    if (token == ids_.end_tool_call) {
        if (place_ == Place::InToolCall) {
            end_tool_call(step);
        }
        place_ = Place::Answer;
        return step;
    }
    if (place_ == Place::InToolCall && token == ids_.escape) {
        call_text_ += decoder_.finish();
        call_text_.append(kGemma4Escape);
        step.part = Part::ToolCall;
        return step;
    }

    auto text = decoder_.push(token);
    if (!text) {
        return forward_error(text);
    }
    if (place_ == Place::InChannelHeader) {
        header_ += *text;
        const std::size_t nl = header_.find('\n');
        if (nl != std::string::npos) {
            const std::string rest = header_.substr(nl + 1);
            header_.clear();
            place_ = Place::InThinking;
            step.part = Part::Reasoning;
            step.text = rest;
            reasoning_ += rest;
        }
        return step;
    }
    if (place_ == Place::InThinking) {
        step.part = Part::Reasoning;
        step.text = std::move(*text);
        reasoning_ += step.text;
        return step;
    }
    if (place_ == Place::InToolCall) {
        step.part = Part::ToolCall;
        step.text = *text;
        call_text_ += *text;
        return step;
    }
    add_answer(step, std::move(*text));
    return step;
}

Gemma4Parser::Step Gemma4Parser::finish() {
    Step step;
    if (place_ == Place::Done) {
        return step;
    }
    const std::string tail = decoder_.finish();
    if (place_ == Place::InThinking) {
        step.part = Part::Reasoning;
        step.text = tail;
        reasoning_ += tail;
    } else if (place_ == Place::InToolCall) {
        malformed_ = true;
        call_text_.clear();
    } else if (place_ == Place::Answer) {
        add_answer(step, tail);
        if (!step.done) {
            flush_answer(step);
        }
    }
    return step;
}

std::vector<std::int32_t> Gemma4Parser::closing_tokens() const {
    if (place_ == Place::InThinking || place_ == Place::InChannelHeader) {
        return {ids_.end_channel};
    }
    if (place_ == Place::InToolCall) {
        return {ids_.end_tool_call};
    }
    return {};
}

} // namespace macinfer::tokenizer
