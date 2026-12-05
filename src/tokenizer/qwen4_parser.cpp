// Reads what Qwen 4 writes (tokenizer/qwen4_parser.hpp; design doc: Repository layout,
// tokenizer/). A port of parse_assistant_response_ids in the release's encoding_qwen4.py, one
// token at a time.
#include "tokenizer/qwen4_parser.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>

#include "tokenizer/qwen4_chat.hpp"

namespace macinfer::tokenizer {
namespace {

using Json = nlohmann::ordered_json;

// The length of the longest end of `text` that is the start of `stop`, at most `most`.
std::size_t open_start(std::string_view text, std::string_view stop, std::size_t most) {
    for (std::size_t n = std::min(most, text.size()); n > 0; --n) {
        if (stop.starts_with(text.substr(text.size() - n))) {
            return n;
        }
    }
    return 0;
}

// The regular expression \r?\n at `at`: the position after it, or nothing.
std::optional<std::size_t> newline_at(std::string_view text, std::size_t at) {
    const std::string_view rest = text.substr(std::min(at, text.size()));
    if (rest.starts_with("\r\n")) {
        return at + 2;
    }
    if (rest.starts_with("\n")) {
        return at + 1;
    }
    return std::nullopt;
}

// The reference reads a call with two regular expressions, with DOTALL, so "." matches a
// newline too:
//     <tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>
//     (?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>
// The first must match the whole call, and the second finds each parameter in the body. The
// code below matches the same texts by hand: std::regex can run out of stack on a long value.
//
// The name and the key are lazy: each ends at the first ">" with a newline after it that still
// lets the rest match. A value ends at the first "\n</parameter>", without the "\r" of a
// "\r\n" before it.

struct Parameter {
    std::string_view key;
    std::string_view value;
    std::size_t end = 0; // the position after </parameter>
};

// The second expression without its prefix, with "<parameter=" at `at`.
std::optional<Parameter> parameter_at(std::string_view body, std::size_t at) {
    constexpr std::string_view kOpen = "<parameter=";
    constexpr std::string_view kClose = "\n</parameter>";
    if (!body.substr(at).starts_with(kOpen)) {
        return std::nullopt;
    }
    const std::size_t key = at + kOpen.size();
    for (std::size_t gt = body.find('>', key); gt != std::string_view::npos;
         gt = body.find('>', gt + 1)) {
        const auto value = newline_at(body, gt + 1);
        if (!value) {
            continue;
        }
        // The first "\n</parameter>" after the value's start. When none follows this key, none
        // follows a longer key either, because a longer key's value starts later.
        const std::size_t close = body.find(kClose, *value);
        if (close == std::string_view::npos) {
            return std::nullopt;
        }
        const std::size_t end = close > *value && body[close - 1] == '\r' ? close - 1 : close;
        return Parameter{.key = body.substr(key, gt - key),
                         .value = body.substr(*value, end - *value),
                         .end = close + kClose.size()};
    }
    return std::nullopt;
}

// _parse_parameters: re.finditer from the left. A parameter starts at the body's start or
// after a newline that comes after the last parameter.
Json parse_parameters(std::string_view body) {
    Json arguments = Json::object();
    std::size_t from = 0; // where the next match may start
    for (std::size_t at = body.find("<parameter="); at != std::string_view::npos;
         at = body.find("<parameter=", at + 1)) {
        const bool starts =
            (at == 0 && from == 0) || (at >= 1 && body[at - 1] == '\n' && at - 1 >= from);
        if (!starts) {
            continue;
        }
        const auto parameter = parameter_at(body, at);
        if (!parameter) {
            continue;
        }
        // json.loads, and the text itself when it is not JSON. A later key of the same name
        // replaces the value but keeps the first place, as a Python dict does. Python also
        // reads NaN and Infinity, which stay text here.
        const std::string value(parameter->value);
        Json parsed = Json::parse(value, nullptr, false);
        arguments[std::string(parameter->key)] =
            parsed.is_discarded() ? Json(value) : std::move(parsed);
        from = parameter->end;
        at = from - 1; // the next search starts at `from`
    }
    return arguments;
}

} // namespace

std::optional<ToolCall> parse_qwen4_tool_call(std::string_view text) {
    constexpr std::string_view kFunction = "<function=";
    const auto start = newline_at(text, 0);
    if (!start || !text.substr(*start).starts_with(kFunction)) {
        return std::nullopt;
    }
    const std::size_t name = *start + kFunction.size();
    // The text ends with "</function>\r?\n", and the body ends before it.
    std::size_t tail = 0;
    if (text.ends_with("</function>\r\n")) {
        tail = text.size() - 13;
    } else if (text.ends_with("</function>\n")) {
        tail = text.size() - 12;
    } else {
        return std::nullopt;
    }
    for (std::size_t gt = text.find('>', name); gt != std::string_view::npos && gt < tail;
         gt = text.find('>', gt + 1)) {
        const auto body = newline_at(text, gt + 1);
        if (body && *body <= tail) {
            return ToolCall{.name = std::string(text.substr(name, gt - name)),
                            .arguments = parse_parameters(text.substr(*body, tail - *body))
                                             .dump(-1, ' ', false, Json::error_handler_t::replace)};
        }
    }
    return std::nullopt;
}

Result<Qwen4Parser> Qwen4Parser::create(const BpeTokenizer& tokenizer, Qwen4ParseOptions options) {
    Ids ids;
    for (auto [token, id] : {std::pair{kQwen4ImEnd, &ids.im_end},
                             std::pair{std::string_view("<|endoftext|>"), &ids.end_of_text},
                             std::pair{kQwen4ThinkClose, &ids.think_close},
                             std::pair{kQwen4ToolCallOpen, &ids.call_open},
                             std::pair{kQwen4ToolCallClose, &ids.call_close}}) {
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
    return Qwen4Parser(tokenizer, ids, std::move(options));
}

Qwen4Parser::Part Qwen4Parser::part() const {
    switch (place_) {
    case Place::Reasoning:
        return Part::Reasoning;
    case Place::Answer:
        return Part::Answer;
    case Place::Call:
    case Place::AfterCall:
        return Part::Other;
    }
    return Part::Other;
}

void Qwen4Parser::add(Step& step, std::string text) {
    if (part() != Part::Answer || options_.stop_sequences.empty()) {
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
        done_ = true;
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

void Qwen4Parser::put(Step& step, std::string text) {
    step.part = part();
    switch (place_) {
    case Place::Reasoning:
        reasoning_ += text;
        break;
    case Place::Answer:
        answer_ += text;
        break;
    case Place::Call:
        call_text_ += text;
        break;
    case Place::AfterCall:
        break; // the reference drops text after a call
    }
    step.text += text;
}

void Qwen4Parser::flush(Step& step) {
    if (!held_.empty()) {
        put(step, std::exchange(held_, {}));
    }
}

bool Qwen4Parser::end_part(Step& step) {
    add(step, decoder_.finish());
    if (done_) {
        return false;
    }
    flush(step);
    return true;
}

void Qwen4Parser::end_call(Step& step) {
    auto call = parse_qwen4_tool_call(call_text_);
    call_text_.clear();
    if (!call) {
        malformed_ = true;
        return;
    }
    tool_calls_.push_back(*call);
    step.tool_calls.push_back(std::move(*call));
}

Result<Qwen4Parser::Step> Qwen4Parser::push(std::int32_t token) {
    Step step;
    step.part = part();
    if (done_) {
        return fail(ErrorCode::InvalidArgument, "token {} after the end of the turn", token);
    }
    // generation_config.json stops at both tokens. The reference knows only <|im_end|>, but a
    // turn that ends with <|endoftext|> has no more text either.
    if (token == ids_.im_end || token == ids_.end_of_text) {
        if (!end_part(step)) {
            return step; // a stop sequence
        }
        if (place_ == Place::Call) {
            call_text_.clear();
            malformed_ = true; // the call has no </tool_call>
        }
        done_ = true;
        ended_ = token == ids_.im_end;
        step.done = true;
        return step;
    }
    if (place_ == Place::Reasoning && token == ids_.think_close) {
        end_part(step); // the reasoning has no stop sequences
        place_ = Place::Answer;
        return step;
    }
    if ((place_ == Place::Answer || place_ == Place::AfterCall) && token == ids_.call_open) {
        if (!end_part(step)) {
            return step;
        }
        place_ = Place::Call;
        call_text_.clear();
        return step;
    }
    if (place_ == Place::Call && token == ids_.call_close) {
        end_part(step);
        end_call(step);
        place_ = Place::AfterCall;
        return step;
    }
    auto text = decoder_.push(token);
    if (!text) {
        return forward_error(text);
    }
    add(step, std::move(*text));
    return step;
}

Qwen4Parser::Step Qwen4Parser::finish() {
    Step step;
    step.part = part();
    if (done_) {
        return step;
    }
    if (end_part(step) && place_ == Place::Call) {
        call_text_.clear();
        malformed_ = true; // the output stopped inside the call
    }
    return step;
}

std::vector<std::int32_t> Qwen4Parser::closing_tokens() const {
    if (ended_) {
        return {};
    }
    switch (place_) {
    case Place::Reasoning:
        return {ids_.think_close, ids_.im_end};
    case Place::Call:
        return {ids_.call_close, ids_.im_end};
    case Place::Answer:
    case Place::AfterCall:
        return {ids_.im_end};
    }
    return {ids_.im_end};
}

} // namespace macinfer::tokenizer
