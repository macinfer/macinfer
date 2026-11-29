#include "tokenizer/deepseek_parser.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <optional>

#include "tokenizer/deepseek_chat.hpp"
#include "tokenizer/python_json.hpp"

namespace macinfer::tokenizer {
namespace {

// The text before the ｜DSML｜ token that starts a block of tool calls.
constexpr std::string_view kBlockLead = "\n\n<";
// The marks of parse_tool_calls() in encoding_dsv4.py.
constexpr std::string_view kBlockStart = "\n\n<｜DSML｜tool_calls";
constexpr std::string_view kBlockEnd = "</｜DSML｜tool_calls>";
constexpr std::string_view kInvoke = "<｜DSML｜invoke";
constexpr std::string_view kInvokeEnd = "</｜DSML｜invoke";
constexpr std::string_view kParameter = "<｜DSML｜parameter";
constexpr std::string_view kParameterEnd = "/｜DSML｜parameter";

// _read_until_stop() of encoding_dsv4.py: the text from `at` to the first of the stops, and
// the stop that ended it. Without a stop, the text runs to the end and `stop` is empty.
struct Read {
    std::size_t next = 0;
    std::string_view content;
    std::string_view stop;
};
Read read_until(std::string_view text, std::size_t at,
                std::initializer_list<std::string_view> stops) {
    std::size_t first = std::string_view::npos;
    std::string_view found;
    for (const std::string_view stop : stops) {
        const std::size_t pos = text.find(stop, at);
        if (pos < first) {
            first = pos;
            found = stop;
        }
    }
    if (first == std::string_view::npos) {
        return {text.size(), text.substr(at), {}};
    }
    return {first + found.size(), text.substr(at, first - at), found};
}

// Python's re `$` also matches before one newline at the very end.
std::string_view without_final_newline(std::string_view text) {
    return text.ends_with('\n') ? text.substr(0, text.size() - 1) : text;
}

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

// The regex ^\s*name="(.*?)">\n$ of parse_tool_calls(), with re.DOTALL.
std::optional<std::string_view> invoke_name(std::string_view content) {
    while (!content.empty() && is_space(content.front())) {
        content.remove_prefix(1);
    }
    constexpr std::string_view kOpen = "name=\"";
    constexpr std::string_view kClose = "\">\n";
    if (!content.starts_with(kOpen)) {
        return std::nullopt;
    }
    content.remove_prefix(kOpen.size());
    // The lazy group takes the shortest name, so a content that ends with "\">\n\n" ends the
    // name before its last newline, where `$` matches.
    for (const std::string_view end : {content, without_final_newline(content)}) {
        if (end.size() >= kClose.size() && end.ends_with(kClose)) {
            return end.substr(0, end.size() - kClose.size());
        }
    }
    return std::nullopt;
}

// The regex ^ name="(.*?)" string="(true|false)">(.*?)<$ of parse_tool_calls(), with
// re.DOTALL: the name, the string flag and the value of one parameter.
struct Parameter {
    std::string_view name;
    bool string = false;
    std::string_view value;
};
std::optional<Parameter> parameter(std::string_view content) {
    constexpr std::string_view kOpen = " name=\"";
    constexpr std::string_view kTrue = "\" string=\"true\">";
    constexpr std::string_view kFalse = "\" string=\"false\">";
    if (!content.starts_with(kOpen)) {
        return std::nullopt;
    }
    content.remove_prefix(kOpen.size());
    // The value runs to a "<" that ends the content, or that comes before its last newline.
    std::string_view body = content.ends_with('<') ? content : without_final_newline(content);
    if (!body.ends_with('<')) {
        return std::nullopt;
    }
    body.remove_suffix(1);
    // The lazy name group stops at the first flag.
    const std::size_t at_true = body.find(kTrue);
    const std::size_t at_false = body.find(kFalse);
    if (at_true == std::string_view::npos && at_false == std::string_view::npos) {
        return std::nullopt;
    }
    const bool string = at_true < at_false;
    const std::size_t at = string ? at_true : at_false;
    const std::size_t flag = string ? kTrue.size() : kFalse.size();
    return Parameter{body.substr(0, at), string, body.substr(at + flag)};
}

// The longest end of `text` that is the start of `watched`, at most `longest` characters.
std::size_t open_start(std::string_view text, std::string_view watched, std::size_t longest) {
    for (std::size_t length = std::min(text.size(), longest); length > 0; --length) {
        if (text.ends_with(watched.substr(0, length))) {
            return length;
        }
    }
    return 0;
}

} // namespace

Result<std::vector<ToolCall>> parse_dsml_tool_calls(std::string_view block) {
    if (!block.starts_with(kBlockStart)) {
        return fail(ErrorCode::Format, "a DSML block starts with \\n\\n<｜DSML｜tool_calls");
    }
    std::vector<ToolCall> calls;
    std::size_t at = kBlockStart.size();
    bool closed = false;
    while (at < block.size()) {
        Read read = read_until(block, at, {kInvoke, kBlockEnd});
        if (read.content != ">\n") {
            return fail(ErrorCode::Format, "tool calls: expected \">\\n\" before an invoke");
        }
        at = read.next;
        if (read.stop == kBlockEnd) {
            closed = true;
            break;
        }
        if (read.stop.empty()) {
            return fail(ErrorCode::Format, "tool calls: the block does not end");
        }
        read = read_until(block, at, {kParameter, kInvokeEnd});
        at = read.next;
        const auto name = invoke_name(read.content);
        if (!name) {
            return fail(ErrorCode::Format, "tool calls: the name of an invoke");
        }
        // decode_dsml_to_arguments(): the arguments as JSON text, in the model's order.
        std::string arguments = "{";
        std::vector<std::string_view> seen;
        while (read.stop == kParameter) {
            read = read_until(block, at, {kParameterEnd});
            at = read.next;
            const auto p = parameter(read.content);
            if (!p) {
                return fail(ErrorCode::Format, "tool calls: a parameter of {}", *name);
            }
            if (std::ranges::contains(seen, p->name)) {
                return fail(ErrorCode::Format, "tool calls: {} has the parameter {} twice", *name,
                            p->name);
            }
            seen.push_back(p->name);
            if (arguments.size() > 1) {
                arguments += ", ";
            }
            arguments += python_json(std::string(p->name));
            arguments += ": ";
            arguments += p->string ? python_json(std::string(p->value)) : std::string(p->value);
            read = read_until(block, at, {kParameter, kInvokeEnd});
            at = read.next;
            if (read.content != ">\n") {
                return fail(ErrorCode::Format, "tool calls: expected \">\\n\" after a parameter");
            }
        }
        arguments += "}";
        // A non-string value is the model's own JSON. The client needs a JSON object.
        const auto parsed = nlohmann::ordered_json::parse(arguments, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) {
            return fail(ErrorCode::Format, "tool calls: the arguments of {} are not JSON", *name);
        }
        calls.push_back({"", std::string(*name), std::move(arguments)});
    }
    if (!closed) {
        return fail(ErrorCode::Format, "tool calls: the block does not end");
    }
    if (at != block.size()) {
        return fail(ErrorCode::Format, "tool calls: text after the block");
    }
    return calls;
}

Result<DeepseekParser> DeepseekParser::create(const BpeTokenizer& tokenizer, bool thinking,
                                              DeepseekParseOptions options) {
    const auto think_end = tokenizer.token_id(kDeepseekThinkEnd);
    const auto eos = tokenizer.token_id(kDeepseekEos);
    if (!think_end || !eos) {
        return fail(ErrorCode::InvalidArgument,
                    "the tokenizer has no {} or {} token: it is not DeepSeek-V4's",
                    kDeepseekThinkEnd, kDeepseekEos);
    }
    // ｜DSML｜ is one token only in DeepSeek-V4's own tokenizer. Without tool calls the
    // parser does not need it, and -1 matches no token.
    std::int32_t dsml = -1;
    if (options.tool_calls) {
        const auto ids = tokenizer.encode(kDeepseekDsml, /*allow_special=*/true);
        if (!ids || ids->size() != 1) {
            return fail(ErrorCode::InvalidArgument,
                        "the tokenizer has no {} token: it cannot read tool calls", kDeepseekDsml);
        }
        dsml = ids->front();
    }
    for (const std::string& stop : options.stop_sequences) {
        if (stop.empty()) {
            return fail(ErrorCode::InvalidArgument, "a stop sequence must not be empty");
        }
    }
    return DeepseekParser(tokenizer, *think_end, *eos, dsml, thinking, std::move(options));
}

DeepseekParser::DeepseekParser(const BpeTokenizer& tokenizer, std::int32_t think_end,
                               std::int32_t eos, std::int32_t dsml, bool thinking,
                               DeepseekParseOptions options)
    : think_end_(think_end), eos_(eos), dsml_(dsml), decoder_(tokenizer, /*skip_special=*/true),
      options_(std::move(options)), part_(thinking ? Part::Reasoning : Part::Answer) {}

void DeepseekParser::add(Step& step, std::string text) {
    step.part = part_;
    (part_ == Part::Reasoning ? reasoning_ : answer_) += text;
    step.text += text;
}

void DeepseekParser::add_answer(Step& step, std::string_view text) {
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
        add(step, held_.substr(0, first));
        held_.clear();
        done_ = true;
        step.done = true;
        step.stop_sequence = *which;
        return;
    }
    // Keep the end that can still grow into the start of a block or a stop sequence.
    // All of "\n\n<" stays: only the next token says whether ｜DSML｜ follows. A full stop
    // sequence ended the turn above, so only a shorter start of one stays.
    std::size_t keep = options_.tool_calls ? open_start(held_, kBlockLead, kBlockLead.size()) : 0;
    for (const std::string& stop : options_.stop_sequences) {
        keep = std::max(keep, open_start(held_, stop, stop.size() - 1));
    }
    const std::size_t ready = held_.size() - keep;
    if (ready > 0) {
        add(step, held_.substr(0, ready));
        held_.erase(0, ready);
    }
}

void DeepseekParser::flush_answer(Step& step) {
    if (!held_.empty()) {
        add(step, std::exchange(held_, {}));
    }
}

void DeepseekParser::end_block(Step& step, bool complete) {
    if (complete) {
        if (auto calls = parse_dsml_tool_calls(block_); calls) {
            tool_calls_ = std::move(*calls);
            step.part = Part::ToolCalls;
            step.tool_calls = tool_calls_;
            block_.clear();
            return;
        }
    }
    // Not a valid block: the model's text goes to the answer as it wrote it.
    malformed_ = true;
    part_ = Part::Answer;
    add(step, std::exchange(block_, {}));
}

Result<DeepseekParser::Step> DeepseekParser::push(std::int32_t token) {
    if (done_) {
        return fail(ErrorCode::InvalidArgument, "a token after the end of the turn");
    }
    Step step;
    step.part = part_;
    if (token == eos_) {
        std::string rest = decoder_.finish();
        if (part_ == Part::ToolCalls) {
            block_ += rest;
            end_block(step, true);
        } else if (part_ == Part::Answer) {
            add_answer(step, rest);
            if (!done_) {
                flush_answer(step);
            }
        } else {
            add(step, std::move(rest));
        }
        done_ = true;
        step.done = true;
        return step;
    }
    if (token == think_end_ && part_ == Part::Reasoning) {
        // The reasoning ends here. Its held-back bytes belong to it, not to the answer.
        add(step, decoder_.finish());
        part_ = Part::Answer;
        return step;
    }
    if (part_ == Part::ToolCalls) {
        auto text = decoder_.push(token);
        if (!text) {
            return forward_error(text);
        }
        block_ += *text;
        return step;
    }
    if (token == dsml_ && part_ == Part::Answer && options_.tool_calls) {
        add_answer(step, decoder_.finish());
        if (done_) {
            return step; // a stop sequence ended the turn first
        }
        if (held_.ends_with(kBlockLead)) {
            // The block starts: its "\n\n<" leaves the answer, and the rest goes out.
            held_.resize(held_.size() - kBlockLead.size());
            flush_answer(step);
            block_ = std::string(kBlockLead) + std::string(kDeepseekDsml);
            part_ = Part::ToolCalls;
            return step;
        }
        // ｜DSML｜ inside the answer, not at the start of a block: plain text.
        add_answer(step, kDeepseekDsml);
        return step;
    }
    auto text = decoder_.push(token);
    if (!text) {
        return forward_error(text);
    }
    if (part_ == Part::Answer) {
        add_answer(step, *text);
    } else {
        add(step, std::move(*text));
    }
    return step;
}

DeepseekParser::Step DeepseekParser::finish() {
    Step step;
    step.part = part_;
    if (done_) {
        return step;
    }
    std::string rest = decoder_.finish();
    if (part_ == Part::ToolCalls) {
        block_ += rest;
        end_block(step, /*complete=*/false);
    } else if (part_ == Part::Answer) {
        add_answer(step, rest);
        if (!done_) {
            flush_answer(step);
        }
    } else {
        add(step, std::move(rest));
    }
    return step;
}

} // namespace macinfer::tokenizer
