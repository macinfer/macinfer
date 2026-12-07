// Reads GLM-5.3-Flash output one token at a time (tokenizer/glm5_next_parser.hpp; design doc:
// Repository layout, tokenizer/).
#include "tokenizer/glm5_next_parser.hpp"

#include <algorithm>
#include <cctype>
#include <nlohmann/json.hpp>

#include "tokenizer/glm5_next_chat.hpp"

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

// Length of the longest suffix of `text` that is a non-empty strict prefix of `needle`.
std::size_t suffix_prefix_overlap(std::string_view text, std::string_view needle) {
    const std::size_t max_len = std::min(text.size(), needle.size() - 1);
    for (std::size_t len = max_len; len > 0; --len) {
        if (text.ends_with(needle.substr(0, len))) {
            return len;
        }
    }
    return 0;
}

// True when a JSON schema types its value as a string: "type" is "string", or a list of
// "string" and "null".
bool is_string_schema(const Json& schema) {
    const auto type = schema.is_object() ? schema.find("type") : schema.end();
    if (!schema.is_object() || type == schema.end()) {
        return false;
    }
    if (type->is_string()) {
        return type->get_ref<const std::string&>() == "string";
    }
    if (!type->is_array()) {
        return false;
    }
    bool has_string = false;
    for (const Json& entry : *type) {
        if (!entry.is_string()) {
            return false;
        }
        const std::string& name = entry.get_ref<const std::string&>();
        if (name == "string") {
            has_string = true;
        } else if (name != "null") {
            return false;
        }
    }
    return has_string;
}

} // namespace

Glm5NextStringArguments glm5_next_string_arguments(std::span<const std::string> tools) {
    Glm5NextStringArguments out;
    for (const std::string& raw : tools) {
        const Json tool = Json::parse(raw, nullptr, false);
        if (!tool.is_object()) {
            continue;
        }
        const auto wrapped = tool.find("function");
        const Json& function = wrapped != tool.end() && wrapped->is_object() ? *wrapped : tool;
        const auto name = function.find("name");
        const auto parameters = function.find("parameters");
        if (name == function.end() || !name->is_string() || parameters == function.end() ||
            !parameters->is_object()) {
            continue;
        }
        const auto properties = parameters->find("properties");
        if (properties == parameters->end() || !properties->is_object()) {
            continue;
        }
        std::set<std::string, std::less<>> strings;
        for (const auto& [key, schema] : properties->items()) {
            if (is_string_schema(schema)) {
                strings.insert(key);
            }
        }
        if (!strings.empty()) {
            out[name->get<std::string>()] = std::move(strings);
        }
    }
    return out;
}

std::optional<ToolCall> parse_glm5_next_tool_call(std::string_view text,
                                                  const Glm5NextStringArguments& string_arguments) {
    const std::string_view trimmed = trim(text);
    if (trimmed.empty()) {
        return std::nullopt;
    }
    constexpr std::string_view kKeyOpen = "<arg_key>";
    constexpr std::string_view kKeyClose = "</arg_key>";
    constexpr std::string_view kValOpen = "<arg_value>";
    constexpr std::string_view kValClose = "</arg_value>";

    const std::size_t first_key = trimmed.find(kKeyOpen);
    const std::string_view name = trim(trimmed.substr(0, first_key));
    if (name.empty()) {
        return std::nullopt;
    }
    const auto strings = string_arguments.find(name);
    Json args = Json::object();
    std::size_t pos = first_key;
    while (pos != std::string_view::npos && pos < trimmed.size()) {
        if (!trimmed.substr(pos).starts_with(kKeyOpen)) {
            if (trim(trimmed.substr(pos)).empty()) {
                break;
            }
            return std::nullopt;
        }
        pos += kKeyOpen.size();
        const std::size_t key_end = trimmed.find(kKeyClose, pos);
        if (key_end == std::string_view::npos) {
            return std::nullopt;
        }
        const std::string key(trim(trimmed.substr(pos, key_end - pos)));
        if (key.empty()) {
            return std::nullopt;
        }
        pos = key_end + kKeyClose.size();
        const std::size_t val_start = trimmed.find(kValOpen, pos);
        if (val_start == std::string_view::npos ||
            !trim(trimmed.substr(pos, val_start - pos)).empty()) {
            return std::nullopt;
        }
        pos = val_start + kValOpen.size();
        const std::size_t val_end = trimmed.find(kValClose, pos);
        if (val_end == std::string_view::npos) {
            return std::nullopt;
        }
        const std::string_view raw_val = trimmed.substr(pos, val_end - pos);
        // The template writes a string value without quotes, so "42", "true" or a JSON document
        // in a string argument must stay text.
        const bool is_string = strings != string_arguments.end() && strings->second.contains(key);
        const Json parsed = is_string ? Json() : Json::parse(raw_val, nullptr, false);
        if (!is_string && !parsed.is_discarded()) {
            args[key] = parsed;
        } else {
            args[key] = std::string(raw_val);
        }
        pos = val_end + kValClose.size();
        while (pos < trimmed.size() &&
               std::isspace(static_cast<unsigned char>(trimmed[pos])) != 0) {
            ++pos;
        }
    }
    return ToolCall{
        .id = {},
        .name = std::string(name),
        .arguments = args.dump(),
    };
}

Result<Glm5NextParser> Glm5NextParser::create(const BpeTokenizer& tokenizer,
                                              Glm5NextParseOptions options) {
    for (const std::string& seq : options.stop_sequences) {
        if (seq.empty()) {
            return fail(ErrorCode::InvalidArgument, "stop sequence must not be empty");
        }
    }
    const auto eot = tokenizer.token_id(kGlm5NextEndOfText);
    if (!eot) {
        return fail(ErrorCode::NotFound, "GLM-5.3-Flash tokenizer has no {}", kGlm5NextEndOfText);
    }
    StopIds stops;
    stops.end_of_text = *eot;
    if (auto u = tokenizer.token_id(kGlm5NextUser)) {
        stops.user = *u;
    }
    if (auto obs = tokenizer.token_id(kGlm5NextObservation)) {
        stops.observation = *obs;
    }
    return Glm5NextParser(tokenizer, stops, std::move(options));
}

Glm5NextParser::Part Glm5NextParser::part() const {
    if (place_ == Place::Reasoning) {
        return Part::Reasoning;
    }
    if (place_ == Place::Answer) {
        return Part::Answer;
    }
    return Part::Other;
}

bool Glm5NextParser::is_stop_id(std::int32_t token) const {
    return token == stops_.end_of_text || (stops_.user >= 0 && token == stops_.user) ||
           (stops_.observation >= 0 && token == stops_.observation);
}

void Glm5NextParser::emit_answer(Step& step, std::string_view text) {
    if (text.empty()) {
        return;
    }
    if (options_.stop_sequences.empty()) {
        answer_ += text;
        step.part = Part::Answer;
        step.text += text;
        return;
    }
    stop_held_ += text;
    std::size_t best_pos = std::string::npos;
    std::string best_seq;
    for (const std::string& seq : options_.stop_sequences) {
        const std::size_t at = stop_held_.find(seq);
        if (at != std::string::npos &&
            (at < best_pos || (at == best_pos && seq.size() > best_seq.size()))) {
            best_pos = at;
            best_seq = seq;
        }
    }
    if (best_pos != std::string::npos) {
        const std::string_view keep(stop_held_.data(), best_pos);
        answer_ += keep;
        step.part = Part::Answer;
        step.text += keep;
        step.done = true;
        step.stop_sequence = std::move(best_seq);
        stop_held_.clear();
        done_ = true;
        return;
    }
    std::size_t hold = 0;
    for (const std::string& seq : options_.stop_sequences) {
        hold = std::max(hold, suffix_prefix_overlap(stop_held_, seq));
    }
    const std::size_t ready = stop_held_.size() - hold;
    if (ready > 0) {
        const std::string_view emit(stop_held_.data(), ready);
        answer_ += emit;
        step.part = Part::Answer;
        step.text += emit;
        stop_held_.erase(0, ready);
    }
}

void Glm5NextParser::flush_stop_hold(Step& step) {
    if (!stop_held_.empty()) {
        answer_ += stop_held_;
        step.part = Part::Answer;
        step.text += stop_held_;
        stop_held_.clear();
    }
}

void Glm5NextParser::finish_call(Step& step) {
    auto parsed = parse_glm5_next_tool_call(call_text_, options_.string_arguments);
    call_text_.clear();
    if (parsed) {
        tool_calls_.push_back(*parsed);
        step.tool_calls.push_back(std::move(*parsed));
    } else {
        malformed_ = true;
    }
    place_ = Place::AfterCall;
}

void Glm5NextParser::process_buffer(Step& step, bool eof) {
    while (!pending_.empty() && !done_) {
        if (place_ == Place::Reasoning) {
            const std::size_t at = pending_.find(kGlm5NextThinkClose);
            if (at != std::string::npos) {
                const std::string_view before(pending_.data(), at);
                if (!before.empty()) {
                    reasoning_ += before;
                    step.part = Part::Reasoning;
                    step.text += before;
                }
                pending_.erase(0, at + kGlm5NextThinkClose.size());
                place_ = Place::Answer;
                continue;
            }
            const std::size_t hold = eof ? 0 : suffix_prefix_overlap(pending_, kGlm5NextThinkClose);
            const std::size_t ready = pending_.size() - hold;
            if (ready > 0) {
                const std::string_view chunk(pending_.data(), ready);
                reasoning_ += chunk;
                step.part = Part::Reasoning;
                step.text += chunk;
                pending_.erase(0, ready);
            }
            break;
        }
        if (place_ == Place::Answer) {
            const std::size_t at = pending_.find(kGlm5NextToolCallOpen);
            if (at != std::string::npos) {
                const std::string_view before(pending_.data(), at);
                emit_answer(step, before);
                if (done_) {
                    pending_.clear();
                    return;
                }
                flush_stop_hold(step);
                pending_.erase(0, at + kGlm5NextToolCallOpen.size());
                place_ = Place::Call;
                step.call_started = true;
                continue;
            }
            const std::size_t hold =
                eof ? 0 : suffix_prefix_overlap(pending_, kGlm5NextToolCallOpen);
            const std::size_t ready = pending_.size() - hold;
            if (ready > 0) {
                const std::string_view chunk(pending_.data(), ready);
                emit_answer(step, chunk);
                pending_.erase(0, ready);
            }
            if (eof && !done_) {
                flush_stop_hold(step);
            }
            break;
        }
        if (place_ == Place::Call) {
            const std::size_t at = pending_.find(kGlm5NextToolCallClose);
            if (at != std::string::npos) {
                call_text_.append(pending_.data(), at);
                pending_.erase(0, at + kGlm5NextToolCallClose.size());
                finish_call(step);
                continue;
            }
            const std::size_t hold =
                eof ? 0 : suffix_prefix_overlap(pending_, kGlm5NextToolCallClose);
            const std::size_t ready = pending_.size() - hold;
            if (ready > 0) {
                call_text_.append(pending_.data(), ready);
                pending_.erase(0, ready);
            }
            if (eof) {
                malformed_ = true;
            }
            break;
        }
        // Place::AfterCall
        const std::size_t at = pending_.find(kGlm5NextToolCallOpen);
        if (at != std::string::npos) {
            pending_.erase(0, at + kGlm5NextToolCallOpen.size());
            place_ = Place::Call;
            step.call_started = true;
            continue;
        }
        const std::size_t hold = eof ? 0 : suffix_prefix_overlap(pending_, kGlm5NextToolCallOpen);
        pending_.erase(0, pending_.size() - hold);
        break;
    }
    if (eof && place_ == Place::Answer && !done_) {
        flush_stop_hold(step);
    }
}

Result<Glm5NextParser::Step> Glm5NextParser::push(std::int32_t token) {
    if (done_) {
        return fail(ErrorCode::InvalidArgument, "token pushed after GLM-5.3-Flash turn ended");
    }
    Step step;
    step.part = part();
    if (is_stop_id(token)) {
        pending_ += decoder_.finish();
        process_buffer(step, /*eof=*/true);
        step.done = true;
        done_ = true;
        return step;
    }
    auto piece = decoder_.push(token);
    if (!piece) {
        return forward_error(piece);
    }
    if (!piece->empty()) {
        pending_ += *piece;
        process_buffer(step, /*eof=*/false);
    }
    return step;
}

Glm5NextParser::Step Glm5NextParser::finish() {
    Step step;
    step.part = part();
    if (done_) {
        return step;
    }
    pending_ += decoder_.finish();
    process_buffer(step, /*eof=*/true);
    done_ = true;
    return step;
}

std::vector<std::int32_t> Glm5NextParser::closing_tokens(const BpeTokenizer& tokenizer) const {
    std::string suffix;
    if (place_ == Place::Reasoning) {
        suffix += kGlm5NextThinkClose;
    } else if (place_ == Place::Call) {
        suffix += kGlm5NextToolCallClose;
    }
    if (suffix.empty()) {
        return {};
    }
    auto encoded = tokenizer.encode(suffix, true);
    return encoded ? std::move(*encoded) : std::vector<std::int32_t>{};
}

} // namespace macinfer::tokenizer
