// Reads GLM-5.3-Flash output one token at a time (design doc: Repository layout, tokenizer/;
// issue #26 Stage 5).
//
// The generation prompt ends with "<|assistant|><think>" (or "<think></think>" when thinking is
// off). The model writes reasoning, "</think>", answer text, and optional tool calls in the form:
//   <tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value>...</tool_call>
// The turn ends on <|endoftext|>, <|user|>, or <|observation|>, or on a client stop sequence.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace macinfer::tokenizer {

// For each tool name, the names of the arguments that the tool's JSON schema types as strings.
// The template writes a string value as it is and every other value as JSON, so only the schema
// tells "42" the string from 42 the number.
using Glm5NextStringArguments =
    std::map<std::string, std::set<std::string, std::less<>>, std::less<>>;

// Reads the string arguments of tool definitions. A definition is an OpenAI tool
// ({"type": "function", "function": {...}}) or a bare function with "parameters". An argument
// counts as a string when its "type" is "string", or a list of "string" and "null".
Glm5NextStringArguments glm5_next_string_arguments(std::span<const std::string> tools);

struct Glm5NextParseOptions {
    bool starts_in_reasoning = true;
    std::vector<std::string> stop_sequences{};
    // The string arguments of the request's tools. Empty: every value that parses as JSON
    // becomes that JSON value.
    Glm5NextStringArguments string_arguments{};
};

class Glm5NextParser {
public:
    enum class Part { Reasoning, Answer, Other };
    enum class Place { Reasoning, Answer, Call, AfterCall };

    static Result<Glm5NextParser> create(const BpeTokenizer& tokenizer,
                                         Glm5NextParseOptions options = {});

    struct Step {
        Part part = Part::Answer;
        std::string text;
        bool done = false;
        std::vector<ToolCall> tool_calls;
        std::string stop_sequence;
        bool call_started = false;
    };

    Result<Step> push(std::int32_t token);
    Step finish();

    Place place() const { return place_; }
    bool done() const { return done_; }
    const std::string& reasoning() const { return reasoning_; }
    const std::string& answer() const { return answer_; }
    const std::vector<ToolCall>& tool_calls() const { return tool_calls_; }
    bool malformed_tool_calls() const { return malformed_; }

    // Tokens to close a turn that stopped before a natural turn-end token (e.g. "</think>" if
    // still in reasoning, "</tool_call>" if inside a call).
    std::vector<std::int32_t> closing_tokens(const BpeTokenizer& tokenizer) const;

private:
    struct StopIds {
        std::int32_t end_of_text = -1;
        std::int32_t user = -1;
        std::int32_t observation = -1;
    };

    Glm5NextParser(const BpeTokenizer& tokenizer, StopIds stops, Glm5NextParseOptions options)
        : stops_(stops), options_(std::move(options)), decoder_(tokenizer, /*skip_special=*/false),
          place_(options_.starts_in_reasoning ? Place::Reasoning : Place::Answer) {}

    Part part() const;
    bool is_stop_id(std::int32_t token) const;
    void process_buffer(Step& step, bool eof);
    void emit_answer(Step& step, std::string_view text);
    void flush_stop_hold(Step& step);
    void finish_call(Step& step);

    StopIds stops_;
    Glm5NextParseOptions options_;
    StreamDecoder decoder_;
    Place place_;
    bool done_ = false;
    std::string pending_;   // text held back for tag detection
    std::string stop_held_; // answer text held back for client stop_sequences
    std::string reasoning_;
    std::string answer_;
    std::string call_text_;
    std::vector<ToolCall> tool_calls_;
    bool malformed_ = false;
};

// Parses the inside of <tool_call>...</tool_call>:
//   "{name}<arg_key>{k1}</arg_key><arg_value>{v1}</arg_value>..."
// A value of a string argument (string_arguments) stays the text as written. Another value
// becomes JSON when it parses as JSON, else it stays text. Returns std::nullopt if the body is
// malformed.
std::optional<ToolCall>
parse_glm5_next_tool_call(std::string_view text,
                          const Glm5NextStringArguments& string_arguments = {});

} // namespace macinfer::tokenizer
