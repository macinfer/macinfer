// Streaming output parser for Gemma 4 (design doc: Repository layout, tokenizer/; ADR-099).
//
// Parses what Gemma 4 generates after <|turn>model\n:
//   - Optional thinking channel: <|channel>thought\n...<channel|>
//   - Optional tool calls: <|tool_call>call:name{key:<|"|>val<|"|>,...}<tool_call|>
//   - Answer text until <turn|> or <eos> (or a client stop sequence).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/error.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace macinfer::tokenizer {

struct Gemma4ParseOptions {
    std::vector<std::string> stop_sequences{};
    // True when the prompt ended inside <|channel>thought\n (e.g. after a tool response in
    // thinking mode).
    bool start_in_thinking = false;
};

class Gemma4Parser {
public:
    enum class Part { Reasoning, Answer, ToolCall };
    enum class Place { Answer, InChannelHeader, InThinking, InToolCall, Done };

    static Result<Gemma4Parser> create(const BpeTokenizer& tokenizer,
                                       Gemma4ParseOptions options = {});

    struct Step {
        Part part = Part::Answer;
        std::string text;
        bool done = false;
        std::vector<ToolCall> tool_calls;
        std::string stop_sequence;
    };

    Result<Step> push(std::int32_t token);
    Step finish();

    Place place() const { return place_; }
    bool done() const { return place_ == Place::Done; }
    const std::string& reasoning() const { return reasoning_; }
    const std::string& answer() const { return answer_; }
    const std::vector<ToolCall>& tool_calls() const { return tool_calls_; }
    bool malformed_tool_calls() const { return malformed_; }
    // Tokens that close an open thinking channel when a turn stopped early.
    std::vector<std::int32_t> closing_tokens() const;
    bool is_turn_end(std::int32_t token) const {
        return token == ids_.end_turn || token == ids_.eos || token == ids_.start_tool_response;
    }

private:
    struct Ids {
        std::int32_t eos = 0;
        std::int32_t end_turn = 0;
        std::int32_t start_channel = 0;
        std::int32_t end_channel = 0;
        std::int32_t start_tool_call = 0;
        std::int32_t end_tool_call = 0;
        std::int32_t start_tool_response = 0;
        std::int32_t escape = 0;
    };

    Gemma4Parser(const BpeTokenizer& tokenizer, Ids ids, Gemma4ParseOptions options)
        : ids_(ids), options_(std::move(options)), decoder_(tokenizer, /*skip_special=*/true),
          place_(options_.start_in_thinking ? Place::InThinking : Place::Answer) {}

    void add_answer(Step& step, std::string text);
    void flush_answer(Step& step);
    void end_tool_call(Step& step);

    Ids ids_;
    Gemma4ParseOptions options_;
    StreamDecoder decoder_;
    Place place_ = Place::Answer;
    std::string header_;
    std::string call_text_;
    std::string reasoning_;
    std::string answer_;
    std::string held_;
    std::vector<ToolCall> tool_calls_;
    bool malformed_ = false;
};

} // namespace macinfer::tokenizer
