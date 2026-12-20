// Reads Mistral 5 (Tekken v15) output one token at a time (design doc: Repository layout,
// tokenizer/).
//
// The generation prompt ends at "[/INST]" or "[/TOOL_RESULTS]". The model writes optional
// "[THINK]{reasoning}[/THINK]", answer text, and zero or more "[TOOL_CALLS]{name}[ARGS]{json}"
// blocks, ending on "</s>" (or defensively "[INST]" / "[TOOL_RESULTS]" or a client stop sequence).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "core/error.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace macinfer::tokenizer {

struct Mistral5ParseOptions {
    std::vector<std::string> stop_sequences{};
};

class Mistral5Parser {
public:
    enum class Part { Reasoning, Answer, Other };
    enum class Place { Start, Reasoning, Answer, CallName, CallArgs };

    static Result<Mistral5Parser> create(const BpeTokenizer& tokenizer,
                                         Mistral5ParseOptions options = {});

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
    std::int32_t think_open_id() const { return ids_.think_open; }
    const std::string& reasoning() const { return reasoning_; }
    const std::string& answer() const { return answer_; }
    const std::vector<ToolCall>& tool_calls() const { return tool_calls_; }
    bool malformed_tool_calls() const { return malformed_; }

    // Closing tokens if the turn stopped early before EOS (e.g. "[/THINK]" if still inside
    // reasoning).
    std::vector<std::int32_t> closing_tokens(const BpeTokenizer& tokenizer) const;

private:
    struct ControlIds {
        std::int32_t eos = -1;
        std::int32_t inst_open = -1;
        std::int32_t tool_results_open = -1;
        std::int32_t think_open = -1;
        std::int32_t think_close = -1;
        std::int32_t tool_calls = -1;
        std::int32_t args = -1;
    };

    Mistral5Parser(const BpeTokenizer& tokenizer, ControlIds ids, Mistral5ParseOptions options)
        : ids_(ids), options_(std::move(options)), decoder_(tokenizer, /*skip_special=*/true) {}

    bool is_stop_id(std::int32_t token) const;
    void emit_answer(Step& step, std::string_view text);
    void flush_stop_hold(Step& step);
    void finish_call(Step& step);

    ControlIds ids_;
    Mistral5ParseOptions options_;
    StreamDecoder decoder_;
    Place place_ = Place::Start;
    bool done_ = false;
    std::string stop_held_; // answer text held back for client stop_sequences
    std::string reasoning_;
    std::string answer_;
    std::string call_name_;
    std::string call_args_;
    std::vector<ToolCall> tool_calls_;
    bool malformed_ = false;
};

} // namespace macinfer::tokenizer
