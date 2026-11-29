// Reads what DeepSeek-V4 writes, one token at a time (design doc: Repository layout,
// tokenizer/). deepseek_chat.hpp writes the prompt; this file reads the answer.
//
// In thinking mode the prompt ends with <think>, and the model writes:
//     The user asks for the capital of France.</think>Paris.<｜end▁of▁sentence｜>
// The text before </think> is the reasoning, and the text after it is the answer. In chat
// mode the prompt ends with </think>, so all the text is the answer. <｜end▁of▁sentence｜>
// ends the turn. Both </think> and <｜end▁of▁sentence｜> are single tokens.
//
// A stream decoder holds back a character that the model splits over two tokens, so that it
// prints whole (stream_decoder.hpp). At </think> the decoder gives its held-back bytes to the
// reasoning, so no byte moves into the answer.
//
// Tool calls, when DeepseekParseOptions::tool_calls is on: the answer can end with a DSML
// block (deepseek_chat.hpp shows its form). It
// starts with the text "\n\n<", then the token ｜DSML｜, then "tool_calls". The parser holds
// back the end of the answer while it can still be the start of that block, so the block's
// first characters never reach the answer. It keeps the block's text, and at the end token it
// reads the calls with the rules of parse_tool_calls() in encoding_dsv4.py. A block that
// breaks those rules, or that the output stops inside, becomes answer text, as the model
// wrote it.
//
// Stop sequences: a client can name texts that end the answer. The parser holds back the end
// of the answer while it can be the start of one, and ends the turn before the first full
// one. They apply to the answer only, as Anthropic's API does, not to the reasoning.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/error.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace macinfer::tokenizer {

struct DeepseekParseOptions {
    // Read a DSML block as tool calls. Off, its text stays in the answer, as `macinfer chat`
    // needs: its history must hold the answer as the model wrote it.
    bool tool_calls = false;
    std::vector<std::string> stop_sequences{};
};

class DeepseekParser {
public:
    // ToolCalls: the parser keeps the text of a DSML block and shows none of it.
    enum class Part { Reasoning, Answer, ToolCalls };

    // With thinking, the output starts with the reasoning. The tokenizer must have </think>,
    // <｜end▁of▁sentence｜> and ｜DSML｜. An empty stop sequence is an error.
    static Result<DeepseekParser> create(const BpeTokenizer& tokenizer, bool thinking,
                                         DeepseekParseOptions options = {});

    struct Step {
        Part part = Part::Answer;         // the part that `text` belongs to
        std::string text;                 // can be empty, for example for </think>
        bool done = false;                // the turn ended: the end token, or a stop sequence
        std::vector<ToolCall> tool_calls; // at the end token, the calls of a valid block
        std::string stop_sequence;        // the stop sequence that ended the turn, if any
    };
    // A token after the end of the turn is an error.
    Result<Step> push(std::int32_t token);
    // The output stops early, at a token limit or by the caller: the text that is still held
    // back, in the current part. A DSML block that is not complete becomes answer text.
    Step finish();

    Part part() const { return part_; }
    bool done() const { return done_; }
    // True when the output closed its reasoning with </think>. Always true in chat mode.
    bool reasoning_closed() const { return part_ != Part::Reasoning; }
    const std::string& reasoning() const { return reasoning_; }
    // The answer text that push() and finish() gave out so far.
    const std::string& answer() const { return answer_; }
    const std::vector<ToolCall>& tool_calls() const { return tool_calls_; }
    // True when the output had a DSML block that broke the rules. Its text went to the answer.
    bool malformed_tool_calls() const { return malformed_; }

private:
    DeepseekParser(const BpeTokenizer& tokenizer, std::int32_t think_end, std::int32_t eos,
                   std::int32_t dsml, bool thinking, DeepseekParseOptions options);
    void add(Step& step, std::string text);
    // Adds decoded answer text: it gives out what can no longer start the block or a stop
    // sequence, and keeps the rest.
    void add_answer(Step& step, std::string_view text);
    // Gives out all answer text that is held back.
    void flush_answer(Step& step);
    // The end token or finish() inside a DSML block.
    void end_block(Step& step, bool complete);

    std::int32_t think_end_;
    std::int32_t eos_;
    std::int32_t dsml_;
    StreamDecoder decoder_;
    DeepseekParseOptions options_;
    Part part_;
    bool done_ = false;
    bool malformed_ = false;
    std::string reasoning_;
    std::string answer_;
    std::string held_;  // answer text that can still start the block or a stop sequence
    std::string block_; // the DSML block's text from its "\n\n<" on
    std::vector<ToolCall> tool_calls_;
};

// Reads the DSML block of a completion, from "\n\n<｜DSML｜tool_calls" to
// "</｜DSML｜tool_calls>", with the rules of parse_tool_calls() in encoding_dsv4.py. Each
// call's arguments are a JSON object as decode_dsml_to_arguments() writes it: a string="true"
// value as a JSON string, any other value as the model wrote it. Fails for a block that breaks
// the rules, for text after the block, and for arguments that are not valid JSON.
Result<std::vector<ToolCall>> parse_dsml_tool_calls(std::string_view block);

} // namespace macinfer::tokenizer
