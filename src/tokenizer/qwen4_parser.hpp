// Reads what Qwen 4 writes, one token at a time (design doc: Repository layout, tokenizer/;
// milestone 11). qwen4_chat.hpp writes the prompt, and this file reads the answer.
//
// The generation prompt ends with "<think>", so the model starts with its reasoning. It closes
// the reasoning with </think>, then writes the answer, then its tool calls, and ends the turn
// with <|im_end|>:
//     The user greets me.</think>Hi!<|im_end|>
// With the effort "off" the prompt already closes the think block, so the output starts with
// the answer. A port of parse_assistant_response_ids in the release's encoding_qwen4.py.
//
// Tool calls. A call is XML-like text between the control tokens <tool_call> and
// </tool_call>:
//     <tool_call>
//     <function=get_weather>
//     <parameter=city>
//     Torino
//     </parameter>
//     </function>
//     </tool_call>
// Its text streams as the part Other, and at </tool_call> the parser reads it. A parameter's
// value is JSON when it parses as JSON, and the text itself when not: "3" is the number 3,
// "Torino" is the string "Torino". A call that does not have this form, or that the output
// stops inside, is malformed: it gives no call, and malformed_tool_calls() says so. As in the
// reference, the answer is only the text before the first call. Text after it goes to Other.
//
// Control tokens split the output into its parts. Inside a part, a control token is text: a
// <tool_call> inside the reasoning stays the characters "<tool_call>", as the reference
// decodes it. A stream decoder holds back a character that the model splits over two tokens,
// so that it prints whole (stream_decoder.hpp). At the end of a part the decoder gives its
// held-back bytes to that part, so no byte moves into the next one.
//
// Stop sequences: a client of `macinfer serve` can name texts that end the answer. While the
// end of the answer can be the start of one, the parser holds it back. The turn ends before
// the first full stop sequence. They apply to the answer only, as in Anthropic's API.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/error.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace macinfer::tokenizer {

struct Qwen4ParseOptions {
    // The prompt ends inside a think block, as the generation prompt writes it for every
    // effort but "off". False: the output starts with the answer.
    bool starts_in_reasoning = true;
    std::vector<std::string> stop_sequences{};
};

class Qwen4Parser {
public:
    enum class Part { Reasoning, Answer, Other };
    // Where the output stands: in the reasoning, in the answer, inside a call, or after a call.
    enum class Place { Reasoning, Answer, Call, AfterCall };

    // The tokenizer must have the format's control tokens (qwen4_chat.hpp). An empty stop
    // sequence is an error.
    static Result<Qwen4Parser> create(const BpeTokenizer& tokenizer,
                                      Qwen4ParseOptions options = {});

    struct Step {
        Part part = Part::Answer; // the part that `text` belongs to
        std::string text;         // can be empty, for example for a control token
        bool done = false;        // the turn ended: <|im_end|>, <|endoftext|> or a stop sequence
        // At a call's </tool_call>: the call, with its arguments as a JSON object in the order
        // that the model wrote them. The id stays empty: the server gives the ids.
        std::vector<ToolCall> tool_calls;
        std::string stop_sequence; // the stop sequence that ended the turn, if any
    };

    // A token after the end of the turn is an error.
    Result<Step> push(std::int32_t token);
    // The output stops early, at a token limit or by the caller: the bytes that are still
    // held back, in the current part.
    Step finish();

    Place place() const { return place_; }
    bool done() const { return done_; }
    const std::string& reasoning() const { return reasoning_; }
    const std::string& answer() const { return answer_; }
    const std::vector<ToolCall>& tool_calls() const { return tool_calls_; }
    bool malformed_tool_calls() const { return malformed_; }

    // The tokens that close a turn which did not end with <|im_end|>, so that the
    // conversation keeps the form of the template: </think> in the reasoning, </tool_call>
    // inside a call, then <|im_end|>. Empty after <|im_end|>.
    std::vector<std::int32_t> closing_tokens() const;

private:
    struct Ids {
        std::int32_t im_end = 0;
        std::int32_t end_of_text = 0;
        std::int32_t think_close = 0;
        std::int32_t call_open = 0;
        std::int32_t call_close = 0;
    };
    Qwen4Parser(const BpeTokenizer& tokenizer, Ids ids, Qwen4ParseOptions options)
        : ids_(ids), options_(std::move(options)), decoder_(tokenizer, /*skip_special=*/false),
          place_(options_.starts_in_reasoning ? Place::Reasoning : Place::Answer) {}
    Part part() const;
    // Adds text to the current part. Answer text goes through the stop sequences first.
    void add(Step& step, std::string text);
    void put(Step& step, std::string text);
    // Gives the answer text that add() holds back.
    void flush(Step& step);
    // Ends the current part: the decoder's held-back bytes, then the held-back answer.
    // False when a stop sequence ended the turn on the way.
    bool end_part(Step& step);
    // Reads the text of the call that ends. Adds a valid call to the step, or marks it
    // malformed.
    void end_call(Step& step);

    Ids ids_;
    Qwen4ParseOptions options_;
    StreamDecoder decoder_;
    Place place_;
    bool done_ = false;
    bool ended_ = false; // the turn ended with <|im_end|>
    std::string reasoning_;
    std::string answer_;
    std::string call_text_; // the text of the current call so far
    std::vector<ToolCall> tool_calls_;
    bool malformed_ = false;
    std::string held_; // answer text that can still start a stop sequence
};

// The call between <tool_call> and </tool_call>, as the reference's regular expressions read
// it, or nothing when the text does not have the form of a call. Its arguments are a JSON
// object.
std::optional<ToolCall> parse_qwen4_tool_call(std::string_view text);

} // namespace macinfer::tokenizer
