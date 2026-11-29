// Reads what Inkling-2-Mini writes, one token at a time (design doc: Repository layout,
// tokenizer/, milestone 10). inkling2_chat.hpp writes the prompt, and this file reads the
// answer.
//
// The model writes its turn as messages, each with a role token, a content token, the text
// and <|end_message|>, and then the end token:
//     <|message_model|><|content_thinking|>The user greets me.<|end_message|>
//     <|message_model|><|content_text|>Hi!<|end_message|><|content_model_end_sampling|>
// The content token picks the part: <|content_thinking|> is the reasoning, <|content_text|>
// the answer. Any other content token, for example a tool call, gives the part Other. Text
// between the role token and the content token, such as a tool's name, belongs to Other too.
// Text outside any message goes to the answer, so that no text is lost.
//
// Tool calls. A call is a message whose content token is <|content_invoke_tool_json|>:
//     <|message_model|>get_time<|content_invoke_tool_json|>{"name":"get_time","args":{}}
//     <|end_message|>
// Its text streams as Other, and at its <|end_message|> the parser reads the JSON. A call
// whose JSON is not an object with an object "args", or that the output stops inside, is
// malformed: it gives no call, and malformed_tool_calls() says so.
//
// A stream decoder holds back a character that the model splits over two tokens, so that it
// prints whole (stream_decoder.hpp). At <|end_message|> the decoder gives its held-back bytes
// to the message that ends, so no byte moves into the next part.
//
// Stop sequences: a client of `macinfer serve` can name texts that end the answer. While the
// end of an answer message can be the start of one, the parser holds it back. The turn ends
// before the first full stop sequence. They apply to the answer only, as in Anthropic's API.
// A stop sequence does not reach over the end of a message.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/error.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace macinfer::tokenizer {

struct Inkling2ParseOptions {
    std::vector<std::string> stop_sequences{};
};

class Inkling2Parser {
public:
    enum class Part { Reasoning, Answer, Other };
    // Where the output stands: before a message, between the role token and the content
    // token, inside a message's text, or after the end token.
    enum class Place { BetweenMessages, InHeader, InMessage, Done };

    // The tokenizer must have the format's added tokens (inkling2_chat.hpp). An empty stop
    // sequence is an error.
    static Result<Inkling2Parser> create(const BpeTokenizer& tokenizer,
                                         Inkling2ParseOptions options = {});

    struct Step {
        Part part = Part::Answer; // the part that `text` belongs to
        std::string text;         // can be empty, for example for a token of the format
        bool done = false;        // the turn ended: the end token, or a stop sequence
        // At a call's <|end_message|>: the call, with its arguments as JSON text in the order
        // that the model wrote them. The id stays empty: the server gives the ids.
        std::vector<ToolCall> tool_calls;
        std::string stop_sequence; // the stop sequence that ended the turn, if any
    };
    // A token after the end token is an error.
    Result<Step> push(std::int32_t token);
    // The output stops early, at a token limit or by the caller: the bytes that are still
    // held back, in the current part.
    Step finish();

    Place place() const { return place_; }
    bool done() const { return place_ == Place::Done; }
    const std::string& reasoning() const { return reasoning_; }
    const std::string& answer() const { return answer_; }
    const std::vector<ToolCall>& tool_calls() const { return tool_calls_; }
    bool malformed_tool_calls() const { return malformed_; }

    // The tokens that close a turn which stopped at `place`, so that the conversation keeps
    // the form that the template writes: <|content_text|> after a lone role token,
    // <|end_message|> inside a message, then the end token.
    std::vector<std::int32_t> closing_tokens() const;

private:
    struct Ids {
        std::int32_t model = 0;
        std::int32_t text = 0;
        std::int32_t thinking = 0;
        std::int32_t end_message = 0;
        std::int32_t end_turn = 0;
        std::int32_t tool_json = 0;
    };
    Inkling2Parser(const BpeTokenizer& tokenizer, Ids ids, Inkling2ParseOptions options)
        : tokenizer_(&tokenizer), ids_(ids), options_(std::move(options)),
          decoder_(tokenizer, /*skip_special=*/true) {}
    // Adds text to the current part. Answer text goes through the stop sequences first.
    void add(Step& step, std::string text);
    void put(Step& step, std::string text);
    // Gives the answer text that add() holds back. The answer message ends.
    void flush(Step& step);
    // Reads the text of the call that ends. Adds a valid call to the step, or marks it
    // malformed.
    void end_call(Step& step);

    const BpeTokenizer* tokenizer_;
    Ids ids_;
    Inkling2ParseOptions options_;
    StreamDecoder decoder_;
    Place place_ = Place::BetweenMessages;
    Part part_ = Part::Answer;
    std::string reasoning_;
    std::string answer_;
    std::string header_;    // the text between the role token and the content token
    bool in_call_ = false;  // inside the text of a call
    std::string call_text_; // the call's JSON so far
    std::vector<ToolCall> tool_calls_;
    bool malformed_ = false;
    std::string held_; // answer text that can still start a stop sequence
};

} // namespace macinfer::tokenizer
