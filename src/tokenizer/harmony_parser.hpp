// Reads what gpt-oss writes, in the harmony format, one token at a time (design doc:
// Repository layout, tokenizer/; milestone 3). chat_format.hpp writes the prompt; this file
// reads the answer.
//
// The prompt ends with "<|start|>assistant". The model then writes one or more messages:
//
//   <|channel|>analysis<|message|>The user asks for the capital ...<|end|>
//   <|start|>assistant<|channel|>final<|message|>Paris.<|return|>
//
// A tool call looks like this (one line in the real output):
//
//   <|channel|>commentary to=functions.get_weather
//   <|constrain|>json<|message|>{"city":"Paris"}<|call|>
//
// Each message has a header and content. The header names the role, the channel, an
// optional recipient after "to=" and an optional content type. The channels are:
//   analysis    the model's reasoning, not for the user
//   commentary  tool calls, and short notes to the user about them
//   final       the answer for the user
// <|end|> closes a message and the model goes on with a new <|start|>. <|return|> closes
// the last message of the turn, and <|call|> closes a tool call. After either one the
// model's turn is over.
//
// The parser can also read a whole rendered conversation, starting before its first
// <|start|>. The tests use that to read back the output of render_harmony().
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/error.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace macinfer::tokenizer {

// The header fields are set when <|message|> ends the header. Before that they are empty,
// except a role that create() received.
struct HarmonyMessage {
    enum class End { Open, End, Return, Call };

    std::string role;
    std::string channel;      // empty when the header has no <|channel|>
    std::string recipient;    // for example "functions.get_weather"; empty when none
    std::string content_type; // for example "json"; empty when none
    std::string content;
    End end = End::Open; // the token that closed the message, or Open
};

class HarmonyParser {
public:
    // With a role, the parser starts inside the header of a message whose "<|start|>role"
    // is already in the prompt: the usual case for generation. With no role, it starts
    // before a <|start|>.
    static Result<HarmonyParser> create(const BpeTokenizer& tokenizer,
                                        std::optional<std::string> role = "assistant");

    struct Step {
        std::string text;          // new content text of the current message, valid UTF-8
        bool message_done = false; // this token closed a message
        bool turn_done = false;    // <|return|> or <|call|>: the model's turn is over
    };

    // Reads one token. A token that breaks the format is an error, and the parser then
    // accepts no more tokens.
    Result<Step> push(std::int32_t id);

    // All messages so far. Only the last one can be open.
    const std::vector<HarmonyMessage>& messages() const { return messages_; }
    bool turn_done() const { return state_ == State::Done; }

private:
    enum class State { Header, Content, BetweenMessages, Done, Failed };

    struct SpecialIds {
        std::int32_t start, channel, constrain, message, end, return_, call;
    };

    HarmonyParser(const BpeTokenizer& tokenizer, SpecialIds ids)
        : tokenizer_(&tokenizer), ids_(ids), decoder_(tokenizer) {}

    void begin_message(std::string role);
    Status finish_header();
    Status fail_on(std::int32_t id, const char* where);

    const BpeTokenizer* tokenizer_;
    SpecialIds ids_;
    StreamDecoder decoder_;
    State state_ = State::BetweenMessages;
    std::vector<HarmonyMessage> messages_;
    // The header so far, as text. <|channel|> and <|constrain|> are kept in it as written,
    // and finish_header() splits the text at them.
    std::string header_;
};

} // namespace macinfer::tokenizer
