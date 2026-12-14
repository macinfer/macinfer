// Generated tokens to printable text, one token at a time (design doc: Repository layout,
// tokenizer/; milestone 3, generation).
//
// A byte-level tokenizer can cut a character in the middle. "é" is the two bytes C3 A9, and
// the model can produce them in two tokens. Printing C3 alone shows a broken character, and
// the terminal does not repair it when A9 arrives. So Utf8Stream holds back an unfinished
// character until its last byte arrives.
//
// Some bytes can never become a valid character: a continuation byte with no lead byte, an
// overlong form such as C0 80, an encoded surrogate, a code point above U+10FFFF. Each of
// these becomes U+FFFD, the replacement character. One U+FFFD replaces each "maximal
// subpart": the longest start of a valid sequence before the bad byte (Unicode Standard,
// section 3.9, "U+FFFD Substitution of Maximal Subparts"). Python's
// bytes.decode("utf-8", errors="replace") follows the same rule, and the tests compare the
// two. Because the rule only looks forward, the streamed text is always equal to the text
// that one decode of all the bytes gives.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "core/error.hpp"
#include "tokenizer/bpe.hpp"

namespace macinfer::tokenizer {

class Utf8Stream {
public:
    // Adds bytes and returns the text that is now complete. The result is valid UTF-8.
    std::string push(std::string_view bytes);

    // The end of the stream: an unfinished character becomes U+FFFD.
    std::string finish();

    // Bytes held back, at most 3.
    std::size_t pending() const { return pending_.size(); }

private:
    std::string pending_;
};

// Valid UTF-8 for any bytes, with the same U+FFFD rule as Utf8Stream.
std::string to_valid_utf8(std::string_view bytes);

class StreamDecoder {
public:
    // With skip_special, special tokens such as <|end|> give no text.
    explicit StreamDecoder(const BpeTokenizer& tokenizer, bool skip_special = false)
        : tokenizer_(&tokenizer), skip_special_(skip_special) {}

    // The text that this token completes. It can be empty, when the token ends inside a
    // character.
    Result<std::string> push(std::int32_t id);
    std::string finish() { return stream_.finish(); }

private:
    const BpeTokenizer* tokenizer_;
    bool skip_special_;
    bool started_ = false;
    Utf8Stream stream_;
};

} // namespace macinfer::tokenizer
