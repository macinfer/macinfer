// The server's own answers, which a client sends back in later requests (design doc:
// Architecture; `macinfer serve`).
//
// A client sends each answer of this server back in the next request, as reasoning, text and
// tool calls. Rendered again, the answer can have other tokens than the model wrote: the
// tokenizer can split the same text another way, and a format writes a call's arguments again
// from their JSON. Then the prompt stops matching the model's state at that answer, and the
// server reads everything after it again. So AnswerMemory keeps the model's own tokens of
// recent answers, and a format's prompt_tokens() puts them back where the client's copy of the
// answer goes (format.hpp). It uses them only when the client's copy says the same as the
// answer: the same reasoning, text and calls.
//
// Most OpenAI clients send an answer back without its reasoning (ADR-089). So the memory also
// keeps each answer's text and calls without the reasoning, and a hash of the prompt that the
// model answered. A format's prompt_tokens() makes the tokens from the first message to the
// last, so it knows the hash of the tokens before each answer, and find_after() finds the
// answer that the model wrote right there. A copy of server/inkling2/answers.hpp without the
// prompt, which each format renders.
#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer/chat_format.hpp"

namespace macinfer::server::shared {

// The content of an assistant turn as one string: its reasoning, text, and each call's name
// and arguments as Python's JSON. Two turns that say the same give the same string.
std::string canonical_answer(const tokenizer::ChatMessage& turn);
// The same without the reasoning: what an OpenAI client keeps of an answer (ADR-089).
std::string visible_answer(const tokenizer::ChatMessage& turn);

// A hash of prompt tokens (64-bit FNV-1a), to tell whether a remembered answer was written
// after the same prompt. Feed the tokens in pieces: the hash of a whole equals the hash of its
// pieces in a row.
class TokenHash {
public:
    void add(std::span<const std::int32_t> tokens);
    std::uint64_t value() const { return value_; }

private:
    std::uint64_t value_ = 0xcbf29ce484222325ULL;
};

// The tokens of the server's last answers. Safe to use from several threads.
class AnswerMemory {
public:
    explicit AnswerMemory(std::size_t capacity = 64) : capacity_(capacity) {}

    // `body` holds the answer's tokens as the format's output parser gives them
    // (OutputParser::answer_body). `visible` is visible_answer() of the turn, and `prompt` the
    // hash of the prompt that the model answered. Both serve find_after().
    void remember(std::string id, std::string canonical, std::vector<std::int32_t> body,
                  std::string visible = {}, std::uint64_t prompt = 0);
    // The body of the answer with this message id whose content is `canonical`, or else of
    // any answer whose content is `canonical`.
    std::optional<std::vector<std::int32_t>> find(std::string_view id,
                                                  std::string_view canonical) const;
    // The body of the answer whose content without reasoning is `visible`, written after a
    // prompt with the hash `prompt`. The prompt pins the place: the model wrote that answer
    // right there.
    std::optional<std::vector<std::int32_t>> find_after(std::string_view visible,
                                                        std::uint64_t prompt) const;
    std::size_t size() const;

private:
    struct Entry {
        std::string id;
        std::string canonical;
        std::vector<std::int32_t> body;
        std::string visible;
        std::uint64_t prompt = 0;
    };
    mutable std::mutex mutex_;
    std::size_t capacity_;
    std::deque<Entry> entries_; // the newest last
};

} // namespace macinfer::server::shared
