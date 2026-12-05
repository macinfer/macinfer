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
// answer: the same reasoning, text and calls. A copy of server/inkling2/answers.hpp without
// the prompt, which each format renders.
#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer/chat_format.hpp"

namespace macinfer::server::shared {

// The content of an assistant turn as one string: its reasoning, text, and each call's name
// and arguments as Python's JSON. Two turns that say the same give the same string.
std::string canonical_answer(const tokenizer::ChatMessage& turn);

// The tokens of the server's last answers. Safe to use from several threads.
class AnswerMemory {
public:
    explicit AnswerMemory(std::size_t capacity = 64) : capacity_(capacity) {}

    // `body` holds the answer's tokens as the format's output parser gives them
    // (OutputParser::answer_body).
    void remember(std::string id, std::string canonical, std::vector<std::int32_t> body);
    // The body of the answer with this message id whose content is `canonical`, or else of
    // any answer whose content is `canonical`.
    std::optional<std::vector<std::int32_t>> find(std::string_view id,
                                                  std::string_view canonical) const;
    std::size_t size() const;

private:
    struct Entry {
        std::string id;
        std::string canonical;
        std::vector<std::int32_t> body;
    };
    mutable std::mutex mutex_;
    std::size_t capacity_;
    std::deque<Entry> entries_; // the newest last
};

} // namespace macinfer::server::shared
