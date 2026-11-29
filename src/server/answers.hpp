// The server's own answers, and the tokens of a request's prompt (design doc: Architecture;
// `macinfer serve`).
//
// A client sends each answer of this server back in the next request, as reasoning, text and
// tool calls. Rendered again, the answer can have other tokens than the model wrote: the
// tokenizer can split the same text another way, and the format writes a tool call's
// arguments again from their JSON. Then the prompt stops matching the model's state at that
// answer, and the server reads everything after it again. So AnswerMemory keeps the model's
// own tokens of recent answers, and prompt_tokens() puts them back where the client's copy
// of the answer goes. It uses them only when the client's copy says the same as the answer:
// the same reasoning, text and calls.
#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "server/anthropic.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"

namespace macinfer::server {

// The content of an assistant turn as one string: its reasoning, text, and each call's name
// and arguments as Python's JSON. Two turns that say the same give the same string.
std::string canonical_answer(const tokenizer::ChatMessage& turn);

// The tokens of the server's last answers. Safe to use from several threads.
class AnswerMemory {
public:
    struct Answer {
        bool thinking = false;          // the mode that the model wrote the answer in
        std::vector<std::int32_t> body; // the turn's body, as render_deepseek_v4_turns() cuts it
    };

    explicit AnswerMemory(std::size_t capacity = 64) : capacity_(capacity) {}

    void remember(std::string id, std::string canonical, Answer answer);
    // The answer with this message id whose content is `canonical`, or else any answer whose
    // content is `canonical`.
    std::optional<Answer> find(std::string_view id, std::string_view canonical) const;
    std::size_t size() const;

private:
    struct Entry {
        std::string id;
        std::string canonical;
        Answer answer;
    };
    mutable std::mutex mutex_;
    std::size_t capacity_;
    std::deque<Entry> entries_; // the newest last
};

struct PromptTokens {
    std::vector<std::int32_t> tokens;
    std::size_t spliced = 0; // answers whose own tokens went in
    // The tokens before the first user turn: the system prompt and the tools. A client sends
    // them the same in each request, so the engine keeps a checkpoint there.
    std::size_t base = 0;
};

// The tokens of the request's prompt: render_deepseek_v4_turns(), the remembered tokens of the
// server's own answers in place of their bodies, and encode_prompt() for the rest.
Result<PromptTokens> prompt_tokens(const MessagesRequest& request,
                                   const tokenizer::BpeTokenizer& tokenizer,
                                   const AnswerMemory& answers);

} // namespace macinfer::server
