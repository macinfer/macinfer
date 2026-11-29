// The server's own answers, and the tokens of a request's prompt, for Inkling-2-Mini (design
// doc: Architecture; `macinfer serve`, milestone 10).
//
// A client sends each answer of this server back in the next request, as reasoning, text and
// tool calls. Rendered again, the answer can have other tokens than the model wrote: the
// tokenizer can split the same text another way, and the template writes a call's arguments
// again from their JSON, with sorted keys. Then the prompt stops matching the model's state at
// that answer, and the server reads everything after it again. So AnswerMemory keeps the
// model's own tokens of recent answers, and prompt_tokens() puts them back where the client's
// copy of the answer goes. It uses them only when the client's copy says the same as the
// answer: the same reasoning, text and calls.
//
// Inkling's prompt has no generation prompt, so the model writes its whole turn: from its
// first <|message_model|> to the end token. The effort is a system message of its own, so an
// answer's tokens fit the request at any effort. This is a copy of server/answers.hpp, the
// DeepSeek-V4 version, so that the two models stay apart.
#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "server/inkling2/request.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"

namespace macinfer::server::inkling2 {

// The content of an assistant turn as one string: its reasoning, text, and each call's name
// and arguments as Python's JSON. Two turns that say the same give the same string.
std::string canonical_answer(const tokenizer::ChatMessage& turn);

// The tokens of the server's last answers. Safe to use from several threads.
class AnswerMemory {
public:
    explicit AnswerMemory(std::size_t capacity = 64) : capacity_(capacity) {}

    // `body` is the model's whole turn, as render_inkling2_turns() cuts it.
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

struct PromptTokens {
    std::vector<std::int32_t> tokens;
    std::size_t spliced = 0; // answers whose own tokens went in
    // The tokens before the first message that is not a system message: the tools, the
    // system prompt and the effort. A client sends them the same in each request, so the
    // engine keeps a checkpoint there.
    std::size_t base = 0;
};

// The tokens of the request's prompt: render_inkling2_turns(), the remembered tokens of the
// server's own answers in place of their bodies, and encode_inkling2_prompt() for the rest.
Result<PromptTokens> prompt_tokens(const MessagesRequest& request,
                                   const tokenizer::BpeTokenizer& tokenizer,
                                   const AnswerMemory& answers);

} // namespace macinfer::server::inkling2
