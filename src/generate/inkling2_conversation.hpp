// A chat of many turns with Inkling-2-Mini that keeps the model's state between turns: the
// text path of `macinfer chat` and `macinfer generate` for Inkling (milestone 10).
//
// The runner keeps its caches from one call to the next, and each call goes on at the next
// position. So a turn feeds the model only its new tokens, not the whole conversation again.
// That works because the chat format only grows at its end (inkling2_chat.hpp). A past
// assistant turn is the messages that the model wrote and the end token. The system message
// with the effort stays where the first turn put it.
//
// A turn renders the conversation before and after the new user message, in pieces. The new
// pieces are the difference, and encode_inkling2_prompt() makes their tokens, so a pasted
// added token stays text. The model's own tokens stay as it wrote them: the tokenizer can
// split the same text another way.
//
// The end token <|content_model_end_sampling|> comes out of the sampler and has not been read
// by the model yet. The next turn feeds it first. A turn can stop early, at the token limit
// or by the caller. Then the conversation adds the tokens that close it in the template's
// form (Inkling2Parser::closing_tokens).
//
// With max_context, a turn writes no more tokens than the positions that are left. A turn
// that has no room left fails before the model reads anything, so the conversation stays
// usable after /reset or with a shorter message.
//
// `macinfer generate` runs a conversation of one turn. DeepSeek-V4 has its own conversation
// in conversation.hpp. Inkling keeps a copy of its own, so that the two models stay apart.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "generate/generate.hpp"
#include "generate/session.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/inkling2_chat.hpp"

namespace macinfer::generate {

struct Inkling2ConversationOptions {
    std::string system;                    // the system prompt; empty for none
    std::string reasoning_effort = "high"; // a name or a number (inkling2_chat.hpp)
    GenerateOptions generate; // its stop tokens must hold <|content_model_end_sampling|>
    // The positions of the model's caches, or 0 for no limit. A turn then writes at most the
    // positions that are left, so a long answer stops at the token limit. Without the cut,
    // the runner fails when its caches are full, and the turn is lost.
    std::int64_t max_context = 0;
};

struct Inkling2Turn {
    std::vector<std::int32_t> fed; // the tokens that the model read before it wrote
    GenerateResult generation;
    int max_new_tokens = 0; // the limit of this turn: generate.max_new_tokens or the room left
    std::string reasoning;
    std::string answer;
};

class Inkling2Conversation {
public:
    // reset_model starts the model's sequence again at position 0.
    static Result<Inkling2Conversation> create(const tokenizer::BpeTokenizer& tokenizer,
                                               ModelStep model, std::function<void()> reset_model,
                                               Inkling2ConversationOptions options);

    // One turn: the user's text in, the reasoning and the answer streamed to `output`. Other
    // messages, such as a tool call, go to output.other. When `stop` returns true, the answer
    // ends after the current token. After an error, only reset() makes the conversation usable
    // again, because the model's state is unknown.
    Result<Inkling2Turn> say(std::string_view text, const SessionOutput& output,
                             const std::function<bool()>& stop = {});

    // Forgets every turn and starts the model again.
    void reset();

    // The tokens of the conversation so far: those that the model read and those that it
    // still has to read at the start of the next turn.
    std::size_t context_tokens() const { return context_.size(); }
    const std::vector<std::int32_t>& context() const { return context_; }
    const std::vector<tokenizer::ChatMessage>& messages() const { return messages_; }

private:
    Inkling2Conversation(const tokenizer::BpeTokenizer& tokenizer, ModelStep model,
                         std::function<void()> reset_model, Inkling2ConversationOptions options)
        : tokenizer_(&tokenizer), model_(std::move(model)), reset_model_(std::move(reset_model)),
          options_(std::move(options)) {}

    Result<std::vector<tokenizer::Inkling2Piece>>
    render(std::span<const tokenizer::ChatMessage> messages) const;

    const tokenizer::BpeTokenizer* tokenizer_;
    ModelStep model_;
    std::function<void()> reset_model_;
    Inkling2ConversationOptions options_;
    std::vector<tokenizer::ChatMessage> messages_;
    std::vector<std::int32_t> context_;
    std::size_t fed_ = 0; // context_[0, fed_) is what the model read
    bool broken_ = false;
};

} // namespace macinfer::generate
