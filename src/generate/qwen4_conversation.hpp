// A chat of many turns with Qwen 4 that keeps the model's state between turns: the text path
// of `macinfer chat` and `macinfer generate` for Qwen 4 (milestone 11).
//
// The runner keeps its caches and its DeltaNet states from one call to the next, and each call
// goes on at the next position. So a turn feeds the model only its new tokens, not the whole
// conversation again. That matters more for Qwen 4 than for the other models: the DeltaNet
// layers keep a running state instead of a cache, so the model cannot go back to an earlier
// position, only start again at 0.
//
// It works because the chat format only grows at its end (qwen4_chat.hpp). The system turn
// with the effort stays where the first turn put it. A turn renders the conversation before
// and after the new user message, in segments. The new segments are the difference, and
// encode_qwen4_prompt() makes their tokens, so pasted control text stays text.
//
// The model's own tokens stay as it wrote them. The template strips the space around an
// assistant turn's reasoning and answer when it renders the turn again, but the model has
// already read the turn as it wrote it, and its state cannot change.
//
// <|im_end|> comes out of the sampler and has not been read by the model yet. The next turn
// feeds it first, then the "\n" that the template writes after it. A turn can stop early, at
// the token limit or by the caller. Then the conversation adds the tokens that close it in the
// template's form (Qwen4Parser::closing_tokens). A turn that ends with <|endoftext|>, the
// other stop token of generation_config.json, gets <|im_end|> in its place.
//
// With max_context, a turn writes no more tokens than the positions that are left. A turn
// that has no room left fails before the model reads anything, so the conversation stays
// usable after /reset or with a shorter message.
//
// `macinfer generate` runs a conversation of one turn. Inkling-2-Mini and DeepSeek-V4 have
// conversations of their own: Qwen 4 keeps a copy of its own, so that the models stay apart.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "generate/generate.hpp"
#include "generate/session.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/qwen4_chat.hpp"

namespace macinfer::generate {

struct Qwen4ConversationOptions {
    std::string system;                    // the system prompt; empty for none
    std::string reasoning_effort = "high"; // xhigh, high, low or off (qwen4_chat.hpp)
    GenerateOptions generate;              // its stop tokens must hold <|im_end|>
    // The positions of the model's caches, or 0 for no limit. A turn then writes at most the
    // positions that are left, so a long answer stops at the token limit. Without the cut,
    // the runner fails when its caches are full, and the turn is lost.
    std::int64_t max_context = 0;
};

struct Qwen4Turn {
    std::vector<std::int32_t> fed; // the tokens that the model read before it wrote
    GenerateResult generation;
    int max_new_tokens = 0; // the limit of this turn: generate.max_new_tokens or the room left
    std::string reasoning;
    std::string answer;
    std::vector<tokenizer::ToolCall> tool_calls;
};

class Qwen4Conversation {
public:
    // reset_model starts the model's sequence again at position 0.
    static Result<Qwen4Conversation> create(const tokenizer::BpeTokenizer& tokenizer,
                                            ModelStep model, std::function<void()> reset_model,
                                            Qwen4ConversationOptions options);

    // One turn: the user's text in, the reasoning and the answer streamed to `output`. The text
    // of a tool call goes to output.other. When `stop` returns true, the answer ends after the
    // current token. After an error, only reset() makes the conversation usable again, because
    // the model's state is unknown.
    Result<Qwen4Turn> say(std::string_view text, const SessionOutput& output,
                          const std::function<bool()>& stop = {});

    // Forgets every turn and starts the model again.
    void reset();

    // The tokens of the conversation so far: those that the model read and those that it
    // still has to read at the start of the next turn.
    std::size_t context_tokens() const { return context_.size(); }
    const std::vector<std::int32_t>& context() const { return context_; }
    const std::vector<tokenizer::ChatMessage>& messages() const { return messages_; }

private:
    Qwen4Conversation(const tokenizer::BpeTokenizer& tokenizer, ModelStep model,
                      std::function<void()> reset_model, Qwen4ConversationOptions options,
                      std::int32_t end_of_text, std::vector<std::int32_t> newline)
        : tokenizer_(&tokenizer), model_(std::move(model)), reset_model_(std::move(reset_model)),
          options_(std::move(options)), end_of_text_(end_of_text), newline_(std::move(newline)) {}

    Result<std::vector<tokenizer::Qwen4Piece>>
    render(std::span<const tokenizer::ChatMessage> messages, bool generation_prompt) const;

    const tokenizer::BpeTokenizer* tokenizer_;
    ModelStep model_;
    std::function<void()> reset_model_;
    Qwen4ConversationOptions options_;
    std::int32_t end_of_text_;          // <|endoftext|>
    std::vector<std::int32_t> newline_; // the "\n" after <|im_end|>
    std::vector<tokenizer::ChatMessage> messages_;
    std::vector<std::int32_t> context_;
    std::size_t fed_ = 0; // context_[0, fed_) is what the model read
    bool broken_ = false;
};

} // namespace macinfer::generate
