// A chat of many turns with DeepSeek-V4 that keeps the model's state between turns: the
// text path of `macinfer chat` (design doc: Benchmark against other engines, "Metrics").
//
// The runner keeps its caches from one call to the next, and each call goes on at the next
// position. So a turn feeds the model only its new tokens, not the whole conversation again.
// That works because the chat format only grows at its end:
//   - In chat mode, a past assistant turn reads "<｜Assistant｜></think>{answer}" and its end
//     token, exactly as the model wrote it.
//   - In thinking mode, the conversation keeps the reasoning of every turn (drop_thinking off
//     in deepseek_chat.hpp). With DeepSeek's default, the reasoning of the earlier turns
//     vanishes from the prompt, and each turn reads the conversation again.
//
// A turn renders the conversation before and after the new user message, and the new text
// is the difference. It starts with <｜User｜>, an added token, so the tokens of the new text
// are the same as at the end of the whole prompt. The model's own tokens stay as it wrote
// them: the tokenizer can split the same text another way.
//
// The last token of a turn, <｜end▁of▁sentence｜>, comes out of the sampler and has not been
// read by the model yet. The next turn feeds it first. When a turn stops early, at the token
// limit or by the caller, the conversation adds </think> if the reasoning is still open and
// <｜end▁of▁sentence｜>, so that it stays in the form that the chat format writes.
#pragma once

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

namespace macinfer::generate {

struct ConversationOptions {
    std::string system; // the system prompt; empty for none
    bool thinking = false;
    std::string reasoning_effort = "low"; // thinking mode: low, high or max
    GenerateOptions generate;             // its stop tokens must hold <｜end▁of▁sentence｜>
};

struct TurnResult {
    std::vector<std::int32_t> fed; // the tokens that the model read before it wrote
    GenerateResult generation;
    std::string reasoning;
    std::string answer;
};

class Conversation {
public:
    // reset_model starts the model's sequence again at position 0.
    static Result<Conversation> create(const tokenizer::BpeTokenizer& tokenizer, ModelStep model,
                                       std::function<void()> reset_model,
                                       ConversationOptions options);

    // One turn: the user's text in, the reasoning and the answer streamed to `output`. When
    // `stop` returns true, the answer ends after the current token. After an error, only
    // reset() makes the conversation usable again, because the model's state is unknown.
    Result<TurnResult> say(std::string_view text, const SessionOutput& output,
                           const std::function<bool()>& stop = {});

    // Forgets every turn and starts the model again.
    void reset();

    // The tokens of the conversation so far: those that the model read and those that it
    // still has to read at the start of the next turn.
    std::size_t context_tokens() const { return context_.size(); }
    const std::vector<std::int32_t>& context() const { return context_; }
    const std::vector<tokenizer::ChatMessage>& messages() const { return messages_; }

private:
    Conversation(const tokenizer::BpeTokenizer& tokenizer, ModelStep model,
                 std::function<void()> reset_model, ConversationOptions options,
                 std::int32_t think_end, std::int32_t eos)
        : tokenizer_(&tokenizer), model_(std::move(model)), reset_model_(std::move(reset_model)),
          options_(std::move(options)), think_end_(think_end), eos_(eos) {}
    Result<std::string> render(std::span<const tokenizer::ChatMessage> messages) const;

    const tokenizer::BpeTokenizer* tokenizer_;
    ModelStep model_;
    std::function<void()> reset_model_;
    ConversationOptions options_;
    std::int32_t think_end_;
    std::int32_t eos_;
    std::vector<tokenizer::ChatMessage> messages_;
    std::vector<std::int32_t> context_;
    std::size_t fed_ = 0; // context_[0, fed_) is what the model read
    bool broken_ = false;
};

} // namespace macinfer::generate
