// Multi-turn conversation for Mistral 5 NemoChonk (design doc: Repository layout, generate/).
// Keeps the GPU runner's GDP state and Sparse MQA cache between turns so each turn feeds only
// its new tokens.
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
#include "tokenizer/mistral5_chat.hpp"

namespace macinfer::generate {

struct Mistral5ConversationOptions {
    std::string system;
    std::string reasoning_effort = "high"; // low, high, or max
    bool thinking = true;
    GenerateOptions generate;
    std::int64_t max_context = 0; // 0: no limit
};

struct Mistral5Turn {
    std::vector<std::int32_t> fed;
    GenerateResult generation;
    int max_new_tokens = 0;
    std::string reasoning;
    std::string answer;
    std::vector<tokenizer::ToolCall> tool_calls;
};

class Mistral5Conversation {
public:
    static Result<Mistral5Conversation> create(const tokenizer::BpeTokenizer& tokenizer,
                                               ModelStep model, std::function<void()> reset_model,
                                               Mistral5ConversationOptions options);

    Result<Mistral5Turn> say(std::string_view text, const SessionOutput& output,
                             const std::function<bool()>& stop = {});

    void reset();

    std::size_t context_tokens() const { return context_.size(); }
    const std::vector<std::int32_t>& context() const { return context_; }
    const std::vector<tokenizer::ChatMessage>& messages() const { return messages_; }

private:
    Mistral5Conversation(const tokenizer::BpeTokenizer& tokenizer, ModelStep model,
                         std::function<void()> reset_model, Mistral5ConversationOptions options,
                         std::int32_t eos_id)
        : tokenizer_(&tokenizer), model_(std::move(model)), reset_model_(std::move(reset_model)),
          options_(std::move(options)), eos_id_(eos_id) {}

    Result<std::vector<tokenizer::Mistral5Piece>>
    render(std::span<const tokenizer::ChatMessage> messages, bool generation_prompt) const;

    const tokenizer::BpeTokenizer* tokenizer_;
    ModelStep model_;
    std::function<void()> reset_model_;
    Mistral5ConversationOptions options_;
    std::int32_t eos_id_ = -1;
    std::vector<tokenizer::ChatMessage> messages_;
    std::vector<std::int32_t> context_;
    std::size_t fed_ = 0;
    bool broken_ = false;
};

} // namespace macinfer::generate
