// Multi-turn conversation for GLM-5.3-Flash (design doc: Repository layout, generate/; issue #26
// Stage 5). Keeps the GPU runner's KDA state and DSA cache between turns so each turn feeds only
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
#include "tokenizer/glm5_next_chat.hpp"

namespace macinfer::generate {

struct Glm5NextConversationOptions {
    std::string system;
    std::string reasoning_effort = "max"; // low, high, or max
    bool thinking = true;
    GenerateOptions generate;
    std::int64_t max_context = 0; // 0: no limit
};

struct Glm5NextTurn {
    std::vector<std::int32_t> fed;
    GenerateResult generation;
    int max_new_tokens = 0;
    std::string reasoning;
    std::string answer;
    std::vector<tokenizer::ToolCall> tool_calls;
};

class Glm5NextConversation {
public:
    static Result<Glm5NextConversation> create(const tokenizer::BpeTokenizer& tokenizer,
                                               ModelStep model, std::function<void()> reset_model,
                                               Glm5NextConversationOptions options);

    Result<Glm5NextTurn> say(std::string_view text, const SessionOutput& output,
                             const std::function<bool()>& stop = {});

    void reset();

    std::size_t context_tokens() const { return context_.size(); }
    const std::vector<std::int32_t>& context() const { return context_; }
    const std::vector<tokenizer::ChatMessage>& messages() const { return messages_; }

private:
    Glm5NextConversation(const tokenizer::BpeTokenizer& tokenizer, ModelStep model,
                         std::function<void()> reset_model, Glm5NextConversationOptions options)
        : tokenizer_(&tokenizer), model_(std::move(model)), reset_model_(std::move(reset_model)),
          options_(std::move(options)) {}

    Result<std::vector<tokenizer::Glm5NextPiece>>
    render(std::span<const tokenizer::ChatMessage> messages, bool generation_prompt) const;

    const tokenizer::BpeTokenizer* tokenizer_;
    ModelStep model_;
    std::function<void()> reset_model_;
    Glm5NextConversationOptions options_;
    std::vector<tokenizer::ChatMessage> messages_;
    std::vector<std::int32_t> context_;
    std::size_t fed_ = 0;
    bool broken_ = false;
};

} // namespace macinfer::generate
