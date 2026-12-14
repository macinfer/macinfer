// Multi-turn conversation for Gemma 4 (design doc: Repository layout, generate/; ADR-100).
// Keeps the GPU runner's sliding and global KV caches between turns so each turn feeds only its
// new tokens.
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

namespace macinfer::generate {

struct Gemma4ConversationOptions {
    std::string system;
    bool thinking = false;
    GenerateOptions generate;
    std::int64_t max_context = 0; // 0: no limit
};

struct Gemma4Turn {
    std::vector<std::int32_t> fed;
    GenerateResult generation;
    int max_new_tokens = 0;
    std::string reasoning;
    std::string answer;
    std::vector<tokenizer::ToolCall> tool_calls;
};

class Gemma4Conversation {
public:
    static Result<Gemma4Conversation> create(const tokenizer::BpeTokenizer& tokenizer,
                                             ModelStep model, std::function<void()> reset_model,
                                             Gemma4ConversationOptions options);

    Result<Gemma4Turn> say(std::string_view text, const SessionOutput& output,
                           const std::function<bool()>& stop = {});

    void reset();

    std::size_t context_tokens() const { return context_.size(); }
    const std::vector<std::int32_t>& context() const { return context_; }
    const std::vector<tokenizer::ChatMessage>& messages() const { return messages_; }

private:
    Gemma4Conversation(const tokenizer::BpeTokenizer& tokenizer, ModelStep model,
                       std::function<void()> reset_model, Gemma4ConversationOptions options)
        : tokenizer_(&tokenizer), model_(std::move(model)), reset_model_(std::move(reset_model)),
          options_(std::move(options)) {}

    const tokenizer::BpeTokenizer* tokenizer_;
    ModelStep model_;
    std::function<void()> reset_model_;
    Gemma4ConversationOptions options_;
    std::vector<tokenizer::ChatMessage> messages_;
    std::vector<std::int32_t> context_;
    std::size_t fed_ = 0;
    bool broken_ = false;
};

} // namespace macinfer::generate
