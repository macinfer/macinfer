// DeepSeek-V4-Flash from text to text, as `macinfer chat` runs it: the tokenizer, the chat
// format, the GPU runner with streamed experts, the output parser and the conversation that
// keeps the model's state between turns. Greedy answers to questions with one right answer
// must hold that answer, and a later turn must feed the model only its new tokens.
//
// It needs the repack in models/deepseek-v4-flash-0731/macinfer and engine.metallib; without
// them it is skipped. A debug build skips it too. The expert cache is 4 GB, as in the other
// real-weight tests of DeepSeek-V4, so that the wired memory stays far below the working set.
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "generate/conversation.hpp"
#include "generate/generation_config.hpp"
#include "model/deepseek_v4/runner.hpp"
#include "test_support.hpp"
#include "tokenizer/bpe.hpp"

namespace macinfer::generate {
namespace {

// The model, its tokenizer and its stop tokens, or the reason to skip.
struct Model {
    deepseek_v4::Runner runner;
    tokenizer::BpeTokenizer tokenizer;
    std::vector<std::int32_t> stop_tokens;
};

std::optional<Model> open_model(std::string& skip) {
    const auto dir = test::model_dir("deepseek-v4-flash-0731");
    const deepseek_v4::RunnerOptions options{.max_context = 1024,
                                             .expert_cache_bytes = std::uint64_t{4} << 30};
    const auto missing = deepseek_v4::missing_for_run(dir, options);
    if (!missing.empty()) {
        skip = "needs " + missing.front();
        return std::nullopt;
    }
    auto tokenizer = tokenizer::BpeTokenizer::load(dir / "tokenizer.json");
    auto config = load_generation_config(dir / "generation_config.json");
    if (!tokenizer || !config) {
        skip = "cannot read the tokenizer or the generation config";
        return std::nullopt;
    }
    auto runner = deepseek_v4::open_runner(dir, options);
    if (!runner) {
        skip = runner.error().describe();
        return std::nullopt;
    }
    return Model{std::move(*runner), std::move(*tokenizer), config->stop_tokens};
}

TEST(DeepseekV4Chat, AnswersInTurnsThatFeedOnlyTheirNewTokens) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build";
#endif
    std::string skip;
    auto model = open_model(skip);
    if (!model) {
        GTEST_SKIP() << skip;
    }
    ConversationOptions options;
    options.generate.stop_tokens = model->stop_tokens;
    options.generate.max_new_tokens = 32;
    options.generate.sampling.temperature = 0.0f; // greedy
    auto chat =
        Conversation::create(model->tokenizer, model->runner.step, model->runner.reset, options);
    ASSERT_TRUE(chat) << chat.error().describe();

    auto first = chat->say("What is the capital of France? Answer in one word.", {});
    ASSERT_TRUE(first) << first.error().describe();
    EXPECT_NE(first->answer.find("Paris"), std::string::npos) << first->answer;
    EXPECT_EQ(first->generation.stop, StopReason::StopToken);

    auto second = chat->say("And of Italy? One word.", {});
    ASSERT_TRUE(second) << second.error().describe();
    EXPECT_NE(second->answer.find("Rome"), std::string::npos) << second->answer;
    const auto new_turn = model->tokenizer.encode(
        "<｜end▁of▁sentence｜><｜User｜>And of Italy? One word.<｜Assistant｜></think>");
    ASSERT_TRUE(new_turn);
    EXPECT_EQ(second->fed, *new_turn) << "the second turn reads only its own tokens";
    std::cout << "answers: " << first->answer << ", " << second->answer << "; "
              << model->runner.stats() << "\n";
}

TEST(DeepseekV4Chat, ThinkingModeReasonsThenAnswers) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build";
#endif
    std::string skip;
    auto model = open_model(skip);
    if (!model) {
        GTEST_SKIP() << skip;
    }
    ConversationOptions options;
    options.thinking = true;
    options.generate.stop_tokens = model->stop_tokens;
    options.generate.max_new_tokens = 400;
    options.generate.sampling.temperature = 0.0f;
    auto chat =
        Conversation::create(model->tokenizer, model->runner.step, model->runner.reset, options);
    ASSERT_TRUE(chat) << chat.error().describe();
    auto turn = chat->say("What is 17 * 23?", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->generation.stop, StopReason::StopToken) << "the reasoning ran out of tokens";
    EXPECT_FALSE(turn->reasoning.empty());
    EXPECT_NE(turn->answer.find("391"), std::string::npos) << turn->answer;
    EXPECT_EQ(turn->reasoning.find("</think>"), std::string::npos);
    std::cout << "reasoning: " << turn->reasoning << "\nanswer: " << turn->answer << "\n";
}

} // namespace
} // namespace macinfer::generate
