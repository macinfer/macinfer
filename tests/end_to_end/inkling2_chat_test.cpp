// Inkling-2-Mini from text to text, as `macinfer chat` runs it (milestone 10): the tokenizer,
// the chat format, the GPU runner with streamed experts, the output parser and the
// conversation that keeps the model's state between turns. Greedy answers to questions with
// one right answer must hold that answer, and a later turn must feed the model only its new
// tokens.
//
// It needs the repack in models/inkling-2-mini/macinfer and engine.metallib. Without them it
// is skipped. A debug build skips it too. The expert cache is 4 GB, as in the other
// real-weight tests, so that the wired memory stays far below the working set.
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "generate/generation_config.hpp"
#include "generate/inkling2_conversation.hpp"
#include "model/inkling2/runner.hpp"
#include "test_support.hpp"
#include "tokenizer/bpe.hpp"

namespace macinfer::generate {
namespace {

// The model, its tokenizer and its stop tokens, or the reason to skip.
struct Model {
    inkling2::Runner runner;
    tokenizer::BpeTokenizer tokenizer;
    std::vector<std::int32_t> stop_tokens;
};

std::optional<Model> open_model(std::string& skip) {
    const auto dir = test::model_dir("inkling-2-mini");
    const inkling2::RunnerOptions options{.max_context = 1024,
                                          .expert_cache_bytes = std::uint64_t{4} << 30};
    const auto missing = inkling2::missing_for_run(dir, options);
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
    auto runner = inkling2::open_runner(dir, options);
    if (!runner) {
        skip = runner.error().describe();
        return std::nullopt;
    }
    return Model{std::move(*runner), std::move(*tokenizer), config->stop_tokens};
}

TEST(Inkling2Chat, AnswersInTurnsThatFeedOnlyTheirNewTokens) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build";
#endif
    std::string skip;
    auto model = open_model(skip);
    if (!model) {
        GTEST_SKIP() << skip;
    }
    Inkling2ConversationOptions options;
    options.generate.stop_tokens = model->stop_tokens;
    // The model reasons before it answers, also at a low effort.
    options.generate.max_new_tokens = 512;
    options.generate.sampling.temperature = 0.0f; // greedy
    auto chat = Inkling2Conversation::create(model->tokenizer, model->runner.step,
                                             model->runner.reset, options);
    ASSERT_TRUE(chat) << chat.error().describe();

    auto first = chat->say("What is the capital of France? Answer in one word.", {});
    ASSERT_TRUE(first) << first.error().describe();
    std::cout << "first answer: " << first->answer << " (" << first->generation.tokens.size()
              << " tokens)\n";
    EXPECT_NE(first->answer.find("Paris"), std::string::npos) << first->answer;
    EXPECT_EQ(first->generation.stop, StopReason::StopToken);

    auto second = chat->say("And of Italy? One word.", {});
    ASSERT_TRUE(second) << second.error().describe();
    std::cout << "second answer: " << second->answer << " (" << second->generation.tokens.size()
              << " tokens)\n";
    EXPECT_NE(second->answer.find("Rome"), std::string::npos) << second->answer;
    // The second turn reads the first answer's end token and its own message, not the whole
    // conversation again.
    EXPECT_LT(second->fed.size(), 20U);
    EXPECT_EQ(chat->context_tokens(), first->fed.size() + first->generation.tokens.size() +
                                          second->fed.size() + second->generation.tokens.size() - 1)
        << "the first end token is counted in both turns";
}

} // namespace
} // namespace macinfer::generate
