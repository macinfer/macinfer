// Tests for the session: the prompt as the model reads it, streamed text by channel, raw
// mode, tool calls, errors, and the token rows of the profile. A scripted model and the
// synthetic byte tokenizer stand in for the model and gpt-oss's tokenizer.
#include <gtest/gtest.h>

#include "generate/scripted_model.hpp"
#include "generate/session.hpp"
#include "test_support.hpp"
#include "tokenizer/byte_tokenizer.hpp"

namespace macinfer::generate {
namespace {

constexpr std::int32_t kReturn = 200002;
constexpr std::int32_t kCall = 200012;

class Session : public ::testing::Test {
protected:
    Session() : tokenizer_(test::byte_tokenizer(dir_)) {
        options_.current_date = "2026-11-15";
        options_.generate.stop_tokens = {kReturn, kCall};
    }

    // The tokens of a model answer, written as text with its special tokens.
    std::vector<std::int32_t> script(const std::string& text) const {
        return *tokenizer_.encode(text, true);
    }

    test::TempDir dir_;
    tokenizer::BpeTokenizer tokenizer_;
    SessionOptions options_;
};

struct Collected {
    std::string answer;
    std::string reasoning;
    std::string other;
    int answer_calls = 0;

    SessionOutput output() {
        return {.answer =
                    [this](std::string_view text) {
                        answer += text;
                        ++answer_calls;
                    },
                .reasoning = [this](std::string_view text) { reasoning += text; },
                .other = [this](std::string_view text) { other += text; }};
    }
};

TEST_F(Session, ChatModeStreamsEachChannelToItsCallback) {
    ScriptedModel model(script("<|channel|>analysis<|message|>Short answer.<|end|>"
                               "<|start|>assistant<|channel|>final<|message|>Ciao 😀<|return|>"),
                        tokenizer_.vocab_size());
    options_.system = "Be brief.";
    Collected seen;
    auto result = run_prompt(tokenizer_, step_of(model), "Hi from 東京", options_, seen.output());
    ASSERT_TRUE(result) << result.error().describe();

    EXPECT_EQ(seen.answer, "Ciao 😀");
    EXPECT_EQ(seen.reasoning, "Short answer.");
    EXPECT_EQ(seen.other, "");
    EXPECT_EQ(result->answer, "Ciao 😀");
    EXPECT_GT(seen.answer_calls, 1) << "the answer arrives piece by piece";
    EXPECT_EQ(result->generation.stop, StopReason::StopToken);
    ASSERT_EQ(result->messages.size(), 2u);
    EXPECT_EQ(result->messages[1].end, tokenizer::HarmonyMessage::End::Return);

    // The model read the rendered harmony prompt in its first call.
    const auto prompt = render_prompt("Hi from 東京", options_);
    ASSERT_TRUE(prompt);
    EXPECT_NE(prompt->find("Be brief."), std::string::npos);
    EXPECT_TRUE(prompt->ends_with("<|start|>user<|message|>Hi from 東京<|end|><|start|>assistant"));
    EXPECT_EQ(model.calls().front(), *tokenizer_.encode(*prompt, true));
    EXPECT_EQ(result->prompt_ids, model.calls().front());
}

TEST_F(Session, RawModeSendsAllTextToTheAnswer) {
    ScriptedModel model(script("Hi 😀<|return|>"), tokenizer_.vocab_size());
    options_.chat = false;
    Collected seen;
    auto result = run_prompt(tokenizer_, step_of(model), "Say hi", options_, seen.output());
    ASSERT_TRUE(result) << result.error().describe();
    EXPECT_EQ(seen.answer, "Hi 😀") << "special tokens give no text";
    EXPECT_TRUE(result->messages.empty());
    EXPECT_EQ(model.calls().front(), script("Say hi")) << "raw mode adds nothing";
}

TEST_F(Session, AToolCallGoesToOtherAndEndsTheTurn) {
    ScriptedModel model(
        script("<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>"
               "{\"city\":\"Paris\"}<|call|>"),
        tokenizer_.vocab_size());
    Collected seen;
    auto result = run_prompt(tokenizer_, step_of(model), "Weather?", options_, seen.output());
    ASSERT_TRUE(result) << result.error().describe();
    EXPECT_EQ(seen.other, "{\"city\":\"Paris\"}");
    EXPECT_EQ(seen.answer, "");
    EXPECT_EQ(result->messages.back().recipient, "functions.get_weather");
    EXPECT_EQ(result->generation.stop, StopReason::StopToken);
}

TEST_F(Session, TokenLimitStopsMidAnswer) {
    ScriptedModel model(script("<|channel|>final<|message|>abcdefgh<|return|>"),
                        tokenizer_.vocab_size());
    // The byte tokenizer makes the header 7 tokens: <|channel|>, f, i, n, a, l, <|message|>.
    options_.generate.max_new_tokens = 11;
    auto result = run_prompt(tokenizer_, step_of(model), "Letters", options_);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->answer, "abcd");
    EXPECT_EQ(result->generation.stop, StopReason::MaxTokens);
}

TEST_F(Session, ABrokenAnswerIsAnError) {
    ScriptedModel model(script("<|channel|>final<|end|>"), tokenizer_.vocab_size());
    auto result = run_prompt(tokenizer_, step_of(model), "Hi", options_);
    ASSERT_FALSE(result);
    EXPECT_NE(result.error().message.find("harmony"), std::string::npos);
}

TEST_F(Session, ProfileGetsOneTokenRowPerNewToken) {
    ScriptedModel model(script("<|channel|>final<|message|>Ok<|return|>"), tokenizer_.vocab_size());
    {
        auto writer = profile::Writer::create(dir_ / "profile.jsonl", {.model = "test"});
        ASSERT_TRUE(writer);
        options_.profile = &*writer;
        auto result = run_prompt(tokenizer_, step_of(model), "Hi", options_);
        ASSERT_TRUE(result) << result.error().describe();
        options_.profile = nullptr;
    }
    auto read = profile::read_profile(dir_ / "profile.jsonl");
    ASSERT_TRUE(read) << read.error().describe();
    const auto expected = script("<|channel|>final<|message|>Ok<|return|>");
    ASSERT_EQ(read->tokens.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(read->tokens[i].token, static_cast<std::int64_t>(i));
        EXPECT_EQ(read->tokens[i].token_id, expected[i]);
        EXPECT_GE(read->tokens[i].wall_s, 0.0);
    }
    // Every token was one sampling step.
    double sampling = 0;
    for (const auto& row : read->tokens) {
        sampling += row.cpu.seconds_of(trace::Phase::Sample);
    }
    EXPECT_GT(sampling, 0.0);
}

} // namespace
} // namespace macinfer::generate
