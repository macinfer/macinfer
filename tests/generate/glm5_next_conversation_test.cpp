// Tests for the GLM-5.3-Flash multi-turn conversation (generate/glm5_next_conversation.hpp;
// issue #26 Stage 5). Verifies incremental feeding across turns, thinking-off mode, early-stop
// closing tokens, context limit protection, and reset.
#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "generate/glm5_next_conversation.hpp"
#include "generate/scripted_model.hpp"
#include "test_support.hpp"
#include "tokenizer/glm5_next_byte_tokenizer.hpp"
#include "tokenizer/glm5_next_chat.hpp"

namespace macinfer::generate {
namespace {

using tokenizer::ChatMessage;
using Role = ChatMessage::Role;

std::string reply(std::string_view answer, std::string_view thinking) {
    return std::string(thinking) + "</think>" + std::string(answer) + "<|endoftext|>";
}

std::string reply_off(std::string_view answer) {
    return std::string(answer) + "<|endoftext|>";
}

class Glm5NextConversationTest : public ::testing::Test {
protected:
    Glm5NextConversationTest() : tokenizer_(test::glm5_next_byte_tokenizer(dir_)) {
        options_.generate.stop_tokens = {test::kGlm5NextEndOfTextId, test::kGlm5NextUserId,
                                         test::kGlm5NextObservationId};
        options_.generate.max_new_tokens = 128;
        options_.reasoning_effort = "high";
        options_.thinking = true;
    }

    std::vector<std::int32_t> ids(const std::string& text) const {
        return *tokenizer_.encode(text, true);
    }

    ScriptedModel scripted(const std::vector<std::string>& turns) const {
        std::vector<std::int32_t> script;
        for (const auto& turn : turns) {
            const auto turn_ids = ids(turn);
            script.insert(script.end(), turn_ids.begin(), turn_ids.end());
        }
        return ScriptedModel(script, tokenizer_.vocab_size());
    }

    Glm5NextConversation open(ScriptedModel& model) {
        auto created = Glm5NextConversation::create(
            tokenizer_, step_of(model), [this] { ++resets_; }, options_);
        if (!created) {
            throw std::runtime_error(created.error().describe());
        }
        return std::move(*created);
    }

    static std::vector<std::int32_t> all_read(const ScriptedModel& model) {
        std::vector<std::int32_t> read;
        for (const auto& call : model.calls()) {
            read.insert(read.end(), call.begin(), call.end());
        }
        return read;
    }

    std::vector<std::int32_t> rendered(const std::vector<ChatMessage>& messages,
                                       bool generation_prompt = false) const {
        auto pieces = tokenizer::render_glm5_next_pieces(
            messages, {.reasoning_effort = options_.reasoning_effort,
                       .thinking = options_.thinking,
                       .add_generation_prompt = generation_prompt});
        EXPECT_TRUE(pieces) << pieces.error().describe();
        auto out = tokenizer::encode_glm5_next_prompt(tokenizer_, *pieces);
        EXPECT_TRUE(out) << out.error().describe();
        return *out;
    }

    test::TempDir dir_;
    tokenizer::BpeTokenizer tokenizer_;
    Glm5NextConversationOptions options_;
    int resets_ = 0;
};

struct Seen {
    std::string reasoning;
    std::string answer;
    SessionOutput output() {
        return {.answer = [this](std::string_view text) { answer += text; },
                .reasoning = [this](std::string_view text) { reasoning += text; }};
    }
};

TEST_F(Glm5NextConversationTest, EachTurnFeedsOnlyItsNewTokens) {
    options_.system = "Be brief.";
    auto model = scripted({reply("Hi", "Greet."), reply("Ok!", "Again?")});
    auto chat = open(model);

    Seen first;
    auto turn = chat.say("hello", first.output());
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(first.reasoning, "Greet.");
    EXPECT_EQ(first.answer, "Hi");
    EXPECT_EQ(turn->fed, rendered({{.role = Role::System, .content = "Be brief."},
                                   {.role = Role::User, .content = "hello"}},
                                  true));

    Seen second;
    turn = chat.say("again", second.output());
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(second.reasoning, "Again?");
    EXPECT_EQ(second.answer, "Ok!");
    // All answer tokens of turn 1 were already fed before <|endoftext|> was sampled, and
    // GLM-5.3-Flash has no trailing end-of-turn tag, so turn 2 feeds only the new user turn.
    EXPECT_EQ(turn->fed, ids("<|user|>again<|assistant|><think>"));

    const std::vector<ChatMessage> messages{
        {.role = Role::System, .content = "Be brief."},
        {.role = Role::User, .content = "hello"},
        {.role = Role::Assistant, .content = "Hi", .thinking = "Greet."},
        {.role = Role::User, .content = "again"},
        {.role = Role::Assistant, .content = "Ok!", .thinking = "Again?"}};
    EXPECT_EQ(chat.context(), rendered(messages));
    EXPECT_EQ(all_read(model), rendered(messages));
}

TEST_F(Glm5NextConversationTest, ThinkingOffStartsInAnswerAndResetClearsState) {
    options_.thinking = false;
    auto model = scripted({reply_off("4"), reply_off("5")});
    auto chat = open(model);

    Seen seen;
    auto turn = chat.say("2 + 2?", seen.output());
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_TRUE(seen.reasoning.empty());
    EXPECT_EQ(seen.answer, "4");

    chat.reset();
    EXPECT_EQ(resets_, 1);
    EXPECT_EQ(chat.context_tokens(), 0u);
    EXPECT_TRUE(chat.messages().empty());

    Seen second;
    turn = chat.say("2 + 3?", second.output());
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(second.answer, "5");
}

TEST_F(Glm5NextConversationTest, CutTurnClosesReasoningBeforeNextTurn) {
    options_.generate.max_new_tokens = 4;
    auto model = scripted({"Thin", reply("y", "o")});
    auto chat = open(model);

    auto turn = chat.say("q1", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->generation.stop, StopReason::MaxTokens);
    EXPECT_EQ(turn->reasoning, "Thin");

    turn = chat.say("q2", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->fed, ids("n</think><|user|>q2<|assistant|><think>"));
    EXPECT_EQ(turn->answer, "y");
}

// A stop token inside <think> also closes the reasoning before the next turn, as the server's
// answer body does.
TEST_F(Glm5NextConversationTest, StopTokenInsideThinkingClosesIt) {
    auto model = scripted({"Thin<|user|>", reply("y", "o")});
    auto chat = open(model);

    auto turn = chat.say("q1", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->generation.stop, StopReason::StopToken);
    EXPECT_EQ(turn->reasoning, "Thin");

    turn = chat.say("q2", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->fed, ids("</think><|user|>q2<|assistant|><think>"));
    EXPECT_EQ(turn->answer, "y");
}

// The parser ends a turn at <|user|> and <|observation|>, so generation stops there even when
// the stop tokens of generation_config.json name only <|endoftext|>.
TEST_F(Glm5NextConversationTest, TurnEndTagsStopEvenWithoutConfiguredStopTokens) {
    options_.generate.stop_tokens = {test::kGlm5NextEndOfTextId};
    auto model = scripted({"o</think>Hi<|user|>", reply("Ok", "t")});
    auto chat = open(model);

    auto turn = chat.say("q1", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->generation.stop, StopReason::StopToken);
    EXPECT_EQ(turn->answer, "Hi");

    turn = chat.say("q2", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->answer, "Ok");
}

TEST_F(Glm5NextConversationTest, TurnRespectsMaxContextLimit) {
    const auto prompt = rendered({{.role = Role::User, .content = "q1"}}, true);
    options_.max_context = static_cast<std::int64_t>(prompt.size()) + 5 + 2;
    auto model = scripted({"a long line of thinking"});
    auto chat = open(model);

    auto turn = chat.say("q1", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->generation.stop, StopReason::MaxTokens);
    EXPECT_EQ(turn->max_new_tokens, 5);
    EXPECT_EQ(turn->reasoning, "a lon");
}

} // namespace
} // namespace macinfer::generate
