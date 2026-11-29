// Tests for the conversation of `macinfer chat`: each turn feeds the model only its new
// tokens, and the tokens that the model read in all turns are the tokens of the whole
// conversation in DeepSeek-V4's chat format. A scripted model and a byte tokenizer with
// DeepSeek's added tokens stand in for the model and its tokenizer.
#include <gtest/gtest.h>

#include "generate/conversation.hpp"
#include "generate/scripted_model.hpp"
#include "test_support.hpp"
#include "tokenizer/byte_tokenizer.hpp"
#include "tokenizer/deepseek_chat.hpp"

namespace macinfer::generate {
namespace {

using tokenizer::ChatMessage;

constexpr std::int32_t kEos = 1;
constexpr std::int32_t kThinkEnd = 128822;

class ConversationTest : public ::testing::Test {
protected:
    ConversationTest() : tokenizer_(test::deepseek_byte_tokenizer(dir_)) {
        options_.generate.stop_tokens = {kEos};
        options_.generate.max_new_tokens = 64;
    }

    std::vector<std::int32_t> ids(const std::string& text) const {
        return *tokenizer_.encode(text, true);
    }

    // The model's script: the given texts, one after the other, as tokens.
    ScriptedModel scripted(const std::vector<std::string>& turns) const {
        std::vector<std::int32_t> script;
        for (const auto& turn : turns) {
            const auto turn_ids = ids(turn);
            script.insert(script.end(), turn_ids.begin(), turn_ids.end());
        }
        return ScriptedModel(script, tokenizer_.vocab_size());
    }

    Conversation open(ScriptedModel& model) {
        auto created =
            Conversation::create(tokenizer_, step_of(model), [this] { ++resets_; }, options_);
        if (!created) {
            throw std::runtime_error(created.error().describe());
        }
        return std::move(*created);
    }

    // Every token that the model read, in order.
    static std::vector<std::int32_t> all_read(const ScriptedModel& model) {
        std::vector<std::int32_t> read;
        for (const auto& call : model.calls()) {
            read.insert(read.end(), call.begin(), call.end());
        }
        return read;
    }

    // The whole conversation in the chat format, as encode_messages() writes it with
    // drop_thinking off.
    std::vector<std::int32_t> rendered(const std::vector<ChatMessage>& messages) const {
        auto text =
            tokenizer::render_deepseek_v4(messages, {.thinking = options_.thinking,
                                                     .reasoning_effort = options_.reasoning_effort,
                                                     .drop_thinking = false});
        EXPECT_TRUE(text) << text.error().describe();
        return ids(*text);
    }

    test::TempDir dir_;
    tokenizer::BpeTokenizer tokenizer_;
    ConversationOptions options_;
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

TEST_F(ConversationTest, ChatModeFeedsOnlyTheNewTurn) {
    options_.system = "Be brief.";
    auto model = scripted({"Hi<｜end▁of▁sentence｜>", "Ok!<｜end▁of▁sentence｜>"});
    auto chat = open(model);
    Seen first;
    auto turn = chat.say("hello", first.output());
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->answer, "Hi");
    EXPECT_EQ(first.answer, "Hi");
    EXPECT_EQ(turn->generation.stop, StopReason::StopToken);
    EXPECT_EQ(turn->fed,
              ids("<｜begin▁of▁sentence｜>Be brief.<｜User｜>hello<｜Assistant｜></think>"));

    Seen second;
    turn = chat.say("again", second.output());
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(second.answer, "Ok!");
    // The end token of the first answer comes first: the model has not read it yet.
    EXPECT_EQ(turn->fed, ids("<｜end▁of▁sentence｜><｜User｜>again<｜Assistant｜></think>"));

    const std::vector<ChatMessage> messages{{ChatMessage::Role::System, "Be brief.", ""},
                                            {ChatMessage::Role::User, "hello", ""},
                                            {ChatMessage::Role::Assistant, "Hi", ""},
                                            {ChatMessage::Role::User, "again", ""},
                                            {ChatMessage::Role::Assistant, "Ok!", ""}};
    EXPECT_EQ(chat.messages().size(), messages.size());
    EXPECT_EQ(chat.context(), rendered(messages));
    auto read = all_read(model);
    read.push_back(kEos);
    EXPECT_EQ(read, chat.context()) << "the model read the conversation once, in order";
}

TEST_F(ConversationTest, ThinkingModeKeepsEveryTurnsReasoning) {
    options_.thinking = true;
    options_.reasoning_effort = "high";
    auto model = scripted({"Small primes.</think>7<｜end▁of▁sentence｜>",
                           "Next one.</think>11<｜end▁of▁sentence｜>"});
    auto chat = open(model);
    Seen first;
    auto turn = chat.say("Name a prime.", first.output());
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(first.reasoning, "Small primes.");
    EXPECT_EQ(first.answer, "7");
    turn = chat.say("Another one?", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->reasoning, "Next one.");
    EXPECT_EQ(turn->answer, "11");
    EXPECT_EQ(turn->fed, ids("<｜end▁of▁sentence｜><｜User｜>Another one?<｜Assistant｜><think>"));

    const std::vector<ChatMessage> messages{{ChatMessage::Role::User, "Name a prime.", ""},
                                            {ChatMessage::Role::Assistant, "7", "Small primes."},
                                            {ChatMessage::Role::User, "Another one?", ""},
                                            {ChatMessage::Role::Assistant, "11", "Next one."}};
    EXPECT_EQ(chat.context(), rendered(messages));
}

// At the token limit the reasoning is still open. The conversation closes it and the turn,
// so the next turn starts from the form that the chat format writes.
TEST_F(ConversationTest, ATurnCutAtTheLimitIsClosed) {
    options_.thinking = true;
    options_.generate.max_new_tokens = 3;
    auto model = scripted({"abc", "x</think>y<｜end▁of▁sentence｜>"});
    auto chat = open(model);
    auto turn = chat.say("q1", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->generation.stop, StopReason::MaxTokens);
    EXPECT_EQ(turn->reasoning, "abc");
    EXPECT_EQ(turn->answer, "");

    // The second turn also stops at 3 tokens, after its reasoning closed: only the end token
    // is added.
    turn = chat.say("q2", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    // "c" was sampled but not read, then the closing tokens.
    EXPECT_EQ(turn->fed, ids("c</think><｜end▁of▁sentence｜><｜User｜>q2<｜Assistant｜><think>"));
    const std::vector<ChatMessage> messages{{ChatMessage::Role::User, "q1", ""},
                                            {ChatMessage::Role::Assistant, "", "abc"},
                                            {ChatMessage::Role::User, "q2", ""},
                                            {ChatMessage::Role::Assistant, "y", "x"}};
    EXPECT_EQ(chat.context(), rendered(messages));
}

TEST_F(ConversationTest, StopEndsTheAnswerAfterTheCurrentToken) {
    auto model = scripted({"long answer<｜end▁of▁sentence｜>", "ok<｜end▁of▁sentence｜>"});
    auto chat = open(model);
    int tokens = 0;
    auto turn = chat.say("hi", {.answer = [&](std::string_view) { ++tokens; }},
                         [&] { return tokens >= 2; });
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->generation.stop, StopReason::Caller);
    EXPECT_EQ(turn->answer, "lo");
    EXPECT_EQ(chat.context().back(), kEos) << "the stopped turn is closed";
}

TEST_F(ConversationTest, AnErrorNeedsAReset) {
    auto model = scripted({"a"}); // the script ends before the turn does
    auto chat = open(model);
    EXPECT_FALSE(chat.say("hi", {}));
    auto again = chat.say("hi", {});
    ASSERT_FALSE(again);
    EXPECT_EQ(again.error().code, ErrorCode::InvalidArgument);
    chat.reset();
    EXPECT_EQ(resets_, 1);
    EXPECT_EQ(chat.context_tokens(), 0U);
    EXPECT_TRUE(chat.messages().empty());
}

TEST_F(ConversationTest, CreateChecksItsOptions) {
    auto model = scripted({"a"});
    auto bad = options_;
    bad.reasoning_effort = "medium";
    EXPECT_FALSE(Conversation::create(tokenizer_, step_of(model), {}, bad));
    bad = options_;
    bad.generate.stop_tokens = {kThinkEnd};
    EXPECT_FALSE(Conversation::create(tokenizer_, step_of(model), {}, bad));
    bad = options_;
    bad.generate.max_new_tokens = 0;
    EXPECT_FALSE(Conversation::create(tokenizer_, step_of(model), {}, bad));
    const test::TempDir other;
    const auto gpt_oss = test::byte_tokenizer(other);
    EXPECT_FALSE(Conversation::create(gpt_oss, step_of(model), {}, options_));
}

} // namespace
} // namespace macinfer::generate
