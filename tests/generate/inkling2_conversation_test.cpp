// Tests for the Inkling-2-Mini conversation of `macinfer chat` (milestone 10). Each turn feeds
// the model only its new tokens. The tokens that the model read in all turns are the tokens
// of the whole conversation in Inkling's chat format. A scripted model and a byte
// tokenizer with Inkling's added tokens stand in for the model and its tokenizer.
#include <gtest/gtest.h>

#include <algorithm>
#include <nlohmann/json.hpp>

#include "generate/inkling2_conversation.hpp"
#include "generate/scripted_model.hpp"
#include "test_support.hpp"
#include "tokenizer/byte_tokenizer.hpp"
#include "tokenizer/inkling2_chat.hpp"

namespace macinfer::generate {
namespace {

using tokenizer::ChatMessage;
using Role = ChatMessage::Role;

constexpr std::int32_t kUser = 200000;
constexpr std::int32_t kEndTurn = 200006;
constexpr std::int32_t kEndMessage = 200010;

// One token per byte, and Inkling's added tokens with their real IDs.
tokenizer::BpeTokenizer inkling2_byte_tokenizer(const test::TempDir& dir) {
    using nlohmann::json;
    json vocab = json::object();
    const auto& table = tokenizer::byte_to_unicode();
    for (int b = 0; b < 256; ++b) {
        vocab[table[static_cast<std::size_t>(b)]] = b;
    }
    json added = json::array();
    for (const auto& [content, id] :
         std::vector<std::pair<std::string, int>>{{"<|message_user|>", 200000},
                                                  {"<|message_model|>", 200001},
                                                  {"<|message_system|>", 200002},
                                                  {"<|message_tool|>", 200003},
                                                  {"<|content_text|>", 200004},
                                                  {"<|content_model_end_sampling|>", 200006},
                                                  {"<|content_thinking|>", 200008},
                                                  {"<|end_message|>", 200010},
                                                  {"<|content_xml|>", 200024},
                                                  {"<|content_invoke_tool_json|>", 200049}}) {
        added.push_back(json{{"id", id}, {"content", content}, {"special", true}});
    }
    const json split = {{"type", "Split"},
                        {"pattern", {{"Regex", "\\S+|\\s+"}}},
                        {"behavior", "Isolated"},
                        {"invert", false}};
    json root;
    root["normalizer"] = nullptr;
    root["pre_tokenizer"] = {
        {"type", "Sequence"},
        {"pretokenizers", json::array({split, json{{"type", "ByteLevel"}, {"use_regex", false}}})}};
    root["added_tokens"] = added;
    root["model"] = {{"type", "BPE"}, {"vocab", vocab}, {"merges", json::array()}};
    auto loaded = test::load_tokenizer_json(dir, root);
    if (!loaded) {
        throw std::runtime_error(loaded.error().describe());
    }
    return std::move(*loaded);
}

// What the model writes for an answer, with or without thinking.
std::string reply(std::string_view answer, std::string_view thinking = {}) {
    std::string text;
    if (!thinking.empty()) {
        text += "<|message_model|><|content_thinking|>" + std::string(thinking) + "<|end_message|>";
    }
    return text + "<|message_model|><|content_text|>" + std::string(answer) +
           "<|end_message|><|content_model_end_sampling|>";
}

class Inkling2ConversationTest : public ::testing::Test {
protected:
    Inkling2ConversationTest() : tokenizer_(inkling2_byte_tokenizer(dir_)) {
        options_.generate.stop_tokens = {kEndTurn};
        options_.generate.max_new_tokens = 64;
        options_.reasoning_effort = "low";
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

    Inkling2Conversation open(ScriptedModel& model) {
        auto created = Inkling2Conversation::create(
            tokenizer_, step_of(model), [this] { ++resets_; }, options_);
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

    // The whole conversation as the template writes it.
    std::vector<std::int32_t> rendered(const std::vector<ChatMessage>& messages) const {
        auto text =
            tokenizer::render_inkling2(messages, {.reasoning_effort = options_.reasoning_effort});
        EXPECT_TRUE(text) << text.error().describe();
        return ids(*text);
    }

    test::TempDir dir_;
    tokenizer::BpeTokenizer tokenizer_;
    Inkling2ConversationOptions options_;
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

TEST_F(Inkling2ConversationTest, EachTurnFeedsOnlyItsNewTokens) {
    options_.system = "Be brief.";
    auto model = scripted({reply("Hi"), reply("Ok!", "Again?")});
    auto chat = open(model);
    Seen first;
    auto turn = chat.say("hello", first.output());
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(first.answer, "Hi");
    EXPECT_EQ(first.reasoning, "");
    EXPECT_EQ(turn->fed, rendered({{.role = Role::System, .content = "Be brief."},
                                   {.role = Role::User, .content = "hello"}}));

    Seen second;
    turn = chat.say("again", second.output());
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(second.answer, "Ok!");
    EXPECT_EQ(second.reasoning, "Again?");
    // The end token of the first answer was sampled but not read, then the new user message.
    std::vector<std::int32_t> expected{kEndTurn};
    const auto user = ids("<|message_user|><|content_text|>again<|end_message|>");
    expected.insert(expected.end(), user.begin(), user.end());
    EXPECT_EQ(turn->fed, expected);

    const std::vector<ChatMessage> messages{
        {.role = Role::System, .content = "Be brief."},
        {.role = Role::User, .content = "hello"},
        {.role = Role::Assistant, .content = "Hi"},
        {.role = Role::User, .content = "again"},
        {.role = Role::Assistant, .content = "Ok!", .thinking = "Again?"}};
    EXPECT_EQ(chat.context(), rendered(messages));
    auto read = all_read(model);
    read.push_back(kEndTurn); // the last end token is not read yet
    EXPECT_EQ(read, rendered(messages)) << "the model read the conversation once, in order";
    ASSERT_EQ(chat.messages().size(), messages.size());
    EXPECT_EQ(chat.messages().back().thinking, "Again?");
}

// A turn that stops at the token limit inside its answer gets <|end_message|> and the end
// token. Then the next turn goes on in the template's form.
TEST_F(Inkling2ConversationTest, ATurnCutAtTheLimitIsClosed) {
    options_.generate.max_new_tokens = 4;
    auto model = scripted({"<|message_model|><|content_text|>ab", reply("y")});
    auto chat = open(model);
    auto turn = chat.say("q1", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->generation.stop, StopReason::MaxTokens);
    EXPECT_EQ(turn->answer, "ab");

    // The second turn feeds "b", which was sampled but not read, the closing tokens, and the
    // new user message.
    turn = chat.say("q2", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->fed, ids("b<|end_message|><|content_model_end_sampling|>"
                             "<|message_user|><|content_text|>q2<|end_message|>"));
    const std::vector<ChatMessage> messages{{.role = Role::User, .content = "q1"},
                                            {.role = Role::Assistant, .content = "ab"},
                                            {.role = Role::User, .content = "q2"},
                                            {.role = Role::Assistant, .content = "y"}};
    EXPECT_EQ(chat.context(), rendered(messages));
}

// With max_context, a turn writes only the positions that are left after room for the tokens
// that close it: at most <|content_text|>, <|end_message|> and the end token. The context then
// fits in the caches.
TEST_F(Inkling2ConversationTest, ATurnStopsWhereTheContextEnds) {
    const auto prompt = rendered({{.role = Role::User, .content = "q1"}});
    options_.max_context = static_cast<std::int64_t>(prompt.size()) + 5 + 3;
    auto model = scripted({"<|message_model|><|content_text|>a long answer"});
    auto chat = open(model);
    auto turn = chat.say("q1", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->generation.stop, StopReason::MaxTokens);
    EXPECT_EQ(turn->max_new_tokens, 5);
    EXPECT_EQ(turn->answer, "a l");
    EXPECT_EQ(all_read(model).size(), prompt.size() + 4);
    EXPECT_LE(chat.context_tokens(), static_cast<std::size_t>(options_.max_context));
}

// A message that does not fit fails before the model reads it. The conversation stays as it
// was, so a shorter message goes on from there without a reset.
TEST_F(Inkling2ConversationTest, AMessageWithNoRoomLeftFailsAndChangesNothing) {
    options_.max_context = 160;
    auto model = scripted({reply("y"), reply("z")});
    auto chat = open(model);
    ASSERT_TRUE(chat.say("q1", {}));
    const auto context = chat.context();
    const auto calls = model.calls().size();

    auto full = chat.say(std::string(200, 'x'), {});
    ASSERT_FALSE(full);
    EXPECT_EQ(full.error().code, ErrorCode::InvalidArgument);
    EXPECT_EQ(chat.context(), context);
    EXPECT_EQ(model.calls().size(), calls) << "the model read nothing";

    auto turn = chat.say("q2", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->answer, "z");
    EXPECT_EQ(resets_, 0);
}

TEST_F(Inkling2ConversationTest, StopEndsTheAnswerAfterTheCurrentToken) {
    auto model = scripted({reply("long answer")});
    auto chat = open(model);
    int tokens = 0;
    auto turn = chat.say("hi", {.answer = [&](std::string_view) { ++tokens; }},
                         [&] { return tokens >= 2; });
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(turn->generation.stop, StopReason::Caller);
    EXPECT_EQ(turn->answer, "lo");
    EXPECT_EQ(chat.context().back(), kEndTurn) << "the stopped turn is closed";
}

// A pasted text with the characters of an added token stays text: the turn has one
// <|message_user|> token, the template's.
TEST_F(Inkling2ConversationTest, PastedTokensStayText) {
    auto model = scripted({reply("ok")});
    auto chat = open(model);
    auto turn = chat.say("see <|message_user|> and <|content_model_end_sampling|>", {});
    ASSERT_TRUE(turn) << turn.error().describe();
    EXPECT_EQ(std::ranges::count(turn->fed, kUser), 1);
    EXPECT_EQ(std::ranges::count(turn->fed, kEndTurn), 0);
}

TEST_F(Inkling2ConversationTest, AnErrorNeedsAReset) {
    auto model = scripted({"<|message_model|>"}); // the script ends before the turn does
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

TEST_F(Inkling2ConversationTest, CreateChecksItsOptions) {
    auto model = scripted({"a"});
    auto bad = options_;
    bad.reasoning_effort = "extreme";
    EXPECT_FALSE(Inkling2Conversation::create(tokenizer_, step_of(model), {}, bad));
    bad = options_;
    bad.generate.stop_tokens = {kEndMessage};
    EXPECT_FALSE(Inkling2Conversation::create(tokenizer_, step_of(model), {}, bad));
    bad = options_;
    bad.generate.max_new_tokens = 0;
    EXPECT_FALSE(Inkling2Conversation::create(tokenizer_, step_of(model), {}, bad));
    bad = options_;
    bad.max_context = -1;
    EXPECT_FALSE(Inkling2Conversation::create(tokenizer_, step_of(model), {}, bad));
}

} // namespace
} // namespace macinfer::generate
