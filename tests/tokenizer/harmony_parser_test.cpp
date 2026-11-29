// Tests for the harmony output parser. Most tests use a synthetic tokenizer with one token
// per byte and the real harmony special tokens, so they need no downloaded model, and every
// character outside ASCII arrives split over several tokens.
#include <gtest/gtest.h>

#include "test_support.hpp"
#include "tokenizer/byte_tokenizer.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/harmony_parser.hpp"

namespace macinfer::tokenizer {
namespace {

using End = HarmonyMessage::End;

struct Parsed {
    std::vector<HarmonyMessage> messages;
    std::vector<std::string> streamed; // the step texts joined, one string per message
    bool turn_done = false;
};

// Encodes text with its special tokens and feeds the tokens to a new parser.
Result<Parsed> parse(const BpeTokenizer& tokenizer, const std::string& text,
                     std::optional<std::string> role = "assistant") {
    auto parser = HarmonyParser::create(tokenizer, std::move(role));
    if (!parser) {
        return forward_error(parser);
    }
    auto ids = tokenizer.encode(text, true);
    if (!ids) {
        return forward_error(ids);
    }
    Parsed parsed;
    for (const auto id : *ids) {
        auto step = parser->push(id);
        if (!step) {
            return forward_error(step);
        }
        parsed.streamed.resize(parser->messages().size());
        if (!parsed.streamed.empty()) {
            parsed.streamed.back() += step->text;
        }
        parsed.turn_done = step->turn_done;
    }
    parsed.messages = parser->messages();
    EXPECT_EQ(parsed.turn_done, parser->turn_done());
    return parsed;
}

class Harmony : public ::testing::Test {
protected:
    Harmony() : tokenizer_(test::byte_tokenizer(dir_)) {}
    test::TempDir dir_;
    BpeTokenizer tokenizer_;
};

TEST_F(Harmony, AnalysisThenFinal) {
    auto parsed = parse(
        tokenizer_, "<|channel|>analysis<|message|>Think: 2+2=4 ✓<|end|>"
                    "<|start|>assistant<|channel|>final<|message|>The answer is 4 😀.<|return|>");
    ASSERT_TRUE(parsed) << parsed.error().describe();
    ASSERT_EQ(parsed->messages.size(), 2u);
    const auto& analysis = parsed->messages[0];
    EXPECT_EQ(analysis.role, "assistant");
    EXPECT_EQ(analysis.channel, "analysis");
    EXPECT_EQ(analysis.content, "Think: 2+2=4 ✓");
    EXPECT_EQ(analysis.end, End::End);
    const auto& final_message = parsed->messages[1];
    EXPECT_EQ(final_message.channel, "final");
    EXPECT_EQ(final_message.recipient, "");
    EXPECT_EQ(final_message.content, "The answer is 4 😀.");
    EXPECT_EQ(final_message.end, End::Return);
    EXPECT_EQ(parsed->streamed[0], analysis.content) << "streamed text equals the content";
    EXPECT_EQ(parsed->streamed[1], final_message.content);
    EXPECT_TRUE(parsed->turn_done);
}

TEST_F(Harmony, ToolCallBothHeaderForms) {
    // The form in the harmony documentation, and the form that chat_template.jinja writes.
    for (const char* text :
         {"<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>"
          "{\"city\":\"Paris\"}<|call|>",
          " to=functions.get_weather<|channel|>commentary json<|message|>"
          "{\"city\":\"Paris\"}<|call|>"}) {
        auto parsed = parse(tokenizer_, text);
        ASSERT_TRUE(parsed) << parsed.error().describe();
        ASSERT_EQ(parsed->messages.size(), 1u);
        const auto& call = parsed->messages[0];
        EXPECT_EQ(call.role, "assistant");
        EXPECT_EQ(call.channel, "commentary");
        EXPECT_EQ(call.recipient, "functions.get_weather");
        EXPECT_EQ(call.content_type, "json");
        EXPECT_EQ(call.content, "{\"city\":\"Paris\"}");
        EXPECT_EQ(call.end, End::Call);
        EXPECT_TRUE(parsed->turn_done);
    }
}

TEST_F(Harmony, AnOpenMessageStaysOpen) {
    auto parsed = parse(tokenizer_, "<|channel|>final<|message|>Still writ");
    ASSERT_TRUE(parsed);
    ASSERT_EQ(parsed->messages.size(), 1u);
    EXPECT_EQ(parsed->messages[0].end, End::Open);
    EXPECT_EQ(parsed->messages[0].content, "Still writ");
    EXPECT_FALSE(parsed->turn_done);
}

TEST_F(Harmony, TokensThatBreakTheFormatAreErrors) {
    EXPECT_FALSE(parse(tokenizer_, "<|channel|>final<|end|>")) << "<|end|> inside a header";
    EXPECT_FALSE(parse(tokenizer_, "<|channel|>final<|message|>a<|end|>b"))
        << "text where <|start|> must come";
    EXPECT_FALSE(parse(tokenizer_, "<|channel|>final<|message|>a<|return|>b"))
        << "text after the end of the turn";
    EXPECT_FALSE(parse(tokenizer_, "<|channel|>final<|message|>a<|start|>"))
        << "<|start|> inside content";
    EXPECT_FALSE(parse(tokenizer_, "assistant<|channel|>final<|message|>a"))
        << "the prompt already gave the role";
    EXPECT_FALSE(parse(tokenizer_, "<|start|><|channel|>final<|message|>a", std::nullopt))
        << "a header with no role";

    auto parser = HarmonyParser::create(tokenizer_);
    ASSERT_TRUE(parser);
    EXPECT_FALSE(parser->push(200007)); // <|end|> in the header
    EXPECT_FALSE(parser->push('a')) << "a failed parser takes no more tokens";
}

TEST_F(Harmony, ReadsBackARenderedConversation) {
    const std::vector<ChatMessage> chat{
        {ChatMessage::Role::System, "Be brief.", ""},
        {ChatMessage::Role::User, "Hi from 東京", ""},
        {ChatMessage::Role::Assistant, "Hello!", ""},
        {ChatMessage::Role::User, "Bye", ""},
    };
    HarmonyOptions options;
    options.current_date = "2026-11-15";
    auto prompt = render_harmony(chat, options);
    ASSERT_TRUE(prompt) << prompt.error().describe();
    auto parsed = parse(tokenizer_, *prompt, std::nullopt);
    ASSERT_TRUE(parsed) << parsed.error().describe();

    const auto& m = parsed->messages;
    ASSERT_EQ(m.size(), 6u) << "system, developer, user, assistant, user, open assistant";
    EXPECT_EQ(m[0].role, "system");
    EXPECT_NE(m[0].content.find("Current date: 2026-11-15"), std::string::npos);
    EXPECT_EQ(m[1].role, "developer");
    EXPECT_NE(m[1].content.find("Be brief."), std::string::npos);
    EXPECT_EQ(m[2].role, "user");
    EXPECT_EQ(m[2].content, "Hi from 東京");
    EXPECT_EQ(m[3].role, "assistant");
    EXPECT_EQ(m[3].channel, "final");
    EXPECT_EQ(m[3].content, "Hello!");
    EXPECT_EQ(m[4].content, "Bye");
    // The generation prompt "<|start|>assistant" opens the next message. Its header is not
    // complete before <|message|>, so its fields are still empty.
    EXPECT_EQ(m[5].end, End::Open);
    EXPECT_EQ(m[5].role, "");
}

TEST(HarmonyGptOss, RealTokens) {
    const auto path = test::model_dir("gpt-oss-20b") / "tokenizer.json";
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "no " << path;
    }
    auto tokenizer = BpeTokenizer::load(path);
    ASSERT_TRUE(tokenizer) << tokenizer.error().describe();
    auto parsed =
        parse(*tokenizer, "<|channel|>analysis<|message|>User wants the capital of France.<|end|>"
                          "<|start|>assistant<|channel|>final<|message|>Paris 🇫🇷<|return|>");
    ASSERT_TRUE(parsed) << parsed.error().describe();
    ASSERT_EQ(parsed->messages.size(), 2u);
    EXPECT_EQ(parsed->messages[1].content, "Paris 🇫🇷");
    EXPECT_EQ(parsed->streamed[1], "Paris 🇫🇷");
    EXPECT_TRUE(parsed->turn_done);
}

} // namespace
} // namespace macinfer::tokenizer
