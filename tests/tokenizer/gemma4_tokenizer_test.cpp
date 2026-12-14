// Tests for the real Gemma 4 tokenizer (models/gemma-4-26b-a4b-it/tokenizer.json; ADR-099).
// Checks added tokens, 10,000-string parity against Hugging Face tokenizers on both scan and
// heap merge paths, and streaming UTF-8 round-trip through StreamDecoder.
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "test_support.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/gemma4_chat.hpp"
#include "tokenizer/gemma4_parser.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace macinfer::tokenizer {
namespace {

class Gemma4Tokenizer : public ::testing::Test {
protected:
    static std::filesystem::path tokenizer_json() {
        return test::model_dir("gemma-4-26b-a4b-it") / "tokenizer.json";
    }
    static void SetUpTestSuite() {
        if (!std::filesystem::exists(tokenizer_json())) {
            return;
        }
        auto loaded = BpeTokenizer::load(tokenizer_json());
        ASSERT_TRUE(loaded) << loaded.error().describe();
        tokenizer_ = std::make_unique<BpeTokenizer>(std::move(*loaded));
    }
    static void TearDownTestSuite() { tokenizer_.reset(); }

    void SetUp() override {
        if (!tokenizer_) {
            GTEST_SKIP() << "needs " << tokenizer_json();
        }
    }

    static std::unique_ptr<BpeTokenizer> tokenizer_;
};

std::unique_ptr<BpeTokenizer> Gemma4Tokenizer::tokenizer_;

TEST_F(Gemma4Tokenizer, SpecialTokensAndVocabSize) {
    EXPECT_EQ(tokenizer_->vocab_size(), 262144u);
    EXPECT_EQ(tokenizer_->token_id("<pad>"), 0);
    EXPECT_EQ(tokenizer_->token_id("<eos>"), 1);
    EXPECT_EQ(tokenizer_->token_id("<bos>"), 2);
    EXPECT_EQ(tokenizer_->token_id("<unk>"), 3);
    EXPECT_TRUE(tokenizer_->token_id("<|turn>").has_value());
    EXPECT_TRUE(tokenizer_->token_id("<turn|>").has_value());
    EXPECT_TRUE(tokenizer_->token_id("<|channel>").has_value());
    EXPECT_TRUE(tokenizer_->token_id("<channel|>").has_value());
    EXPECT_TRUE(tokenizer_->token_id("<|think|>").has_value());
    EXPECT_TRUE(tokenizer_->token_id("<|tool_call>").has_value());
    EXPECT_TRUE(tokenizer_->token_id("<tool_call|>").has_value());
    EXPECT_TRUE(tokenizer_->is_special(*tokenizer_->token_id("<bos>")));
    EXPECT_TRUE(tokenizer_->is_special(*tokenizer_->token_id("<turn|>")));
}

TEST_F(Gemma4Tokenizer, MatchesHuggingFaceOnTenThousandStrings) {
    const auto path = test::test_data("gemma4/tokenizer_cases.jsonl");
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "needs " << path;
    }
    std::ifstream in(path);
    ASSERT_TRUE(in.is_open());

    std::size_t count = 0;
    std::string line;
    while (std::getline(in, line)) {
        const auto row = nlohmann::json::parse(line);
        const auto text = row.at("text").get<std::string>();
        const auto expected = row.at("ids").get<std::vector<std::int32_t>>();
        const auto got = tokenizer_->encode(text, /*allow_special=*/true);
        ASSERT_TRUE(got) << "case " << count << ": " << got.error().describe();
        ASSERT_EQ(*got, expected) << "case " << count << " text=" << text;

        // Verify scan and heap give identical output on the first 500 cases.
        if (count < 500) {
            tokenizer_->set_scan_limit(0);
            const auto heap_ids = tokenizer_->encode(text, /*allow_special=*/true);
            tokenizer_->set_scan_limit(BpeTokenizer::kDefaultScanLimit);
            ASSERT_TRUE(heap_ids) << "heap case " << count;
            ASSERT_EQ(*heap_ids, expected) << "heap mismatch on case " << count;
        }
        ++count;
    }
    EXPECT_EQ(count, 10000u);
}

TEST_F(Gemma4Tokenizer, StreamDecoderRoundTripsTextAndEmoji) {
    const std::string sample = "Hello, Turin! 日本語 😀 12345  two spaces\nnew line";
    const auto ids = tokenizer_->encode(sample, /*allow_special=*/false);
    ASSERT_TRUE(ids) << ids.error().describe();
    const auto full = tokenizer_->decode(*ids);
    ASSERT_TRUE(full) << full.error().describe();
    EXPECT_EQ(*full, sample);

    StreamDecoder stream(*tokenizer_, /*skip_special=*/true);
    std::string streamed;
    for (const std::int32_t id : *ids) {
        const auto chunk = stream.push(id);
        ASSERT_TRUE(chunk) << chunk.error().describe();
        streamed += *chunk;
    }
    streamed += stream.finish();
    EXPECT_EQ(streamed, sample);
}

TEST_F(Gemma4Tokenizer, ChatFormatMatchesJinjaTemplate) {
    const auto path = test::test_data("gemma4/chat_cases.jsonl");
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "needs " << path;
    }
    std::ifstream in(path);
    ASSERT_TRUE(in.is_open());
    std::string line;
    int count = 0;
    while (std::getline(in, line)) {
        const auto row = nlohmann::ordered_json::parse(line);
        const auto name = row.at("name").get<std::string>();
        std::vector<ChatMessage> messages;
        for (const auto& m : row.at("messages")) {
            const auto role_s = m.at("role").get<std::string>();
            if (role_s == "tool") {
                ChatMessage msg{.role = ChatMessage::Role::User};
                msg.blocks.push_back({.kind = ContentBlock::Kind::ToolResult,
                                      .text = m.at("content").get<std::string>(),
                                      .tool_use_id = m.at("tool_call_id").get<std::string>()});
                messages.push_back(std::move(msg));
                continue;
            }
            ChatMessage msg{.role = role_s == "system"      ? ChatMessage::Role::System
                                    : role_s == "assistant" ? ChatMessage::Role::Assistant
                                                            : ChatMessage::Role::User,
                            .content = m.value("content", std::string{}),
                            .thinking = m.value("reasoning_content", std::string{})};
            if (m.contains("tool_calls")) {
                for (const auto& tc : m.at("tool_calls")) {
                    msg.tool_calls.push_back(
                        {.id = tc.at("id").get<std::string>(),
                         .name = tc.at("function").at("name").get<std::string>(),
                         .arguments = tc.at("function").at("arguments").dump()});
                }
            }
            messages.push_back(std::move(msg));
        }

        Gemma4ChatOptions opts;
        const auto& kw = row.at("kwargs");
        opts.enable_thinking = kw.value("enable_thinking", false);
        opts.preserve_thinking = kw.value("preserve_thinking", false);
        if (kw.contains("tools")) {
            for (const auto& t : kw.at("tools")) {
                opts.tools.push_back(t.dump());
            }
        }
        const auto rendered = render_gemma4(messages, opts);
        ASSERT_TRUE(rendered) << name << ": " << rendered.error().describe();
        EXPECT_EQ(*rendered, row.at("rendered").get<std::string>()) << name;

        const auto pieces = render_gemma4_pieces(messages, opts);
        ASSERT_TRUE(pieces) << name;
        const auto ids = encode_gemma4_prompt(*tokenizer_, *pieces);
        ASSERT_TRUE(ids) << name << ": " << ids.error().describe();
        EXPECT_EQ(*ids, row.at("ids").get<std::vector<std::int32_t>>()) << name;
        ++count;
    }
    EXPECT_GT(count, 0);
}

TEST_F(Gemma4Tokenizer, ParserHandlesThinkingToolCallsAndStopSequences) {
    auto parser = Gemma4Parser::create(*tokenizer_);
    ASSERT_TRUE(parser) << parser.error().describe();
    const std::string output =
        "<|channel>thought\nNeed city.<channel|>"
        "<|tool_call>call:get_weather{city:<|\"|>Turin<|\"|>,unit:<|\"|>c<|\"|>}<tool_call|>"
        "It is 18C.<turn|>";
    const auto ids = tokenizer_->encode(output, /*allow_special=*/true);
    ASSERT_TRUE(ids);
    for (const std::int32_t id : *ids) {
        const auto step = parser->push(id);
        ASSERT_TRUE(step) << step.error().describe();
    }
    EXPECT_TRUE(parser->done());
    EXPECT_EQ(parser->reasoning(), "Need city.");
    EXPECT_EQ(parser->answer(), "It is 18C.");
    ASSERT_EQ(parser->tool_calls().size(), 1u);
    EXPECT_EQ(parser->tool_calls()[0].name, "get_weather");
    EXPECT_EQ(parser->tool_calls()[0].arguments, R"({"city":"Turin","unit":"c"})");
    EXPECT_FALSE(parser->malformed_tool_calls());

    // Stop sequence cuts answer cleanly.
    auto stopped = Gemma4Parser::create(*tokenizer_, {.stop_sequences = {"STOP"}});
    ASSERT_TRUE(stopped);
    const auto stop_ids = tokenizer_->encode("Hello STOP world<turn|>", /*allow_special=*/true);
    ASSERT_TRUE(stop_ids);
    std::string stop_seq;
    for (const std::int32_t id : *stop_ids) {
        const auto step = stopped->push(id);
        ASSERT_TRUE(step) << step.error().describe();
        if (step->done) {
            stop_seq = step->stop_sequence;
            break;
        }
    }
    EXPECT_TRUE(stopped->done());
    EXPECT_EQ(stopped->answer(), "Hello ");
    EXPECT_EQ(stop_seq, "STOP");
}

TEST_F(Gemma4Tokenizer, ParserHandlesToolResponseHeldBoundaryAndControlChars) {
    // 1. Model emitting <|tool_response> ends the turn cleanly.
    {
        auto parser = Gemma4Parser::create(*tokenizer_);
        ASSERT_TRUE(parser);
        const auto ids = tokenizer_->encode("Done.<|tool_response>fake", /*allow_special=*/true);
        ASSERT_TRUE(ids);
        bool saw_done = false;
        for (const std::int32_t id : *ids) {
            const auto step = parser->push(id);
            ASSERT_TRUE(step) << step.error().describe();
            if (step->done) {
                saw_done = true;
                break;
            }
        }
        EXPECT_TRUE(saw_done);
        EXPECT_TRUE(parser->done());
        EXPECT_EQ(parser->answer(), "Done.");
    }

    // 2. Partial stop sequence held before <|tool_call> flushes to answer without losing bytes.
    {
        auto parser = Gemma4Parser::create(*tokenizer_, {.stop_sequences = {"STOP"}});
        ASSERT_TRUE(parser);
        const auto ids = tokenizer_->encode("ST<|tool_call>call:ping{msg:<|\"|>a\x01"
                                            "b<|\"|>}<tool_call|><turn|>",
                                            /*allow_special=*/true);
        ASSERT_TRUE(ids);
        for (const std::int32_t id : *ids) {
            const auto step = parser->push(id);
            ASSERT_TRUE(step) << step.error().describe();
        }
        EXPECT_TRUE(parser->done());
        EXPECT_EQ(parser->answer(), "ST");
        ASSERT_EQ(parser->tool_calls().size(), 1u);
        EXPECT_FALSE(parser->malformed_tool_calls());
        // Control byte 0x01 must be escaped so the arguments string is valid JSON.
        const auto parsed_args = nlohmann::json::parse(parser->tool_calls()[0].arguments);
        EXPECT_EQ(parsed_args.at("msg").get<std::string>(), std::string("a\x01"
                                                                        "b"));
    }

    // 3. Tool schema with null/mistyped fields renders without throwing.
    {
        Gemma4ChatOptions opts;
        opts.tools.push_back(R"({
            "type": "function",
            "function": {
                "name": "ping",
                "description": null,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "string", "nullable": null, "description": 123}
                    },
                    "required": ["x", null, 42]
                }
            }
        })");
        const std::vector<ChatMessage> msgs{{.role = ChatMessage::Role::User, .content = "hi"}};
        const auto rendered = render_gemma4(msgs, opts);
        ASSERT_TRUE(rendered) << rendered.error().describe();
        EXPECT_NE(rendered->find("declaration:ping"), std::string::npos);
    }
}

} // namespace
} // namespace macinfer::tokenizer
