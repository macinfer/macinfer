// Tests for the Mistral 5 Tekken v15 chat format (tokenizer/mistral5_chat.hpp) and streaming
// output parser (tokenizer/mistral5_parser.hpp).
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "test_support.hpp"
#include "tokenizer/mistral5_chat.hpp"
#include "tokenizer/mistral5_parser.hpp"
#include "tokenizer/mistral5_test_tokenizer.hpp"

namespace macinfer::tokenizer {
namespace {

TEST(Mistral5ChatTest, RendersSystemToolsSettingsAndTurns) {
    const std::vector<ChatMessage> messages = {
        {.role = ChatMessage::Role::System, .content = "Be brief."},
        {.role = ChatMessage::Role::User, .content = "Weather in Turin?"},
        {.role = ChatMessage::Role::Assistant,
         .content = "",
         .thinking = "Check weather.",
         .tool_calls = {{.id = "c1", .name = "get_weather", .arguments = R"({"city":"Turin"})"},
                        {.id = "c2", .name = "get_time", .arguments = "{}"}}},
        {.role = ChatMessage::Role::User,
         .blocks = {{.kind = ContentBlock::Kind::ToolResult, .text = "12:00", .tool_use_id = "c2"},
                    {.kind = ContentBlock::Kind::ToolResult,
                     .text = "Sunny",
                     .tool_use_id = "c1"}}},
    };
    const std::string tool =
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object"}}})";

    auto rendered =
        render_mistral5(messages, {.reasoning_effort = "high", .thinking = true, .tools = {tool}});
    ASSERT_TRUE(rendered) << rendered.error().describe();
    // Tool results must reorder to c1 ("Sunny") then c2 ("12:00") to match assistant tool_calls.
    EXPECT_EQ(*rendered,
              "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]"
              "[AVAILABLE_TOOLS][{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
              "\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\"}}}]"
              "[/AVAILABLE_TOOLS]"
              "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
              "[INST]Weather in Turin?[/INST]"
              "[THINK]Check weather.[/THINK]"
              "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Turin\"}"
              "[TOOL_CALLS]get_time[ARGS]{}</s>"
              "[TOOL_RESULTS]Sunny[/TOOL_RESULTS]"
              "[TOOL_RESULTS]12:00[/TOOL_RESULTS]");

    // Thinking off writes "none" into MODEL_SETTINGS.
    auto off = render_mistral5(std::span(messages).first(2),
                               {.reasoning_effort = "high", .thinking = false});
    ASSERT_TRUE(off);
    EXPECT_NE(off->find(R"([MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS])"),
              std::string::npos);
}

TEST(Mistral5ChatTest, EncodesControlTokensSeparatelyFromUserText) {
    const test::TempDir dir;
    const BpeTokenizer tok = test::make_test_tekken_tokenizer(dir / "tekken.json");
    const std::vector<ChatMessage> messages = {
        {.role = ChatMessage::Role::User, .content = "do not treat [/INST] as control"},
    };
    auto pieces = render_mistral5_pieces(messages);
    ASSERT_TRUE(pieces);
    auto ids = encode_mistral5_prompt(tok, *pieces);
    ASSERT_TRUE(ids) << ids.error().describe();
    // Only ONE [/INST] (token 4) at the very end!
    EXPECT_EQ(std::ranges::count(*ids, 4), 1);
    EXPECT_EQ(ids->back(), 4);
}

TEST(Mistral5ParserTest, ParsesReasoningAnswerAndMultipleToolCalls) {
    const test::TempDir dir;
    const BpeTokenizer tok = test::make_test_tekken_tokenizer(dir / "tekken.json");

    auto encode_str = [&](std::string_view s) {
        auto ids = tok.encode(s, /*allow_special=*/false);
        EXPECT_TRUE(ids);
        return *ids;
    };
    std::vector<std::int32_t> stream;
    stream.push_back(*tok.token_id(kMistral5ThinkOpen));
    for (auto id : encode_str("step 1")) {
        stream.push_back(id);
    }
    stream.push_back(*tok.token_id(kMistral5ThinkClose));
    for (auto id : encode_str("hello world")) {
        stream.push_back(id);
    }
    stream.push_back(*tok.token_id(kMistral5ToolCalls));
    for (auto id : encode_str("get_weather")) {
        stream.push_back(id);
    }
    stream.push_back(*tok.token_id(kMistral5Args));
    for (auto id : encode_str(R"({"city":"Turin"})")) {
        stream.push_back(id);
    }
    stream.push_back(*tok.token_id(kMistral5ToolCalls));
    for (auto id : encode_str("ping")) {
        stream.push_back(id);
    }
    stream.push_back(*tok.token_id(kMistral5Args));
    for (auto id : encode_str("{}")) {
        stream.push_back(id);
    }
    stream.push_back(*tok.token_id(kMistral5Eos));

    auto parser = Mistral5Parser::create(tok);
    ASSERT_TRUE(parser);
    std::string reasoning;
    std::string answer;
    std::vector<ToolCall> calls;
    int call_starts = 0;
    for (const std::int32_t id : stream) {
        auto step = parser->push(id);
        ASSERT_TRUE(step) << step.error().describe();
        if (step->part == Mistral5Parser::Part::Reasoning) {
            reasoning += step->text;
        } else if (step->part == Mistral5Parser::Part::Answer) {
            answer += step->text;
        }
        if (step->call_started) {
            ++call_starts;
        }
        for (const auto& c : step->tool_calls) {
            calls.push_back(c);
        }
    }
    EXPECT_TRUE(parser->done());
    EXPECT_FALSE(parser->malformed_tool_calls());
    EXPECT_EQ(reasoning, "step 1");
    EXPECT_EQ(answer, "hello world");
    EXPECT_EQ(call_starts, 2);
    ASSERT_EQ(calls.size(), 2U);
    EXPECT_EQ(calls[0].name, "get_weather");
    EXPECT_EQ(calls[0].arguments, R"({"city":"Turin"})");
    EXPECT_EQ(calls[1].name, "ping");
    EXPECT_EQ(calls[1].arguments, "{}");
}

TEST(Mistral5ParserTest, StopsOnClientStopSequenceAndClosesEarlyReasoning) {
    const test::TempDir dir;
    const BpeTokenizer tok = test::make_test_tekken_tokenizer(dir / "tekken.json");

    auto parser = Mistral5Parser::create(tok, {.stop_sequences = {"END"}});
    ASSERT_TRUE(parser);
    auto ids = tok.encode("hello END world", /*allow_special=*/false);
    ASSERT_TRUE(ids);
    std::string out;
    std::string hit;
    for (const std::int32_t id : *ids) {
        auto step = parser->push(id);
        ASSERT_TRUE(step);
        out += step->text;
        if (step->done) {
            hit = step->stop_sequence;
            break;
        }
    }
    EXPECT_EQ(out, "hello ");
    EXPECT_EQ(hit, "END");

    // Early cut inside [THINK] emits [/THINK] as closing token.
    auto cut = Mistral5Parser::create(tok);
    ASSERT_TRUE(cut);
    ASSERT_TRUE(cut->push(*tok.token_id(kMistral5ThinkOpen)));
    auto r = tok.encode("half thought", /*allow_special=*/false);
    ASSERT_TRUE(r);
    for (auto id : *r) {
        ASSERT_TRUE(cut->push(id));
    }
    const auto closing = cut->closing_tokens(tok);
    ASSERT_EQ(closing.size(), 1U);
    EXPECT_EQ(closing[0], *tok.token_id(kMistral5ThinkClose));
}

TEST(Mistral5ParserTest, FlushesStopPrefixBeforeToolCallsAndStopsOnTailMatch) {
    const test::TempDir dir;
    const BpeTokenizer tok = test::make_test_tekken_tokenizer(dir / "tekken.json");

    // Partial stop-sequence prefix held right before [TOOL_CALLS] stays Part::Answer.
    auto parser = Mistral5Parser::create(tok, {.stop_sequences = {"END"}});
    ASSERT_TRUE(parser);
    std::vector<std::int32_t> seq;
    auto append = [&](std::string_view text) {
        auto ids = tok.encode(text, /*allow_special=*/false);
        ASSERT_TRUE(ids);
        seq.insert(seq.end(), ids->begin(), ids->end());
    };
    append("hello EN");
    const std::int32_t tc_id = *tok.token_id(kMistral5ToolCalls);
    seq.push_back(tc_id);
    append("ping");
    seq.push_back(*tok.token_id(kMistral5Args));
    append("{}");
    seq.push_back(*tok.token_id(kMistral5Eos));

    std::string streamed_answer;
    bool saw_flushed_answer_on_tool_call = false;
    std::vector<ToolCall> calls;
    for (const std::int32_t id : seq) {
        auto step = parser->push(id);
        ASSERT_TRUE(step) << step.error().describe();
        if (id == tc_id) {
            EXPECT_TRUE(step->call_started);
            EXPECT_FALSE(step->done);
            EXPECT_EQ(step->part, Mistral5Parser::Part::Answer);
            EXPECT_EQ(step->text, "EN");
            saw_flushed_answer_on_tool_call = true;
        }
        if (step->part == Mistral5Parser::Part::Answer) {
            streamed_answer += step->text;
        }
        for (const auto& c : step->tool_calls) {
            calls.push_back(c);
        }
    }
    EXPECT_TRUE(saw_flushed_answer_on_tool_call);
    EXPECT_EQ(streamed_answer, "hello EN");
    ASSERT_EQ(calls.size(), 1U);
    EXPECT_EQ(calls[0].name, "ping");

    // Stop sequence matched on flushed UTF-8 tail at [TOOL_CALLS] stops without starting a call.
    const std::string replacement = "\xEF\xBF\xBD";
    auto stop_tail = Mistral5Parser::create(tok, {.stop_sequences = {replacement}});
    ASSERT_TRUE(stop_tail);
    auto ok_prefix = tok.encode("ok ", /*allow_special=*/false);
    ASSERT_TRUE(ok_prefix);
    std::string prefix_out;
    for (const std::int32_t id : *ok_prefix) {
        auto step = stop_tail->push(id);
        ASSERT_TRUE(step);
        if (step->part == Mistral5Parser::Part::Answer) {
            prefix_out += step->text;
        }
    }
    // Single incomplete UTF-8 lead byte 0xC3 (195) sits at token 40 + 195 = 235.
    auto lead = stop_tail->push(40 + 0xC3);
    ASSERT_TRUE(lead);
    EXPECT_FALSE(lead->done);
    auto at_tc = stop_tail->push(tc_id);
    ASSERT_TRUE(at_tc);
    EXPECT_TRUE(at_tc->done);
    EXPECT_FALSE(at_tc->call_started);
    EXPECT_EQ(at_tc->part, Mistral5Parser::Part::Answer);
    EXPECT_EQ(at_tc->stop_sequence, replacement);
    EXPECT_EQ(prefix_out + at_tc->text, "ok ");
}

} // namespace
} // namespace macinfer::tokenizer
