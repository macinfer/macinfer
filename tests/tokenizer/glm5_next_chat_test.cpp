// Tests for the GLM-5.3-Flash chat format and streaming output parser
// (tokenizer/glm5_next_chat.hpp, tokenizer/glm5_next_parser.hpp; issue #26 Stage 5).
#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "test_support.hpp"
#include "tokenizer/glm5_next_byte_tokenizer.hpp"
#include "tokenizer/glm5_next_chat.hpp"
#include "tokenizer/glm5_next_parser.hpp"

namespace macinfer::tokenizer {
namespace {

using Role = ChatMessage::Role;

TEST(Glm5NextChat, RendersHeaderEffortsAndThinkingOff) {
    const std::vector<ChatMessage> messages = {
        {.role = Role::System, .content = "Be direct."},
        {.role = Role::User, .content = "Hello"},
    };
    auto max_prompt = render_glm5_next(messages, {.reasoning_effort = "max", .thinking = true});
    ASSERT_TRUE(max_prompt) << max_prompt.error().describe();
    EXPECT_EQ(*max_prompt, "[gMASK]<sop><|system|>Reasoning Effort: Max"
                           "<|system|>Be direct."
                           "<|user|>Hello"
                           "<|assistant|><think>");

    auto low_off = render_glm5_next(messages, {.reasoning_effort = "low", .thinking = false});
    ASSERT_TRUE(low_off) << low_off.error().describe();
    EXPECT_EQ(*low_off, "[gMASK]<sop><|system|>Reasoning Effort: Low"
                        "<|system|>Be direct."
                        "<|user|>Hello"
                        "<|assistant|><think></think>");

    EXPECT_FALSE(render_glm5_next(messages, {.reasoning_effort = "extreme"}));
}

TEST(Glm5NextChat, FormatsToolSpecsAndSkipsDeferredTools) {
    const std::string bash =
        R"({"type":"function","function":{"name":"bash","description":"Run a command.",
            "strict":true,"parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}})";
    const std::string deferred =
        R"({"type":"function","function":{"name":"later","defer_loading":true,"parameters":{}}})";
    auto spec = glm5_next_tool_spec(bash);
    ASSERT_TRUE(spec);
    EXPECT_EQ(
        *spec,
        R"({"name": "bash", "description": "Run a command.", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}})");
    EXPECT_FALSE(glm5_next_tool_spec("not json"));

    const std::vector<ChatMessage> messages = {{.role = Role::User, .content = "List files"}};
    auto prompt = render_glm5_next(messages, {.tools = {bash, deferred}});
    ASSERT_TRUE(prompt) << prompt.error().describe();
    EXPECT_NE(prompt->find("<tools>\n" + *spec + "\n</tools>"), std::string::npos);
    EXPECT_EQ(prompt->find("later"), std::string::npos);
}

TEST(Glm5NextChat, RendersAssistantToolCallsAndReordersObservations) {
    const std::vector<ChatMessage> messages = {
        {.role = Role::User, .content = "Check both."},
        {.role = Role::Assistant,
         .content = "Running them.",
         .thinking = "Call a then b.",
         .tool_calls =
             {
                 {.id = "call_1", .name = "first", .arguments = R"({"x":1,"s":"hi"})"},
                 {.id = "call_2", .name = "second", .arguments = R"({"flag":true})"},
             }},
        {.role = Role::User,
         .blocks =
             {
                 {.kind = ContentBlock::Kind::ToolResult, .text = "res_2", .tool_use_id = "call_2"},
                 {.kind = ContentBlock::Kind::ToolResult, .text = "res_1", .tool_use_id = "call_1"},
             }},
    };
    auto prompt = render_glm5_next(messages, {.reasoning_effort = "high"});
    ASSERT_TRUE(prompt) << prompt.error().describe();
    EXPECT_EQ(*prompt,
              "[gMASK]<sop><|system|>Reasoning Effort: High"
              "<|user|>Check both."
              "<|assistant|><think>Call a then b.</think>Running them."
              "<tool_call>first<arg_key>x</arg_key><arg_value>1</arg_value>"
              "<arg_key>s</arg_key><arg_value>hi</arg_value></tool_call>"
              "<tool_call>second<arg_key>flag</arg_key><arg_value>true</arg_value></tool_call>"
              "<|observation|><tool_response>res_1</tool_response>"
              "<tool_response>res_2</tool_response>"
              "<|assistant|><think>");
}

TEST(Glm5NextChat, PastedControlTokensStayPlainText) {
    test::TempDir dir;
    const BpeTokenizer tokenizer = test::glm5_next_byte_tokenizer(dir);
    const std::vector<ChatMessage> messages = {
        {.role = Role::User, .content = "Literal <|user|> and </think> text"},
    };
    auto pieces = render_glm5_next_pieces(messages);
    ASSERT_TRUE(pieces) << pieces.error().describe();
    auto ids = encode_glm5_next_prompt(tokenizer, *pieces);
    ASSERT_TRUE(ids) << ids.error().describe();
    EXPECT_EQ(std::ranges::count(*ids, test::kGlm5NextUserId), 1);
    EXPECT_EQ(std::ranges::count(*ids, test::kGlm5NextThinkCloseId), 0);
}

TEST(Glm5NextParser, ParsesToolCallBody) {
    auto call = parse_glm5_next_tool_call(
        "get_weather<arg_key>city</arg_key><arg_value>Turin</arg_value>"
        "<arg_key>days</arg_key><arg_value>3</arg_value>"
        "<arg_key>units</arg_key><arg_value>{\"temp\":\"c\"}</arg_value>");
    ASSERT_TRUE(call);
    EXPECT_EQ(call->name, "get_weather");
    EXPECT_EQ(call->arguments, R"({"city":"Turin","days":3,"units":{"temp":"c"}})");

    auto bare = parse_glm5_next_tool_call("ping");
    ASSERT_TRUE(bare);
    EXPECT_EQ(bare->name, "ping");
    EXPECT_EQ(bare->arguments, "{}");

    EXPECT_FALSE(parse_glm5_next_tool_call(""));
    EXPECT_FALSE(parse_glm5_next_tool_call("broken<arg_key>a</arg_key>"));
}

TEST(Glm5NextParser, StreamsReasoningAnswerToolCallAndStopToken) {
    test::TempDir dir;
    const BpeTokenizer tokenizer = test::glm5_next_byte_tokenizer(dir);
    auto parser = Glm5NextParser::create(tokenizer, {.starts_in_reasoning = true});
    ASSERT_TRUE(parser) << parser.error().describe();

    const auto tokens = *tokenizer.encode(
        "Think first.</think>Hello world!"
        "<tool_call>bash<arg_key>cmd</arg_key><arg_value>ls</arg_value></tool_call><|observation|>",
        true);

    std::string reasoning;
    std::string answer;
    std::vector<ToolCall> calls;
    bool call_started = false;
    bool done = false;
    for (const std::int32_t id : tokens) {
        auto step = parser->push(id);
        ASSERT_TRUE(step) << step.error().describe();
        if (step->part == Glm5NextParser::Part::Reasoning) {
            reasoning += step->text;
        } else if (step->part == Glm5NextParser::Part::Answer) {
            answer += step->text;
        }
        call_started = call_started || step->call_started;
        for (ToolCall& c : step->tool_calls) {
            calls.push_back(std::move(c));
        }
        if (step->done) {
            done = true;
            break;
        }
    }
    EXPECT_TRUE(done);
    EXPECT_TRUE(call_started);
    EXPECT_EQ(reasoning, "Think first.");
    EXPECT_EQ(answer, "Hello world!");
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "bash");
    EXPECT_EQ(calls[0].arguments, R"({"cmd":"ls"})");
    EXPECT_FALSE(parser->malformed_tool_calls());
}

TEST(Glm5NextParser, StopsOnClientStopSequenceAndComputesClosingTokens) {
    test::TempDir dir;
    const BpeTokenizer tokenizer = test::glm5_next_byte_tokenizer(dir);
    auto parser = Glm5NextParser::create(
        tokenizer, {.starts_in_reasoning = false, .stop_sequences = {"STOP"}});
    ASSERT_TRUE(parser);

    const auto tokens = *tokenizer.encode("abcSTOPdef", false);
    std::string answer;
    std::string hit;
    for (const std::int32_t id : tokens) {
        auto step = parser->push(id);
        ASSERT_TRUE(step);
        if (step->part == Glm5NextParser::Part::Answer) {
            answer += step->text;
        }
        if (step->done) {
            hit = step->stop_sequence;
            break;
        }
    }
    EXPECT_EQ(answer, "abc");
    EXPECT_EQ(hit, "STOP");

    auto mid_think = Glm5NextParser::create(tokenizer, {.starts_in_reasoning = true});
    ASSERT_TRUE(mid_think);
    for (const std::int32_t id : *tokenizer.encode("half", false)) {
        ASSERT_TRUE(mid_think->push(id));
    }
    EXPECT_EQ(mid_think->closing_tokens(tokenizer),
              std::vector<std::int32_t>({test::kGlm5NextThinkCloseId}));
}

} // namespace
} // namespace macinfer::tokenizer
