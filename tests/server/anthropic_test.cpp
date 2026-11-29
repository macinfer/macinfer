// Tests for the Anthropic Messages layer of `macinfer serve` (server/anthropic.hpp): requests
// in DeepSeek Harness's shape become DeepSeek-V4 messages, and the event streams pass the
// rules that dsh checks (stream_checker.hpp).
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include "server/anthropic.hpp"
#include "server/stream_checker.hpp"
#include "tokenizer/deepseek_chat.hpp"

namespace macinfer::server {
namespace {

using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using Role = ChatMessage::Role;

// A request as dsh's DeepSeek adapter sends it on the second step of a tool round: the whole
// conversation, the tools, thinking with an effort, and dsh's own extra fields.
constexpr std::string_view kToolRound = R"({
  "model": "deepseek-v4-flash",
  "stream": true,
  "max_tokens": 8192,
  "thinking": {"type": "enabled"},
  "output_config": {"effort": "high"},
  "system": "You are a coding agent.",
  "tools": [
    {"name": "bash", "description": "Run a command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}},
                      "required": ["command"]}},
    {"name": "later", "description": "Loaded later.", "input_schema": {}, "defer_loading": true},
    {"type": "web_search_20250305", "name": "web_search"}
  ],
  "messages": [
    {"role": "user", "content": "List the files."},
    {"role": "assistant", "content": [
      {"type": "thinking", "thinking": "Use ls.", "signature": "msg_0123456789abcdef01234567"},
      {"type": "text", "text": "Listing."},
      {"type": "tool_use", "id": "toolu_0123456789abcdef01234567_0", "name": "bash",
       "input": {"command": "ls -la", "timeout": 30}}
    ]},
    {"role": "user", "content": [
      {"type": "tool_result", "tool_use_id": "toolu_0123456789abcdef01234567_0",
       "content": [{"type": "text", "text": "a.txt"}, {"type": "image", "source": {}}]},
      {"type": "text", "text": "Now count them.", "cache_control": {"type": "ephemeral"}}
    ]}
  ],
  "metadata": {"user_id": "x"},
  "dsh_session_log": {"entries": []},
  "dsh_plugin_packages": []
})";

TEST(AnthropicRequest, MapsADshToolRound) {
    auto request = parse_messages_request(kToolRound);
    ASSERT_TRUE(request) << request.error().message;
    EXPECT_EQ(request->model, "deepseek-v4-flash");
    EXPECT_TRUE(request->stream);
    EXPECT_EQ(request->max_tokens, 8192);
    EXPECT_TRUE(request->chat.thinking);
    EXPECT_EQ(request->chat.reasoning_effort, "high");
    EXPECT_FALSE(request->chat.drop_thinking) << "a conversation must only grow at its end";

    const auto& messages = request->messages;
    ASSERT_EQ(messages.size(), 4U);
    ASSERT_EQ(request->answer_keys.size(), 4U);
    EXPECT_EQ(messages[0].role, Role::System);
    EXPECT_EQ(messages[0].content, "You are a coding agent.");
    // The deferred tool and the API's own web search tool are not shown.
    ASSERT_EQ(messages[0].tools.size(), 1U);
    EXPECT_EQ(messages[0].tools[0],
              R"({"name": "bash", "description": "Run a command.", "parameters": {"type": )"
              R"("object", "properties": {"command": {"type": "string"}}, "required": )"
              R"(["command"]}})");

    EXPECT_EQ(messages[2].role, Role::Assistant);
    EXPECT_EQ(messages[2].thinking, "Use ls.");
    EXPECT_EQ(messages[2].content, "Listing.");
    ASSERT_EQ(messages[2].tool_calls.size(), 1U);
    EXPECT_EQ(messages[2].tool_calls[0].name, "bash");
    EXPECT_EQ(messages[2].tool_calls[0].arguments, R"({"command": "ls -la", "timeout": 30})");
    EXPECT_EQ(request->answer_keys[2], "msg_0123456789abcdef01234567");
    EXPECT_EQ(request->answer_keys[1], "");

    ASSERT_EQ(messages[3].blocks.size(), 2U);
    EXPECT_EQ(messages[3].blocks[0].kind, ContentBlock::Kind::ToolResult);
    EXPECT_EQ(messages[3].blocks[0].text, "a.txt\n\n[Unsupported image]");
    EXPECT_EQ(messages[3].blocks[1].text, "Now count them.");

    // The messages render: the tools section, the call in DSML, the result block.
    auto prompt = tokenizer::render_deepseek_v4(request->messages, request->chat);
    ASSERT_TRUE(prompt) << prompt.error().describe();
    EXPECT_NE(prompt->find("## Tools"), std::string::npos);
    EXPECT_NE(prompt->find("<｜DSML｜parameter name=\"command\" string=\"true\">ls -la"),
              std::string::npos);
    EXPECT_NE(prompt->find("<｜DSML｜parameter name=\"timeout\" string=\"false\">30"),
              std::string::npos);
    EXPECT_NE(prompt->find("<tool_result>a.txt\n\n[Unsupported image]</tool_result>\n\nNow count"),
              std::string::npos);
    EXPECT_TRUE(prompt->ends_with("<｜Assistant｜><think>"));
}

TEST(AnthropicRequest, JoinsSystemBlocksAndUserTurnsInARow) {
    auto request = parse_messages_request(R"({
      "max_tokens": 10,
      "system": [{"type": "text", "text": "One."}, {"type": "text", "text": "Two."}],
      "messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]})");
    ASSERT_TRUE(request) << request.error().message;
    ASSERT_EQ(request->messages.size(), 2U);
    EXPECT_EQ(request->messages[0].content, "One.\n\nTwo.");
    EXPECT_EQ(request->messages[1].blocks.size(), 2U);
    EXPECT_FALSE(request->chat.thinking) << "without a thinking field: chat mode";
    EXPECT_FALSE(request->stream);
}

TEST(AnthropicRequest, RefusesWhatItCannotServe) {
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"not json", "the body is not a JSON object"},
        {R"({"messages": [{"role": "user", "content": "a"}]})", "max_tokens"},
        {R"({"max_tokens": 0, "messages": [{"role": "user", "content": "a"}]})", "max_tokens"},
        {R"({"max_tokens": 5, "messages": []})", "messages"},
        {R"({"max_tokens": 5, "messages": [{"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"}]})",
         "last message"},
        {R"({"max_tokens": 5, "output_config": {"effort": "huge"},
            "messages": [{"role": "user", "content": "a"}]})",
         "effort"},
        {R"({"max_tokens": 5, "stop_sequences": [""],
            "messages": [{"role": "user", "content": "a"}]})",
         "stop_sequences"},
    };
    for (const auto& [body, word] : cases) {
        auto request = parse_messages_request(body);
        ASSERT_FALSE(request) << body;
        EXPECT_EQ(request.error().status, 400);
        EXPECT_NE(request.error().message.find(word), std::string::npos) << request.error().message;
    }
    const auto json = nlohmann::json::parse(error_body(invalid_request("bad")));
    EXPECT_EQ(json["type"], "error");
    EXPECT_EQ(json["error"]["type"], "invalid_request_error");
    EXPECT_EQ(json["error"]["message"], "bad");
}

// A full answer: reasoning, text and two tool calls. The stream passes dsh's checks, the
// signature and the tool ids lead back to the message id, and message() holds the same.
TEST(MessageStream, StreamsAnAnswerThatDshAccepts) {
    MessageStream stream("msg_00112233445566778899aabb", "deepseek-v4-flash");
    std::string sse = MessageStream::keepalive();
    sse += stream.start(120, 8000);
    sse += MessageStream::ping();
    sse += stream.reasoning("Two ");
    sse += stream.reasoning("files.");
    sse += stream.answer("Counting ");
    sse += stream.answer("them.");
    const std::vector<tokenizer::ToolCall> calls = {
        {"", "bash", R"({"command": "ls | wc -l"})"},
        {"", "bash", R"({"command": "du", "flags": ["-s", "-h"]})"}};
    sse += stream.tool_calls(calls);
    sse += stream.finish("tool_use", "", 42);

    const auto checked = test::check_stream(sse);
    ASSERT_EQ(checked.error, "") << sse;
    EXPECT_EQ(checked.usage["input_tokens"], 120);
    EXPECT_EQ(checked.usage["cache_read_input_tokens"], 8000);
    EXPECT_EQ(checked.reasoning, "Two files.");
    EXPECT_EQ(checked.signature, stream.id());
    EXPECT_EQ(checked.text, "Counting them.");
    ASSERT_EQ(checked.tool_uses.size(), 2U);
    EXPECT_EQ(checked.tool_uses[1].input["flags"][1], "-h");
    EXPECT_EQ(checked.stop_reason, "tool_use");
    EXPECT_EQ(checked.output_tokens, 42);

    std::vector<std::string> ids;
    for (const auto& use : checked.tool_uses) {
        ids.push_back(use.id);
    }
    EXPECT_EQ(answer_key("", ids), stream.id()) << "the tool ids lead back to the message";
    EXPECT_EQ(answer_key(checked.signature, {}), stream.id());

    const auto message = stream.message();
    EXPECT_EQ(message["content"].size(), 4U);
    EXPECT_EQ(message["content"][0]["signature"], stream.id());
    EXPECT_EQ(message["stop_reason"], "tool_use");
    EXPECT_EQ(message["usage"]["output_tokens"], 42);
}

// An answer with no text gets an empty text block, because dsh retries an empty answer. A stop
// sequence goes into message_delta.
TEST(MessageStream, AnEmptyAnswerStillHasABlock) {
    MessageStream stream(new_message_id(), "m");
    EXPECT_EQ(stream.id().size(), 4U + 24U);
    std::string sse = stream.start(5, 0);
    sse += stream.finish("stop_sequence", "\nUser:", 3);
    const auto checked = test::check_stream(sse);
    ASSERT_EQ(checked.error, "") << sse;
    EXPECT_EQ(checked.text, "");
    EXPECT_EQ(checked.stop_sequence, "\nUser:");
}

// The checker itself refuses what dsh refuses.
TEST(StreamChecker, RefusesBrokenStreams) {
    MessageStream stream("msg_00112233445566778899aabb", "m");
    const std::string start = stream.start(1, 0);
    EXPECT_NE(test::check_stream(MessageStream::ping() + start).error, "")
        << "a ping before message_start";
    EXPECT_NE(test::check_stream(start + stream.answer("x")).error, "") << "no message_stop";
    EXPECT_NE(test::check_stream(start + stream.error(api_error("engine"))).error, "");
}

} // namespace
} // namespace macinfer::server
