// Tests for the Anthropic Messages layer of `macinfer serve` (server/anthropic.hpp): the event
// streams pass the rules that DeepSeek Harness checks (stream_checker.hpp).
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include "server/anthropic.hpp"
#include "server/stream_checker.hpp"

namespace macinfer::server {
namespace {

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
