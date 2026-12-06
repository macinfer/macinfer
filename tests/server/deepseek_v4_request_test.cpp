// Tests for the DeepSeek-V4 format of the shared server (server/deepseek_v4/format.hpp): requests
// in DeepSeek Harness's and Claude Code's shapes become DeepSeek-V4 messages, with one system
// prompt, a line for each tool, and calls in Python's JSON.
#include <gtest/gtest.h>

#include <expected>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "server/deepseek_v4/format.hpp"
#include "server/shared/request.hpp"
#include "tokenizer/deepseek_chat.hpp"

namespace macinfer::server {
namespace {

using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using Role = ChatMessage::Role;

// A request as the DeepSeek-V4 format writes it: the shared parser reads it, and the format
// gives its messages and its thinking mode and effort.
struct Mapped {
    std::string model;
    bool stream = false;
    int max_tokens = 0;
    tokenizer::DeepseekChatOptions chat;
    std::vector<ChatMessage> messages;
    std::vector<std::string> answer_keys;
};

std::expected<Mapped, ApiError> parse_messages_request(std::string_view body) {
    const auto format = deepseek_v4::deepseek_format();
    auto request = shared::parse_messages_request(body, *format);
    if (!request) {
        return std::unexpected(request.error());
    }
    auto options = deepseek_v4::deepseek_options(*request);
    if (!options) {
        return std::unexpected(options.error());
    }
    auto conversation = deepseek_v4::deepseek_conversation(*request);
    return Mapped{.model = request->model,
                  .stream = request->stream,
                  .max_tokens = request->max_tokens,
                  .chat = *options,
                  .messages = std::move(conversation.messages),
                  .answer_keys = std::move(conversation.answer_keys)};
}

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

TEST(DeepseekV4Request, MapsADshToolRound) {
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

TEST(DeepseekV4Request, JoinsSystemBlocksAndUserTurnsInARow) {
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

// Claude Code sends a part of its system prompt as a message with the role "system" after the
// first user turn. The DeepSeek-V4 format has one system prompt, at the start, so the message's
// text joins it, and the user's turn stays the last message. The next request of the same
// conversation renders the first one's prompt, then more.
TEST(DeepseekV4Request, JoinsSystemRoleMessagesIntoTheSystemPrompt) {
    auto request = parse_messages_request(R"({
      "max_tokens": 10,
      "system": [{"type": "text", "text": "One."}],
      "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
      "messages": [
        {"role": "user", "content": "a"},
        {"role": "system", "content": [
          {"type": "text", "text": "Two.", "cache_control": {"type": "ephemeral"}}]}]})");
    ASSERT_TRUE(request) << request.error().message;
    ASSERT_EQ(request->messages.size(), 2U);
    ASSERT_EQ(request->answer_keys.size(), 2U);
    EXPECT_EQ(request->messages[0].role, Role::System);
    EXPECT_EQ(request->messages[0].content, "One.\n\nTwo.");
    EXPECT_EQ(request->messages[0].tools.size(), 1U);
    EXPECT_EQ(request->messages[1].role, Role::User);
    auto prompt = tokenizer::render_deepseek_v4(request->messages, request->chat);
    ASSERT_TRUE(prompt) << prompt.error().describe();
    const std::string turn =
        std::string(tokenizer::kDeepseekUser) + "a" + std::string(tokenizer::kDeepseekAssistant);
    const std::size_t turn_at = prompt->find(turn);
    ASSERT_NE(turn_at, std::string::npos) << *prompt;
    EXPECT_LT(prompt->find("One.\n\nTwo."), turn_at);

    auto next = parse_messages_request(R"({
      "max_tokens": 10,
      "system": [{"type": "text", "text": "One."}],
      "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
      "messages": [
        {"role": "user", "content": "a"},
        {"role": "system", "content": "Two."},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"}]})");
    ASSERT_TRUE(next) << next.error().message;
    auto next_prompt = tokenizer::render_deepseek_v4(next->messages, next->chat);
    ASSERT_TRUE(next_prompt) << next_prompt.error().describe();
    EXPECT_TRUE(next_prompt->starts_with(prompt->substr(0, turn_at + turn.size())))
        << *prompt << "\n---\n"
        << *next_prompt;

    // Without a system field, the message alone is the system prompt. The user turns around it
    // become one turn.
    auto alone = parse_messages_request(R"({"max_tokens": 10, "messages": [
      {"role": "user", "content": "a"}, {"role": "system", "content": "Two."},
      {"role": "user", "content": "b"}]})");
    ASSERT_TRUE(alone) << alone.error().message;
    ASSERT_EQ(alone->messages.size(), 2U);
    EXPECT_EQ(alone->messages[0].content, "Two.");
    EXPECT_EQ(alone->messages[1].blocks.size(), 2U);
}

// Claude Code's ToolSearch tool answers with tool_reference blocks, and the client sends the
// referenced tool with defer_loading. The tool stays out of the system prompt, and its line
// comes where the reference stands, in a <functions> block.
TEST(DeepseekV4Request, WritesReferencedToolsWhereTheReferenceStands) {
    auto request = parse_messages_request(R"({
      "max_tokens": 10,
      "tools": [
        {"name": "bash", "description": "Run a command.", "input_schema": {"type": "object"}},
        {"name": "ToolSearch", "description": "Find tools.", "input_schema": {"type": "object"}},
        {"name": "CronList", "description": "List jobs.", "defer_loading": true,
         "input_schema": {"type": "object", "properties": {}}}],
      "messages": [
        {"role": "user", "content": "List the jobs."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1_0",
          "name": "ToolSearch", "input": {"query": "select:CronList,bash"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1_0",
          "content": [{"type": "tool_reference", "tool_name": "CronList"},
                      {"type": "tool_reference", "tool_name": "bash"},
                      {"type": "text", "text": "Done."},
                      {"type": "tool_reference", "tool_name": "Missing"}]}]}]})");
    ASSERT_TRUE(request) << request.error().message;
    ASSERT_EQ(request->messages.size(), 4U);
    EXPECT_EQ(request->messages[0].tools.size(), 2U) << "the deferred tool is not in the list";
    const auto& blocks = request->messages[3].blocks;
    ASSERT_EQ(blocks.size(), 1U);
    EXPECT_EQ(blocks[0].kind, ContentBlock::Kind::ToolResult);
    EXPECT_EQ(blocks[0].text, "<functions>\n"
                              R"(<function>{"name": "CronList", "description": "List jobs.", )"
                              R"("parameters": {"type": "object", "properties": {}}}</function>)"
                              "\n"
                              R"(<function>{"name": "bash", "description": "Run a command.", )"
                              R"("parameters": {"type": "object"}}</function>)"
                              "\n</functions>\n\nDone.\n\n[Unknown tool Missing]");
    auto prompt = tokenizer::render_deepseek_v4(request->messages, request->chat);
    ASSERT_TRUE(prompt) << prompt.error().describe();

    // The next turn keeps the same tool reference, so its prompt starts with this turn's prompt.
    auto next = parse_messages_request(R"({
      "max_tokens": 10,
      "tools": [
        {"name": "bash", "description": "Run a command.", "input_schema": {"type": "object"}},
        {"name": "ToolSearch", "description": "Find tools.", "input_schema": {"type": "object"}},
        {"name": "CronList", "description": "List jobs.", "defer_loading": true,
         "input_schema": {"type": "object", "properties": {}}}],
      "messages": [
        {"role": "user", "content": "List the jobs."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1_0",
          "name": "ToolSearch", "input": {"query": "select:CronList,bash"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1_0",
          "content": [{"type": "tool_reference", "tool_name": "CronList"},
                      {"type": "tool_reference", "tool_name": "bash"},
                      {"type": "text", "text": "Done."},
                      {"type": "tool_reference", "tool_name": "Missing"}]}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_2_0",
          "name": "CronList", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_2_0",
          "content": "No jobs."}]}]})");
    ASSERT_TRUE(next) << next.error().message;
    auto next_prompt = tokenizer::render_deepseek_v4(next->messages, next->chat);
    ASSERT_TRUE(next_prompt) << next_prompt.error().describe();
    EXPECT_TRUE(next_prompt->starts_with(*prompt)) << *prompt << "\n---\n" << *next_prompt;
}

// Claude Code starts its system prompt with a billing block whose text changes from one
// conversation to the next. The block stays out, so two conversations share their start.
TEST(DeepseekV4Request, LeavesTheBillingBlockOutOfTheSystemPrompt) {
    const auto system_of = [](std::string_view header) {
        auto request = parse_messages_request(std::string(R"({"max_tokens": 10, "system": [
          {"type": "text", "text": ")") + std::string(header) +
                                              R"("},
          {"type": "text", "text": "One."}],
          "messages": [{"role": "user", "content": "a"}]})");
        return request ? request->messages[0].content : "error " + request.error().message;
    };
    EXPECT_EQ(
        system_of("x-anthropic-billing-header: cc_version=2.1.329.56c; cc_entrypoint=sdk-cli;"),
        "One.");
    EXPECT_EQ(
        system_of("x-anthropic-billing-header: cc_version=2.1.329.0a6; cc_entrypoint=sdk-cli;"),
        "One.");
    EXPECT_EQ(system_of("Zero."), "Zero.\n\nOne.") << "other blocks stay";

    // A billing-only system prompt leaves no empty system message.
    auto only_billing = parse_messages_request(R"({"max_tokens": 10,
      "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.329.56c;"}],
      "messages": [{"role": "user", "content": "a"}]})");
    ASSERT_TRUE(only_billing) << only_billing.error().message;
    ASSERT_EQ(only_billing->messages.size(), 1U);
    EXPECT_EQ(only_billing->messages[0].role, Role::User);

    // If real instructions follow the billing line in the same block or string, only the first
    // line leaves.
    auto multiline = parse_messages_request(R"({"max_tokens": 10,
      "system": [{"type": "text", "text": "x-anthropic-billing-header: v1\n\nKeep this."}],
      "messages": [{"role": "user", "content": "a"}]})");
    ASSERT_TRUE(multiline) << multiline.error().message;
    ASSERT_EQ(multiline->messages.size(), 2U);
    EXPECT_EQ(multiline->messages[0].content, "Keep this.");

    auto plain_string = parse_messages_request(R"({"max_tokens": 10,
      "system": "x-anthropic-billing-header: v1\n\nKeep this too.",
      "messages": [{"role": "user", "content": "a"}]})");
    ASSERT_TRUE(plain_string) << plain_string.error().message;
    ASSERT_EQ(plain_string->messages.size(), 2U);
    EXPECT_EQ(plain_string->messages[0].content, "Keep this too.");
}

// Null or wrong-typed optional JSON fields never throw nlohmann::json::type_error out of
// parse_messages_request(): valid requests keep working, and bad fields return 400.
TEST(DeepseekV4Request, HandlesNullAndWrongTypedOptionalFields) {
    auto request = parse_messages_request(R"({
      "max_tokens": 10,
      "stream": null,
      "thinking": {"type": null},
      "system": [{"type": "text", "text": null}, {"type": null}, {"type": "text", "text": "Ok."}],
      "tools": [
        {"name": "bash", "defer_loading": null, "input_schema": {"type": "object"}},
        {"name": "", "input_schema": {"type": "object"}}],
      "messages": [
        {"role": "user", "content": [
          {"type": "tool_result", "tool_use_id": null,
           "content": [{"type": "tool_reference", "tool_name": null},
                       {"type": "text", "text": null},
                       {"type": 123}]}]}]})");
    ASSERT_TRUE(request) << request.error().message;
    ASSERT_EQ(request->messages.size(), 2U);
    EXPECT_EQ(request->messages[0].tools.size(), 1U) << "null defer_loading stays loaded";
    EXPECT_EQ(request->messages[1].blocks[0].text, "[Unknown tool ]\n\n\n\n[Unsupported ]");

    for (const char* body : {
             R"({"max_tokens": 5, "messages": [{"role": null, "content": "a"}]})",
             R"({"max_tokens": 5, "output_config": {"effort": null},
               "messages": [{"role": "user", "content": "a"}]})",
             R"({"max_tokens": 5, "stop_sequences": 123,
               "messages": [{"role": "user", "content": "a"}]})",
         }) {
        auto refused = parse_messages_request(body);
        ASSERT_FALSE(refused) << body;
        EXPECT_EQ(refused.error().status, 400);
    }
}

TEST(DeepseekV4Request, RefusesWhatItCannotServe) {
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"not json", "the body is not a JSON object"},
        {R"({"max_tokens": 5, "messages": [{"role": "system", "content": "a"}]})", "last message"},
        {R"({"max_tokens": 5, "messages": [{"role": "system", "content": ""}]})", "last message"},
        {R"({"max_tokens": 5, "messages": [{"role": "tool", "content": "a"}]})", "role"},
        {R"({"max_tokens": 5, "messages": [{"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"}, {"role": "system", "content": "c"}]})",
         "last message"},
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

} // namespace
} // namespace macinfer::server
