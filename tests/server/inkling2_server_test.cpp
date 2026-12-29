// Tests for the server of `macinfer serve` with Inkling-2-Mini (server/inkling2/, milestone 10):
// the request mapping, the engine and the HTTP server, with a scripted fake model. They need
// no GPU and no weights, only Inkling-2-Mini's tokenizer for the engine and HTTP tests. Every
// stream must pass the rules that DeepSeek Harness checks (stream_checker.hpp).
#include <gtest/gtest.h>

#include "server/http_client.hpp"

#include <algorithm>
#include <chrono>
#include <format>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>

#include "server/family_fixture.hpp"
#include "server/inkling2/format.hpp"
#include "server/shared/answers.hpp"
#include "server/shared/control.hpp"
#include "server/shared/engine.hpp"
#include "server/shared/http.hpp"
#include "server/shared/request.hpp"
#include "server/stream_checker.hpp"
#include "test_support.hpp"
#include "tokenizer/inkling2_chat.hpp"

namespace macinfer::server::shared {
namespace {

// A request as the Inkling-2-Mini format reads it: the shared parser, then Inkling's effort
// and tools.
struct Mapped {
    std::string model;
    bool stream = false;
    int max_tokens = 0;
    std::vector<tokenizer::ChatMessage> messages;
    std::vector<std::string> answer_keys;
    tokenizer::Inkling2ChatOptions chat;
};

std::expected<Mapped, ApiError> parse(std::string_view body) {
    const auto format = inkling2::inkling2_format();
    auto request = parse_messages_request(body, *format);
    if (!request) {
        return std::unexpected(request.error());
    }
    auto effort = inkling2::inkling2_effort(*request);
    if (!effort) {
        return std::unexpected(effort.error());
    }
    return Mapped{.model = request->model,
                  .stream = request->stream,
                  .max_tokens = request->max_tokens,
                  .messages = request->messages,
                  .answer_keys = request->answer_keys,
                  .chat = {.reasoning_effort = *effort, .tools = request->tools}};
}

using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using Role = ChatMessage::Role;

// A request of a tool round, as DeepSeek Harness sends it: the system text, a tool, the user's
// message, the server's answer with its reasoning and a call, and the call's result.
TEST(Inkling2Request, MapsADshToolRound) {
    const auto request = parse(R"({"model": "inkling-2-mini",
      "max_tokens": 4096, "stream": true, "temperature": 0.6,
      "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"},
      "system": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}],
      "tools": [{"name": "bash", "description": "Run a command.",
                 "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}},
                {"name": "later", "defer_loading": true, "input_schema": {}},
                {"type": "web_search_20250305", "name": "web_search"}],
      "messages": [
        {"role": "user", "content": "List the files."},
        {"role": "assistant", "content": [
          {"type": "thinking", "thinking": "I run ls.", "signature": "msg_0123456789abcdef01234567"},
          {"type": "tool_use", "id": "toolu_0123456789abcdef01234567_0", "name": "bash",
           "input": {"command": "ls"}}]},
        {"role": "user", "content": [
          {"type": "tool_result", "tool_use_id": "toolu_0123456789abcdef01234567_0",
           "content": [{"type": "text", "text": "a.txt"}, {"type": "image"}]},
          {"type": "text", "text": "And now?"}]}]})");
    ASSERT_TRUE(request) << request.error().message;
    EXPECT_EQ(request->chat.reasoning_effort, "medium");
    ASSERT_EQ(request->chat.tools.size(), 1U) << "no deferred tool and no server tool";
    EXPECT_EQ(request->chat.tools[0],
              R"({"name":"bash","description":"Run a command.","parameters":{"type":"object",)"
              R"("properties":{"command":{"type":"string"}}}})");
    ASSERT_EQ(request->messages.size(), 4U);
    EXPECT_EQ(request->messages[0].role, Role::System);
    EXPECT_EQ(request->messages[0].content, "Be brief.");
    const ChatMessage& answer = request->messages[2];
    EXPECT_EQ(answer.thinking, "I run ls.");
    ASSERT_EQ(answer.tool_calls.size(), 1U);
    EXPECT_EQ(answer.tool_calls[0].arguments, R"({"command":"ls"})");
    const auto& blocks = request->messages[3].blocks;
    ASSERT_EQ(blocks.size(), 2U);
    EXPECT_EQ(blocks[0].kind, ContentBlock::Kind::ToolResult);
    EXPECT_EQ(blocks[0].text, "a.txt\n\n[Unsupported image]");
    EXPECT_EQ(blocks[1].text, "And now?");
    ASSERT_EQ(request->answer_keys.size(), 4U);
    EXPECT_EQ(request->answer_keys[2], "msg_0123456789abcdef01234567");
    EXPECT_TRUE(request->answer_keys[3].empty());
    // The whole request renders in Inkling's format.
    EXPECT_TRUE(tokenizer::render_inkling2(request->messages, request->chat));
}

// Claude Code sends a part of its system prompt as a message with the role "system" after the
// first user turn, and keeps it there in every later request. The message keeps its place, as
// the template writes it, so the next request renders the same text up to that point.
TEST(Inkling2Request, KeepsSystemRoleMessagesInPlace) {
    const auto request = parse(R"({"max_tokens": 10,
      "system": [{"type": "text", "text": "One."}],
      "messages": [
        {"role": "user", "content": "a"},
        {"role": "system", "content": [
          {"type": "text", "text": "Two.", "cache_control": {"type": "ephemeral"}}]}]})");
    ASSERT_TRUE(request) << request.error().message;
    ASSERT_EQ(request->messages.size(), 3U);
    ASSERT_EQ(request->answer_keys.size(), 3U);
    EXPECT_EQ(request->messages[0].content, "One.");
    EXPECT_EQ(request->messages[1].role, Role::User);
    EXPECT_EQ(request->messages[2].role, Role::System);
    EXPECT_EQ(request->messages[2].content, "Two.");
    const auto prompt = tokenizer::render_inkling2(request->messages, request->chat);
    ASSERT_TRUE(prompt);
    const std::string end(tokenizer::kInkling2EndMessage);
    const std::string text(tokenizer::kInkling2Text);
    const std::string turns = std::string(tokenizer::kInkling2User) + text + "a" + end +
                              std::string(tokenizer::kInkling2System) + text + "Two." + end;
    const std::size_t turns_at = prompt->find(turns);
    ASSERT_NE(turns_at, std::string::npos) << *prompt;

    const auto next = parse(R"({"max_tokens": 10,
      "system": [{"type": "text", "text": "One."}],
      "messages": [
        {"role": "user", "content": "a"},
        {"role": "system", "content": "Two."},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "t", "signature": ""},
                                          {"type": "text", "text": "b"}]},
        {"role": "user", "content": "c"}]})");
    ASSERT_TRUE(next) << next.error().message;
    const auto next_prompt = tokenizer::render_inkling2(next->messages, next->chat);
    ASSERT_TRUE(next_prompt);
    EXPECT_TRUE(next_prompt->starts_with(prompt->substr(0, turns_at + turns.size())))
        << *prompt << "\n---\n"
        << *next_prompt;

    // User turns with a system message between them stay two turns. An empty system message
    // is skipped.
    const auto between = parse(R"({"max_tokens": 10, "messages": [
      {"role": "user", "content": "a"}, {"role": "system", "content": "Two."},
      {"role": "system", "content": ""}, {"role": "user", "content": "b"}]})");
    ASSERT_TRUE(between) << between.error().message;
    ASSERT_EQ(between->messages.size(), 3U);
    EXPECT_EQ(between->messages[1].role, Role::System);
}

// Claude Code's ToolSearch tool answers with tool_reference blocks, and the client sends the
// referenced tool with defer_loading. Its spec comes where the reference stands, in a
// <functions> block, and the tool joins the tools' message.
TEST(Inkling2Request, WritesReferencedToolsWhereTheReferenceStands) {
    const auto request = parse(R"({"max_tokens": 10,
      "tools": [
        {"name": "bash", "description": "Run a command.", "input_schema": {"type": "object"}},
        {"name": "ToolSearch", "description": "Find tools.", "input_schema": {"type": "object"}},
        {"name": "CronList", "description": "List jobs.", "defer_loading": true,
         "input_schema": {"type": "object", "properties": {}}},
        {"name": "Later", "description": "Not loaded.", "defer_loading": true,
         "input_schema": {"type": "object"}}],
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
    // The referenced deferred tool joins the tools' message, and the other one does not.
    ASSERT_EQ(request->chat.tools.size(), 3U);
    EXPECT_NE(request->chat.tools[2].find("CronList"), std::string::npos);
    ASSERT_EQ(request->messages.size(), 3U);
    const auto& blocks = request->messages[2].blocks;
    ASSERT_EQ(blocks.size(), 1U);
    EXPECT_EQ(blocks[0].kind, ContentBlock::Kind::ToolResult);
    EXPECT_EQ(blocks[0].text,
              "<functions>\n"
              R"(<function>{"description":"List jobs.","name":"CronList",)"
              R"("parameters":{"properties":{},"type":"object"},"type":"function"}</function>)"
              "\n"
              R"(<function>{"description":"Run a command.","name":"bash",)"
              R"("parameters":{"type":"object"},"type":"function"}</function>)"
              "\n</functions>\n\nDone.\n\n[Unknown tool Missing]");
    const auto prompt = tokenizer::render_inkling2(request->messages, request->chat);
    ASSERT_TRUE(prompt) << prompt.error().describe();

    // The next turn keeps the same referenced tool, so its prompt starts with this turn's prompt.
    const auto next = parse(R"({"max_tokens": 10,
      "tools": [
        {"name": "bash", "description": "Run a command.", "input_schema": {"type": "object"}},
        {"name": "ToolSearch", "description": "Find tools.", "input_schema": {"type": "object"}},
        {"name": "CronList", "description": "List jobs.", "defer_loading": true,
         "input_schema": {"type": "object", "properties": {}}},
        {"name": "Later", "description": "Not loaded.", "defer_loading": true,
         "input_schema": {"type": "object"}}],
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
    const auto next_prompt = tokenizer::render_inkling2(next->messages, next->chat);
    ASSERT_TRUE(next_prompt) << next_prompt.error().describe();
    EXPECT_TRUE(next_prompt->starts_with(*prompt)) << *prompt << "\n---\n" << *next_prompt;
}

// Claude Code starts its system prompt with a billing block whose text changes from one
// conversation to the next. The block stays out, so two conversations share their start.
TEST(Inkling2Request, LeavesTheBillingBlockOutOfTheSystemMessage) {
    const auto system_of = [](std::string_view header) {
        auto request = parse(std::string(R"({"max_tokens": 10, "system": [
          {"type": "text", "text": ")") +
                             std::string(header) +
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
    const auto only_billing = parse(R"({"max_tokens": 10,
      "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.329.56c;"}],
      "messages": [{"role": "user", "content": "a"}]})");
    ASSERT_TRUE(only_billing) << only_billing.error().message;
    ASSERT_EQ(only_billing->messages.size(), 1U);
    EXPECT_EQ(only_billing->messages[0].role, Role::User);

    // If real instructions follow the billing line in the same block or string, only the first
    // line leaves.
    const auto multiline = parse(R"({"max_tokens": 10,
      "system": [{"type": "text", "text": "x-anthropic-billing-header: v1\n\nKeep this."}],
      "messages": [{"role": "user", "content": "a"}]})");
    ASSERT_TRUE(multiline) << multiline.error().message;
    ASSERT_EQ(multiline->messages.size(), 2U);
    EXPECT_EQ(multiline->messages[0].content, "Keep this.");

    const auto plain_string = parse(R"({"max_tokens": 10,
      "system": "x-anthropic-billing-header: v1\n\nKeep this too.",
      "messages": [{"role": "user", "content": "a"}]})");
    ASSERT_TRUE(plain_string) << plain_string.error().message;
    ASSERT_EQ(plain_string->messages.size(), 2U);
    EXPECT_EQ(plain_string->messages[0].content, "Keep this too.");
}

// Null or wrong-typed optional JSON fields never throw nlohmann::json::type_error out of
// the parser: valid requests keep working, and bad fields return 400.
TEST(Inkling2Request, HandlesNullAndWrongTypedOptionalFields) {
    const auto request = parse(R"({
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
    ASSERT_EQ(request->chat.tools.size(), 1U) << "null defer_loading stays loaded";
    EXPECT_EQ(request->messages[1].blocks[0].text, "[Unknown tool ]\n\n\n\n[Unsupported ]");

    for (const char* body : {
             R"({"max_tokens": 5, "messages": [{"role": null, "content": "a"}]})",
             R"({"max_tokens": 5, "output_config": {"effort": null},
               "messages": [{"role": "user", "content": "a"}]})",
             R"({"max_tokens": 5, "stop_sequences": 123,
               "messages": [{"role": "user", "content": "a"}]})",
         }) {
        const auto refused = parse(body);
        ASSERT_FALSE(refused) << body;
        EXPECT_EQ(refused.error().status, 400);
    }
}

// The effort: high by default, none with thinking disabled. An image in the user's turn becomes
// text, and the requests that the server cannot answer get 400.
TEST(Inkling2Request, EffortsBlocksAndRefusals) {
    const auto effort = [](std::string_view fields) {
        auto request = parse(std::string(R"({"max_tokens": 5, )") + std::string(fields) +
                             R"("messages": [{"role": "user", "content": "Hi"}]})");
        return request ? request->chat.reasoning_effort : "error " + request.error().message;
    };
    EXPECT_EQ(effort(""), "high");
    EXPECT_EQ(effort(R"("thinking": {"type": "enabled", "budget_tokens": 2048}, )"), "high");
    EXPECT_EQ(effort(R"("output_config": {"effort": "max"}, )"), "max");
    EXPECT_EQ(effort(R"("thinking": {"type": "disabled"}, "output_config": {"effort": "low"}, )"),
              "none");
    EXPECT_EQ(effort(R"("output_config": {"effort": "xhigh"}, )"), "xhigh") << "Inkling's own name";
    EXPECT_TRUE(effort(R"("output_config": {"effort": "huge"}, )").starts_with("error"));

    const auto image = parse(R"({"max_tokens": 5, "messages": [{"role": "user",
      "content": [{"type": "image", "source": {}}, {"type": "text", "text": "What is it?"}]}]})");
    ASSERT_TRUE(image);
    ASSERT_EQ(image->messages.size(), 1U);
    EXPECT_EQ(image->messages[0].blocks[0].text, "[Unsupported image]");
    EXPECT_EQ(image->messages[0].blocks[0].kind, ContentBlock::Kind::Text);

    for (const char* body : {
             R"({"messages": [{"role": "user", "content": "Hi"}]})",
             R"({"max_tokens": 5, "messages": []})",
             R"({"max_tokens": 5, "messages": [{"role": "user", "content": "Hi"},
               {"role": "assistant", "content": "Hello"}]})",
             R"({"max_tokens": 5, "messages": [{"role": "user", "content": "Hi"},
               {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "x",
                 "input": [1]}]}, {"role": "user", "content": "?"}]})",
             R"({"max_tokens": 5, "stop_sequences": [""],
               "messages": [{"role": "user", "content": "Hi"}]})",
             R"({"max_tokens": 5, "messages": [{"role": "system", "content": "Hi"}]})",
             R"({"max_tokens": 5, "messages": [{"role": "tool", "content": "Hi"}]})",
             R"({"max_tokens": 5, "messages": [{"role": "user", "content": "Hi"},
               {"role": "assistant", "content": "Hello"}, {"role": "system", "content": "!"}]})",
             R"({"max_tokens": 5, "messages": [{"role": "user", "content": "Hi"},
               {"role": "assistant", "content": "One"}, {"role": "system", "content": "Note"},
               {"role": "assistant", "content": "Two"}, {"role": "user", "content": "End"}]})",
         }) {
        const auto refused = parse(body);
        ASSERT_FALSE(refused) << body;
        EXPECT_EQ(refused.error().status, 400);
    }
}

// The body of POST /macinfer/v1/model: Inkling-2-Mini has no cache-aware routing, so a cache
// bonus other than 0 is an error.
TEST(Inkling2Request, ModelRequests) {
    auto request = parse_model_request(R"({"path": "/m", "cache_gb": 6, "cache_bonus": 0,
      "context": 32768})",
                                       false);
    ASSERT_TRUE(request);
    EXPECT_EQ(request->path, "/m");
    EXPECT_EQ(request->cache_gb, 6.0);
    EXPECT_EQ(request->context, 32768);
    EXPECT_FALSE(parse_model_request(R"({"cache_bonus": 0.32})", false));
    EXPECT_FALSE(parse_model_request(R"({"bonus": 1})", false)) << "an unknown field";
}

std::expected<MessagesRequest, ApiError> parse_request(std::string_view body) {
    return parse_messages_request(body, *inkling2::inkling2_format());
}

class Inkling2Server : public Inkling2Fixture {};

// The model's turn as it writes it. Its JSON has spaces, which the template does not write.
constexpr std::string_view kToolAnswer =
    "<|message_model|><|content_thinking|>I should run ls.<|end_message|>"
    "<|message_model|><|content_text|>Let me check.<|end_message|>"
    "<|message_model|>bash<|content_invoke_tool_json|>"
    "{\"name\": \"bash\", \"args\": {\"command\": \"ls\"}}<|end_message|>"
    "<|content_model_end_sampling|>";

// The engine reads the prompt, streams the reasoning, the answer text and the call, and keeps
// the answer's tokens. The client then sends the answer back with a tool result: the spliced
// prompt extends what the model read, so the engine reads only the end token and the new turn.
TEST_F(Inkling2Server, ATurnReusesTheModelsOwnTokens) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/false), answers);

    const std::string tools =
        R"("tools": [{"name": "bash", "description": "Run.", "input_schema": {"type": "object"}}],)";
    auto request =
        parse_request(R"({"max_tokens": 100, "system": "Be brief.", )" + tools +
                      R"("messages": [{"role": "user", "content": "List the files."}]})");
    ASSERT_TRUE(request);
    auto prompt = format().prompt_tokens(*request, *tokenizer_, answers);
    ASSERT_TRUE(prompt) << prompt.error().describe();
    // The tools, the system prompt and the effort end where the user's message starts.
    ASSERT_GT(prompt->base, 1U);
    EXPECT_EQ(prompt->tokens[prompt->base], tokenizer_->token_id(tokenizer::kInkling2User));
    const auto answer = encode(kToolAnswer);
    fake.script(answer);
    auto job = std::make_shared<Job>();
    job->request = {.message_id = "msg_0123456789abcdef01234567",
                    .prompt = prompt->tokens,
                    .max_new_tokens = 100,
                    .parser = parser(*request)};
    ASSERT_TRUE(engine.submit(job));
    const auto updates = drain(*job);
    ASSERT_GE(updates.size(), 5U);
    EXPECT_EQ(updates.front().kind, Update::Kind::Started);
    EXPECT_EQ(updates.front().input_tokens, static_cast<std::int64_t>(prompt->tokens.size()));
    std::string reasoning;
    std::string text;
    std::vector<tokenizer::ToolCall> calls;
    for (const Update& update : updates) {
        if (update.kind == Update::Kind::Reasoning) {
            reasoning += update.text;
        } else if (update.kind == Update::Kind::Answer) {
            text += update.text;
        } else if (update.kind == Update::Kind::ToolCalls) {
            calls = update.tool_calls;
        }
    }
    EXPECT_EQ(reasoning, "I should run ls.");
    EXPECT_EQ(text, "Let me check.") << "the call's name and JSON go to no client";
    ASSERT_EQ(calls.size(), 1U);
    EXPECT_EQ(calls[0].name, "bash");
    EXPECT_EQ(calls[0].arguments, R"({"command":"ls"})");
    EXPECT_EQ(updates.back().kind, Update::Kind::Finished);
    EXPECT_EQ(updates.back().stop_reason, "tool_use");
    EXPECT_EQ(updates.back().output_tokens, static_cast<std::int64_t>(answer.size()));
    EXPECT_EQ(answers.size(), 1U);
    ASSERT_EQ(fake.reads.size(), 1U);
    EXPECT_EQ(fake.reads[0], prompt->tokens);

    // The client sends the answer back, as dsh does, with the tool result.
    auto again = parse_request(R"({"max_tokens": 100, "system": "Be brief.", )" + tools +
                               R"("messages": [
        {"role": "user", "content": "List the files."},
        {"role": "assistant", "content": [
          {"type": "thinking", "thinking": "I should run ls.",
           "signature": "msg_0123456789abcdef01234567"},
          {"type": "text", "text": "Let me check."},
          {"type": "tool_use", "id": "toolu_0123456789abcdef01234567_0", "name": "bash",
           "input": {"command": "ls"}}]},
        {"role": "user", "content": [{"type": "tool_result",
          "tool_use_id": "toolu_0123456789abcdef01234567_0", "content": "a.txt"}]}]})");
    ASSERT_TRUE(again);
    auto second = format().prompt_tokens(*again, *tokenizer_, answers);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->spliced, 1U);
    // The spliced prompt holds the first prompt and the model's own tokens.
    ASSERT_GT(second->tokens.size(), prompt->tokens.size() + answer.size());
    EXPECT_TRUE(std::equal(prompt->tokens.begin(), prompt->tokens.end(), second->tokens.begin()));
    EXPECT_TRUE(
        std::equal(answer.begin(), answer.end(),
                   second->tokens.begin() + static_cast<std::ptrdiff_t>(prompt->tokens.size())));

    fake.script(encode("<|message_model|><|content_text|>Done.<|end_message|>"
                       "<|content_model_end_sampling|>"));
    auto next = std::make_shared<Job>();
    next->request = {.message_id = "msg_1",
                     .prompt = second->tokens,
                     .max_new_tokens = 10,
                     .parser = parser(*again)};
    ASSERT_TRUE(engine.submit(next));
    const auto later = drain(*next);
    ASSERT_FALSE(later.empty());
    // The model read the first prompt and all of its answer but the end token.
    const auto read_before = static_cast<std::int64_t>(prompt->tokens.size() + answer.size() - 1);
    EXPECT_EQ(later.front().cached_tokens, read_before);
    ASSERT_EQ(fake.reads.size(), 2U);
    EXPECT_EQ(fake.reads[1].front(), answer.back()) << "the end token comes first";
    EXPECT_EQ(fake.resets, 0);
    EXPECT_EQ(later.back().stop_reason, "end_turn");
}

// A turn that stops at max_tokens: the answer memory keeps its tokens with the tokens that
// close it in the template's form. The client's copy of the turn then reuses them, and the
// model reads on from its last token.
TEST_F(Inkling2Server, ATurnThatStopsEarlyComesBackClosed) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/false), answers);
    auto request =
        parse_request(R"({"max_tokens": 5, "messages": [{"role": "user", "content": "Count."}]})");
    ASSERT_TRUE(request);
    auto prompt = format().prompt_tokens(*request, *tokenizer_, answers);
    ASSERT_TRUE(prompt);
    const auto script = encode("<|message_model|><|content_text|>one two three four five six"
                               "<|end_message|><|content_model_end_sampling|>");
    fake.script(script);
    auto job = std::make_shared<Job>();
    job->request = {.message_id = "msg_2",
                    .prompt = prompt->tokens,
                    .max_new_tokens = 4,
                    .parser = parser(*request)};
    ASSERT_TRUE(engine.submit(job));
    const auto updates = drain(*job);
    ASSERT_FALSE(updates.empty());
    EXPECT_EQ(updates.back().stop_reason, "max_tokens");
    std::string text;
    for (const Update& update : updates) {
        if (update.kind == Update::Kind::Answer) {
            text += update.text;
        }
    }

    auto again = parse_request(
        R"({"max_tokens": 5, "messages": [{"role": "user", "content": "Count."},
          {"role": "assistant", "content": [{"type": "text", "text": ")" +
        text + R"("}]}, {"role": "user", "content": "Go on."}]})");
    ASSERT_TRUE(again);
    auto second = format().prompt_tokens(*again, *tokenizer_, answers);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->spliced, 1U);
    const auto end_message = *tokenizer_->token_id(tokenizer::kInkling2EndMessage);
    const auto end_turn = *tokenizer_->token_id(tokenizer::kInkling2EndTurn);
    const std::size_t at = prompt->tokens.size();
    ASSERT_GT(second->tokens.size(), at + 6);
    EXPECT_TRUE(std::equal(script.begin(), script.begin() + 4,
                           second->tokens.begin() + static_cast<std::ptrdiff_t>(at)));
    EXPECT_EQ(second->tokens[at + 4], end_message);
    EXPECT_EQ(second->tokens[at + 5], end_turn);

    fake.script(encode("<|message_model|><|content_text|>six<|end_message|>"
                       "<|content_model_end_sampling|>"));
    auto next = std::make_shared<Job>();
    next->request = {.message_id = "msg_3",
                     .prompt = second->tokens,
                     .max_new_tokens = 10,
                     .parser = parser(*again)};
    ASSERT_TRUE(engine.submit(next));
    const auto later = drain(*next);
    ASSERT_FALSE(later.empty());
    EXPECT_EQ(later.front().cached_tokens, static_cast<std::int64_t>(at + 3));
    EXPECT_EQ(fake.resets, 0);
}

// A stop sequence ends the answer before it. The answer is not kept: the client's copy lacks
// the sequence that the model wrote.
TEST_F(Inkling2Server, AStopSequenceEndsTheAnswer) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/false), answers);
    fake.script(encode("<|message_model|><|content_text|>One two END three<|end_message|>"
                       "<|content_model_end_sampling|>"));
    MessagesRequest stops;
    stops.stop_sequences = {"END"};
    auto job = std::make_shared<Job>();
    job->request = {.message_id = "msg_4",
                    .prompt = encode("<|message_user|><|content_text|>Hi<|end_message|>"),
                    .max_new_tokens = 50,
                    .parser = parser(stops)};
    ASSERT_TRUE(engine.submit(job));
    const auto updates = drain(*job);
    std::string text;
    for (const Update& update : updates) {
        if (update.kind == Update::Kind::Answer) {
            text += update.text;
        }
    }
    EXPECT_EQ(text, "One two ");
    ASSERT_FALSE(updates.empty());
    EXPECT_EQ(updates.back().stop_reason, "stop_sequence");
    EXPECT_EQ(updates.back().stop_sequence, "END");
    EXPECT_EQ(answers.size(), 0U);
}

// The whole path over HTTP: checks, a streamed answer that passes dsh's rules, a JSON answer
// for stream: false, the models list, and the errors.
TEST_F(Inkling2Server, ServesTheMessagesApiOverHttp) {
    FakeModel fake(tokenizer_->vocab_size());
    StatusBoard board;
    ModelHost host(
        [&](const ModelRequest&) -> Result<LoadedModel> {
            return LoadedModel{.model = fake.engine(2048, /*state_copies=*/false),
                               .tokenizer = {std::shared_ptr<void>(), tokenizer_},
                               .format = format_ptr(),
                               .name = "inkling-2-mini"};
        },
        board);
    ASSERT_TRUE(host.load({.path = "fake"}));
    ServerOptions options;
    options.port = 0;
    options.api_key = "secret";
    options.family = "inkling-2-mini";
    options.model_name = "inkling-2-mini";
    options.keep_alive = std::chrono::milliseconds(50);
    HttpServer http(host, board, options);
    ASSERT_TRUE(http.bind());
    std::jthread serving([&] { (void)http.listen(); });
    test::HttpClient client("127.0.0.1", http.port());
    client.set_read_timeout(std::chrono::seconds(10));
    const test::HttpHeaders key = {{"x-api-key", "secret"}};

    const std::string body = R"({"model": "inkling-2-mini", "max_tokens": 200, "stream": true,
      "thinking": {"type": "adaptive"},
      "tools": [{"name": "bash", "description": "Run.", "input_schema": {"type": "object"}}],
      "messages": [{"role": "user", "content": "List the files."}]})";
    fake.script(encode(kToolAnswer));
    auto streamed = client.Post("/v1/messages", key, body, "application/json");
    ASSERT_TRUE(streamed);
    EXPECT_EQ(streamed->status, 200);
    const auto checked = test::check_stream(streamed->body);
    ASSERT_EQ(checked.error, "") << streamed->body;
    EXPECT_EQ(checked.reasoning, "I should run ls.");
    EXPECT_EQ(checked.text, "Let me check.");
    ASSERT_EQ(checked.tool_uses.size(), 1U);
    EXPECT_EQ(checked.tool_uses[0].name, "bash");
    EXPECT_EQ(checked.tool_uses[0].input["command"], "ls");
    EXPECT_EQ(checked.stop_reason, "tool_use");

    fake.script(encode("<|message_model|><|content_thinking|>A greeting.<|end_message|>"
                       "<|message_model|><|content_text|>Hello.<|end_message|>"
                       "<|content_model_end_sampling|>"));
    auto whole =
        client.Post("/v1/messages", key,
                    R"({"max_tokens": 20, "messages": [{"role": "user", "content": "Hi"}]})",
                    "application/json");
    ASSERT_TRUE(whole);
    EXPECT_EQ(whole->status, 200);
    const auto message = nlohmann::json::parse(whole->body);
    ASSERT_EQ(message["content"].size(), 2U);
    EXPECT_EQ(message["content"][0]["type"], "thinking");
    EXPECT_EQ(message["content"][1]["text"], "Hello.");
    EXPECT_EQ(message["stop_reason"], "end_turn");

    // The models list holds the loaded model, under its loader's name.
    auto models = client.Get("/v1/models", key);
    ASSERT_TRUE(models);
    EXPECT_EQ(nlohmann::json::parse(models->body)["data"][0]["id"], "inkling-2-mini");

    const auto status = [&](const test::HttpHeaders& headers, const std::string& request) {
        auto res = client.Post("/v1/messages", headers, request, "application/json");
        return res ? res->status : -1;
    };
    const std::string hi = R"({"max_tokens": 5, "messages": [{"role": "user", "content": "Hi"}]})";
    EXPECT_EQ(status({}, hi), 401) << "no key";
    EXPECT_EQ(status({{"x-api-key", "secret"}, {"Origin", "https://example.com"}}, hi), 403);
    EXPECT_EQ(status({{"Authorization", "Bearer secret"}}, R"({"messages": []})"), 400);
    // A prompt longer than the context of 2,048 positions.
    std::string long_text;
    for (int i = 0; i < 3000; ++i) {
        long_text += std::format("word{} ", i);
    }
    EXPECT_EQ(status(key, R"({"max_tokens": 5, "messages": [{"role": "user", "content": ")" +
                              long_text + R"("}]})"),
              400);
    http.stop();
}

} // namespace
} // namespace macinfer::server::shared
