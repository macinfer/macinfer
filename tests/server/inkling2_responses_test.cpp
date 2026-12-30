// Tests for the OpenAI Responses API of `macinfer serve` with Inkling-2-Mini
// (server/responses.hpp, ADR-090): the mapping to the template's format through the Chat
// Completions code, and the shared HTTP server with a scripted fake model. The HTTP test needs
// Inkling-2-Mini's tokenizer. Every stream must pass response_checker.hpp.
#include <gtest/gtest.h>

#include "server/http_client.hpp"

#include <chrono>
#include <nlohmann/json.hpp>
#include <thread>

#include "server/family_fixture.hpp"
#include "server/inkling2/format.hpp"
#include "server/openai.hpp"
#include "server/response_checker.hpp"
#include "server/responses.hpp"
#include "server/shared/control.hpp"
#include "server/shared/http.hpp"
#include "tokenizer/inkling2_chat.hpp"

namespace macinfer::server::shared {
namespace {

// A function tool and a namespace, as Codex sends them.
constexpr std::string_view kTools =
    R"("tools": [
      {"type": "function", "name": "bash", "description": "Run.",
       "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}},
      {"type": "namespace", "name": "agents", "description": "Sub-agents.", "tools": [
        {"type": "function", "name": "spawn_agent", "description": "Spawn.",
         "parameters": {"type": "object", "properties": {}}}]},
      {"type": "web_search"}],)";

// The Responses request gives Inkling-2-Mini the prompt that the same conversation gives on
// the Chat Completions API.
TEST(Inkling2Responses, MapsToTheSamePromptAsChatCompletions) {
    const auto responses = parse_responses_request(R"({"instructions": "Be brief.",
      "reasoning": {"effort": "medium"},
      "tools": [{"type": "function", "name": "bash", "description": "Run.",
       "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}],
      "input": [
        {"role": "user", "content": "List the files."},
        {"role": "developer", "content": "Use tools."},
        {"type": "reasoning", "summary": [], "encrypted_content": "macinfer:I run ls."},
        {"role": "assistant", "content": "Let me check."},
        {"type": "function_call", "call_id": "call_0123456789abcdef01234567_0", "name": "bash",
         "arguments": "{\"command\": \"ls\"}"},
        {"type": "function_call_output", "call_id": "call_0123456789abcdef01234567_0", "output": "a.txt"},
        {"role": "user", "content": "And now?"}]})");
    ASSERT_TRUE(responses) << responses.error().message;
    const auto chat = parse_chat_request(R"({"reasoning_effort": "medium",
      "tools": [{"type": "function", "function": {"name": "bash", "description": "Run.",
       "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}],
      "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "List the files."},
        {"role": "developer", "content": "Use tools."},
        {"role": "assistant", "content": "Let me check.", "reasoning_content": "I run ls.",
         "tool_calls": [{"id": "call_0123456789abcdef01234567_0", "type": "function",
                         "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}}]},
        {"role": "tool", "tool_call_id": "call_0123456789abcdef01234567_0", "content": "a.txt"},
        {"role": "user", "content": "And now?"}]})");
    ASSERT_TRUE(chat) << chat.error().message;
    const auto format = inkling2::inkling2_format();
    const auto from_responses = format->chat_request(responses->chat);
    const auto from_chat = format->chat_request(*chat);
    ASSERT_TRUE(from_responses && from_chat);
    EXPECT_EQ(from_responses->answer_keys, from_chat->answer_keys);
    const auto options = [](const MessagesRequest& request) {
        return tokenizer::Inkling2ChatOptions{.reasoning_effort =
                                                  inkling2::inkling2_effort(request).value_or(""),
                                              .tools = request.tools};
    };
    auto a = tokenizer::render_inkling2(from_responses->messages, options(*from_responses));
    auto b = tokenizer::render_inkling2(from_chat->messages, options(*from_chat));
    ASSERT_TRUE(a && b);
    EXPECT_EQ(*a, *b);
}

class Inkling2ResponsesServer : public Inkling2Fixture {};

// The model's turn as it writes it: thinking, text, and a call of the namespace's tool.
constexpr std::string_view kToolAnswer =
    "<|message_model|><|content_thinking|>I should spawn an agent.<|end_message|>"
    "<|message_model|><|content_text|>Let me check.<|end_message|>"
    "<|message_model|>spawn_agent<|content_invoke_tool_json|>"
    "{\"name\": \"spawn_agent\", \"args\": {}}<|end_message|>"
    "<|content_model_end_sampling|>";

TEST_F(Inkling2ResponsesServer, ServesTheResponsesApiOverHttp) {
    FakeModel fake(tokenizer_->vocab_size());
    StatusBoard board;
    ModelHost host(
        [&](const ModelRequest&) -> Result<LoadedModel> {
            return LoadedModel{.model = fake.engine(4096, /*state_copies=*/false),
                               .tokenizer = {std::shared_ptr<void>(), tokenizer_},
                               .format = format_ptr(),
                               .name = "inkling-2-mini"};
        },
        board);
    ASSERT_TRUE(host.load({.path = "fake"}));
    ServerOptions options;
    options.port = 0;
    options.family = "inkling-2-mini";
    options.model_name = "inkling-2-mini";
    options.keep_alive = std::chrono::milliseconds(50);
    HttpServer http(host, board, options);
    ASSERT_TRUE(http.bind());
    std::jthread serving([&] { (void)http.listen(); });
    test::HttpClient client("127.0.0.1", http.port());
    client.set_read_timeout(std::chrono::seconds(10));

    const std::string start = std::string(R"({"model": "inkling-2-mini", "stream": true,
      "store": false, "include": ["reasoning.encrypted_content"], )") +
                              std::string(kTools) +
                              R"("input": [{"role": "user", "content": "Find the bug."})";
    const auto answer = encode(kToolAnswer);
    fake.script(answer);
    auto first = client.Post("/v1/responses", start + "]}", "application/json");
    ASSERT_TRUE(first);
    EXPECT_EQ(first->status, 200);
    const auto checked = test::check_responses(first->body);
    ASSERT_EQ(checked.error, "") << first->body;
    EXPECT_EQ(checked.reasoning, "I should spawn an agent.");
    EXPECT_EQ(checked.content, "Let me check.") << "the call's name and JSON go to no client";
    ASSERT_EQ(checked.calls.size(), 1U);
    EXPECT_EQ(checked.calls[0].name, "spawn_agent");
    EXPECT_EQ(checked.calls[0].space, "agents");
    EXPECT_EQ(checked.calls[0].arguments, "{}");
    const std::int64_t prompt = checked.usage["input_tokens"];

    // The items come back with the call's output: the turn's own tokens stay in the prompt.
    nlohmann::json items = checked.output;
    items.push_back({{"type", "function_call_output"},
                     {"call_id", checked.calls[0].call_id},
                     {"output", "spawned"}});
    std::string next = items.dump();
    next = start + "," + next.substr(1, next.size() - 2) + "]}";
    fake.script(encode("<|message_model|><|content_text|>Done.<|end_message|>"
                       "<|content_model_end_sampling|>"));
    auto second = client.Post("/v1/responses", next, "application/json");
    ASSERT_TRUE(second);
    const auto again = test::check_responses(second->body);
    ASSERT_EQ(again.error, "") << second->body;
    EXPECT_EQ(again.content, "Done.");
    EXPECT_GE(again.usage["input_tokens_details"]["cached_tokens"].get<std::int64_t>(),
              prompt + static_cast<std::int64_t>(answer.size()) - 1);

    fake.script(encode("<|message_model|><|content_thinking|>A greeting.<|end_message|>"
                       "<|message_model|><|content_text|>Hello.<|end_message|>"
                       "<|content_model_end_sampling|>"));
    auto whole = client.Post("/v1/responses", R"({"max_output_tokens": 30, "input": "Hi"})",
                             "application/json");
    ASSERT_TRUE(whole);
    EXPECT_EQ(whole->status, 200);
    const auto response = nlohmann::json::parse(whole->body);
    EXPECT_EQ(response["status"], "completed");
    ASSERT_EQ(response["output"].size(), 2U);
    EXPECT_EQ(response["output"][0]["type"], "reasoning");
    EXPECT_EQ(response["output"][1]["content"][0]["text"], "Hello.");
    EXPECT_EQ(response["max_output_tokens"], 30);

    auto refused =
        client.Post("/v1/responses", R"({"input": "Hi", "background": true})", "application/json");
    ASSERT_TRUE(refused);
    EXPECT_EQ(refused->status, 400);
    EXPECT_TRUE(nlohmann::json::parse(refused->body)["error"]["message"].is_string());
    http.stop();
}

} // namespace
} // namespace macinfer::server::shared
