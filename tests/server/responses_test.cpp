// Tests for the OpenAI Responses API of `macinfer serve` (server/responses.hpp, ADR-090): the
// request reader, the event writer, the mapping to DeepSeek-V4's format through the Chat
// Completions code, and the shared HTTP server with a scripted fake model. The HTTP tests need
// DeepSeek-V4's tokenizer. Every stream must pass response_checker.hpp.
#include <gtest/gtest.h>

#include "server/http_client.hpp"

#include <chrono>
#include <nlohmann/json.hpp>
#include <thread>

#include "server/deepseek_v4/format.hpp"
#include "server/family_fixture.hpp"
#include "server/openai.hpp"
#include "server/response_checker.hpp"
#include "server/responses.hpp"
#include "server/shared/control.hpp"
#include "server/shared/http.hpp"
#include "tokenizer/deepseek_chat.hpp"

namespace macinfer::server::shared {
namespace {

using Role = ChatTurn::Role;

// The tools as Codex sends them: a function, a namespace of functions, and web_search.
constexpr std::string_view kTools =
    R"("tools": [
      {"type": "function", "name": "bash", "description": "Run.", "strict": false,
       "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}},
      {"type": "namespace", "name": "agents", "description": "Sub-agents.", "tools": [
        {"type": "function", "name": "spawn_agent", "description": "Spawn.",
         "parameters": {"type": "object", "properties": {}}}]},
      {"type": "web_search", "external_web_access": false}],)";

// A tool round as Codex sends it with store: false: instructions, developer and user
// messages, the earlier answer as reasoning, message and function_call items, the call's
// output, and the next question.
TEST(ResponsesRequest, ReadsACodexToolRound) {
    const auto request = parse_responses_request(std::string(R"({"model": "inkling-2-mini",
      "instructions": "Be brief.", "stream": true, "store": false, "max_output_tokens": 300,
      "temperature": 0.6, "top_p": 0.9, "tool_choice": "auto", "parallel_tool_calls": true,
      "reasoning": {"effort": "low", "summary": "auto"},
      "include": ["reasoning.encrypted_content"], "prompt_cache_key": "k",
      "client_metadata": {"a": "b"}, "text": {"format": {"type": "text"}, "verbosity": "low"}, )") +
                                                 std::string(kTools) + R"(
      "input": [
        {"type": "message", "role": "developer", "content": [
          {"type": "input_text", "text": "Use tools."}, {"type": "input_text", "text": "Be safe."}]},
        {"role": "user", "content": "List the files."},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Plan."}],
         "encrypted_content": "macinfer:I run ls."},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Let me check."}]},
        {"type": "function_call", "call_id": "call_0123456789abcdef01234567_0", "name": "bash",
         "arguments": "{\"command\":\"ls\"}"},
        {"type": "function_call_output", "call_id": "call_0123456789abcdef01234567_0",
         "output": "a.txt"},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "And now?"}]}]})");
    ASSERT_TRUE(request) << request.error().message;
    const ChatRequest& chat = request->chat;
    EXPECT_EQ(chat.model, "inkling-2-mini");
    EXPECT_TRUE(chat.stream);
    EXPECT_EQ(chat.max_tokens, 300);
    EXPECT_EQ(chat.temperature, 0.6);
    EXPECT_EQ(chat.top_p, 0.9);
    EXPECT_EQ(chat.reasoning_effort, "low");
    EXPECT_EQ(chat.tool_choice.mode, ToolChoice::Mode::Auto);
    EXPECT_TRUE(request->encrypted_reasoning);

    ASSERT_EQ(chat.messages.size(), 6U);
    EXPECT_EQ(chat.messages[0].role, Role::System);
    EXPECT_EQ(chat.messages[0].text, "Be brief.");
    EXPECT_EQ(chat.messages[1].role, Role::Developer);
    EXPECT_EQ(chat.messages[1].text, "Use tools.\n\nBe safe.");
    EXPECT_EQ(chat.messages[2].role, Role::User);
    // The reasoning, the message and the call are one assistant turn.
    const ChatTurn& answer = chat.messages[3];
    EXPECT_EQ(answer.role, Role::Assistant);
    EXPECT_EQ(answer.reasoning, "I run ls.") << "the text after the prefix, not the summary";
    EXPECT_EQ(answer.text, "Let me check.");
    ASSERT_EQ(answer.tool_calls.size(), 1U);
    EXPECT_EQ(answer.tool_calls[0].id, "call_0123456789abcdef01234567_0");
    EXPECT_EQ(answer.tool_calls[0].name, "bash");
    EXPECT_EQ(answer.tool_calls[0].arguments, R"({"command":"ls"})");
    EXPECT_EQ(chat.messages[4].role, Role::Tool);
    EXPECT_EQ(chat.messages[4].tool_call_id, "call_0123456789abcdef01234567_0");
    EXPECT_EQ(chat.messages[4].text, "a.txt");
    EXPECT_EQ(chat.messages[5].text, "And now?");

    // The namespace's tool joins the tools by its own name. web_search is left out.
    ASSERT_EQ(chat.tools.size(), 2U);
    EXPECT_EQ(
        chat.tools[0].dump(),
        R"({"name":"bash","description":"Run.","parameters":{"type":"object","properties":{"command":{"type":"string"}}}})");
    EXPECT_EQ(chat.tools[1]["name"], "spawn_agent");
    EXPECT_EQ(request->origins.at("spawn_agent").space, "agents");
    EXPECT_EQ(request->origins.at("spawn_agent").name, "spawn_agent");
    EXPECT_FALSE(request->origins.contains("bash"));

    EXPECT_EQ(request->echo["tool_choice"], "auto");
    EXPECT_EQ(request->echo["max_output_tokens"], 300);
    EXPECT_EQ(request->echo["reasoning"]["effort"], "low");

    // A reasoning item of another server gives no reasoning: its encrypted_content is not
    // text. A string input is one user message.
    const auto other = parse_responses_request(R"({"input": [
        {"role": "user", "content": "Hi"},
        {"type": "reasoning", "summary": [], "encrypted_content": "gAAAAB..."},
        {"role": "assistant", "content": "Hello."},
        {"role": "user", "content": "Bye"}]})");
    ASSERT_TRUE(other) << other.error().message;
    ASSERT_EQ(other->chat.messages.size(), 3U);
    EXPECT_FALSE(other->chat.messages[1].reasoning);
    EXPECT_FALSE(other->encrypted_reasoning);
    const auto plain = parse_responses_request(R"({"input": "Hi", "tool_choice": "none"})");
    ASSERT_TRUE(plain);
    ASSERT_EQ(plain->chat.messages.size(), 1U);
    EXPECT_EQ(plain->chat.messages[0].role, Role::User);
    EXPECT_EQ(plain->chat.tool_choice.mode, ToolChoice::Mode::None);
}

// The safety reviewer of fx sends tool_choice required with its one decision tool (ADR-090).
// The request names that tool's call, and the response repeats "required".
TEST(ResponsesRequest, RequiredWithOneToolIsTheCallOfThatTool) {
    const auto request = parse_responses_request(R"({"input": "Is this safe?",
      "tool_choice": "required", "tools": [{"type": "function", "name": "permission_decision",
        "parameters": {"type": "object", "properties": {"decision": {"type": "string"}}}}]})");
    ASSERT_TRUE(request) << request.error().message;
    EXPECT_EQ(request->chat.tool_choice.mode, ToolChoice::Mode::Function);
    EXPECT_EQ(request->chat.tool_choice.name, "permission_decision");
    EXPECT_EQ(request->echo["tool_choice"], "required");
}

// Items that Codex can put in the history must not stop a conversation: an image in a tool's
// output becomes a note, a configuration_update is ignored, and additional_tools join the
// tools.
TEST(ResponsesRequest, KeepsACodexConversationGoing) {
    const auto request = parse_responses_request(R"({
      "tools": [{"type": "function", "name": "view_image", "parameters": {"type": "object"}}],
      "input": [
        {"role": "user", "content": "Look at a.png."},
        {"type": "function_call", "call_id": "call_1_0", "name": "view_image",
         "arguments": "{\"path\":\"a.png\"}"},
        {"type": "function_call_output", "call_id": "call_1_0", "output": [
          {"type": "input_text", "text": "a.png:"},
          {"type": "input_image", "image_url": "data:image/png;base64,iVBOR"}]},
        {"type": "configuration_update", "reasoning": {"effort": "low"}},
        {"type": "additional_tools", "role": "developer", "tools": [
          {"type": "function", "name": "view_image", "parameters": {"type": "object"}},
          {"type": "function", "name": "lookup", "parameters": {"type": "object"}}]},
        {"role": "user", "content": "And now?"}]})");
    ASSERT_TRUE(request) << request.error().message;
    const ChatRequest& chat = request->chat;
    ASSERT_EQ(chat.messages.size(), 4U);
    EXPECT_EQ(chat.messages[2].role, Role::Tool);
    EXPECT_EQ(chat.messages[2].text, "a.png:\n\n(an image: this model reads text only)");
    EXPECT_EQ(chat.messages[3].text, "And now?");
    ASSERT_EQ(chat.tools.size(), 2U) << "view_image comes again and is not added twice";
    EXPECT_EQ(chat.tools[1]["name"], "lookup");
}

// Two namespaces can hold tools with one name, as two MCP servers can. The model then sees a
// clashing tool as "<namespace>__<name>", and the call goes back with its own name and its
// namespace.
TEST(ResponsesRequest, GivesClashingNamespaceToolsTheirNamespace) {
    const auto request = parse_responses_request(R"({
      "tools": [
        {"type": "namespace", "name": "docs", "tools": [{"type": "function", "name": "search"}]},
        {"type": "function", "name": "search"},
        {"type": "namespace", "name": "web", "tools": [{"type": "function", "name": "search"},
                                                      {"type": "function", "name": "open"}]}],
      "input": [
        {"role": "user", "content": "Find it."},
        {"type": "function_call", "call_id": "call_1_0", "name": "search", "namespace": "web",
         "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1_0", "output": "found"}]})");
    ASSERT_TRUE(request) << request.error().message;
    const ChatRequest& chat = request->chat;
    ASSERT_EQ(chat.tools.size(), 4U);
    EXPECT_EQ(chat.tools[0]["name"], "docs__search") << "the plain name is the function's";
    EXPECT_EQ(chat.tools[1]["name"], "search");
    EXPECT_EQ(chat.tools[2]["name"], "web__search");
    EXPECT_EQ(chat.tools[3]["name"], "open");
    EXPECT_EQ(request->origins.at("web__search").space, "web");
    EXPECT_EQ(request->origins.at("open").space, "web");
    ASSERT_EQ(chat.messages[1].tool_calls.size(), 1U);
    EXPECT_EQ(chat.messages[1].tool_calls[0].name, "web__search") << "the name the model wrote";

    ResponseStream stream("msg_1", "m", 1, *request);
    const std::vector<tokenizer::ToolCall> calls{
        {"", "web__search", "{}"}, {"", "search", "{}"}, {"", "open", "{}"}};
    const auto checked = test::check_responses(stream.start(1, 0) + stream.tool_calls(calls) +
                                               stream.finish("tool_use", 3));
    ASSERT_EQ(checked.error, "");
    ASSERT_EQ(checked.calls.size(), 3U);
    EXPECT_EQ(checked.calls[0].name, "search");
    EXPECT_EQ(checked.calls[0].space, "web");
    EXPECT_EQ(checked.calls[1].name, "search");
    EXPECT_EQ(checked.calls[1].space, "");
    EXPECT_EQ(checked.calls[2].name, "open");
    EXPECT_EQ(checked.calls[2].space, "web");
}

TEST(ResponsesRequest, RefusesWhatTheServerCannotDo) {
    const auto refused = [](const std::string& body, std::string_view part) {
        const auto request = parse_responses_request(body);
        ASSERT_FALSE(request) << body;
        EXPECT_EQ(request.error().status, 400);
        EXPECT_TRUE(request.error().message.contains(part)) << request.error().message;
    };
    refused("[]", "JSON object");
    refused(R"({"input": []})", "input");
    refused(R"({"model": "m"})", "input");
    refused(R"({"input": "Hi", "previous_response_id": "resp_1"})", "keeps no responses");
    refused(R"({"input": "Hi", "conversation": "conv_1"})", "keeps no responses");
    refused(R"({"input": "Hi", "background": true})", "background");
    refused(R"({"input": "Hi", "text": {"format": {"type": "json_schema"}}})", "text.format");
    refused(R"({"input": [{"role": "user", "content": [{"type": "input_image",
            "image_url": "https://example.com/a.png"}]}]})",
            "input_image");
    refused(R"({"input": [{"type": "item_reference", "id": "msg_1"}]})", "keeps no responses");
    refused(R"({"input": [{"type": "compaction", "encrypted_content": "gAAAAB..."}]})",
            "remote_compaction");
    refused(R"({"input": [{"role": "user", "content": "Hi"}, {"type": "compaction_trigger"}]})",
            "remote_compaction");
    refused(R"({"input": [{"type": "local_shell_call", "call_id": "c"}]})", "local_shell_call");
    refused(R"({"input": [{"type": "function_call", "name": "bash"}]})", "call_id");
    refused(R"({"input": [{"type": "function_call_output", "output": "x"}]})", "call_id");
    refused(R"({"input": [{"role": "tool", "content": "x"}]})", "role");
    refused(R"({"input": "Hi", "tools": [{"type": "custom", "name": "apply_patch"}]})", "custom");
    refused(R"({"input": "Hi", "tools": [{"type": "function", "name": "a"},
            {"type": "function", "name": "a"}]})",
            "two tools");
    refused(R"({"input": "Hi", "tool_choice": "required"})", "required needs a function tool");
    refused(R"({"input": "Hi", "tool_choice": "required", "tools": [
            {"type": "function", "name": "a"}, {"type": "function", "name": "b"}]})",
            "required works with one function tool");
    refused(R"({"input": "Hi", "tool_choice": {"type": "function", "name": "nope"}})", "nope");
    refused(R"({"input": "Hi", "max_output_tokens": 0})", "max_output_tokens");
}

// An answer with reasoning, text and two calls, one of them in a namespace, as Codex reads it.
TEST(ResponseStream, StreamsEventsThatCodexReads) {
    auto request =
        parse_responses_request(std::string(R"({"include": ["reasoning.encrypted_content"], )") +
                                std::string(kTools) + R"("input": "Hi"})");
    ASSERT_TRUE(request) << request.error().message;
    ResponseStream stream("msg_0123456789abcdef01234567", "inkling-2-mini", 1764892800, *request);
    EXPECT_EQ(stream.id(), "resp_0123456789abcdef01234567");
    std::string body = stream.keepalive(); // the job waits: created and in_progress
    body += stream.keepalive();
    body += stream.start(13, 359);
    body += stream.reasoning("I run ls.");
    body += stream.reasoning("");
    body += stream.answer("Let me ");
    body += stream.answer("check.");
    const std::vector<tokenizer::ToolCall> calls{{"", "bash", R"({"command": "ls"})"},
                                                 {"", "spawn_agent", "{}"}};
    body += stream.tool_calls(calls);
    body += stream.finish("tool_use", 42);
    const auto checked = test::check_responses(body);
    ASSERT_EQ(checked.error, "") << body;
    EXPECT_EQ(checked.status, "completed");
    EXPECT_EQ(checked.in_progress, 2);
    EXPECT_EQ(checked.reasoning, "I run ls.");
    EXPECT_EQ(checked.encrypted_content, "macinfer:I run ls.");
    EXPECT_EQ(checked.content, "Let me check.");
    ASSERT_EQ(checked.calls.size(), 2U);
    EXPECT_EQ(checked.calls[0].call_id, "call_0123456789abcdef01234567_0");
    EXPECT_EQ(checked.calls[0].arguments, R"({"command":"ls"})");
    EXPECT_EQ(checked.calls[0].space, "");
    EXPECT_EQ(checked.calls[1].call_id, "call_0123456789abcdef01234567_1");
    EXPECT_EQ(checked.calls[1].space, "agents");
    ASSERT_TRUE(checked.usage.is_object());
    EXPECT_EQ(checked.usage["input_tokens"], 372) << "the read and the reused tokens";
    EXPECT_EQ(checked.usage["input_tokens_details"]["cached_tokens"], 359);
    EXPECT_EQ(checked.usage["output_tokens"], 42);
    EXPECT_EQ(checked.usage["total_tokens"], 414);
    EXPECT_EQ(chat_answer_key(std::vector<std::string>{checked.calls[1].call_id}),
              "msg_0123456789abcdef01234567")
        << "the answer memory finds the answer by its calls";
    EXPECT_FALSE(checked.response.contains("tools")) << "tens of kilobytes in every event";

    // The whole object of the same answer, for stream: false.
    const auto whole = stream.response();
    EXPECT_EQ(whole["status"], "completed");
    EXPECT_EQ(nlohmann::json::parse(whole["output"].dump()), checked.output);
    EXPECT_EQ(whole["usage"]["input_tokens"], 372);

    // The token limit leaves the answer incomplete. Without include, the reasoning item has
    // no encrypted_content.
    auto plain_request = parse_responses_request(R"({"input": "Hi"})");
    ASSERT_TRUE(plain_request);
    ResponseStream cut("msg_1", "m", 1, *plain_request);
    const std::string cut_body =
        cut.start(5, 0) + cut.reasoning("Hm.") + cut.answer("Hi") + cut.finish("max_tokens", 3);
    const auto cut_checked = test::check_responses(cut_body);
    ASSERT_EQ(cut_checked.error, "") << cut_body;
    EXPECT_EQ(cut_checked.status, "incomplete");
    EXPECT_EQ(cut_checked.response["incomplete_details"]["reason"], "max_output_tokens");
    EXPECT_EQ(cut_checked.encrypted_content, "");

    // An error after the start: response.failed with the error.
    ResponseStream failing("msg_2", "m", 1, *plain_request);
    const std::string failed = failing.start(1, 0) + failing.answer("Hel") +
                               failing.error({499, "api_error", "the request was cancelled"});
    const auto failed_checked = test::check_responses(failed);
    ASSERT_EQ(failed_checked.error, "") << failed;
    EXPECT_EQ(failed_checked.status, "failed");
    EXPECT_EQ(failed_checked.response["error"]["message"], "the request was cancelled");
    EXPECT_EQ(failed_checked.response["error"]["code"], "invalid_prompt")
        << "a code that Codex does not retry, so a cancel stays a cancel";
    ResponseStream busy("msg_3", "m", 1, *plain_request);
    const auto busy_checked =
        test::check_responses(busy.start(1, 0) + busy.error({529, "overloaded_error", "busy"}));
    EXPECT_EQ(busy_checked.response["error"]["code"], "server_is_overloaded");
    ResponseStream broken("msg_4", "m", 1, *plain_request);
    const auto broken_checked =
        test::check_responses(broken.start(1, 0) + broken.error({500, "api_error", "bad"}));
    EXPECT_EQ(broken_checked.response["error"]["code"], "api_error");
}

// The Responses request gives DeepSeek-V4 the prompt that the same conversation gives on the
// Chat Completions API.
TEST(Responses, MapsToTheSamePromptAsChatCompletions) {
    const auto responses = parse_responses_request(R"({"instructions": "Be brief.",
      "reasoning": {"effort": "high"},
      "tools": [{"type": "function", "name": "bash", "description": "Run.",
       "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}],
      "input": [
        {"role": "developer", "content": "Use tools."},
        {"role": "user", "content": "List the files."},
        {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "I run ls."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Let me check."}]},
        {"type": "function_call", "call_id": "call_0123456789abcdef01234567_0", "name": "bash",
         "arguments": "{\"command\":\"ls\"}"},
        {"type": "function_call_output", "call_id": "call_0123456789abcdef01234567_0", "output": "a.txt"},
        {"role": "user", "content": "And now?"}]})");
    ASSERT_TRUE(responses) << responses.error().message;
    const auto chat = parse_chat_request(R"({"reasoning_effort": "high",
      "tools": [{"type": "function", "function": {"name": "bash", "description": "Run.",
       "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}],
      "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "developer", "content": "Use tools."},
        {"role": "user", "content": "List the files."},
        {"role": "assistant", "content": "Let me check.", "reasoning_content": "I run ls.",
         "tool_calls": [{"id": "call_0123456789abcdef01234567_0", "type": "function",
                         "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]},
        {"role": "tool", "tool_call_id": "call_0123456789abcdef01234567_0", "content": "a.txt"},
        {"role": "user", "content": "And now?"}]})");
    ASSERT_TRUE(chat) << chat.error().message;
    const auto format = deepseek_v4::deepseek_format();
    const auto from_responses = format->chat_request(responses->chat);
    const auto from_chat = format->chat_request(*chat);
    ASSERT_TRUE(from_responses && from_chat);
    const auto first = deepseek_v4::deepseek_conversation(*from_responses);
    const auto second = deepseek_v4::deepseek_conversation(*from_chat);
    EXPECT_EQ(first.answer_keys, second.answer_keys);
    const auto first_options = deepseek_v4::deepseek_options(*from_responses);
    const auto second_options = deepseek_v4::deepseek_options(*from_chat);
    ASSERT_TRUE(first_options && second_options);
    auto a = tokenizer::render_deepseek_v4(first.messages, *first_options);
    auto b = tokenizer::render_deepseek_v4(second.messages, *second_options);
    ASSERT_TRUE(a && b);
    EXPECT_EQ(*a, *b);
}

constexpr std::string_view kToolAnswer =
    "Let me check.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"bash\">\n"
    "<｜DSML｜parameter name=\"command\" string=\"true\">ls</｜DSML｜parameter>\n"
    "</｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>";

class ResponsesServer : public DeepseekV4Fixture {
protected:
    inline static const test::HttpHeaders bearer = {{"Authorization", "Bearer secret"}};

    // Runs `body` with an HTTP server of the scripted model, which wants the key "secret".
    void with_server(const std::function<void(FakeModel&, test::HttpClient&)>& body) {
        FakeModel fake(tokenizer_->vocab_size());
        StatusBoard board;
        ModelHost host(
            [&](const ModelRequest&) -> Result<LoadedModel> {
                return LoadedModel{.model = fake.engine(4096, /*state_copies=*/false),
                                   .tokenizer = {std::shared_ptr<void>(), tokenizer_},
                                   .format = format_ptr(),
                                   .name = "deepseek-v4-flash"};
            },
            board);
        ASSERT_TRUE(host.load({.path = "fake"}));
        ServerOptions options;
        options.port = 0;
        options.api_key = "secret";
        options.model_name = "deepseek-v4-flash";
        options.keep_alive = std::chrono::milliseconds(50);
        HttpServer http(host, board, options);
        ASSERT_TRUE(http.bind());
        std::jthread serving([&] { (void)http.listen(); });
        test::HttpClient client("127.0.0.1", http.port());
        client.set_read_timeout(std::chrono::seconds(10));
        body(fake, client);
        http.stop();
    }

    // A tool round as Codex runs it: the call, then the output items back with the call's
    // output. The answer's own tokens stay in the prompt, so the engine reads only the end of
    // the answer and the new items. `sealed`: the reasoning item comes back with its
    // encrypted_content. Else it comes back as Codex sends an item of a server that gives no
    // encrypted_content: without its text.
    void tool_round(bool sealed) {
        with_server([&](FakeModel& fake, test::HttpClient& client) {
            const std::string start = std::string(R"({"model": "deepseek-v4-flash", "stream": true,
              "store": false, "include": ["reasoning.encrypted_content"], "reasoning": {"effort": "low"},
              "instructions": "Be brief.", )") +
                                      std::string(kTools) +
                                      R"("input": [{"role": "user", "content": "List the files."})";
            const auto answer = encode("I should run ls.</think>" + std::string(kToolAnswer));
            fake.script(answer);
            auto first = client.Post("/v1/responses", bearer, start + "]}", "application/json");
            ASSERT_TRUE(first);
            EXPECT_EQ(first->status, 200);
            EXPECT_EQ(first->get_header_value("Content-Type"), "text/event-stream");
            const auto checked = test::check_responses(first->body);
            ASSERT_EQ(checked.error, "") << first->body;
            EXPECT_EQ(checked.status, "completed");
            EXPECT_EQ(checked.reasoning, "I should run ls.");
            EXPECT_EQ(checked.content, "Let me check.");
            ASSERT_EQ(checked.calls.size(), 1U);
            EXPECT_EQ(checked.calls[0].name, "bash");
            EXPECT_EQ(nlohmann::json::parse(checked.calls[0].arguments)["command"], "ls");
            EXPECT_EQ(checked.response["model"], "deepseek-v4-flash");
            const std::int64_t prompt = checked.usage["input_tokens"];
            EXPECT_EQ(checked.usage["input_tokens_details"]["cached_tokens"], 0);

            nlohmann::json items = nlohmann::json::array();
            for (nlohmann::json item : checked.output) {
                if (item["type"] == "reasoning" && !sealed) {
                    item.erase("encrypted_content");
                    item.erase("content"); // Codex does not send the reasoning text back
                }
                items.push_back(std::move(item));
            }
            items.push_back({{"type", "function_call_output"},
                             {"call_id", checked.calls[0].call_id},
                             {"output", "a.txt"}});
            std::string next = items.dump();
            next = start + "," + next.substr(1, next.size() - 2) + "]}";
            fake.script(encode("</think>Done.<｜end▁of▁sentence｜>"));
            auto second = client.Post("/v1/responses", bearer, next, "application/json");
            ASSERT_TRUE(second);
            const auto again = test::check_responses(second->body);
            ASSERT_EQ(again.error, "") << second->body;
            EXPECT_EQ(again.content, "Done.");
            EXPECT_EQ(again.usage["input_tokens_details"]["cached_tokens"],
                      prompt + static_cast<std::int64_t>(answer.size()) - 1);
        });
    }
};

TEST_F(ResponsesServer, AToolRoundWithTheSealedReasoningReusesTheAnswer) {
    tool_round(true);
}

TEST_F(ResponsesServer, AToolRoundWithoutTheReasoningReusesTheAnswer) {
    tool_round(false);
}

TEST_F(ResponsesServer, ServesTheResponsesApiOverHttp) {
    with_server([&](FakeModel& fake, test::HttpClient& client) {
        // stream: false gives the response object.
        fake.script(encode("Hello.<｜end▁of▁sentence｜>"));
        auto whole = client.Post("/v1/responses", bearer, R"({"input": "Hi"})", "application/json");
        ASSERT_TRUE(whole);
        EXPECT_EQ(whole->status, 200);
        const auto response = nlohmann::json::parse(whole->body);
        EXPECT_EQ(response["object"], "response");
        EXPECT_EQ(response["status"], "completed");
        EXPECT_EQ(response["model"], "deepseek-v4-flash");
        ASSERT_EQ(response["output"].size(), 1U);
        EXPECT_EQ(response["output"][0]["content"][0]["text"], "Hello.");
        EXPECT_GT(response["usage"]["input_tokens"].get<int>(), 0);

        // Errors have the OpenAI shape, also those of the checks before the route.
        const auto error = [&](const test::HttpHeaders& headers, const std::string& request) {
            auto res = client.Post("/v1/responses", headers, request, "application/json");
            if (!res) {
                return std::pair{-1, nlohmann::json()};
            }
            return std::pair{res->status, nlohmann::json::parse(res->body, nullptr, false)};
        };
        auto [status, json] = error({}, R"({"input": "Hi"})");
        EXPECT_EQ(status, 401) << "no key";
        EXPECT_TRUE(json["error"]["message"].is_string()) << json;
        EXPECT_FALSE(json.contains("type")) << "not the Anthropic shape";
        std::tie(status, json) =
            error(bearer, R"({"input": "Hi", "previous_response_id": "resp_1"})");
        EXPECT_EQ(status, 400);
        EXPECT_EQ(json["error"]["type"], "invalid_request_error");
        std::tie(status, json) =
            error(bearer, R"({"input": [{"role": "assistant", "content": "Hi"}]})");
        EXPECT_EQ(status, 400) << "the last item must be the user's or a tool result";
    });
}

} // namespace
} // namespace macinfer::server::shared
