// Tests for the OpenAI Chat Completions API of the shared server of `macinfer serve` with the
// Qwen 4 format (server/qwen4/format.hpp, ADR-089): the mapping to the format, and the engine
// and HTTP server with a scripted fake model and a byte tokenizer that has Qwen 4's control
// tokens. They are copies of inkling2_chat_completions_test.cpp for the shared server. Every
// stream must pass chunk_checker.hpp.
#include <gtest/gtest.h>

#include "server/http_client.hpp"

#include <algorithm>
#include <chrono>
#include <format>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>

#include "server/chunk_checker.hpp"
#include "server/openai.hpp"
#include "server/qwen4/format.hpp"
#include "server/response_checker.hpp"
#include "server/shared/answers.hpp"
#include "server/shared/control.hpp"
#include "server/shared/engine.hpp"
#include "server/shared/http.hpp"
#include "server/shared/request.hpp"
#include "server/shared_fake_model.hpp"
#include "server/stream_checker.hpp"
#include "test_support.hpp"
#include "tokenizer/qwen4_byte_tokenizer.hpp"
#include "tokenizer/qwen4_chat.hpp"

namespace macinfer::server::shared {
namespace {

using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using Role = ChatMessage::Role;

const ChatFormat& format() {
    static const auto qwen4 = qwen4::qwen4_format();
    return *qwen4;
}

std::expected<MessagesRequest, ApiError> chat_request(std::string_view body) {
    auto chat = parse_chat_request(body);
    if (!chat) {
        return std::unexpected(chat.error());
    }
    return format().chat_request(*chat);
}

constexpr std::string_view kTools =
    R"("tools": [{"type": "function", "function": {"name": "bash", "description": "Run.",
       "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}],)";

// System and developer messages keep their places, tool results join the user's turn, and the
// prompt is the one that the same conversation gives on the Messages API.
TEST(Qwen4ChatCompletions, MapsToTheSamePromptAsTheMessagesApi) {
    const auto request =
        chat_request(std::string(R"({"reasoning_effort": "medium", )") + std::string(kTools) + R"(
      "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "List the files."},
        {"role": "developer", "content": "Use tools."},
        {"role": "assistant", "content": "Let me check.", "reasoning_content": "I run ls.",
         "tool_calls": [{"id": "call_0123456789abcdef01234567_0", "type": "function",
                         "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}}]},
        {"role": "tool", "tool_call_id": "call_0123456789abcdef01234567_0", "content": "a.txt"},
        {"role": "user", "content": "And now?"}]})");
    ASSERT_TRUE(request) << request.error().message;
    EXPECT_EQ(*qwen4::qwen4_effort(*request), "high");
    EXPECT_TRUE(request->find_answers_by_text);
    ASSERT_EQ(request->tools.size(), 1U);
    ASSERT_EQ(request->messages.size(), 5U);
    EXPECT_EQ(request->messages[2].role, Role::System);
    EXPECT_EQ(request->messages[2].content, "Use tools.");
    EXPECT_EQ(request->messages[3].tool_calls[0].arguments, R"({"command":"ls"})");
    EXPECT_EQ(request->answer_keys[3], "msg_0123456789abcdef01234567");
    ASSERT_EQ(request->messages[4].blocks.size(), 2U);
    EXPECT_EQ(request->messages[4].blocks[0].kind, ContentBlock::Kind::ToolResult);

    const auto messages = parse_messages_request(R"({"max_tokens": 9,
      "output_config": {"effort": "medium"}, "system": "Be brief.",
      "tools": [{"name": "bash", "description": "Run.", "input_schema": {"type": "object",
                 "properties": {"command": {"type": "string"}}}}],
      "messages": [
        {"role": "user", "content": "List the files."},
        {"role": "system", "content": "Use tools."},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "I run ls."},
          {"type": "text", "text": "Let me check."},
          {"type": "tool_use", "id": "toolu_0123456789abcdef01234567_0", "name": "bash",
           "input": {"command": "ls"}}]},
        {"role": "user", "content": [{"type": "tool_result",
          "tool_use_id": "toolu_0123456789abcdef01234567_0", "content": "a.txt"},
          {"type": "text", "text": "And now?"}]}]})",
                                                 format());
    ASSERT_TRUE(messages) << messages.error().message;
    auto from_chat = tokenizer::render_qwen4(
        request->messages,
        {.reasoning_effort = *qwen4::qwen4_effort(*request), .tools = request->tools});
    auto from_messages = tokenizer::render_qwen4(
        messages->messages,
        {.reasoning_effort = *qwen4::qwen4_effort(*messages), .tools = messages->tools});
    ASSERT_TRUE(from_chat && from_messages);
    EXPECT_EQ(*from_chat, *from_messages);
}

TEST(Qwen4ChatCompletions, MapsTheEffortsAndRefusesWhatTheTemplateCannotWrite) {
    const auto mapped = [](const std::string& fields,
                           const std::string& messages = R"([{"role": "user", "content": "Hi"}])") {
        return chat_request("{" + fields + R"(, "messages": )" + messages + "}");
    };
    const auto effort = [&](const std::string& fields) {
        const auto request = mapped(fields);
        EXPECT_TRUE(request) << fields;
        return request ? *qwen4::qwen4_effort(*request) : std::string();
    };
    EXPECT_EQ(effort(R"("model": "x")"), "high") << "the release's default";
    EXPECT_EQ(effort(R"("reasoning_effort": "none")"), "off");
    EXPECT_EQ(effort(R"("reasoning_effort": "minimal")"), "low");
    EXPECT_EQ(effort(R"("reasoning_effort": "low")"), "low");
    EXPECT_EQ(effort(R"("reasoning_effort": "medium")"), "high");
    EXPECT_EQ(effort(R"("reasoning_effort": "high")"), "high");
    EXPECT_EQ(effort(R"("reasoning_effort": "xhigh")"), "xhigh");
    EXPECT_EQ(effort(R"("reasoning_effort": "max")"), "xhigh");
    EXPECT_EQ(effort(R"("thinking": {"type": "disabled"}, "reasoning_effort": "max")"), "off");
    EXPECT_FALSE(mapped(R"("reasoning_effort": "0.5")"));
    const auto not_an_object = mapped(R"("model": "x")", R"([{"role": "user", "content": "Hi"},
        {"role": "assistant", "tool_calls": [{"id": "c", "type": "function",
          "function": {"name": "f", "arguments": "[1]"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "1"}])");
    ASSERT_FALSE(not_an_object);
    EXPECT_TRUE(not_an_object.error().message.starts_with(
        "messages[1].tool_calls[0].function.arguments: a JSON object"));
    EXPECT_FALSE(
        mapped(R"("model": "x")",
               R"([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "A"},
                            {"role": "system", "content": "S"}])"))
        << "the last turn that is not a system message is the model's";
    EXPECT_TRUE(mapped(R"("model": "x")", R"([{"role": "user", "content": "Hi"},
                                             {"role": "system", "content": "S"}])"));
}

class Qwen4ChatServer : public ::testing::Test {
protected:
    Qwen4ChatServer() : tokenizer_(test::qwen4_byte_tokenizer(dir_)) {}

    std::vector<std::int32_t> encode(std::string_view text) const {
        auto ids = tokenizer_.encode(text, true);
        EXPECT_TRUE(ids);
        return ids ? *ids : std::vector<std::int32_t>{};
    }
    static std::vector<Update> drain(Job& job) {
        std::vector<Update> out;
        while (auto update = job.updates.pop(std::chrono::seconds(10))) {
            out.push_back(std::move(*update));
        }
        return out;
    }
    std::shared_ptr<Job> job(const MessagesRequest& request, std::vector<std::int32_t> prompt,
                             std::string id, int max_new_tokens) {
        auto made = std::make_shared<Job>();
        auto parser = format().parser(request, tokenizer_);
        EXPECT_TRUE(parser) << parser.error().describe();
        made->request = {.message_id = std::move(id),
                         .prompt = std::move(prompt),
                         .max_new_tokens = max_new_tokens,
                         .parser = parser ? std::move(*parser) : nullptr,
                         .tool_calls = request.tool_choice.mode != ToolChoice::Mode::None};
        return made;
    }
    struct Seen {
        std::string reasoning;
        std::string text;
        std::vector<tokenizer::ToolCall> calls;
    };
    static Seen collect(const std::vector<Update>& updates) {
        Seen seen;
        for (const Update& update : updates) {
            if (update.kind == Update::Kind::Reasoning) {
                seen.reasoning += update.text;
            } else if (update.kind == Update::Kind::Answer) {
                seen.text += update.text;
            } else if (update.kind == Update::Kind::ToolCalls) {
                seen.calls.insert(seen.calls.end(), update.tool_calls.begin(),
                                  update.tool_calls.end());
            }
        }
        return seen;
    }

    test::TempDir dir_;
    tokenizer::BpeTokenizer tokenizer_;
};

// The model's turn after the generation prompt's <think>.
constexpr std::string_view kToolAnswer =
    "I should run ls.</think>Let me check.<tool_call>\n<function=bash>\n<parameter=command>\n"
    "ls\n</parameter>\n</function>\n</tool_call><|im_end|>";

// An OpenAI client sends the answer back without its reasoning_content. The prompt still gets
// the model's own tokens of the turn, its reasoning included, so the engine reads only the
// tool result.
TEST_F(Qwen4ChatServer, ATurnWithoutTheReasoningReusesTheModelsOwnTokens) {
    FakeModel fake(tokenizer_.vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096), answers);
    const std::string start = std::string("{") + std::string(kTools) + R"("messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "List the files."})";
    auto request = chat_request(start + "]}");
    ASSERT_TRUE(request) << request.error().message;
    auto prompt = format().prompt_tokens(*request, tokenizer_, answers);
    ASSERT_TRUE(prompt) << prompt.error().describe();
    EXPECT_EQ(prompt->tokens[prompt->base], test::kQwen4ImStartId);
    EXPECT_EQ(prompt->tokens[prompt->base + 1], 'u');
    const auto answer = encode(kToolAnswer);
    fake.script(answer);
    auto first = job(*request, prompt->tokens, "msg_0123456789abcdef01234567", 200);
    ASSERT_TRUE(engine.submit(first));
    // A client sends its next request as soon as it reads the end. So the answer is in the
    // memory when the end goes out, not some time later.
    std::vector<Update> updates;
    while (auto update = first->updates.pop(std::chrono::seconds(10))) {
        updates.push_back(std::move(*update));
        if (updates.back().kind == Update::Kind::Finished) {
            EXPECT_EQ(answers.size(), 1U) << "the answer is remembered before its end";
            break;
        }
    }
    (void)drain(*first);
    const auto seen = collect(updates);
    EXPECT_EQ(seen.reasoning, "I should run ls.");
    ASSERT_EQ(seen.calls.size(), 1U);

    auto again = chat_request(start + R"(,
        {"role": "assistant", "content": "Let me check.", "tool_calls": [
          {"id": "call_0123456789abcdef01234567_0", "type": "function",
           "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]},
        {"role": "tool", "tool_call_id": "call_0123456789abcdef01234567_0", "content": "a.txt"}]})");
    ASSERT_TRUE(again) << again.error().message;
    auto second = format().prompt_tokens(*again, tokenizer_, answers);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->spliced, 1U);
    EXPECT_EQ(second->base, prompt->base);
    EXPECT_TRUE(std::equal(prompt->tokens.begin(), prompt->tokens.end(), second->tokens.begin()));
    EXPECT_TRUE(
        std::equal(answer.begin(), answer.end(),
                   second->tokens.begin() + static_cast<std::ptrdiff_t>(prompt->tokens.size())));

    // The same text after another prompt is another answer: the hash of the prompt pins it.
    auto elsewhere = chat_request(std::string("{") + std::string(kTools) + R"("messages": [
        {"role": "user", "content": "List the other files."},
        {"role": "assistant", "content": "Let me check.", "tool_calls": [
          {"id": "call_x", "type": "function",
           "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]},
        {"role": "tool", "tool_call_id": "call_x", "content": "b.txt"}]})");
    ASSERT_TRUE(elsewhere) << elsewhere.error().message;
    auto other = format().prompt_tokens(*elsewhere, tokenizer_, answers);
    ASSERT_TRUE(other);
    EXPECT_EQ(other->spliced, 0U);

    fake.script(encode("Done here.</think>Done.<|im_end|>"));
    auto next = job(*again, second->tokens, "msg_1", 20);
    ASSERT_TRUE(engine.submit(next));
    const auto later = drain(*next);
    ASSERT_FALSE(later.empty());
    EXPECT_EQ(later.front().cached_tokens,
              static_cast<std::int64_t>(prompt->tokens.size() + answer.size() - 1));
}

// tool_choice names a function: after the reasoning, the parser writes the opening of the call
// in place of the model's first token, a word or the end of its turn, and the model writes the
// parameters. With the effort off, the answer starts at once.
TEST_F(Qwen4ChatServer, ANamedFunctionOpensTheCallAfterTheReasoning) {
    FakeModel fake(tokenizer_.vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096), answers);
    auto opening = qwen4::qwen4_call_opening(tokenizer_, "bash");
    ASSERT_TRUE(opening) << opening.error().describe();
    ASSERT_GT(opening->size(), 2U);
    const auto rest = encode("<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
                             "<|im_end|>");
    const auto filler = encode("S").front();
    const auto im_end = encode("<|im_end|>").front();
    const std::string chosen =
        R"("tool_choice": {"type": "function", "function": {"name": "bash"}},)";
    struct Case {
        bool thinking;
        std::int32_t first; // the model's first token of the answer
    };
    for (const Case c : {Case{true, filler}, Case{true, im_end}, Case{false, filler}}) {
        auto request = chat_request(std::string("{") + chosen + std::string(kTools) +
                                    (c.thinking ? "" : R"("reasoning_effort": "none",)") +
                                    R"("messages": [{"role": "user", "content": "ls"}]})");
        ASSERT_TRUE(request) << request.error().message;
        std::vector<std::int32_t> script =
            c.thinking ? encode("I run ls.</think>") : std::vector<std::int32_t>{};
        // The first token goes, and the decode steps of the opening's later tokens are not
        // sampled.
        script.push_back(c.first);
        script.insert(script.end(), opening->size() - 1, filler);
        script.insert(script.end(), rest.begin(), rest.end());
        fake.script(script);
        auto prompt = format().prompt_tokens(*request, tokenizer_, answers);
        ASSERT_TRUE(prompt);
        auto made = job(*request, prompt->tokens, "msg_0123456789abcdef01234567", 100);
        ASSERT_TRUE(engine.submit(made));
        const auto updates = drain(*made);
        const auto seen = collect(updates);
        EXPECT_EQ(seen.reasoning, c.thinking ? "I run ls." : "");
        EXPECT_EQ(seen.text, "");
        ASSERT_EQ(seen.calls.size(), 1U) << c.thinking << " " << c.first;
        EXPECT_EQ(seen.calls[0].name, "bash");
        EXPECT_EQ(seen.calls[0].arguments, R"({"command":"ls"})");
        EXPECT_EQ(updates.back().stop_reason, "tool_use");
    }
}

// tool_choice none: the answer ends where a call starts, and the cut answer is not remembered.
TEST_F(Qwen4ChatServer, ToolChoiceNoneEndsTheAnswerWhereACallStarts) {
    FakeModel fake(tokenizer_.vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096), answers);
    auto request = chat_request(std::string(R"({"tool_choice": "none", )") + std::string(kTools) +
                                R"("messages": [{"role": "user", "content": "ls"}]})");
    ASSERT_TRUE(request) << request.error().message;
    fake.script(encode(kToolAnswer));
    auto prompt = format().prompt_tokens(*request, tokenizer_, answers);
    ASSERT_TRUE(prompt);
    auto made = job(*request, prompt->tokens, "msg_x", 100);
    EXPECT_FALSE(made->request.tool_calls);
    ASSERT_TRUE(engine.submit(made));
    const auto updates = drain(*made);
    const auto seen = collect(updates);
    EXPECT_EQ(seen.reasoning, "I should run ls.");
    EXPECT_EQ(seen.text, "Let me check.");
    EXPECT_TRUE(seen.calls.empty());
    ASSERT_EQ(updates.back().kind, Update::Kind::Finished);
    EXPECT_EQ(updates.back().stop_reason, "end_turn");
    EXPECT_EQ(answers.size(), 0U);
}

TEST_F(Qwen4ChatServer, ServesTheChatCompletionsApiOverHttp) {
    FakeModel fake(tokenizer_.vocab_size());
    StatusBoard board;
    ModelHost host(
        [&](const ModelRequest&) -> Result<LoadedModel> {
            return LoadedModel{.model = fake.engine(2048),
                               .tokenizer = {std::shared_ptr<void>(), &tokenizer_},
                               .format = qwen4::qwen4_format(),
                               .name = "qwen4"};
        },
        board);
    ASSERT_TRUE(host.load({.path = "fake"}));
    ServerOptions options;
    options.port = 0;
    options.api_key = "secret";
    options.keep_alive = std::chrono::milliseconds(50);
    options.model_name = "qwen4";
    options.family = "qwen4";
    HttpServer http(host, board, options);
    ASSERT_TRUE(http.bind());
    std::jthread serving([&] { (void)http.listen(); });
    test::HttpClient client("127.0.0.1", http.port());
    client.set_read_timeout(std::chrono::seconds(10));
    const test::HttpHeaders bearer = {{"Authorization", "Bearer secret"}};

    const std::string body = std::string(R"({"model": "qwen4", "stream": true,
      "stream_options": {"include_usage": true}, )") +
                             std::string(kTools) +
                             R"("messages": [{"role": "user", "content": "List the files."}]})";
    fake.script(encode(kToolAnswer));
    auto streamed = client.Post("/v1/chat/completions", bearer, body, "application/json");
    ASSERT_TRUE(streamed);
    EXPECT_EQ(streamed->status, 200);
    const auto checked = test::check_chunks(streamed->body);
    ASSERT_EQ(checked.error, "") << streamed->body;
    EXPECT_EQ(checked.reasoning, "I should run ls.");
    EXPECT_EQ(checked.content, "Let me check.") << "the call's markup goes to no client";
    ASSERT_EQ(checked.calls.size(), 1U);
    EXPECT_EQ(checked.calls[0].name, "bash");
    EXPECT_EQ(checked.calls[0].arguments, R"({"command":"ls"})");
    EXPECT_EQ(checked.finish_reason, "tool_calls");
    ASSERT_TRUE(checked.usage.is_object());

    fake.script(encode("A greeting.</think>Hello.<|im_end|>"));
    auto whole =
        client.Post("/v1/chat/completions", bearer,
                    R"({"max_tokens": 20, "messages": [{"role": "user", "content": "Hi"}]})",
                    "application/json");
    ASSERT_TRUE(whole);
    EXPECT_EQ(whole->status, 200);
    const auto completion = nlohmann::json::parse(whole->body);
    const auto& message = completion["choices"][0]["message"];
    EXPECT_EQ(message["content"], "Hello.");
    EXPECT_EQ(message["reasoning_content"], "A greeting.");
    EXPECT_EQ(completion["choices"][0]["finish_reason"], "stop");
    EXPECT_EQ(completion["model"], "qwen4");

    auto models = client.Get("/v1/models", bearer);
    ASSERT_TRUE(models);
    const auto list = nlohmann::json::parse(models->body);
    EXPECT_EQ(list["object"], "list");
    EXPECT_EQ(list["data"][0]["id"], "qwen4");
    EXPECT_EQ(list["data"][0]["object"], "model");
    EXPECT_EQ(list["data"][0]["owned_by"], "macinfer");
    EXPECT_GT(list["data"][0]["created"].get<std::int64_t>(), 0) << "the time of the load";

    auto unauthorized =
        client.Post("/v1/chat/completions", {},
                    R"({"messages": [{"role": "user", "content": "Hi"}]})", "application/json");
    ASSERT_TRUE(unauthorized);
    EXPECT_EQ(unauthorized->status, 401);
    EXPECT_TRUE(nlohmann::json::parse(unauthorized->body)["error"]["message"].is_string());
    auto refused =
        client.Post("/v1/chat/completions", bearer,
                    R"({"logprobs": true, "messages": [{"role": "user", "content": "Hi"}]})",
                    "application/json");
    ASSERT_TRUE(refused);
    EXPECT_EQ(refused->status, 400);
    auto bad_effort = client.Post(
        "/v1/chat/completions", bearer,
        R"({"reasoning_effort": "extreme", "messages": [{"role": "user", "content": "Hi"}]})",
        "application/json");
    ASSERT_TRUE(bad_effort);
    EXPECT_EQ(bad_effort->status, 400);
    EXPECT_TRUE(nlohmann::json::parse(bad_effort->body)["error"]["message"].is_string());
    http.stop();
}

// The safety reviewer of fx asks for its decision with one tool: tool_choice required on the
// OpenAI routes, {"type": "any"} on the Messages API. fx takes only an answer with exactly one
// call of that tool; any other answer holds the action. The model reasons and starts to answer
// in text, and the engine writes the call's opening in place of that text (ADR-089).
TEST_F(Qwen4ChatServer, TheReviewerOfFxGetsItsDecisionAsACallOnEveryRoute) {
    FakeModel fake(tokenizer_.vocab_size());
    StatusBoard board;
    ModelHost host(
        [&](const ModelRequest&) -> Result<LoadedModel> {
            return LoadedModel{.model = fake.engine(4096),
                               .tokenizer = {std::shared_ptr<void>(), &tokenizer_},
                               .format = qwen4::qwen4_format(),
                               .name = "qwen4"};
        },
        board);
    ASSERT_TRUE(host.load({.path = "fake"}));
    ServerOptions options;
    options.port = 0;
    options.keep_alive = std::chrono::milliseconds(50);
    options.model_name = "qwen4";
    options.family = "qwen4";
    HttpServer http(host, board, options);
    ASSERT_TRUE(http.bind());
    std::jthread serving([&] { (void)http.listen(); });
    test::HttpClient client("127.0.0.1", http.port());
    client.set_read_timeout(std::chrono::seconds(10));

    auto opening = qwen4::qwen4_call_opening(tokenizer_, "permission_decision");
    ASSERT_TRUE(opening) << opening.error().describe();
    // The decode steps of the opening's tokens are not sampled: the filler in their places of
    // the script never reaches the client.
    std::vector<std::int32_t> script = encode("I check the action.</think>");
    script.insert(script.end(), opening->size(), encode("C").front());
    const auto rest =
        encode("<parameter=decision>\nclear\n</parameter>\n</function>\n</tool_call><|im_end|>");
    script.insert(script.end(), rest.begin(), rest.end());
    const std::string schema =
        R"({"type": "object", "properties": {"decision": {"type": "string",
            "enum": ["clear", "caution"]}}, "required": ["decision"]})";
    const std::string conversation =
        R"("max_tokens": 2048, "stream": true,
           "messages": [{"role": "user", "content": "Review: touch a.txt"}])";

    fake.script(script);
    auto chat = client.Post("/v1/chat/completions",
                            std::format(R"({{"tool_choice": "required", "tools": [{{"type":
                              "function", "function": {{"name": "permission_decision",
                              "parameters": {}}}}}], {}}})",
                                        schema, conversation),
                            "application/json");
    ASSERT_TRUE(chat);
    ASSERT_EQ(chat->status, 200) << chat->body;
    const auto chunks = test::check_chunks(chat->body);
    ASSERT_EQ(chunks.error, "") << chat->body;
    EXPECT_EQ(chunks.content, "");
    ASSERT_EQ(chunks.calls.size(), 1U);
    EXPECT_EQ(chunks.calls[0].name, "permission_decision");
    EXPECT_EQ(chunks.calls[0].arguments, R"({"decision":"clear"})");
    EXPECT_EQ(chunks.finish_reason, "tool_calls");

    fake.script(script);
    auto responses =
        client.Post("/v1/responses",
                    std::format(R"({{"tool_choice": "required", "store": false, "tools":
                      [{{"type": "function", "name": "permission_decision", "parameters": {}}}],
                      "max_output_tokens": 2048, "stream": true,
                      "input": [{{"role": "user", "content": "Review: touch a.txt"}}]}})",
                                schema),
                    "application/json");
    ASSERT_TRUE(responses);
    ASSERT_EQ(responses->status, 200) << responses->body;
    const auto events = test::check_responses(responses->body);
    ASSERT_EQ(events.error, "") << responses->body;
    EXPECT_EQ(events.content, "");
    ASSERT_EQ(events.calls.size(), 1U);
    EXPECT_EQ(events.calls[0].name, "permission_decision");
    EXPECT_EQ(events.calls[0].arguments, R"({"decision":"clear"})");
    EXPECT_EQ(events.response["tool_choice"], "required");

    fake.script(script);
    auto messages = client.Post("/v1/messages",
                                std::format(R"({{"tool_choice": {{"type": "any"}}, "tools":
                                  [{{"name": "permission_decision", "input_schema": {}}}],
                                  {}}})",
                                            schema, conversation),
                                "application/json");
    ASSERT_TRUE(messages);
    ASSERT_EQ(messages->status, 200) << messages->body;
    const auto stream = test::check_stream(messages->body);
    ASSERT_EQ(stream.error, "") << messages->body;
    EXPECT_EQ(stream.text, "");
    ASSERT_EQ(stream.tool_uses.size(), 1U);
    EXPECT_EQ(stream.tool_uses[0].name, "permission_decision");
    EXPECT_EQ(stream.tool_uses[0].input, nlohmann::json({{"decision", "clear"}}));
    EXPECT_EQ(stream.stop_reason, "tool_use");
    http.stop();
}

} // namespace
} // namespace macinfer::server::shared
