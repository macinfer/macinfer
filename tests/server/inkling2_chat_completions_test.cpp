// Tests for the OpenAI Chat Completions API of `macinfer serve` with Inkling-2-Mini
// (server/inkling2/chat_completions.hpp, ADR-089): the mapping to the template's format, and
// the engine and HTTP server with a scripted fake model. The engine and HTTP tests need
// Inkling-2-Mini's tokenizer. Every stream must pass chunk_checker.hpp.
#include <gtest/gtest.h>

#include "server/http_client.hpp"

#include <chrono>
#include <nlohmann/json.hpp>
#include <thread>

#include "server/chunk_checker.hpp"
#include "server/family_fixture.hpp"
#include "server/inkling2/format.hpp"
#include "server/openai.hpp"
#include "server/shared/answers.hpp"
#include "server/shared/control.hpp"
#include "server/shared/engine.hpp"
#include "server/shared/http.hpp"
#include "server/shared/request.hpp"
#include "tokenizer/inkling2_chat.hpp"

namespace macinfer::server::shared {
namespace {

const ChatFormat& inkling() {
    static const auto format = inkling2::inkling2_format();
    return *format;
}

// The request's effort and tools as Inkling's template takes them.
tokenizer::Inkling2ChatOptions inkling_options(const MessagesRequest& request) {
    auto effort = inkling2::inkling2_effort(request);
    EXPECT_TRUE(effort) << effort.error().message;
    return {.reasoning_effort = effort.value_or(""), .tools = request.tools};
}

using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using Role = ChatMessage::Role;

constexpr std::string_view kTools =
    R"("tools": [{"type": "function", "function": {"name": "bash", "description": "Run.",
       "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}],)";

// System and developer messages keep their places, tool results become tool messages, and the
// prompt is the one that the same conversation gives on the Messages API.
TEST(Inkling2ChatCompletions, MapsToTheSamePromptAsTheMessagesApi) {
    const auto chat = parse_chat_request(std::string(R"({"reasoning_effort": "medium", )") +
                                         std::string(kTools) + R"(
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
    const auto request = inkling().chat_request(*chat);
    ASSERT_TRUE(request) << request.error().message;
    EXPECT_EQ(inkling_options(*request).reasoning_effort, "medium");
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
                                                 inkling());
    ASSERT_TRUE(messages) << messages.error().message;
    // The tool message names the call's tool, which both requests give, so the ids can differ.
    auto from_chat = tokenizer::render_inkling2(request->messages, inkling_options(*request));
    auto from_messages = tokenizer::render_inkling2(messages->messages, inkling_options(*messages));
    ASSERT_TRUE(from_chat && from_messages);
    EXPECT_EQ(*from_chat, *from_messages);
}

TEST(Inkling2ChatCompletions, MapsTheEffortsAndRefusesWhatTheTemplateCannotWrite) {
    const auto mapped = [](const std::string& fields,
                           const std::string& messages = R"([{"role": "user", "content": "Hi"}])") {
        auto chat = parse_chat_request("{" + fields + R"(, "messages": )" + messages + "}");
        EXPECT_TRUE(chat) << fields;
        return inkling().chat_request(*chat);
    };
    const auto effort = [&](const std::string& fields) {
        const auto request = mapped(fields);
        EXPECT_TRUE(request) << fields;
        return request ? inkling_options(*request).reasoning_effort : std::string();
    };
    EXPECT_EQ(effort(R"("model": "x")"), "high");
    for (const std::string name : {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) {
        EXPECT_EQ(effort(R"("reasoning_effort": ")" + name + "\""), name);
    }
    EXPECT_EQ(effort(R"("thinking": {"type": "disabled"}, "reasoning_effort": "max")"), "none");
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

class Inkling2ChatServer : public Inkling2Fixture {};

// The model's turn as it writes it. Its JSON has spaces, which the template does not write.
constexpr std::string_view kToolAnswer =
    "<|message_model|><|content_thinking|>I should run ls.<|end_message|>"
    "<|message_model|><|content_text|>Let me check.<|end_message|>"
    "<|message_model|>bash<|content_invoke_tool_json|>"
    "{\"name\": \"bash\", \"args\": {\"command\": \"ls\"}}<|end_message|>"
    "<|content_model_end_sampling|>";

struct Seen {
    std::string reasoning;
    std::string text;
    std::vector<tokenizer::ToolCall> calls;
};
Seen collect(const std::vector<Update>& updates) {
    Seen seen;
    for (const Update& update : updates) {
        if (update.kind == Update::Kind::Reasoning) {
            seen.reasoning += update.text;
        } else if (update.kind == Update::Kind::Answer) {
            seen.text += update.text;
        } else if (update.kind == Update::Kind::ToolCalls) {
            seen.calls.insert(seen.calls.end(), update.tool_calls.begin(), update.tool_calls.end());
        }
    }
    return seen;
}

// An OpenAI client sends the answer back without its reasoning_content. The prompt still gets
// the model's own tokens of the turn, its thinking message included, so the engine reads only
// the tool result.
TEST_F(Inkling2ChatServer, ATurnWithoutTheReasoningReusesTheModelsOwnTokens) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/false), answers);
    const std::string start = std::string("{") + std::string(kTools) + R"("messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "List the files."})";
    auto chat = parse_chat_request(start + "]}");
    ASSERT_TRUE(chat);
    auto request = format().chat_request(*chat);
    ASSERT_TRUE(request);
    auto prompt = format().prompt_tokens(*request, *tokenizer_, answers);
    ASSERT_TRUE(prompt) << prompt.error().describe();
    EXPECT_EQ(prompt->tokens[prompt->base], tokenizer_->token_id(tokenizer::kInkling2User));
    const auto answer = encode(kToolAnswer);
    fake.script(answer);
    auto job = std::make_shared<Job>();
    job->request = {.message_id = "msg_0123456789abcdef01234567",
                    .prompt = prompt->tokens,
                    .base = prompt->base,
                    .max_new_tokens = 100,
                    .parser = parser(*request)};
    ASSERT_TRUE(engine.submit(job));
    // A client sends its next request as soon as it reads the end. So the answer is in the
    // memory when the end goes out, not some time later.
    std::vector<Update> updates;
    while (auto update = job->updates.pop(std::chrono::seconds(10))) {
        updates.push_back(std::move(*update));
        if (updates.back().kind == Update::Kind::Finished) {
            EXPECT_EQ(answers.size(), 1U) << "the answer is remembered before its end";
            break;
        }
    }
    (void)drain(*job);
    const auto seen = collect(updates);
    EXPECT_EQ(seen.reasoning, "I should run ls.");
    ASSERT_EQ(seen.calls.size(), 1U);

    auto again = parse_chat_request(start + R"(,
        {"role": "assistant", "content": "Let me check.", "tool_calls": [
          {"id": "call_0123456789abcdef01234567_0", "type": "function",
           "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]},
        {"role": "tool", "tool_call_id": "call_0123456789abcdef01234567_0", "content": "a.txt"}]})");
    ASSERT_TRUE(again);
    auto next_request = format().chat_request(*again);
    ASSERT_TRUE(next_request);
    auto second = format().prompt_tokens(*next_request, *tokenizer_, answers);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->spliced, 1U);
    EXPECT_EQ(second->base, prompt->base);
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
                     .parser = parser(*next_request)};
    ASSERT_TRUE(engine.submit(next));
    const auto later = drain(*next);
    ASSERT_FALSE(later.empty());
    const auto read_before = static_cast<std::int64_t>(prompt->tokens.size() + answer.size() - 1);
    EXPECT_EQ(later.front().cached_tokens, read_before);
}

// tool_choice names a function: the model writes its thinking message, and where it starts
// its next message, or would end its turn, the engine writes the opening of the call.
TEST_F(Inkling2ChatServer, ANamedFunctionOpensTheCallAfterTheReasoning) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/false), answers);
    auto forced = inkling2::inkling2_call_opening(*tokenizer_, "bash");
    ASSERT_TRUE(forced) << forced.error().describe();
    const auto rest = encode(R"({"command":"ls"}}<|end_message|><|content_model_end_sampling|>)");
    const auto filler = encode("Sure").front();
    const auto thinking = encode("<|message_model|><|content_thinking|>I run ls.<|end_message|>");
    // Once the model starts a text message after its reasoning, and once it ends its turn.
    for (const bool ends : {false, true}) {
        std::vector<std::int32_t> script = thinking;
        if (ends) {
            script.push_back(*tokenizer_->token_id(tokenizer::kInkling2EndTurn));
            script.insert(script.end(), forced->size(), filler);
        } else {
            script.push_back(*tokenizer_->token_id(tokenizer::kInkling2Model));
            script.push_back(*tokenizer_->token_id(tokenizer::kInkling2Text));
            script.insert(script.end(), forced->size() - 1, filler);
        }
        script.insert(script.end(), rest.begin(), rest.end());
        fake.script(script);
        MessagesRequest named;
        named.tool_choice = {.mode = ToolChoice::Mode::Function, .name = "bash"};
        auto job = std::make_shared<Job>();
        job->request = {.message_id = "msg_0123456789abcdef01234567",
                        .prompt = encode("<|message_user|><|content_text|>ls<|end_message|>"),
                        .max_new_tokens = 100,
                        .parser = parser(named)};
        ASSERT_TRUE(engine.submit(job));
        const auto updates = drain(*job);
        const auto seen = collect(updates);
        EXPECT_EQ(seen.reasoning, "I run ls.");
        EXPECT_EQ(seen.text, "");
        ASSERT_EQ(seen.calls.size(), 1U) << ends;
        EXPECT_EQ(seen.calls[0].name, "bash");
        EXPECT_EQ(seen.calls[0].arguments, R"({"command":"ls"})");
        EXPECT_EQ(updates.back().stop_reason, "tool_use");
    }
}

// tool_choice none: the answer ends where a call starts, and the cut answer is not remembered.
TEST_F(Inkling2ChatServer, ToolChoiceNoneEndsTheAnswerWhereACallStarts) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/false), answers);
    fake.script(encode(kToolAnswer));
    auto job = std::make_shared<Job>();
    job->request = {.message_id = "msg_x",
                    .prompt = encode("<|message_user|><|content_text|>ls<|end_message|>"),
                    .max_new_tokens = 100,
                    .parser = parser(),
                    .tool_calls = false};
    ASSERT_TRUE(engine.submit(job));
    const auto updates = drain(*job);
    const auto seen = collect(updates);
    EXPECT_EQ(seen.reasoning, "I should run ls.");
    EXPECT_EQ(seen.text, "Let me check.");
    EXPECT_TRUE(seen.calls.empty());
    ASSERT_EQ(updates.back().kind, Update::Kind::Finished);
    EXPECT_EQ(updates.back().stop_reason, "end_turn");
    EXPECT_EQ(answers.size(), 0U);
}

TEST_F(Inkling2ChatServer, ServesTheChatCompletionsApiOverHttp) {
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
    const test::HttpHeaders bearer = {{"Authorization", "Bearer secret"}};

    const std::string body = std::string(R"({"model": "inkling-2-mini", "stream": true,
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
    EXPECT_EQ(checked.content, "Let me check.") << "the call's name and JSON go to no client";
    ASSERT_EQ(checked.calls.size(), 1U);
    EXPECT_EQ(checked.calls[0].name, "bash");
    EXPECT_EQ(checked.calls[0].arguments, R"({"command":"ls"})");
    EXPECT_EQ(checked.finish_reason, "tool_calls");
    ASSERT_TRUE(checked.usage.is_object());

    fake.script(encode("<|message_model|><|content_thinking|>A greeting.<|end_message|>"
                       "<|message_model|><|content_text|>Hello.<|end_message|>"
                       "<|content_model_end_sampling|>"));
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
    EXPECT_EQ(completion["model"], "inkling-2-mini");

    auto models = client.Get("/v1/models", bearer);
    ASSERT_TRUE(models);
    const auto list = nlohmann::json::parse(models->body);
    EXPECT_EQ(list["object"], "list");
    EXPECT_EQ(list["data"][0]["id"], "inkling-2-mini");
    EXPECT_EQ(list["data"][0]["object"], "model");
    EXPECT_EQ(list["data"][0]["owned_by"], "macinfer");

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
    http.stop();
}

} // namespace
} // namespace macinfer::server::shared
