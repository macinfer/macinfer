// Tests for the shared server of `macinfer serve` with the DeepSeek-V4 format
// (server/shared/engine.hpp, server/shared/http.hpp, server/deepseek_v4/format.hpp), with a
// scripted fake model: no GPU and no weights, only DeepSeek-V4's tokenizer. Every stream must
// pass the rules that DeepSeek Harness checks.
#include <gtest/gtest.h>

#include "server/http_client.hpp"

#include <chrono>
#include <filesystem>
#include <format>
#include <nlohmann/json.hpp>
#include <thread>

#include "server/family_fixture.hpp"
#include "server/shared/answers.hpp"
#include "server/shared/control.hpp"
#include "server/shared/engine.hpp"
#include "server/shared/http.hpp"
#include "server/shared/request.hpp"
#include "server/stream_checker.hpp"
#include "test_support.hpp"
#include "tokenizer/deepseek_chat.hpp"

namespace macinfer::server::shared {
namespace {

class DeepseekV4Server : public DeepseekV4Fixture {};

constexpr std::string_view kToolAnswer =
    "Let me check.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"bash\">\n"
    "<｜DSML｜parameter name=\"command\" string=\"true\">ls</｜DSML｜parameter>\n"
    "</｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>";

// The engine reads the prompt, streams the answer text and the call, and keeps the answer's
// tokens. The client then sends the answer back with a tool result: the spliced prompt
// extends what the model read, so the engine reads only the end token and the new turn.
TEST_F(DeepseekV4Server, ATurnReusesTheModelsOwnTokens) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/false), answers);

    const std::string first_body = R"({"max_tokens": 100,
      "system": "Be brief.",
      "tools": [{"name": "bash", "description": "Run.", "input_schema": {"type": "object"}}],
      "messages": [{"role": "user", "content": "List the files."}]})";
    auto request = parse_messages_request(first_body, format());
    ASSERT_TRUE(request);
    auto prompt = format().prompt_tokens(*request, *tokenizer_, answers);
    ASSERT_TRUE(prompt);
    // The system prompt and the tools end where the first user turn starts.
    ASSERT_GT(prompt->base, 1U);
    EXPECT_EQ(prompt->tokens[prompt->base], tokenizer_->token_id(tokenizer::kDeepseekUser));
    const auto answer = encode(kToolAnswer);
    fake.script(answer);
    auto job = std::make_shared<Job>();
    job->request = {.message_id = "msg_0123456789abcdef01234567",
                    .prompt = prompt->tokens,
                    .max_new_tokens = 100,
                    .parser = parser(*request)};
    ASSERT_TRUE(engine.submit(job));
    const auto updates = drain(*job);
    ASSERT_GE(updates.size(), 4U);
    EXPECT_EQ(updates.front().kind, Update::Kind::Started);
    EXPECT_EQ(updates.front().input_tokens, static_cast<std::int64_t>(prompt->tokens.size()));
    EXPECT_EQ(updates.front().cached_tokens, 0);
    std::string text;
    std::vector<tokenizer::ToolCall> calls;
    for (const Update& update : updates) {
        if (update.kind == Update::Kind::Answer) {
            text += update.text;
        } else if (update.kind == Update::Kind::ToolCalls) {
            calls = update.tool_calls;
        }
    }
    EXPECT_EQ(text, "Let me check.");
    ASSERT_EQ(calls.size(), 1U);
    EXPECT_EQ(calls[0].arguments, R"({"command": "ls"})");
    EXPECT_EQ(updates.back().kind, Update::Kind::Finished);
    EXPECT_EQ(updates.back().stop_reason, "tool_use");
    EXPECT_EQ(updates.back().output_tokens, static_cast<std::int64_t>(answer.size()));
    EXPECT_EQ(answers.size(), 1U);
    ASSERT_EQ(fake.reads.size(), 1U);
    EXPECT_EQ(fake.reads[0], prompt->tokens);

    // The client sends the answer back, as dsh does, with the tool result.
    const std::string second_body = R"({"max_tokens": 100,
      "system": "Be brief.",
      "tools": [{"name": "bash", "description": "Run.", "input_schema": {"type": "object"}}],
      "messages": [{"role": "user", "content": "List the files."},
        {"role": "assistant", "content": [{"type": "text", "text": "Let me check."},
          {"type": "tool_use", "id": "toolu_0123456789abcdef01234567_0", "name": "bash",
           "input": {"command": "ls"}}]},
        {"role": "user", "content": [{"type": "tool_result",
          "tool_use_id": "toolu_0123456789abcdef01234567_0", "content": "a.txt"}]}]})";
    auto again = parse_messages_request(second_body, format());
    ASSERT_TRUE(again);
    auto second = format().prompt_tokens(*again, *tokenizer_, answers);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->spliced, 1U);
    // The spliced prompt holds the first prompt and the model's own tokens.
    ASSERT_GT(second->tokens.size(), prompt->tokens.size() + answer.size());
    EXPECT_TRUE(
        std::equal(answer.begin(), answer.end(),
                   second->tokens.begin() + static_cast<std::ptrdiff_t>(prompt->tokens.size())));

    fake.script(encode("Done.<｜end▁of▁sentence｜>"));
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
    EXPECT_EQ(fake.reads[1].size(), second->tokens.size() - static_cast<std::size_t>(read_before));
    EXPECT_EQ(fake.resets, 0);
    EXPECT_EQ(later.back().stop_reason, "end_turn");
}

// The template writes a thinking answer and a chat answer in other ways, so an answer's tokens
// go back only into a request of the same mode (OutputParser::answer_tag).
TEST_F(DeepseekV4Server, AnAnswerFitsOnlyARequestOfItsMode) {
    AnswerMemory answers;
    const std::string id = "msg_0123456789abcdef01234567";
    const tokenizer::ChatMessage turn{
        .role = tokenizer::ChatMessage::Role::Assistant, .content = "Done.", .thinking = "Hmm."};
    auto made = parser(*parse_messages_request(
        R"({"max_tokens": 5, "thinking": {"type": "enabled"},
            "messages": [{"role": "user", "content": "a"}]})",
        format()));
    ASSERT_TRUE(made);
    answers.remember(id, canonical_answer(turn) + made->answer_tag(), {11, 22, 33});
    const auto spliced = [&](std::string_view thinking) {
        auto request = parse_messages_request(
            std::format(R"({{"max_tokens": 5, "thinking": {{"type": "{}"}}, "messages": [
              {{"role": "user", "content": "a"}},
              {{"role": "assistant", "content": [
                {{"type": "thinking", "thinking": "Hmm.", "signature": "{}"}},
                {{"type": "text", "text": "Done."}}]}},
              {{"role": "user", "content": "b"}}]}})",
                        thinking, id),
            format());
        EXPECT_TRUE(request) << request.error().message;
        auto prompt = format().prompt_tokens(*request, *tokenizer_, answers);
        EXPECT_TRUE(prompt) << prompt.error().describe();
        return prompt ? prompt->spliced : 99U;
    };
    EXPECT_EQ(spliced("enabled"), 1U);
    EXPECT_EQ(spliced("disabled"), 0U) << "a chat request renders the turn another way";
}

// A prompt that does not extend what the model read starts over.
TEST_F(DeepseekV4Server, ADifferentPromptStartsOver) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/false), answers);
    for (const auto& prompt :
         {std::vector<std::int32_t>{5, 6, 7}, std::vector<std::int32_t>{5, 9}}) {
        fake.script(encode("Hi.<｜end▁of▁sentence｜>"));
        auto job = std::make_shared<Job>();
        job->request = {
            .message_id = "msg_x", .prompt = prompt, .max_new_tokens = 5, .parser = parser()};
        ASSERT_TRUE(engine.submit(job));
        (void)drain(*job);
    }
    EXPECT_EQ(fake.resets, 1);
    ASSERT_EQ(fake.reads.size(), 2U);
    EXPECT_EQ(fake.reads[1], (std::vector<std::int32_t>{5, 9}));
}

// A retried request finds the checkpoint at its prompt's end, with the last logits: the
// model reads nothing and answers at once.
TEST_F(DeepseekV4Server, ARetryReadsNothing) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/true), answers);
    const std::vector<std::int32_t> prompt = {5, 6, 7, 8};
    std::vector<std::string> texts;
    for (int attempt = 0; attempt < 2; ++attempt) {
        fake.script(encode("Hi there.<｜end▁of▁sentence｜>"));
        auto job = std::make_shared<Job>();
        job->request = {
            .message_id = "msg_r", .prompt = prompt, .max_new_tokens = 9, .parser = parser()};
        ASSERT_TRUE(engine.submit(job));
        const auto updates = drain(*job);
        ASSERT_FALSE(updates.empty());
        EXPECT_EQ(updates.front().cached_tokens, attempt == 0 ? 0 : 4);
        EXPECT_EQ(updates.front().input_tokens, attempt == 0 ? 4 : 0);
        std::string text;
        for (const Update& update : updates) {
            if (update.kind == Update::Kind::Answer) {
                text += update.text;
            }
        }
        texts.push_back(text);
    }
    EXPECT_EQ(texts[0], "Hi there.");
    EXPECT_EQ(texts[1], texts[0]);
    EXPECT_EQ(fake.reads.size(), 1U);
    EXPECT_EQ(fake.restores, (std::vector<std::int64_t>{4}));
    EXPECT_EQ(fake.resets, 0);
}

// A job that the client leaves stops between two tokens. The model keeps what it read, so the
// next request still reuses it.
TEST_F(DeepseekV4Server, ACancelledJobStopsAndKeepsTheState) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/false), answers);
    fake.script(encode("one two three four five six seven<｜end▁of▁sentence｜>"));
    auto job = std::make_shared<Job>();
    job->request = {
        .message_id = "msg_c", .prompt = {5, 6, 7}, .max_new_tokens = 50, .parser = parser()};
    int steps = 0;
    fake.on_decode = [&] {
        if (++steps == 3) {
            job->cancelled = true;
        }
    };
    ASSERT_TRUE(engine.submit(job));
    const auto updates = drain(*job);
    EXPECT_TRUE(std::ranges::none_of(
        updates, [](const Update& u) { return u.kind == Update::Kind::Finished; }));
    EXPECT_EQ(answers.size(), 0U);
    fake.on_decode = {};

    // The next prompt extends what was read: the prompt and the decoded tokens.
    std::vector<std::int32_t> extended = {5, 6, 7};
    extended.insert(extended.end(), fake.decodes.begin(), fake.decodes.end());
    extended.push_back(8);
    fake.script(encode("Ok.<｜end▁of▁sentence｜>"));
    auto next = std::make_shared<Job>();
    next->request = {
        .message_id = "msg_d", .prompt = extended, .max_new_tokens = 5, .parser = parser()};
    ASSERT_TRUE(engine.submit(next));
    const auto later = drain(*next);
    ASSERT_FALSE(later.empty());
    EXPECT_EQ(later.front().cached_tokens, static_cast<std::int64_t>(extended.size() - 1));
    EXPECT_EQ(fake.resets, 0);
}

// stop() fails the jobs that wait, and the engine takes no more.
TEST_F(DeepseekV4Server, StoppingFailsTheWaitingJobs) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    auto engine = std::make_unique<Engine>(fake.engine(4096, /*state_copies=*/false), answers,
                                           EngineOptions{.queue_limit = 4});
    fake.script(encode("a b c d e f g h<｜end▁of▁sentence｜>"));
    std::vector<std::shared_ptr<Job>> jobs;
    for (int i = 0; i < 3; ++i) {
        auto job = std::make_shared<Job>();
        job->request = {
            .message_id = "msg_s", .prompt = {5, 6}, .max_new_tokens = 20, .parser = parser()};
        jobs.push_back(job);
        ASSERT_TRUE(engine->submit(job));
    }
    engine->stop();
    EXPECT_FALSE(engine->submit(std::make_shared<Job>()));
    for (const auto& job : jobs) {
        const auto updates = drain(*job);
        EXPECT_TRUE(job->updates.closed());
        if (!updates.empty() && updates.back().kind == Update::Kind::Failed) {
            EXPECT_EQ(updates.back().error.status, 529);
        }
    }
}

// The whole path over HTTP: checks, a streamed answer that passes dsh's rules, a JSON answer
// for stream: false, the models list, and the errors.
TEST_F(DeepseekV4Server, ServesTheMessagesApiOverHttp) {
    FakeModel fake(tokenizer_->vocab_size());
    StatusBoard board;
    ModelHost host(
        [&](const ModelRequest&) -> Result<LoadedModel> {
            return LoadedModel{.model = fake.engine(2048),
                               .tokenizer = {std::shared_ptr<void>(), tokenizer_},
                               .format = format_ptr(),
                               .name = "deepseek-v4-flash"};
        },
        board);
    ASSERT_TRUE(host.load({.path = "fake"}));
    ServerOptions options;
    options.port = 0;
    options.api_key = "secret";
    options.keep_alive = std::chrono::milliseconds(50);
    HttpServer http(host, board, options);
    ASSERT_TRUE(http.bind());
    std::jthread serving([&] { (void)http.listen(); });
    test::HttpClient client("127.0.0.1", http.port());
    client.set_read_timeout(std::chrono::seconds(10));
    const test::HttpHeaders key = {{"x-api-key", "secret"}};

    const std::string body = R"({"model": "deepseek-v4-flash", "max_tokens": 200, "stream": true,
      "thinking": {"type": "enabled"},
      "tools": [{"name": "bash", "description": "Run.", "input_schema": {"type": "object"}}],
      "messages": [{"role": "user", "content": "List the files."}]})";
    fake.script(encode(std::string("I should run ls.</think>") + std::string(kToolAnswer)));
    auto streamed = client.Post("/v1/messages", key, body, "application/json");
    ASSERT_TRUE(streamed);
    EXPECT_EQ(streamed->status, 200);
    const auto checked = test::check_stream(streamed->body);
    ASSERT_EQ(checked.error, "") << streamed->body;
    EXPECT_EQ(checked.reasoning, "I should run ls.");
    EXPECT_EQ(checked.text, "Let me check.");
    ASSERT_EQ(checked.tool_uses.size(), 1U);
    EXPECT_EQ(checked.tool_uses[0].input["command"], "ls");
    EXPECT_EQ(checked.stop_reason, "tool_use");

    fake.script(encode("Hello.<｜end▁of▁sentence｜>"));
    auto whole =
        client.Post("/v1/messages", key,
                    R"({"max_tokens": 9, "messages": [{"role": "user", "content": "Hi"}]})",
                    "application/json");
    ASSERT_TRUE(whole);
    EXPECT_EQ(whole->status, 200);
    const auto message = nlohmann::json::parse(whole->body);
    EXPECT_EQ(message["content"][0]["text"], "Hello.");
    EXPECT_EQ(message["stop_reason"], "end_turn");

    // The models list holds the loaded model, under its loader's name.
    auto models = client.Get("/v1/models", key);
    ASSERT_TRUE(models);
    EXPECT_EQ(nlohmann::json::parse(models->body)["data"][0]["id"], "deepseek-v4-flash");

    const auto status = [&](const test::HttpHeaders& headers, const std::string& request) {
        auto res = client.Post("/v1/messages", headers, request, "application/json");
        return res ? res->status : -1;
    };
    const std::string hi = R"({"max_tokens": 5, "messages": [{"role": "user", "content": "Hi"}]})";
    EXPECT_EQ(status({}, hi), 401) << "no key";
    EXPECT_EQ(status({{"x-api-key", "secret"}, {"Origin", "https://example.com"}}, hi), 403);
    EXPECT_EQ(status({{"x-api-key", "secret"}, {"Host", "evil.example:80"}}, hi), 403);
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
