// Tests for the shared server of `macinfer serve` with the Qwen 4 format (server/shared/,
// server/qwen4/, milestone 11): the request mapping, the prompt with the server's own answers,
// the engine and the HTTP server, with a scripted fake model and a byte tokenizer that has
// Qwen 4's control tokens. They need no GPU, no weights and no downloaded tokenizer. Every
// stream must pass the rules that DeepSeek Harness checks (stream_checker.hpp).
#include <gtest/gtest.h>

#include <httplib.h>

#include <algorithm>
#include <chrono>
#include <format>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>

#include "server/qwen4/format.hpp"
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

std::expected<MessagesRequest, ApiError> parse(std::string_view body) {
    return parse_messages_request(body, format());
}

TEST(Qwen4ServerRequest, MapsTheEffortsOfTheApi) {
    const auto effort = [](std::string_view fields) {
        auto request = parse(std::format(
            R"({{"max_tokens": 5, {}"messages": [{{"role": "user", "content": "Hi"}}]}})", fields));
        EXPECT_TRUE(request) << request.error().message;
        return qwen4::qwen4_effort(*request);
    };
    EXPECT_EQ(*effort(""), "high") << "the release's default";
    EXPECT_EQ(*effort(R"("output_config": {"effort": "low"}, )"), "low");
    EXPECT_EQ(*effort(R"("output_config": {"effort": "medium"}, )"), "high");
    EXPECT_EQ(*effort(R"("output_config": {"effort": "max"}, )"), "xhigh");
    EXPECT_EQ(*effort(R"("output_config": {"effort": "xhigh"}, )"), "xhigh");
    EXPECT_EQ(*effort(R"("thinking": {"type": "disabled"}, "output_config": {"effort": "max"}, )"),
              "off");
    EXPECT_EQ(*effort(R"("thinking": {"type": "adaptive"}, )"), "high");
    auto bad = parse(R"({"max_tokens": 5, "output_config": {"effort": "extreme"},
      "messages": [{"role": "user", "content": "Hi"}]})");
    ASSERT_TRUE(bad);
    const auto refused = format().check(*bad);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().status, 400);
}

// A deferred tool joins the tools only when a tool result refers to it, and the reference
// shows the tool's spec as Qwen 4's tools block writes it.
// tool_choice of the Messages API (ADR-099): none, a named tool, and any with one tool, which
// the safety reviewer of fx sends. What the server cannot force stays auto, as every
// tool_choice was before ADR-099.
TEST(Qwen4ServerRequest, ReadsTheToolChoiceOfTheMessagesApi) {
    const auto choice = [](std::string_view tool_choice, std::string_view tools) {
        return parse(std::format(R"({{"max_tokens": 5, "tool_choice": {}, "tools": [{}],
          "messages": [{{"role": "user", "content": "Hi"}}]}})",
                                 tool_choice, tools));
    };
    constexpr std::string_view kOne =
        R"({"name": "permission_decision", "input_schema": {"type": "object"}})";
    constexpr std::string_view kTwo = R"({"name": "a", "input_schema": {"type": "object"}},
        {"name": "b", "input_schema": {"type": "object"}})";
    using Mode = ToolChoice::Mode;

    const auto any = choice(R"({"type": "any"})", kOne);
    ASSERT_TRUE(any) << any.error().message;
    EXPECT_EQ(any->tool_choice.mode, Mode::Function);
    EXPECT_EQ(any->tool_choice.name, "permission_decision");
    EXPECT_TRUE(any->tool_choice.required);
    const auto named = choice(R"({"type": "tool", "name": "b"})", kTwo);
    ASSERT_TRUE(named) << named.error().message;
    EXPECT_EQ(named->tool_choice.mode, Mode::Function);
    EXPECT_EQ(named->tool_choice.name, "b");
    EXPECT_FALSE(named->tool_choice.required);
    const auto none = choice(R"({"type": "none"})", kTwo);
    ASSERT_TRUE(none);
    EXPECT_EQ(none->tool_choice.mode, Mode::None);
    // This reader refuses no request: what the server cannot force stays auto.
    for (const std::string_view stays_auto :
         {R"({"type": "auto"})", R"({"type": "any"})", R"({"type": "tool", "name": "nope"})",
          R"({"type": "later"})", R"("any")"}) {
        const auto request = choice(stays_auto, kTwo);
        ASSERT_TRUE(request) << stays_auto;
        EXPECT_EQ(request->tool_choice.mode, Mode::Auto) << stays_auto;
    }
}

TEST(Qwen4ServerRequest, WritesReferencedToolsAsTheToolsBlockDoes) {
    auto request = parse(R"({"max_tokens": 5,
      "tools": [{"name": "bash", "description": "Run.", "input_schema": {"type": "object"}},
                {"name": "later", "description": "Later.", "defer_loading": true,
                 "input_schema": {"type": "object"}}],
      "messages": [{"role": "user", "content": "Find a tool."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "search",
                                           "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
          "content": [{"type": "tool_reference", "tool_name": "later"}]}]}]})");
    ASSERT_TRUE(request) << request.error().message;
    ASSERT_EQ(request->tools.size(), 2U) << "the referenced deferred tool joins";
    const auto& result = request->messages.back().blocks.at(0);
    EXPECT_EQ(result.text,
              "<functions>\n<function>{\"type\": \"function\", \"function\": {\"name\": \"later\", "
              "\"description\": \"Later.\", \"parameters\": {\"type\": \"object\"}}}</function>\n"
              "</functions>");
    EXPECT_TRUE(tokenizer::render_qwen4(request->messages, {.tools = request->tools}));
}

class Qwen4Server : public ::testing::Test {
protected:
    Qwen4Server() : tokenizer_(test::qwen4_byte_tokenizer(dir_)) {}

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
                         .parser = parser ? std::move(*parser) : nullptr};
        return made;
    }
    struct Seen {
        std::string reasoning;
        std::string text;
        std::vector<tokenizer::ToolCall> calls;
    };
    static Seen seen(const std::vector<Update>& updates) {
        Seen out;
        for (const Update& update : updates) {
            if (update.kind == Update::Kind::Reasoning) {
                out.reasoning += update.text;
            } else if (update.kind == Update::Kind::Answer) {
                out.text += update.text;
            } else if (update.kind == Update::Kind::ToolCalls) {
                out.calls = update.tool_calls;
            }
        }
        return out;
    }

    test::TempDir dir_;
    tokenizer::BpeTokenizer tokenizer_;
};

constexpr std::string_view kToolAnswer =
    "I should run ls.</think>Let me check.<tool_call>\n<function=bash>\n<parameter=command>\n"
    "ls\n</parameter>\n</function>\n</tool_call><|im_end|>";

// The engine reads the prompt, streams the reasoning, the answer text and the call, and keeps
// the answer's tokens. The client then sends the answer back with a tool result: the spliced
// prompt extends what the model read, so the engine reads only <|im_end|> and the new turn.
TEST_F(Qwen4Server, ATurnReusesTheModelsOwnTokens) {
    FakeModel fake(tokenizer_.vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096), answers);
    const std::string tools =
        R"("tools": [{"name": "bash", "description": "Run.", "input_schema": {"type": "object"}}],)";
    auto request = parse(R"({"max_tokens": 200, "system": "Be brief.", )" + tools +
                         R"("messages": [{"role": "user", "content": "List the files."}]})");
    ASSERT_TRUE(request);
    auto prompt = format().prompt_tokens(*request, tokenizer_, answers);
    ASSERT_TRUE(prompt) << prompt.error().describe();
    // The effort, the tools and the system prompt end where the user's turn starts.
    ASSERT_GT(prompt->base, 1U);
    EXPECT_EQ(prompt->tokens[prompt->base], test::kQwen4ImStartId);
    EXPECT_EQ(prompt->tokens[prompt->base + 1], 'u');
    const auto answer = encode(kToolAnswer);
    fake.script(answer);
    auto first = job(*request, prompt->tokens, "msg_0123456789abcdef01234567", 200);
    ASSERT_TRUE(engine.submit(first));
    const auto updates = drain(*first);
    ASSERT_GE(updates.size(), 4U);
    EXPECT_EQ(updates.front().kind, Update::Kind::Started);
    const Seen got = seen(updates);
    EXPECT_EQ(got.reasoning, "I should run ls.");
    EXPECT_EQ(got.text, "Let me check.") << "the call's markup goes to no client";
    ASSERT_EQ(got.calls.size(), 1U);
    EXPECT_EQ(got.calls[0].name, "bash");
    EXPECT_EQ(got.calls[0].arguments, R"({"command":"ls"})");
    EXPECT_EQ(updates.back().stop_reason, "tool_use");
    EXPECT_EQ(updates.back().output_tokens, static_cast<std::int64_t>(answer.size()));
    EXPECT_EQ(answers.size(), 1U);

    auto again = parse(R"({"max_tokens": 200, "system": "Be brief.", )" + tools + R"("messages": [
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
    auto second = format().prompt_tokens(*again, tokenizer_, answers);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->spliced, 1U);
    // The spliced prompt holds the first prompt and the model's own tokens.
    ASSERT_GT(second->tokens.size(), prompt->tokens.size() + answer.size());
    EXPECT_TRUE(std::equal(prompt->tokens.begin(), prompt->tokens.end(), second->tokens.begin()));
    EXPECT_TRUE(
        std::equal(answer.begin(), answer.end(),
                   second->tokens.begin() + static_cast<std::ptrdiff_t>(prompt->tokens.size())));

    fake.script(encode("Done here.</think>Done.<|im_end|>"));
    auto next = job(*again, second->tokens, "msg_1", 20);
    ASSERT_TRUE(engine.submit(next));
    const auto later = drain(*next);
    ASSERT_FALSE(later.empty());
    // The model read the first prompt and all of its answer but <|im_end|>.
    EXPECT_EQ(later.front().cached_tokens,
              static_cast<std::int64_t>(prompt->tokens.size() + answer.size() - 1));
    ASSERT_EQ(fake.reads.size(), 2U);
    EXPECT_EQ(fake.reads[1].front(), test::kQwen4ImEndId) << "the unread end token comes first";
    EXPECT_EQ(fake.resets, 0);
    EXPECT_EQ(later.back().stop_reason, "end_turn");
}

// With thinking disabled the prompt closes the think block, and the model starts with the
// answer. The kept body gets </think> first, so the client's copy of the answer still lines up.
TEST_F(Qwen4Server, AnAnswerWithThinkingOffComesBackWhole) {
    FakeModel fake(tokenizer_.vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096), answers);
    auto request = parse(R"({"max_tokens": 20, "thinking": {"type": "disabled"},
      "messages": [{"role": "user", "content": "Hi"}]})");
    ASSERT_TRUE(request);
    auto prompt = format().prompt_tokens(*request, tokenizer_, answers);
    ASSERT_TRUE(prompt);
    ASSERT_GE(prompt->tokens.size(), 2U);
    EXPECT_EQ(prompt->tokens[prompt->tokens.size() - 2], test::kQwen4ThinkOpenId);
    EXPECT_EQ(prompt->tokens.back(), test::kQwen4ThinkCloseId);
    const auto answer = encode("Hello.<|im_end|>");
    fake.script(answer);
    auto first = job(*request, prompt->tokens, "msg_5", 20);
    ASSERT_TRUE(engine.submit(first));
    const auto updates = drain(*first);
    const Seen got = seen(updates);
    EXPECT_EQ(got.text, "Hello.");
    EXPECT_TRUE(got.reasoning.empty());

    auto again = parse(R"({"max_tokens": 20, "thinking": {"type": "disabled"}, "messages": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello."}]},
        {"role": "user", "content": "Bye"}]})");
    ASSERT_TRUE(again);
    auto second = format().prompt_tokens(*again, tokenizer_, answers);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->spliced, 1U);
    EXPECT_TRUE(std::equal(prompt->tokens.begin(), prompt->tokens.end(), second->tokens.begin()));
    EXPECT_TRUE(
        std::equal(answer.begin(), answer.end(),
                   second->tokens.begin() + static_cast<std::ptrdiff_t>(prompt->tokens.size())));
}

// A turn that stops at max_tokens inside its reasoning: the kept answer gets </think> and
// <|im_end|>, so the client's copy of the turn reuses it, and the model reads on.
TEST_F(Qwen4Server, ATurnThatStopsEarlyComesBackClosed) {
    FakeModel fake(tokenizer_.vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096), answers);
    auto request =
        parse(R"({"max_tokens": 5, "messages": [{"role": "user", "content": "Count."}]})");
    ASSERT_TRUE(request);
    auto prompt = format().prompt_tokens(*request, tokenizer_, answers);
    ASSERT_TRUE(prompt);
    const auto script = encode("Counting.</think>one<|im_end|>");
    fake.script(script);
    auto first = job(*request, prompt->tokens, "msg_2", 4);
    ASSERT_TRUE(engine.submit(first));
    const auto updates = drain(*first);
    ASSERT_FALSE(updates.empty());
    EXPECT_EQ(updates.back().stop_reason, "max_tokens");
    const Seen got = seen(updates);
    EXPECT_EQ(got.reasoning, "Coun");

    auto again = parse(
        R"({"max_tokens": 5, "messages": [{"role": "user", "content": "Count."},
          {"role": "assistant", "content": [{"type": "thinking", "thinking": "Coun",
           "signature": "msg_2"}]}, {"role": "user", "content": "Go on."}]})");
    ASSERT_TRUE(again);
    auto second = format().prompt_tokens(*again, tokenizer_, answers);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->spliced, 1U);
    const std::size_t at = prompt->tokens.size();
    ASSERT_GT(second->tokens.size(), at + 6);
    EXPECT_TRUE(std::equal(script.begin(), script.begin() + 4,
                           second->tokens.begin() + static_cast<std::ptrdiff_t>(at)));
    EXPECT_EQ(second->tokens[at + 4], test::kQwen4ThinkCloseId);
    EXPECT_EQ(second->tokens[at + 5], test::kQwen4ImEndId);

    fake.script(encode("More.</think>five<|im_end|>"));
    auto next = job(*again, second->tokens, "msg_3", 20);
    ASSERT_TRUE(engine.submit(next));
    const auto later = drain(*next);
    ASSERT_FALSE(later.empty());
    EXPECT_EQ(later.front().cached_tokens, static_cast<std::int64_t>(at + 3));
    EXPECT_EQ(fake.resets, 0);
}

// The whole path over HTTP: checks, a streamed answer that passes dsh's rules, a JSON answer
// for stream: false, the models list, and the errors.
TEST_F(Qwen4Server, ServesTheMessagesApiOverHttp) {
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
    httplib::Client client("127.0.0.1", http.port());
    client.set_read_timeout(std::chrono::seconds(10));
    const httplib::Headers key = {{"x-api-key", "secret"}};

    const std::string body = R"({"model": "qwen4", "max_tokens": 300, "stream": true,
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

    fake.script(encode("A greeting.</think>Hello.<|im_end|>"));
    auto whole =
        client.Post("/v1/messages", key,
                    R"({"max_tokens": 40, "messages": [{"role": "user", "content": "Hi"}]})",
                    "application/json");
    ASSERT_TRUE(whole);
    EXPECT_EQ(whole->status, 200);
    const auto message = nlohmann::json::parse(whole->body);
    ASSERT_EQ(message["content"].size(), 2U);
    EXPECT_EQ(message["content"][0]["type"], "thinking");
    EXPECT_EQ(message["content"][1]["text"], "Hello.");
    EXPECT_EQ(message["stop_reason"], "end_turn");

    auto models = client.Get("/v1/models", key);
    ASSERT_TRUE(models);
    EXPECT_EQ(nlohmann::json::parse(models->body)["data"][0]["id"], "qwen4");

    const auto status = [&](const httplib::Headers& headers, const std::string& request) {
        auto res = client.Post("/v1/messages", headers, request, "application/json");
        return res ? res->status : -1;
    };
    const std::string hi = R"({"max_tokens": 5, "messages": [{"role": "user", "content": "Hi"}]})";
    EXPECT_EQ(status({}, hi), 401) << "no key";
    EXPECT_EQ(status({{"x-api-key", "secret"}, {"Origin", "https://example.com"}}, hi), 403);
    EXPECT_EQ(status({{"Authorization", "Bearer secret"}}, R"({"messages": []})"), 400);
    EXPECT_EQ(status(key, R"({"max_tokens": 5, "output_config": {"effort": "extreme"},
      "messages": [{"role": "user", "content": "Hi"}]})"),
              400)
        << "an effort that Qwen 4 does not have";
    std::string long_text(3000, 'x'); // one byte token each: past the context of 2,048
    EXPECT_EQ(status(key, R"({"max_tokens": 5, "messages": [{"role": "user", "content": ")" +
                              long_text + R"("}]})"),
              400);
    http.stop();
}

} // namespace
} // namespace macinfer::server::shared
