// Tests for the OpenAI Chat Completions API of `macinfer serve` (server/openai.hpp, ADR-089):
// the request reader, the chunk writer, the mapping of the DeepSeek-V4 format
// (server/deepseek_v4/format.hpp), and the shared engine and HTTP server with a scripted fake
// model. The engine and HTTP tests need DeepSeek-V4's tokenizer. Every stream must pass
// chunk_checker.hpp.
#include <gtest/gtest.h>

#include "server/http_client.hpp"

#include <chrono>
#include <nlohmann/json.hpp>
#include <thread>

#include "server/chunk_checker.hpp"
#include "server/deepseek_v4/format.hpp"
#include "server/family_fixture.hpp"
#include "server/openai.hpp"
#include "server/shared/answers.hpp"
#include "server/shared/control.hpp"
#include "server/shared/engine.hpp"
#include "server/shared/http.hpp"
#include "server/shared/request.hpp"
#include "tokenizer/deepseek_chat.hpp"

namespace macinfer::server::shared {
namespace {

using tokenizer::ChatMessage;
using tokenizer::ContentBlock;
using Role = ChatMessage::Role;

const ChatFormat& deepseek() {
    static const auto format = deepseek_v4::deepseek_format();
    return *format;
}

// A request as the DeepSeek-V4 format writes it: its thinking mode and effort, and its
// messages with one system prompt.
struct DeepseekView {
    tokenizer::DeepseekChatOptions chat;
    std::vector<ChatMessage> messages;
    std::vector<std::string> answer_keys;
};
DeepseekView deepseek_view(const MessagesRequest& request) {
    auto options = deepseek_v4::deepseek_options(request);
    EXPECT_TRUE(options) << options.error().message;
    auto conversation = deepseek_v4::deepseek_conversation(request);
    return {.chat = options.value_or(tokenizer::DeepseekChatOptions{}),
            .messages = std::move(conversation.messages),
            .answer_keys = std::move(conversation.answer_keys)};
}

constexpr std::string_view kTools =
    R"("tools": [{"type": "function", "function": {"name": "bash", "description": "Run.",
       "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
       "strict": true}}],)";

// A request of a tool round, as an OpenAI agent sends it: instructions, a tool, the user's
// message, the server's answer with a call, the call's result, and a question.
TEST(ChatRequest, ReadsAToolRound) {
    const auto request = parse_chat_request(std::string(R"({"model": "deepseek-v4-flash",
      "max_tokens": 100, "max_completion_tokens": 200, "temperature": 0.6, "top_p": 0.9,
      "seed": -1, "stop": "END", "stream": true, "stream_options": {"include_usage": true},
      "reasoning_effort": "medium", "tool_choice": {"type": "function", "function": {"name": "bash"}},
      "frequency_penalty": 0, "presence_penalty": 0, "user": "u", "n": 1, "logprobs": false,
      "parallel_tool_calls": true, "response_format": {"type": "text"}, )") +
                                            std::string(kTools) + R"(
      "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "developer", "content": [{"type": "text", "text": "Use tools."}]},
        {"role": "user", "content": [{"type": "text", "text": "List"}, {"type": "text", "text": "the files."}]},
        {"role": "assistant", "content": null, "reasoning_content": "I run ls.",
         "tool_calls": [{"id": "call_0123456789abcdef01234567_0", "type": "function",
                         "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}}]},
        {"role": "tool", "tool_call_id": "call_0123456789abcdef01234567_0", "content": "a.txt"},
        {"role": "user", "content": "And now?"}]})");
    ASSERT_TRUE(request) << request.error().message;
    EXPECT_EQ(request->model, "deepseek-v4-flash");
    EXPECT_EQ(request->max_tokens, 200) << "max_completion_tokens wins";
    EXPECT_EQ(request->temperature, 0.6);
    EXPECT_EQ(request->top_p, 0.9);
    EXPECT_EQ(request->seed, std::uint64_t(-1));
    EXPECT_EQ(request->stop, std::vector<std::string>{"END"});
    EXPECT_TRUE(request->stream);
    EXPECT_TRUE(request->include_usage);
    EXPECT_EQ(request->reasoning_effort, "medium");
    EXPECT_EQ(request->tool_choice.mode, ToolChoice::Mode::Function);
    EXPECT_EQ(request->tool_choice.name, "bash");
    ASSERT_EQ(request->tools.size(), 1U);
    EXPECT_EQ(request->tools[0].dump(),
              R"({"name":"bash","description":"Run.","parameters":{"type":"object",)"
              R"("properties":{"command":{"type":"string"}}}})")
        << "the Messages API's order, without strict";
    ASSERT_EQ(request->messages.size(), 6U);
    EXPECT_EQ(request->messages[1].role, ChatTurn::Role::Developer);
    EXPECT_EQ(request->messages[1].text, "Use tools.");
    EXPECT_EQ(request->messages[2].text, "List\n\nthe files.");
    const ChatTurn& answer = request->messages[3];
    EXPECT_EQ(answer.text, "");
    EXPECT_EQ(answer.reasoning, "I run ls.");
    ASSERT_EQ(answer.tool_calls.size(), 1U);
    EXPECT_EQ(answer.tool_calls[0].name, "bash");
    EXPECT_EQ(answer.tool_calls[0].arguments, R"({"command": "ls"})");
    EXPECT_EQ(request->messages[4].role, ChatTurn::Role::Tool);
    EXPECT_EQ(request->messages[4].tool_call_id, "call_0123456789abcdef01234567_0");

    const auto plain = parse_chat_request(
        R"({"messages": [{"role": "user", "content": "Hi"}], "tool_choice": "none",
            "stop": ["a", "b"], "max_tokens": null, "temperature": null, "seed": null,
            "stream_options": null, "thinking": {"type": "disabled"}})");
    ASSERT_TRUE(plain) << plain.error().message;
    EXPECT_FALSE(plain->max_tokens) << "the answer can run to the end of the context";
    EXPECT_FALSE(plain->stream);
    EXPECT_EQ(plain->tool_choice.mode, ToolChoice::Mode::None);
    EXPECT_EQ(plain->stop, (std::vector<std::string>{"a", "b"}));
    EXPECT_EQ(plain->thinking, false);
}

// What the engine cannot do gets 400 with a message that names the field.
TEST(ChatRequest, RefusesWhatTheEngineCannotDo) {
    const auto refused = [](const std::string& extra,
                            const std::string& messages =
                                R"([{"role": "user", "content": "Hi"}])") {
        const auto request = parse_chat_request("{" + extra + (extra.empty() ? "" : ", ") +
                                                R"("messages": )" + messages + "}");
        EXPECT_FALSE(request) << extra << messages;
        return request ? std::string() : request.error().message;
    };
    EXPECT_TRUE(refused("", R"([{"role": "user", "content": [{"type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAAA"}}]}])")
                    .starts_with("messages[0].content[0]: image_url parts are not supported"));
    EXPECT_TRUE(refused("", R"([{"role": "user", "content": [{"type": "input_audio"}]}])")
                    .contains("input_audio"));
    EXPECT_TRUE(refused(R"("n": 2)").starts_with("n:"));
    EXPECT_TRUE(refused(R"("logprobs": true)").starts_with("logprobs:"));
    EXPECT_TRUE(refused(R"("top_logprobs": 3)").starts_with("top_logprobs:"));
    EXPECT_TRUE(
        refused(R"("response_format": {"type": "json_object"})").starts_with("response_format:"));
    EXPECT_TRUE(refused(R"("response_format": {"type": "json_schema", "json_schema": {}})")
                    .starts_with("response_format:"));
    EXPECT_TRUE(refused(R"("modalities": ["text", "audio"])").starts_with("modalities:"));
    EXPECT_TRUE(refused(R"("functions": [{"name": "f"}])").starts_with("functions:"));
    EXPECT_TRUE(refused(R"("tool_choice": {"type": "function", "function": {"name": "nope"}})")
                    .contains("no function named \"nope\""));
    EXPECT_TRUE(refused(R"("tools": [{"type": "custom", "custom": {"name": "x"}}])")
                    .starts_with("tools[0].type: function"));
    EXPECT_TRUE(refused(R"("max_completion_tokens": 0)").starts_with("max_completion_tokens:"));
    EXPECT_TRUE(refused(R"("temperature": -1)").starts_with("temperature:"));
    EXPECT_TRUE(refused(R"("stop": [""])").starts_with("stop:"));
    EXPECT_TRUE(refused("", R"([{"role": "function", "name": "f", "content": "1"}])")
                    .starts_with("messages[0].role: function"));
    EXPECT_TRUE(refused("", R"([{"role": "tool", "content": "1"}])")
                    .starts_with("messages[0].tool_call_id"));
    EXPECT_TRUE(refused("", "[]").starts_with("messages:"));
    EXPECT_FALSE(parse_chat_request("[1, 2]"));

    // tool_choice required needs exactly one function tool (ADR-089).
    EXPECT_EQ(refused(R"("tool_choice": "required")"),
              "tool_choice: required needs a function tool in tools");
    EXPECT_TRUE(refused(R"("tool_choice": "required", "tools": [
        {"type": "function", "function": {"name": "a"}},
        {"type": "function", "function": {"name": "b"}}])")
                    .starts_with("tool_choice: required works with one function tool"));

    const ApiError error = invalid_request("n: this server writes one choice; n must be 1");
    const auto body = nlohmann::json::parse(openai_error_body(error));
    EXPECT_EQ(body["error"]["message"], error.message);
    EXPECT_EQ(body["error"]["type"], "invalid_request_error");
    EXPECT_TRUE(body["error"]["param"].is_null());
    EXPECT_TRUE(body["error"]["code"].is_null());
}

// The safety reviewer of fx sends tool_choice required with its one decision tool. With one
// function tool, required is the named call of that tool, so the format forces it (ADR-089).
TEST(ChatRequest, RequiredWithOneToolIsTheCallOfThatTool) {
    const auto request =
        parse_chat_request(std::string(R"({"tool_choice": "required", )") + std::string(kTools) +
                           R"("messages": [{"role": "user", "content": "Hi"}]})");
    ASSERT_TRUE(request) << request.error().message;
    EXPECT_EQ(request->tool_choice.mode, ToolChoice::Mode::Function);
    EXPECT_EQ(request->tool_choice.name, "bash");
    EXPECT_TRUE(request->tool_choice.required);

    const auto named = parse_chat_request(
        std::string(R"({"tool_choice": {"type": "function", "function": {"name": "bash"}}, )") +
        std::string(kTools) + R"("messages": [{"role": "user", "content": "Hi"}]})");
    ASSERT_TRUE(named) << named.error().message;
    EXPECT_FALSE(named->tool_choice.required) << "the client named the function itself";
}

// The chunks of an answer with reasoning, text and two calls, as the openai SDK reads them.
TEST(CompletionStream, StreamsChunksThatOpenAiClientsRead) {
    CompletionStream stream("msg_0123456789abcdef01234567", "deepseek-v4-flash", 1764892800,
                            /*include_usage=*/true);
    std::string body = CompletionStream::keepalive();
    body += stream.start(13, 359);
    body += stream.reasoning("I run ls.");
    body += stream.reasoning("");
    body += stream.answer("Let me check.");
    const std::vector<tokenizer::ToolCall> calls{{"", "bash", R"({"command": "ls"})"},
                                                 {"", "read", R"({"path": "a.txt"})"}};
    body += stream.tool_calls(calls);
    body += stream.finish("tool_use", 42);
    const auto checked = test::check_chunks(body);
    ASSERT_EQ(checked.error, "") << body;
    EXPECT_EQ(checked.id, "chatcmpl-0123456789abcdef01234567");
    EXPECT_EQ(checked.reasoning, "I run ls.");
    EXPECT_EQ(checked.content, "Let me check.");
    ASSERT_EQ(checked.calls.size(), 2U);
    EXPECT_EQ(checked.calls[0].id, "call_0123456789abcdef01234567_0");
    EXPECT_EQ(checked.calls[0].arguments, R"({"command":"ls"})");
    EXPECT_EQ(checked.calls[1].id, "call_0123456789abcdef01234567_1");
    EXPECT_EQ(checked.calls[1].name, "read");
    EXPECT_EQ(checked.finish_reason, "tool_calls");
    ASSERT_TRUE(checked.usage.is_object());
    EXPECT_EQ(checked.usage["prompt_tokens"], 372) << "the read and the reused tokens";
    EXPECT_EQ(checked.usage["prompt_tokens_details"]["cached_tokens"], 359);
    EXPECT_EQ(checked.usage["completion_tokens"], 42);
    EXPECT_EQ(checked.usage["total_tokens"], 414);
    EXPECT_EQ(chat_answer_key(std::vector<std::string>{checked.calls[1].id}),
              "msg_0123456789abcdef01234567");

    // The whole object of the same answer, for stream: false.
    const auto whole = stream.completion();
    EXPECT_EQ(whole["object"], "chat.completion");
    EXPECT_EQ(whole["choices"][0]["finish_reason"], "tool_calls");
    const auto& message = whole["choices"][0]["message"];
    EXPECT_EQ(message["role"], "assistant");
    EXPECT_EQ(message["content"], "Let me check.");
    EXPECT_EQ(message["reasoning_content"], "I run ls.");
    ASSERT_EQ(message["tool_calls"].size(), 2U);
    EXPECT_EQ(message["tool_calls"][0]["function"]["arguments"], R"({"command":"ls"})");
    EXPECT_EQ(whole["usage"]["prompt_tokens"], 372);

    // Without include_usage, no chunk names a usage, and no usage chunk comes.
    CompletionStream plain("msg_1", "m", 1, false);
    const std::string short_body =
        plain.start(5, 0) + plain.answer("Hi.") + plain.finish("max_tokens", 3);
    const auto short_checked = test::check_chunks(short_body);
    ASSERT_EQ(short_checked.error, "") << short_body;
    EXPECT_EQ(short_checked.finish_reason, "length");
    EXPECT_TRUE(short_checked.usage.is_null());
    EXPECT_FALSE(short_body.contains("usage"));
    EXPECT_FALSE(plain.completion()["choices"][0]["message"].contains("reasoning_content"));
    EXPECT_EQ(finish_reason("end_turn"), "stop");
    EXPECT_EQ(finish_reason("stop_sequence"), "stop");

    // A turn of calls alone has no content.
    CompletionStream calls_only("msg_2", "m", 1, false);
    (void)calls_only.start(1, 0);
    (void)calls_only.tool_calls(calls);
    (void)calls_only.finish("tool_use", 9);
    EXPECT_TRUE(calls_only.completion()["choices"][0]["message"]["content"].is_null());

    // An error after the start ends the stream with the error and [DONE].
    CompletionStream failing("msg_3", "m", 1, false);
    const std::string failed =
        failing.start(1, 0) + failing.error({499, "api_error", "the request was cancelled"});
    const auto failed_checked = test::check_chunks(failed);
    ASSERT_EQ(failed_checked.error, "") << failed;
    EXPECT_EQ(failed_checked.api_error["message"], "the request was cancelled");
}

// DeepSeek-V4: the system and developer texts join the system prompt, tool results join the
// user turn, and the prompt is the one that the same conversation gives on the Messages API.
TEST(ChatCompletions, MapsToTheSamePromptAsTheMessagesApi) {
    const auto chat = parse_chat_request(std::string(R"({"reasoning_effort": "high", )") +
                                         std::string(kTools) + R"(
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
    const auto request = deepseek().chat_request(*chat);
    ASSERT_TRUE(request) << request.error().message;
    EXPECT_TRUE(request->find_answers_by_text);
    const DeepseekView view = deepseek_view(*request);
    EXPECT_TRUE(view.chat.thinking);
    EXPECT_EQ(view.chat.reasoning_effort, "high");
    EXPECT_FALSE(view.chat.drop_thinking);
    ASSERT_EQ(view.messages.size(), 4U);
    EXPECT_EQ(view.messages[0].content, "Be brief.\n\nUse tools.");
    ASSERT_EQ(view.messages[3].blocks.size(), 2U) << "the result and the question";
    EXPECT_EQ(view.messages[3].blocks[0].kind, ContentBlock::Kind::ToolResult);
    EXPECT_EQ(view.messages[3].blocks[1].text, "And now?");
    EXPECT_EQ(view.answer_keys[2], "msg_0123456789abcdef01234567");
    EXPECT_EQ(view.messages[2].tool_calls[0].arguments, R"({"command": "ls"})");

    const auto messages = parse_messages_request(R"({"max_tokens": 9,
      "thinking": {"type": "enabled"}, "output_config": {"effort": "high"},
      "system": "Be brief.",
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
                                                 deepseek());
    ASSERT_TRUE(messages) << messages.error().message;
    const DeepseekView other = deepseek_view(*messages);
    auto from_chat = tokenizer::render_deepseek_v4(view.messages, view.chat);
    auto from_messages = tokenizer::render_deepseek_v4(other.messages, other.chat);
    ASSERT_TRUE(from_chat && from_messages);
    // The call ids differ, and the format writes no id.
    EXPECT_EQ(*from_chat, *from_messages);
}

TEST(ChatCompletions, MapsTheEffortsOfDeepseekV4) {
    const auto mapped = [](const std::string& fields) {
        auto chat = parse_chat_request("{" + fields +
                                       R"(, "messages": [{"role": "user", "content": "Hi"}]})");
        EXPECT_TRUE(chat) << fields;
        return deepseek().chat_request(*chat);
    };
    const auto check = [&](const std::string& fields, bool thinking, std::string_view effort) {
        const auto request = mapped(fields);
        ASSERT_TRUE(request) << fields;
        const auto options = deepseek_v4::deepseek_options(*request);
        ASSERT_TRUE(options) << fields;
        EXPECT_EQ(options->thinking, thinking) << fields;
        if (thinking) {
            EXPECT_EQ(options->reasoning_effort, effort) << fields;
        }
    };
    check(R"("model": "x")", false, "");
    check(R"("reasoning_effort": "none")", false, "");
    check(R"("reasoning_effort": "minimal")", true, "low");
    check(R"("reasoning_effort": "low")", true, "low");
    check(R"("reasoning_effort": "medium")", true, "high");
    check(R"("reasoning_effort": "high")", true, "high");
    check(R"("reasoning_effort": "xhigh")", true, "max");
    check(R"("reasoning_effort": "max")", true, "max");
    check(R"("thinking": {"type": "enabled"})", true, "low");
    check(R"("thinking": {"type": "disabled"}, "reasoning_effort": "high")", false, "");
    EXPECT_FALSE(mapped(R"("reasoning_effort": "extreme")"));

    auto ends_with_answer = parse_chat_request(
        R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]})");
    ASSERT_TRUE(ends_with_answer);
    EXPECT_FALSE(deepseek().chat_request(*ends_with_answer));
    auto two_answers = parse_chat_request(
        R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "A"},
            {"role": "assistant", "content": "B"}, {"role": "user", "content": "?"}]})");
    ASSERT_TRUE(two_answers);
    EXPECT_FALSE(deepseek().chat_request(*two_answers));
}

// find_after() gives an answer by its text only after the prompt that the model answered.
TEST(AnswerMemory, FindsAnAnswerByItsTextOnlyAfterTheSamePrompt) {
    AnswerMemory answers;
    const ChatMessage turn{.role = Role::Assistant, .content = "OK.", .thinking = "Easy."};
    TokenHash prompt;
    prompt.add(std::vector<std::int32_t>{1, 2, 3});
    TokenHash in_pieces;
    in_pieces.add(std::vector<std::int32_t>{1});
    in_pieces.add(std::vector<std::int32_t>{2, 3});
    EXPECT_EQ(prompt.value(), in_pieces.value());
    answers.remember("msg_a", canonical_answer(turn), {7, 8}, visible_answer(turn), prompt.value());
    ChatMessage copy = turn;
    copy.thinking.clear();
    EXPECT_FALSE(answers.find("", canonical_answer(copy))) << "the reasoning differs";
    const auto found = answers.find_after(visible_answer(copy), prompt.value());
    ASSERT_TRUE(found);
    EXPECT_EQ(*found, (std::vector<std::int32_t>{7, 8}));
    TokenHash other;
    other.add(std::vector<std::int32_t>{1, 2, 4});
    EXPECT_FALSE(answers.find_after(visible_answer(copy), other.value()));
}

class ChatServer : public DeepseekV4Fixture {};

constexpr std::string_view kToolAnswer =
    "Let me check.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"bash\">\n"
    "<｜DSML｜parameter name=\"command\" string=\"true\">ls</｜DSML｜parameter>\n"
    "</｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>";
// The end of a call after the opening that deepseek_call_opening() gives.
constexpr std::string_view kCallRest =
    "<｜DSML｜parameter name=\"command\" string=\"true\">ls</｜DSML｜parameter>\n"
    "</｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>";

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
// the model's own tokens of the answer, reasoning included, so the engine reads only the tool
// result and the new turn.
TEST_F(ChatServer, ATurnWithoutTheReasoningReusesTheModelsOwnTokens) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/false), answers);
    const std::string start =
        std::string(R"({"reasoning_effort": "high", )") + std::string(kTools) + R"("messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "List the files."})";
    auto chat = parse_chat_request(start + "]}");
    ASSERT_TRUE(chat);
    auto request = format().chat_request(*chat);
    ASSERT_TRUE(request);
    auto prompt = format().prompt_tokens(*request, *tokenizer_, answers);
    ASSERT_TRUE(prompt) << prompt.error().describe();
    const auto answer = encode("I should run ls.</think>" + std::string(kToolAnswer));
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
    EXPECT_EQ(seen.text, "Let me check.");
    ASSERT_EQ(seen.calls.size(), 1U);

    // The answer comes back without reasoning_content and with compact arguments.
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
    ASSERT_GT(second->tokens.size(), prompt->tokens.size() + answer.size());
    EXPECT_TRUE(std::equal(prompt->tokens.begin(), prompt->tokens.end(), second->tokens.begin()));
    EXPECT_TRUE(
        std::equal(answer.begin(), answer.end(),
                   second->tokens.begin() + static_cast<std::ptrdiff_t>(prompt->tokens.size())));

    // The Messages API keeps its rule: a copy without the thinking block is not the answer.
    MessagesRequest strict = *next_request;
    strict.find_answers_by_text = false;
    auto unspliced = format().prompt_tokens(strict, *tokenizer_, answers);
    ASSERT_TRUE(unspliced);
    EXPECT_EQ(unspliced->spliced, 0U);

    fake.script(encode("Done.<｜end▁of▁sentence｜>"));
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
    EXPECT_EQ(later.front().input_tokens,
              static_cast<std::int64_t>(second->tokens.size()) - read_before);
}

// tool_choice names a function: the model reasons, and where its answer starts, the engine
// writes the opening of the call in place of the text that the model would write.
TEST_F(ChatServer, ANamedFunctionOpensTheCallAfterTheReasoning) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/false), answers);
    auto forced = deepseek_v4::deepseek_call_opening(*tokenizer_, "bash");
    ASSERT_TRUE(forced) << forced.error().describe();
    for (const bool thinking : {true, false}) {
        // The model "wants" to answer in text where the opening goes.
        std::vector<std::int32_t> script =
            thinking ? encode("I run ls.</think>") : std::vector<std::int32_t>{};
        const auto text = encode("Sure");
        script.insert(script.end(), forced->size(), text.front());
        const auto rest = encode(kCallRest);
        script.insert(script.end(), rest.begin(), rest.end());
        fake.script(script);
        MessagesRequest named;
        named.thinking = thinking;
        named.tool_choice = {.mode = ToolChoice::Mode::Function, .name = "bash"};
        auto job = std::make_shared<Job>();
        job->request = {.message_id = "msg_0123456789abcdef01234567",
                        .prompt = encode(thinking ? "<｜User｜>ls<｜Assistant｜><think>"
                                                  : "<｜User｜>ls<｜Assistant｜></think>"),
                        .max_new_tokens = 100,
                        .parser = parser(named)};
        ASSERT_TRUE(engine.submit(job));
        const auto updates = drain(*job);
        const auto seen = collect(updates);
        EXPECT_EQ(seen.reasoning, thinking ? "I run ls." : "");
        EXPECT_EQ(seen.text, "");
        ASSERT_EQ(seen.calls.size(), 1U) << thinking;
        EXPECT_EQ(seen.calls[0].name, "bash");
        EXPECT_EQ(seen.calls[0].arguments, R"({"command": "ls"})");
        EXPECT_EQ(updates.back().stop_reason, "tool_use");
    }
}

// tool_choice none: the tools stay in the prompt, and the answer ends where a call starts.
// No part of the call reaches the client, and the cut answer is not remembered.
TEST_F(ChatServer, ToolChoiceNoneEndsTheAnswerWhereACallStarts) {
    FakeModel fake(tokenizer_->vocab_size());
    AnswerMemory answers;
    Engine engine(fake.engine(4096, /*state_copies=*/false), answers);
    fake.script(encode(kToolAnswer));
    auto job = std::make_shared<Job>();
    job->request = {.message_id = "msg_x",
                    .prompt = encode("<｜User｜>ls<｜Assistant｜></think>"),
                    .max_new_tokens = 100,
                    .parser = parser(),
                    .tool_calls = false};
    ASSERT_TRUE(engine.submit(job));
    const auto updates = drain(*job);
    const auto seen = collect(updates);
    EXPECT_EQ(seen.text, "Let me check.");
    EXPECT_TRUE(seen.calls.empty());
    ASSERT_EQ(updates.back().kind, Update::Kind::Finished);
    EXPECT_EQ(updates.back().stop_reason, "end_turn");
    EXPECT_EQ(answers.size(), 0U);
}

TEST_F(ChatServer, ServesTheChatCompletionsApiOverHttp) {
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
    options.model_name = "deepseek-v4-flash";
    options.keep_alive = std::chrono::milliseconds(50);
    HttpServer http(host, board, options);
    ASSERT_TRUE(http.bind());
    std::jthread serving([&] { (void)http.listen(); });
    test::HttpClient client("127.0.0.1", http.port());
    client.set_read_timeout(std::chrono::seconds(10));
    const test::HttpHeaders bearer = {{"Authorization", "Bearer secret"}};

    const std::string body = std::string(R"({"model": "deepseek-v4-flash", "stream": true,
      "stream_options": {"include_usage": true}, "reasoning_effort": "low", )") +
                             std::string(kTools) +
                             R"("messages": [{"role": "user", "content": "List the files."}]})";
    fake.script(encode("I should run ls.</think>" + std::string(kToolAnswer)));
    auto streamed = client.Post("/v1/chat/completions", bearer, body, "application/json");
    ASSERT_TRUE(streamed);
    EXPECT_EQ(streamed->status, 200);
    EXPECT_EQ(streamed->get_header_value("Content-Type"), "text/event-stream");
    const auto checked = test::check_chunks(streamed->body);
    ASSERT_EQ(checked.error, "") << streamed->body;
    EXPECT_EQ(checked.reasoning, "I should run ls.");
    EXPECT_EQ(checked.content, "Let me check.");
    ASSERT_EQ(checked.calls.size(), 1U);
    EXPECT_EQ(checked.calls[0].name, "bash");
    EXPECT_EQ(nlohmann::json::parse(checked.calls[0].arguments)["command"], "ls");
    EXPECT_EQ(checked.finish_reason, "tool_calls");
    ASSERT_TRUE(checked.usage.is_object());
    EXPECT_GT(checked.usage["prompt_tokens"].get<int>(), 0);

    const auto hello = encode("Hello.<｜end▁of▁sentence｜>");
    fake.script(hello);
    auto whole =
        client.Post("/v1/chat/completions", bearer,
                    R"({"messages": [{"role": "user", "content": "Hi"}]})", "application/json");
    ASSERT_TRUE(whole);
    EXPECT_EQ(whole->status, 200);
    const auto completion = nlohmann::json::parse(whole->body);
    EXPECT_EQ(completion["object"], "chat.completion");
    EXPECT_EQ(completion["model"], "deepseek-v4-flash");
    EXPECT_EQ(completion["choices"][0]["message"]["content"], "Hello.");
    EXPECT_FALSE(completion["choices"][0]["message"].contains("reasoning_content"));
    EXPECT_EQ(completion["choices"][0]["finish_reason"], "stop");
    EXPECT_EQ(completion["usage"]["completion_tokens"], hello.size());

    // The models list has the fields of both APIs.
    auto models = client.Get("/v1/models", bearer);
    ASSERT_TRUE(models);
    const auto list = nlohmann::json::parse(models->body);
    EXPECT_EQ(list["object"], "list");
    EXPECT_EQ(list["has_more"], false);
    ASSERT_EQ(list["data"].size(), 1U);
    const auto& model = list["data"][0];
    EXPECT_EQ(model["id"], "deepseek-v4-flash");
    EXPECT_EQ(model["object"], "model");
    EXPECT_EQ(model["owned_by"], "macinfer");
    EXPECT_GT(model["created"].get<std::int64_t>(), 1'700'000'000);
    EXPECT_EQ(model["type"], "model");
    EXPECT_EQ(model["display_name"], "deepseek-v4-flash");
    EXPECT_EQ(model["created_at"].get<std::string>().size(), 20U) << model["created_at"];

    // Errors have the OpenAI shape, also those of the checks before the route.
    const auto error = [&](const test::HttpHeaders& headers, const std::string& request) {
        auto res = client.Post("/v1/chat/completions", headers, request, "application/json");
        if (!res) {
            return std::pair{-1, nlohmann::json()};
        }
        return std::pair{res->status, nlohmann::json::parse(res->body, nullptr, false)};
    };
    const std::string hi = R"({"messages": [{"role": "user", "content": "Hi"}]})";
    auto [status, json] = error({}, hi);
    EXPECT_EQ(status, 401) << "no key";
    EXPECT_TRUE(json["error"]["message"].is_string()) << json;
    EXPECT_FALSE(json.contains("type")) << "not the Anthropic shape";
    std::tie(status, json) =
        error({{"Authorization", "Bearer secret"}, {"Origin", "https://example.com"}}, hi);
    EXPECT_EQ(status, 403);
    std::tie(status, json) = error({{"x-api-key", "secret"}, {"Host", "evil.example:80"}}, hi);
    EXPECT_EQ(status, 403);
    std::tie(status, json) =
        error(bearer, R"({"n": 3, "messages": [{"role": "user", "content": "Hi"}]})");
    EXPECT_EQ(status, 400);
    EXPECT_EQ(json["error"]["type"], "invalid_request_error");
    std::tie(status, json) = error(bearer, R"({"messages": [{"role": "user", "content":
        [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]})");
    EXPECT_EQ(status, 400);
    EXPECT_TRUE(json["error"]["message"].get<std::string>().contains("image_url")) << json;
    std::string long_text;
    for (int i = 0; i < 3000; ++i) {
        long_text += std::format("word{} ", i);
    }
    std::tie(status, json) =
        error(bearer, R"({"messages": [{"role": "user", "content": ")" + long_text + R"("}]})");
    EXPECT_EQ(status, 400);
    EXPECT_TRUE(json["error"]["message"].get<std::string>().starts_with("prompt is too long"));
    http.stop();
}

} // namespace
} // namespace macinfer::server::shared
