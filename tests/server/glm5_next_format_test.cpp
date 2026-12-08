// Tests for the GLM-5.3-Flash shared server format (server/glm5_next/format.hpp; issue #26
// Stage 5): request effort mapping, OpenAI chat request translation, AnswerMemory splicing, and
// forced tool calls via OutputParser.
#include <gtest/gtest.h>

#include <format>
#include <string>
#include <vector>

#include "server/glm5_next/format.hpp"
#include "server/shared/answers.hpp"
#include "server/shared/request.hpp"
#include "test_support.hpp"
#include "tokenizer/glm5_next_byte_tokenizer.hpp"
#include "tokenizer/glm5_next_chat.hpp"

namespace macinfer::server::shared {
namespace {

const ChatFormat& format() {
    static const auto glm5 = glm5_next::glm5_next_format();
    return *glm5;
}

std::expected<MessagesRequest, ApiError> parse(std::string_view body) {
    return parse_messages_request(body, format());
}

TEST(Glm5NextServerFormat, MapsEffortsAndThinkingToggle) {
    const auto effort = [](std::string_view fields) {
        auto request = parse(std::format(
            R"({{"max_tokens": 5, {}"messages": [{{"role": "user", "content": "Hi"}}]}})", fields));
        EXPECT_TRUE(request) << request.error().message;
        return glm5_next::glm5_next_effort(*request);
    };
    const auto def = effort("");
    ASSERT_TRUE(def);
    EXPECT_EQ(def->effort, "max");
    EXPECT_TRUE(def->thinking);

    EXPECT_EQ(effort(R"("output_config": {"effort": "low"}, )")->effort, "low");
    EXPECT_EQ(effort(R"("output_config": {"effort": "medium"}, )")->effort, "high");
    EXPECT_EQ(effort(R"("output_config": {"effort": "high"}, )")->effort, "high");
    EXPECT_EQ(effort(R"("output_config": {"effort": "max"}, )")->effort, "max");

    const auto off =
        effort(R"("thinking": {"type": "disabled"}, "output_config": {"effort": "low"}, )");
    ASSERT_TRUE(off);
    EXPECT_FALSE(off->thinking);
    EXPECT_EQ(off->effort, "low");

    auto bad = parse(R"({"max_tokens": 5, "output_config": {"effort": "extreme"},
      "messages": [{"role": "user", "content": "Hi"}]})");
    ASSERT_TRUE(bad);
    EXPECT_FALSE(format().check(*bad));
}

TEST(Glm5NextServerFormat, TranslatesOpenAiChatRequest) {
    ChatRequest chat;
    chat.model = "glm-5.3-flash";
    chat.reasoning_effort = "medium";
    chat.messages = {
        {.role = ChatTurn::Role::System, .text = "Be concise."},
        {.role = ChatTurn::Role::User, .text = "Run ls"},
        {.role = ChatTurn::Role::Assistant,
         .text = "",
         .reasoning = "Check directory.",
         .tool_calls = {{.id = "c1", .name = "bash", .arguments = R"({"cmd":"ls"})"}}},
        {.role = ChatTurn::Role::Tool, .text = "a.txt", .tool_call_id = "c1"},
    };
    auto request = format().chat_request(chat);
    ASSERT_TRUE(request) << request.error().message;
    EXPECT_EQ(request->effort, "high");
    ASSERT_EQ(request->messages.size(), 4u);
    EXPECT_EQ(request->messages[3].blocks.size(), 1u);
    EXPECT_EQ(request->messages[3].blocks[0].tool_use_id, "c1");

    chat.reasoning_effort = "none";
    auto off = format().chat_request(chat);
    ASSERT_TRUE(off) << off.error().message;
    EXPECT_EQ(off->thinking, false);
}

TEST(Glm5NextServerFormat, SplicesRememberedAnswerTokensAndPreservesNextTurnMarker) {
    test::TempDir dir;
    const tokenizer::BpeTokenizer tokenizer = test::glm5_next_byte_tokenizer(dir);

    auto req1 = parse(R"({"max_tokens": 16, "messages": [{"role": "user", "content": "Hi"}]})");
    ASSERT_TRUE(req1);
    auto parser = format().parser(*req1, tokenizer);
    ASSERT_TRUE(parser) << parser.error().describe();

    const auto generated = *tokenizer.encode("secret thought</think>Hello!<|endoftext|>", true);
    for (const std::int32_t id : generated) {
        auto step = (*parser)->push(id);
        ASSERT_TRUE(step);
        if (step->done) {
            break;
        }
    }
    const auto body = (*parser)->answer_body(generated, true);

    AnswerMemory answers;
    tokenizer::ChatMessage saved{.role = tokenizer::ChatMessage::Role::Assistant,
                                 .content = (*parser)->answer(),
                                 .thinking = (*parser)->reasoning()};
    answers.remember("msg_1", canonical_answer(saved), body, visible_answer(saved), 0);

    auto req2 = parse(R"({"max_tokens": 16, "messages": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "secret thought",
                                           "signature": "msg_1"},
                                          {"type": "text", "text": "Hello!"}]},
        {"role": "user", "content": "Next"}]})");
    ASSERT_TRUE(req2) << req2.error().message;

    auto prompt = format().prompt_tokens(*req2, tokenizer, answers);
    ASSERT_TRUE(prompt) << prompt.error().describe();
    EXPECT_EQ(prompt->spliced, 1u);
    EXPECT_GT(prompt->base, 0u);
    auto decoded = tokenizer.decode(prompt->tokens);
    ASSERT_TRUE(decoded);
    EXPECT_NE(decoded->find("<|assistant|><think>secret thought</think>Hello!<|user|>Next"),
              std::string::npos)
        << *decoded;
}

TEST(Glm5NextServerFormat, ForcesToolCallOpeningWhenToolChoiceNamesFunction) {
    test::TempDir dir;
    const tokenizer::BpeTokenizer tokenizer = test::glm5_next_byte_tokenizer(dir);
    ChatRequest chat;
    chat.model = "glm-5.3-flash";
    chat.thinking = false;
    chat.tool_choice = {.mode = ToolChoice::Mode::Function, .name = "bash"};
    chat.messages = {{.role = ChatTurn::Role::User, .text = "Run"}};
    auto req = format().chat_request(chat);
    ASSERT_TRUE(req) << req.error().message;
    auto parser = format().parser(*req, tokenizer);
    ASSERT_TRUE(parser) << parser.error().describe();

    const auto forced = (*parser)->instead_of('x');
    EXPECT_EQ(forced, *tokenizer.encode("<tool_call>bash", true));
    EXPECT_TRUE((*parser)->instead_of('y').empty()) << "forced opening fires once";
}

// The request's tool schemas reach the output parser: a string argument that holds JSON text
// goes back to the client as a string.
TEST(Glm5NextServerFormat, ToolSchemasKeepStringArgumentsAsText) {
    test::TempDir dir;
    const tokenizer::BpeTokenizer tokenizer = test::glm5_next_byte_tokenizer(dir);
    auto request = parse(R"({"max_tokens": 64, "thinking": {"type": "disabled"},
      "tools": [{"name": "Write", "description": "Writes a file",
                 "input_schema": {"type": "object", "properties": {
                   "content": {"type": "string"}, "lines": {"type": "integer"}}}}],
      "messages": [{"role": "user", "content": "Write it"}]})");
    ASSERT_TRUE(request) << request.error().message;
    auto parser = format().parser(*request, tokenizer);
    ASSERT_TRUE(parser) << parser.error().describe();

    const auto generated = *tokenizer.encode(
        "<tool_call>Write<arg_key>content</arg_key><arg_value>{\"a\": 1}</arg_value>"
        "<arg_key>lines</arg_key><arg_value>1</arg_value></tool_call><|observation|>",
        true);
    for (const std::int32_t id : generated) {
        auto step = (*parser)->push(id);
        ASSERT_TRUE(step) << step.error().describe();
        if (step->done) {
            break;
        }
    }
    ASSERT_EQ((*parser)->tool_calls().size(), 1u);
    EXPECT_EQ((*parser)->tool_calls()[0].arguments, R"({"content":"{\"a\": 1}","lines":1})");
}

} // namespace
} // namespace macinfer::server::shared
