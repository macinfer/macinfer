// Tests for the Gemma 4 shared server format (server/gemma4/format.hpp; ADR-095, ADR-101):
// thinking toggle, OpenAI chat request translation, AnswerMemory splicing, tool specs, and
// forced tool calls via OutputParser.
#include <gtest/gtest.h>

#include <format>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "server/gemma4/format.hpp"
#include "server/shared/answers.hpp"
#include "server/shared/request.hpp"
#include "test_support.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/gemma4_chat.hpp"

namespace macinfer::server::shared {
namespace {

tokenizer::BpeTokenizer make_gemma4_test_tokenizer(const test::TempDir& dir) {
    nlohmann::ordered_json vocab = nlohmann::ordered_json::object();
    int id = 0;
    const std::vector<std::string> specials = {
        "<bos>",
        "<eos>",
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|think|>",
        "<|tool>",
        "<tool|>",
        "<|tool_call>",
        "<tool_call|>",
        "<|tool_response>",
        "<tool_response|>",
        "<|\"|>",
    };
    nlohmann::ordered_json added = nlohmann::ordered_json::array();
    for (const std::string& tok : specials) {
        vocab[tok] = id;
        added.push_back({{"id", id},
                         {"content", tok},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", false},
                         {"special", true}});
        ++id;
    }
    for (int b = 0; b < 256; ++b) {
        const std::string hex = std::format("<0x{:02X}>", b);
        vocab[hex] = id++;
    }
    for (int c = 33; c <= 126; ++c) {
        const std::string s(1, static_cast<char>(c));
        vocab[s] = id++;
    }
    vocab["\xE2\x96\x81"] = id++;
    vocab["\n"] = id++;

    nlohmann::ordered_json root = {
        {"version", "1.0"},
        {"added_tokens", added},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Metaspace"},
          {"replacement", "\xE2\x96\x81"},
          {"prepend_scheme", "never"},
          {"split", false}}},
        {"decoder",
         {{"type", "Sequence"},
          {"decoders",
           nlohmann::ordered_json::array(
               {{{"type", "Replace"}, {"pattern", {{"String", "\xE2\x96\x81"}}}, {"content", " "}},
                {{"type", "ByteFallback"}}})}}},
        {"model",
         {{"type", "BPE"},
          {"byte_fallback", true},
          {"vocab", vocab},
          {"merges", nlohmann::ordered_json::array()}}},
    };
    const auto path = dir / "tokenizer.json";
    std::ofstream(path) << root.dump();
    auto loaded = tokenizer::BpeTokenizer::load(path);
    EXPECT_TRUE(loaded) << loaded.error().describe();
    return std::move(*loaded);
}

const ChatFormat& format() {
    static const auto gemma4 = gemma4::gemma4_format();
    return *gemma4;
}

std::expected<MessagesRequest, ApiError> parse(std::string_view body) {
    return parse_messages_request(body, format());
}

TEST(Gemma4ServerFormat, MapsThinkingToggleAndEffort) {
    const auto effort = [](std::string_view fields) {
        auto request = parse(std::format(
            R"({{"max_tokens": 5, {}"messages": [{{"role": "user", "content": "Hi"}}]}})", fields));
        EXPECT_TRUE(request) << request.error().message;
        return gemma4::gemma4_effort(*request);
    };
    const auto def = effort("");
    ASSERT_TRUE(def);
    EXPECT_FALSE(def->thinking);
    EXPECT_EQ(def->effort, "high");

    const auto enabled = effort(R"("thinking": {"type": "enabled"}, )");
    ASSERT_TRUE(enabled);
    EXPECT_TRUE(enabled->thinking);

    const auto by_effort = effort(R"("output_config": {"effort": "high"}, )");
    ASSERT_TRUE(by_effort);
    EXPECT_TRUE(by_effort->thinking);

    const auto disabled =
        effort(R"("thinking": {"type": "disabled"}, "output_config": {"effort": "high"}, )");
    ASSERT_TRUE(disabled);
    EXPECT_FALSE(disabled->thinking);

    auto bad = parse(R"({"max_tokens": 5, "output_config": {"effort": "extreme"},
      "messages": [{"role": "user", "content": "Hi"}]})");
    ASSERT_TRUE(bad);
    EXPECT_FALSE(format().check(*bad));
}

TEST(Gemma4ServerFormat, FormatsToolSpecAndTranslatesOpenAiChat) {
    const auto spec = format().tool_spec(
        R"({"name":"ls","description":"List files","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}})");
    ASSERT_TRUE(spec);
    EXPECT_NE(spec->find("<|tool>declaration:ls{"), std::string::npos);
    EXPECT_NE(spec->find("<tool|>"), std::string::npos);

    ChatRequest chat;
    chat.model = "gemma-4-26b-a4b-it";
    chat.reasoning_effort = "high";
    chat.messages = {
        {.role = ChatTurn::Role::System, .text = "Be concise."},
        {.role = ChatTurn::Role::User, .text = "Run ls"},
        {.role = ChatTurn::Role::Assistant,
         .text = "",
         .reasoning = "Check directory.",
         .tool_calls = {{.id = "c1", .name = "ls", .arguments = R"({"path":"."})"}}},
        {.role = ChatTurn::Role::Tool, .text = "a.txt", .tool_call_id = "c1"},
    };
    auto request = format().chat_request(chat);
    ASSERT_TRUE(request) << request.error().message;
    EXPECT_EQ(request->thinking, true);
    ASSERT_EQ(request->messages.size(), 4u);
    EXPECT_EQ(request->messages[3].blocks[0].tool_use_id, "c1");

    chat.reasoning_effort = "none";
    auto off = format().chat_request(chat);
    ASSERT_TRUE(off) << off.error().message;
    EXPECT_EQ(off->thinking, false);
}

TEST(Gemma4ServerFormat, SplicesRememberedAnswerAndForcesToolCall) {
    test::TempDir dir;
    const tokenizer::BpeTokenizer tokenizer = make_gemma4_test_tokenizer(dir);

    auto req1 = parse(R"({"max_tokens": 16, "messages": [{"role": "user", "content": "Hi"}]})");
    ASSERT_TRUE(req1);
    auto parser = format().parser(*req1, tokenizer);
    ASSERT_TRUE(parser) << parser.error().describe();
    EXPECT_GT((*parser)->prompt_tokens_in_body(), 0u);

    const auto generated = *tokenizer.encode("Hello!<turn|>", true);
    for (const std::int32_t id : generated) {
        auto step = (*parser)->push(id);
        ASSERT_TRUE(step);
        if (step->done) {
            break;
        }
    }
    const auto body = (*parser)->answer_body(generated, true);
    ASSERT_FALSE(body.empty());

    AnswerMemory answers;
    tokenizer::ChatMessage saved{.role = tokenizer::ChatMessage::Role::Assistant,
                                 .content = (*parser)->answer()};
    const std::string tag = (*parser)->answer_tag();
    answers.remember("msg_1", canonical_answer(saved) + tag, body, visible_answer(saved) + tag, 0);

    auto req2 = parse(R"({"max_tokens": 16, "messages": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello!"}]},
        {"role": "user", "content": "Next"}]})");
    ASSERT_TRUE(req2) << req2.error().message;

    auto prompt = format().prompt_tokens(*req2, tokenizer, answers);
    ASSERT_TRUE(prompt) << prompt.error().describe();
    EXPECT_EQ(prompt->spliced, 1u);

    // Forced function call via tool_choice.
    auto forced_req = parse(R"({
        "max_tokens": 16,
        "tools": [{"name": "ls", "description": "List", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "tool", "name": "ls"},
        "messages": [{"role": "user", "content": "List"}]
    })");
    ASSERT_TRUE(forced_req) << forced_req.error().message;
    auto forced_parser = format().parser(*forced_req, tokenizer);
    ASSERT_TRUE(forced_parser) << forced_parser.error().describe();
    const auto opening = (*forced_parser)->instead_of(*tokenizer.token_id("H"));
    ASSERT_FALSE(opening.empty());
    EXPECT_EQ(opening.front(), *tokenizer.token_id("<|tool_call>"));
    EXPECT_TRUE((*forced_parser)->instead_of(*tokenizer.token_id("H")).empty());
}

} // namespace
} // namespace macinfer::server::shared
