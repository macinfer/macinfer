// Tests for the Qwen 4 tokenizer and chat format (tokenizer/qwen4_chat.hpp) against the
// release's own code: tools/fixtures/make_qwen4_tokenizer_fixtures.py writes, with
// encoding_qwen4.py and the release's BPE, plain texts with their tokens and conversations
// with their rendered text and tokens. The rendering checks always run. The token checks need
// the release's tokenizer-compat/tokenizer.json in models/qwen4-35b-a3b-fp8.
#include <gtest/gtest.h>

#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "core/file_io.hpp"
#include "test_support.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/qwen4_chat.hpp"

namespace macinfer::tokenizer {
namespace {

using Json = nlohmann::ordered_json;

Json fixture() {
    auto text = read_text_file(test::fixture("qwen4/chat.json"));
    EXPECT_TRUE(text) << text.error().describe();
    return Json::parse(*text);
}

// The shared messages for an OpenAI-style conversation of the fixture. A run of tool messages
// becomes one user message with a tool-result block each, as a server receives them.
std::vector<ChatMessage> messages_of(const Json& chat) {
    std::vector<ChatMessage> out;
    for (const Json& m : chat["messages"]) {
        const std::string role = m["role"];
        if (role == "tool") {
            if (out.empty() || out.back().role != ChatMessage::Role::User ||
                out.back().blocks.empty()) {
                out.push_back({.role = ChatMessage::Role::User});
            }
            out.back().blocks.push_back({.kind = ContentBlock::Kind::ToolResult,
                                         .text = m["content"],
                                         .tool_use_id = m["tool_call_id"]});
            continue;
        }
        ChatMessage message;
        message.role = role == "system"      ? ChatMessage::Role::System
                       : role == "assistant" ? ChatMessage::Role::Assistant
                                             : ChatMessage::Role::User;
        message.content = m.value("content", "");
        message.thinking = m.value("reasoning_content", "");
        if (m.contains("tool_calls")) {
            for (const Json& call : m["tool_calls"]) {
                message.tool_calls.push_back({.id = call["id"],
                                              .name = call["function"]["name"],
                                              .arguments = call["function"]["arguments"]});
            }
        }
        out.push_back(std::move(message));
    }
    return out;
}

Qwen4ChatOptions options_of(const Json& chat) {
    Qwen4ChatOptions options;
    options.reasoning_effort = chat["options"].value("reasoning_effort", "high");
    for (const Json& tool : chat["tools"]) {
        options.tools.push_back(tool.dump());
    }
    return options;
}

TEST(Qwen4ChatFormat, RendersAsTheRelease) {
    for (const Json& chat : fixture()["chats"]) {
        const auto messages = messages_of(chat);
        auto rendered = render_qwen4(messages, options_of(chat));
        ASSERT_TRUE(rendered) << chat["name"] << ": " << rendered.error().describe();
        EXPECT_EQ(*rendered, chat["rendered"].get<std::string>()) << chat["name"];
    }
}

TEST(Qwen4ChatFormat, RefusesWhatItCannotRender) {
    const std::vector<ChatMessage> hello{{.role = ChatMessage::Role::User, .content = "Hi"}};
    Qwen4ChatOptions options;
    options.reasoning_effort = "medium";
    EXPECT_FALSE(render_qwen4(hello, options));
    std::vector<ChatMessage> call{{.role = ChatMessage::Role::Assistant}};
    call[0].tool_calls.push_back({.id = "x", .name = "f", .arguments = "[1, 2]"});
    EXPECT_FALSE(render_qwen4(call, {}));
    call[0].tool_calls[0].arguments = "not json";
    EXPECT_FALSE(render_qwen4(call, {}));
}

// The body of an assistant turn is what the model writes after a generation prompt that opens
// the think block: from after <think> to <|im_end|>, so a server can put the model's own
// tokens there. Other messages have no body.
TEST(Qwen4ChatFormat, MarksTheBodyOfEachAnswer) {
    std::vector<ChatMessage> messages{
        {.role = ChatMessage::Role::System, .content = "Be brief."},
        {.role = ChatMessage::Role::User, .content = "Weather?"},
        {.role = ChatMessage::Role::Assistant, .content = "Checking.", .thinking = "A call."},
        {.role = ChatMessage::Role::User},
        {.role = ChatMessage::Role::Assistant, .content = "Sunny."}};
    messages[2].tool_calls.push_back(
        {.id = "c1", .name = "get_weather", .arguments = R"({"city": "Torino"})"});
    messages[3].blocks.push_back(
        {.kind = ContentBlock::Kind::ToolResult, .text = "sun", .tool_use_id = "c1"});
    auto rendered = render_qwen4_turns(messages, {.add_generation_prompt = false});
    ASSERT_TRUE(rendered) << rendered.error().describe();
    ASSERT_EQ(rendered->bodies.size(), messages.size());
    const auto body = [&](std::size_t i) {
        std::string text;
        const auto [first, last] = rendered->bodies[i];
        for (std::size_t p = first; p < last; ++p) {
            text += rendered->pieces[p].text;
        }
        return text;
    };
    EXPECT_EQ(body(0), "");
    EXPECT_EQ(body(1), "");
    EXPECT_EQ(body(2), "A call.</think>Checking.<tool_call>\n<function=get_weather>\n"
                       "<parameter=city>\nTorino\n</parameter>\n</function>\n</tool_call>"
                       "<|im_end|>");
    EXPECT_EQ(body(3), "");
    EXPECT_EQ(body(4), "</think>Sunny.<|im_end|>") << "an answer without reasoning";
}

class Qwen4Tokenizer : public ::testing::Test {
protected:
    static std::filesystem::path tokenizer_json() {
        return test::model_dir("qwen4-35b-a3b-fp8") / "tokenizer-compat" / "tokenizer.json";
    }
    // The 13 MB tokenizer.json loads once for all the tests of the suite.
    static void SetUpTestSuite() {
        if (std::filesystem::exists(tokenizer_json())) {
            auto loaded = BpeTokenizer::load(tokenizer_json());
            if (loaded) {
                shared_.emplace(std::move(*loaded));
            }
        }
    }
    void SetUp() override {
        if (!std::filesystem::exists(tokenizer_json())) {
            GTEST_SKIP() << "no " << tokenizer_json() << "; it comes with the model's small files";
        }
        ASSERT_TRUE(shared_.has_value()) << "cannot load " << tokenizer_json();
        tokenizer_ = &*shared_;
    }
    static inline std::optional<BpeTokenizer> shared_;
    const BpeTokenizer* tokenizer_ = nullptr;
};

TEST_F(Qwen4Tokenizer, EncodesTextAsTheRelease) {
    for (const Json& item : fixture()["texts"]) {
        const std::string text = item["text"];
        auto ids = tokenizer_->encode(text, false);
        ASSERT_TRUE(ids) << ids.error().describe();
        EXPECT_EQ(*ids, item["ids"].get<std::vector<std::int32_t>>()) << text;
        auto back = tokenizer_->decode(*ids);
        ASSERT_TRUE(back);
        EXPECT_EQ(*back, text);
    }
}

TEST_F(Qwen4Tokenizer, ControlTokensHaveTheReleaseIds) {
    for (const auto& [tag, id] : fixture()["controls"].items()) {
        EXPECT_EQ(tokenizer_->token_id(tag), id.get<std::int32_t>()) << tag;
        EXPECT_TRUE(tokenizer_->is_special(id.get<std::int32_t>())) << tag;
    }
}

TEST_F(Qwen4Tokenizer, PromptTokensMatchTheRelease) {
    for (const Json& chat : fixture()["chats"]) {
        const auto messages = messages_of(chat);
        auto pieces = render_qwen4_pieces(messages, options_of(chat));
        ASSERT_TRUE(pieces) << pieces.error().describe();
        auto ids = encode_qwen4_prompt(*tokenizer_, *pieces);
        ASSERT_TRUE(ids) << ids.error().describe();
        EXPECT_EQ(*ids, chat["ids"].get<std::vector<std::int32_t>>()) << chat["name"];
    }
}

} // namespace
} // namespace macinfer::tokenizer
