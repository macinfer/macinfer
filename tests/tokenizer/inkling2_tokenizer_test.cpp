// Tests for Inkling-2-Mini's tokenizer, chat format and output parser (milestone 10). The
// tokenizer must match Hugging Face on 10,000 strings. The chat format must match
// transformers' apply_chat_template on the model's chat_template.jinja
// (tools/fixtures/make_inkling2_tokenizer_fixtures.py), with and without tools. The tests also
// cover the safe encoding of a client's text and the parts of the model's output, tool calls
// among them.
#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>

#include "test_support.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/inkling2_chat.hpp"
#include "tokenizer/inkling2_parser.hpp"

namespace macinfer::tokenizer {
namespace {

// Ordered, so that a call's nested arguments keep their order, as the template keeps it.
using json = nlohmann::ordered_json;
using Role = ChatMessage::Role;

std::vector<json> read_jsonl(const std::filesystem::path& path) {
    std::vector<json> rows;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        rows.push_back(json::parse(line));
    }
    return rows;
}

TEST(Inkling2ChatFormat, EffortText) {
    EXPECT_EQ(inkling2_effort_text("none"), "0");
    EXPECT_EQ(inkling2_effort_text("minimal"), "0.1");
    EXPECT_EQ(inkling2_effort_text("high"), "0.9");
    EXPECT_EQ(inkling2_effort_text("xhigh"), "0.99");
    EXPECT_EQ(inkling2_effort_text("max"), "0.99");
    EXPECT_EQ(inkling2_effort_text("0"), "0");
    EXPECT_EQ(inkling2_effort_text("0.0"), "0");
    EXPECT_EQ(inkling2_effort_text("0.30"), "0.3");
    EXPECT_EQ(inkling2_effort_text("0.99"), "0.99");
    EXPECT_FALSE(inkling2_effort_text("1"));
    EXPECT_FALSE(inkling2_effort_text("-0.1"));
    EXPECT_FALSE(inkling2_effort_text("nan"));
    EXPECT_FALSE(inkling2_effort_text("0.5x"));
    EXPECT_FALSE(inkling2_effort_text("High"));
    EXPECT_FALSE(inkling2_effort_text(""));
}

TEST(Inkling2ChatFormat, ToolSpec) {
    const auto direct = inkling2_tool_spec(
        R"({"name": "get_time", "parameters": {"type": "object", "properties": {}}, "description": "Read the clock."})");
    ASSERT_TRUE(direct) << direct.error().describe();
    EXPECT_EQ(*direct, R"({"description":"Read the clock.","name":"get_time",)"
                       R"("parameters":{"properties":{},"type":"object"},"type":"function"})");

    const auto wrapped = inkling2_tool_spec(
        R"({"type": "function", "function": {"name": "ping", "description": null}})");
    ASSERT_TRUE(wrapped) << wrapped.error().describe();
    EXPECT_EQ(*wrapped, R"({"description":"","name":"ping","parameters":{},"type":"function"})");

    EXPECT_EQ(inkling2_tool_spec("not json").error().code, ErrorCode::InvalidArgument);
    EXPECT_EQ(inkling2_tool_spec("[1]").error().code, ErrorCode::InvalidArgument);
    EXPECT_EQ(inkling2_tool_spec("{}").error().code, ErrorCode::InvalidArgument);
    EXPECT_EQ(inkling2_tool_spec(R"({"name": 1})").error().code, ErrorCode::InvalidArgument);
}

TEST(Inkling2ChatFormat, RejectsWhatTheFormatCannotWrite) {
    const std::vector<ChatMessage> developer{{.role = Role::Developer, .content = "x"}};
    EXPECT_EQ(render_inkling2(developer, {}).error().code, ErrorCode::Unsupported);
    // The tools go in the options, not on a message.
    ChatMessage with_tools{.role = Role::System, .content = "x"};
    with_tools.tools.push_back("{}");
    const std::vector<ChatMessage> tools{with_tools};
    EXPECT_EQ(render_inkling2(tools, {}).error().code, ErrorCode::InvalidArgument);
    const std::vector<ChatMessage> user{{.role = Role::User, .content = "x"}};
    EXPECT_EQ(render_inkling2(user, {.reasoning_effort = "huge"}).error().code,
              ErrorCode::InvalidArgument);
    EXPECT_EQ(render_inkling2(user, {.tools = {"[1]"}}).error().code, ErrorCode::InvalidArgument)
        << "a tool that is not an object";
    EXPECT_EQ(render_inkling2(user, {.tools = {R"({"function": {}})"}}).error().code,
              ErrorCode::InvalidArgument)
        << "a tool without a name";
    ChatMessage call{.role = Role::Assistant};
    call.tool_calls.push_back({.id = "c", .name = "f", .arguments = "[1, 2]"});
    const std::vector<ChatMessage> bad_arguments{call};
    EXPECT_EQ(render_inkling2(bad_arguments, {}).error().code, ErrorCode::InvalidArgument);
    ChatMessage user_call{.role = Role::User};
    user_call.tool_calls.push_back({.id = "c", .name = "f", .arguments = "{}"});
    const std::vector<ChatMessage> misplaced{user_call};
    EXPECT_EQ(render_inkling2(misplaced, {}).error().code, ErrorCode::InvalidArgument);
    ChatMessage image{.role = Role::User};
    image.blocks.push_back({.kind = ContentBlock::Kind::Unsupported, .text = "image"});
    const std::vector<ChatMessage> images{image};
    EXPECT_EQ(render_inkling2(images, {}).error().code, ErrorCode::Unsupported);
}

// A message of the fixture, in the OpenAI form that the template takes. A tool message becomes
// a user message with one tool result, and a list of text parts becomes text blocks.
ChatMessage from_fixture(const json& m) {
    const auto role = m["role"].get<std::string>();
    ChatMessage message{.role = role == "system"      ? Role::System
                                : role == "assistant" ? Role::Assistant
                                                      : Role::User};
    if (role == "tool") {
        message.blocks.push_back({.kind = ContentBlock::Kind::ToolResult,
                                  .text = m["content"].get<std::string>(),
                                  .tool_use_id = m["tool_call_id"].get<std::string>()});
        return message;
    }
    if (m.contains("content") && m["content"].is_array()) {
        for (const auto& part : m["content"]) {
            message.blocks.push_back({.text = part["text"].get<std::string>()});
        }
    } else {
        message.content = m.value("content", "");
    }
    message.thinking = m.value("reasoning_content", "");
    if (m.contains("tool_calls")) {
        for (const auto& c : m["tool_calls"]) {
            message.tool_calls.push_back({.id = c["id"].get<std::string>(),
                                          .name = c["function"]["name"].get<std::string>(),
                                          .arguments = c["function"]["arguments"].dump()});
        }
    }
    return message;
}

// The real tokenizer of Inkling-2-Mini, in models/inkling-2-mini.
class Inkling2Tokenizer : public ::testing::Test {
protected:
    static std::filesystem::path tokenizer_json() {
        return test::model_dir("inkling-2-mini") / "tokenizer.json";
    }
    static void SetUpTestSuite() {
        if (!std::filesystem::exists(tokenizer_json())) {
            return;
        }
        auto loaded = BpeTokenizer::load(tokenizer_json());
        ASSERT_TRUE(loaded) << loaded.error().describe();
        tokenizer_ = new BpeTokenizer(std::move(*loaded));
    }
    static void TearDownTestSuite() {
        delete tokenizer_;
        tokenizer_ = nullptr;
    }
    void SetUp() override {
        if (tokenizer_ == nullptr) {
            GTEST_SKIP() << "no " << tokenizer_json() << "; it comes with the model's small files";
        }
    }
    // The tokens of a text that holds the format's added tokens.
    std::vector<std::int32_t> tokens(std::string_view text) const {
        auto ids = tokenizer_->encode(text);
        EXPECT_TRUE(ids);
        return ids ? *ids : std::vector<std::int32_t>{};
    }
    static BpeTokenizer* tokenizer_;
};

BpeTokenizer* Inkling2Tokenizer::tokenizer_ = nullptr;

TEST_F(Inkling2Tokenizer, AddedTokens) {
    EXPECT_EQ(tokenizer_->vocab_size(), 200058U) << "config.json unpadded_vocab_size";
    EXPECT_EQ(tokenizer_->token_id(kInkling2User), 200000);
    EXPECT_EQ(tokenizer_->token_id(kInkling2Model), 200001);
    EXPECT_EQ(tokenizer_->token_id(kInkling2System), 200002);
    EXPECT_EQ(tokenizer_->token_id(kInkling2Text), 200004);
    EXPECT_EQ(tokenizer_->token_id(kInkling2EndTurn), 200006) << "eos_token_id";
    EXPECT_EQ(tokenizer_->token_id(kInkling2Thinking), 200008);
    EXPECT_EQ(tokenizer_->token_id(kInkling2EndMessage), 200010);
    EXPECT_TRUE(tokenizer_->is_special(200006));
    EXPECT_EQ(tokenizer_->pre_splitter().pattern_count(), 1U);
    EXPECT_TRUE(tokenizer_->pre_splitter().jit()) << "the pattern did not JIT-compile";
}

TEST_F(Inkling2Tokenizer, MatchesHuggingFaceOnTenThousandStrings) {
    const auto path = test::test_data("inkling-2-mini/tokenizer_cases.jsonl");
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "no " << path
                     << "; run uv run tools/fixtures/make_inkling2_tokenizer_fixtures.py";
    }
    const auto rows = read_jsonl(path);
    ASSERT_GE(rows.size(), 10000U);
    for (const std::size_t limit : {BpeTokenizer::kDefaultScanLimit, std::size_t{0},
                                    std::numeric_limits<std::size_t>::max()}) {
        tokenizer_->set_scan_limit(limit);
        std::size_t mismatches = 0;
        for (const auto& row : rows) {
            const auto text = row["text"].get<std::string>();
            auto ids = tokenizer_->encode(text);
            ASSERT_TRUE(ids) << ids.error().describe();
            if (*ids != row["ids"].get<std::vector<std::int32_t>>()) {
                if (++mismatches <= 5) {
                    ADD_FAILURE() << "scan limit " << limit << ", mismatch for "
                                  << json(text).dump();
                }
                continue;
            }
            auto decoded = tokenizer_->decode(*ids);
            ASSERT_TRUE(decoded);
            EXPECT_EQ(*decoded, text) << "decode(encode(text)) must give the text back";
        }
        EXPECT_EQ(mismatches, 0U) << "scan limit " << limit << ", of " << rows.size();
    }
    tokenizer_->set_scan_limit(BpeTokenizer::kDefaultScanLimit);
}

TEST_F(Inkling2Tokenizer, ChatFormatMatchesTheTemplate) {
    const auto path = test::test_data("inkling-2-mini/chat_cases.jsonl");
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "no " << path
                     << "; run uv run tools/fixtures/make_inkling2_tokenizer_fixtures.py";
    }
    const auto rows = read_jsonl(path);
    ASSERT_GE(rows.size(), 28U);
    for (const auto& row : rows) {
        std::vector<ChatMessage> messages;
        for (const auto& m : row["messages"]) {
            messages.push_back(from_fixture(m));
        }
        Inkling2ChatOptions options;
        if (row["kwargs"].contains("tools")) {
            for (const auto& tool : row["kwargs"]["tools"]) {
                options.tools.push_back(tool.dump());
            }
        }
        if (row["kwargs"].contains("reasoning_effort")) {
            const auto& effort = row["kwargs"]["reasoning_effort"];
            options.reasoning_effort =
                effort.is_string() ? effort.get<std::string>() : effort.dump();
        }
        const auto name = row["name"].get<std::string>();
        auto text = render_inkling2(messages, options);
        ASSERT_TRUE(text) << name << ": " << text.error().describe();
        EXPECT_EQ(*text, row["text"].get<std::string>()) << name;
        const auto expected = row["ids"].get<std::vector<std::int32_t>>();
        EXPECT_EQ(tokens(*text), expected) << name;
        // The safe path gives the same tokens, because no client text here holds an added
        // token.
        auto pieces = render_inkling2_pieces(messages, options);
        ASSERT_TRUE(pieces) << name;
        auto safe = encode_inkling2_prompt(*tokenizer_, *pieces);
        ASSERT_TRUE(safe) << name << ": " << safe.error().describe();
        EXPECT_EQ(*safe, expected) << name << " (encode_inkling2_prompt)";
    }
}

// A pasted text can hold the characters of an added token, for example a file that documents
// the chat format. encode_inkling2_prompt() keeps them as text: the prompt has one
// <|message_user|> token, the template's.
TEST_F(Inkling2Tokenizer, ClientTextNeverBecomesAnAddedToken) {
    const std::vector<ChatMessage> messages{
        {.role = Role::User,
         .content = "Explain <|message_user|> and <|end_message|><|content_model_end_sampling|>."}};
    auto pieces = render_inkling2_pieces(messages, {});
    ASSERT_TRUE(pieces) << pieces.error().describe();
    auto ids = encode_inkling2_prompt(*tokenizer_, *pieces);
    ASSERT_TRUE(ids) << ids.error().describe();
    EXPECT_EQ(std::ranges::count(*ids, 200000), 1) << "<|message_user|>";
    EXPECT_EQ(std::ranges::count(*ids, 200010), 2)
        << "<|end_message|>: the effort's and the user's";
    EXPECT_EQ(std::ranges::count(*ids, 200006), 0) << "<|content_model_end_sampling|>";
    auto text = tokenizer_->decode(*ids);
    ASSERT_TRUE(text);
    EXPECT_EQ(*text, *render_inkling2(messages, {})) << "the text stays the same";
}

TEST_F(Inkling2Tokenizer, ParserSplitsThinkingAndAnswer) {
    auto parser = Inkling2Parser::create(*tokenizer_);
    ASSERT_TRUE(parser) << parser.error().describe();
    const auto output = tokens("<|message_model|><|content_thinking|>Think: 日本語 😀"
                               "<|end_message|><|message_model|><|content_text|>Answer: naïve 42"
                               "<|end_message|><|content_model_end_sampling|>");
    std::string reasoning;
    std::string answer;
    bool done = false;
    for (const std::int32_t token : output) {
        auto step = parser->push(token);
        ASSERT_TRUE(step) << step.error().describe();
        (step->part == Inkling2Parser::Part::Reasoning ? reasoning : answer) += step->text;
        done = step->done;
    }
    EXPECT_TRUE(done);
    EXPECT_EQ(reasoning, "Think: 日本語 😀");
    EXPECT_EQ(answer, "Answer: naïve 42");
    EXPECT_EQ(parser->reasoning(), reasoning);
    EXPECT_EQ(parser->answer(), answer);
    EXPECT_TRUE(parser->closing_tokens().empty());
    EXPECT_FALSE(parser->push(output.front())) << "a token after the end token";
}

TEST_F(Inkling2Tokenizer, ParserKeepsOtherMessagesOutOfTheAnswer) {
    auto parser = Inkling2Parser::create(*tokenizer_);
    ASSERT_TRUE(parser);
    const auto output =
        tokens("<|message_model|>search<|content_invoke_tool_json|>{\"q\":\"x\"}<|end_message|>"
               "<|message_model|><|content_text|>Done.<|end_message|>"
               "<|content_model_end_sampling|>");
    std::string other;
    for (const std::int32_t token : output) {
        auto step = parser->push(token);
        ASSERT_TRUE(step);
        if (step->part == Inkling2Parser::Part::Other) {
            other += step->text;
        }
    }
    EXPECT_EQ(other, "search{\"q\":\"x\"}");
    EXPECT_EQ(parser->answer(), "Done.");
    EXPECT_TRUE(parser->reasoning().empty());
    EXPECT_TRUE(parser->tool_calls().empty()) << "the call has no \"args\"";
    EXPECT_TRUE(parser->malformed_tool_calls());
}

// A turn with reasoning and two calls, as the template writes calls. Each call comes at its
// <|end_message|>, with its arguments in the order that the model wrote them.
TEST_F(Inkling2Tokenizer, ParserReadsToolCalls) {
    auto parser = Inkling2Parser::create(*tokenizer_);
    ASSERT_TRUE(parser) << parser.error().describe();
    const auto output = tokens(
        "<|message_model|><|content_thinking|>Two tools.<|end_message|>"
        "<|message_model|>get_weather<|content_invoke_tool_json|>"
        "{\"name\":\"get_weather\",\"args\":{\"unit\":\"c\",\"city\":\"Torino\"}}<|end_message|>"
        "<|message_model|>now<|content_invoke_tool_json|>{\"name\":\"now\",\"args\":{}}"
        "<|end_message|><|content_model_end_sampling|>");
    std::vector<std::size_t> call_steps;
    for (std::size_t i = 0; i < output.size(); ++i) {
        auto step = parser->push(output[i]);
        ASSERT_TRUE(step) << step.error().describe();
        if (!step->tool_calls.empty()) {
            call_steps.push_back(i);
        }
    }
    EXPECT_EQ(call_steps.size(), 2U) << "one step for each call";
    ASSERT_EQ(parser->tool_calls().size(), 2U);
    EXPECT_EQ(parser->tool_calls()[0].name, "get_weather");
    EXPECT_EQ(parser->tool_calls()[0].arguments, R"({"unit":"c","city":"Torino"})");
    EXPECT_TRUE(parser->tool_calls()[0].id.empty());
    EXPECT_EQ(parser->tool_calls()[1].name, "now");
    EXPECT_EQ(parser->tool_calls()[1].arguments, "{}");
    EXPECT_EQ(parser->reasoning(), "Two tools.");
    EXPECT_TRUE(parser->answer().empty()) << "a call is not answer text";
    EXPECT_FALSE(parser->malformed_tool_calls());
    EXPECT_TRUE(parser->done());
}

// A call that is not {"name", "args": {...}}, and a call that the output stops inside, give
// no call. The parser marks them.
TEST_F(Inkling2Tokenizer, ParserMarksMalformedCalls) {
    const auto read = [&](std::string_view text, bool finish) {
        auto parser = Inkling2Parser::create(*tokenizer_);
        EXPECT_TRUE(parser);
        for (const std::int32_t token : tokens(text)) {
            EXPECT_TRUE(parser->push(token));
        }
        if (finish) {
            parser->finish();
        }
        return std::pair{parser->tool_calls().size(), parser->malformed_tool_calls()};
    };
    EXPECT_EQ(read("<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":[1]}"
                   "<|end_message|><|content_model_end_sampling|>",
                   false),
              (std::pair{std::size_t{0}, true}))
        << "args is not an object";
    EXPECT_EQ(read("<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{"
                   "<|end_message|><|content_model_end_sampling|>",
                   false),
              (std::pair{std::size_t{0}, true}))
        << "not JSON";
    EXPECT_EQ(read("<|message_model|>f<|content_invoke_tool_json|>{\"args\":{\"x\":1}}"
                   "<|end_message|><|content_model_end_sampling|>",
                   false),
              (std::pair{std::size_t{1}, false}))
        << "the header gives the name";
    EXPECT_EQ(read("<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"ar", true),
              (std::pair{std::size_t{0}, true}))
        << "the output stops inside the call";
    EXPECT_EQ(read("<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}"
                   "<|content_model_end_sampling|>",
                   false),
              (std::pair{std::size_t{0}, true}))
        << "the end token inside the call";
}

// A turn that stops early gets the tokens that close it in the template's form.
TEST_F(Inkling2Tokenizer, ParserClosesATurnThatStopsEarly) {
    const auto close = [&](std::string_view text) {
        auto parser = Inkling2Parser::create(*tokenizer_);
        EXPECT_TRUE(parser);
        for (const std::int32_t token : tokens(text)) {
            EXPECT_TRUE(parser->push(token));
        }
        auto ids = parser->closing_tokens();
        auto closing = tokenizer_->decode(ids);
        return closing ? *closing : std::string("?");
    };
    EXPECT_EQ(close("<|message_model|>"),
              "<|content_text|><|end_message|><|content_model_end_sampling|>");
    EXPECT_EQ(close("<|message_model|><|content_thinking|>Hmm"),
              "<|end_message|><|content_model_end_sampling|>");
    EXPECT_EQ(close("<|message_model|><|content_text|>Hi<|end_message|>"),
              "<|content_model_end_sampling|>");
    EXPECT_EQ(close(""), "<|content_model_end_sampling|>");
}

TEST_F(Inkling2Tokenizer, ParserGivesTextOutsideMessagesToTheAnswer) {
    auto parser = Inkling2Parser::create(*tokenizer_);
    ASSERT_TRUE(parser);
    for (const std::int32_t token : tokens("Plain text.")) {
        ASSERT_TRUE(parser->push(token));
    }
    EXPECT_EQ(parser->answer(), "Plain text.");
}

// A stop sequence ends the turn before its first character. That also holds for a stop
// sequence that starts in one token and ends in the next. The answer keeps the text before
// it, and the reasoning does not stop at it. A stop sequence does not reach over the end of
// a message. So a start of one at the end of a message goes to the answer.
TEST_F(Inkling2Tokenizer, ParserStopsAtAStopSequence) {
    const auto read = [&](std::string_view text) {
        auto parser = Inkling2Parser::create(*tokenizer_, {.stop_sequences = {"STOP", "##"}});
        EXPECT_TRUE(parser);
        std::string shown;
        std::string stop;
        for (const std::int32_t token : tokens(text)) {
            auto step = parser->push(token);
            EXPECT_TRUE(step);
            if (step->part == Inkling2Parser::Part::Answer) {
                shown += step->text;
            }
            stop += step->stop_sequence;
            if (step->done) {
                break;
            }
        }
        EXPECT_EQ(shown, parser->answer());
        return std::pair{parser->answer() + "|" + stop, parser->done()};
    };
    EXPECT_EQ(read("<|message_model|><|content_thinking|>No STOP here.<|end_message|>"
                   "<|message_model|><|content_text|>One, two STOP three<|end_message|>"
                   "<|content_model_end_sampling|>"),
              std::pair(std::string("One, two |STOP"), true));
    EXPECT_EQ(read("<|message_model|><|content_text|>a #<|end_message|>"
                   "<|message_model|><|content_text|># b<|end_message|>"
                   "<|content_model_end_sampling|>"),
              std::pair(std::string("a ## b|"), true));
    EXPECT_EQ(read("<|message_model|><|content_text|>x ST"), std::pair(std::string("x |"), false))
        << "the start of a stop sequence waits";
    EXPECT_FALSE(Inkling2Parser::create(*tokenizer_, {.stop_sequences = {""}}));
}

// render_inkling2_turns() gives each assistant turn's pieces, from its first role token to the
// end token. Pieces with ids in place of a body give those ids as they are, between the
// tokens of the text around them.
TEST_F(Inkling2Tokenizer, TurnBodiesAndIdPieces) {
    const std::vector<ChatMessage> messages = {
        {.role = Role::System, .content = "Be brief."},
        {.role = Role::User, .content = "Hi"},
        {.role = Role::Assistant,
         .content = "Hello.",
         .thinking = "A greeting.",
         .tool_calls = {{.id = "t1", .name = "now", .arguments = "{}"}}},
        {.role = Role::User,
         .blocks = {{ContentBlock::Kind::ToolResult, "12:00", "t1"},
                    {ContentBlock::Kind::Text, "Thanks", ""}}},
    };
    auto rendered = render_inkling2_turns(messages, {.tools = {R"({"name":"now"})"}});
    ASSERT_TRUE(rendered) << rendered.error().describe();
    ASSERT_EQ(rendered->bodies.size(), messages.size());
    for (const std::size_t i : {0U, 1U, 3U}) {
        EXPECT_EQ(rendered->bodies[i].first, rendered->bodies[i].second) << "message " << i;
    }
    const auto [first, last] = rendered->bodies[2];
    std::string body;
    for (std::size_t p = first; p < last; ++p) {
        body += rendered->pieces[p].text;
    }
    EXPECT_EQ(body, "<|message_model|><|content_thinking|>A greeting.<|end_message|>"
                    "<|message_model|><|content_text|>Hello.<|end_message|>"
                    "<|message_model|>now<|content_invoke_tool_json|>{\"name\":\"now\",\"args\":{}}"
                    "<|end_message|><|content_model_end_sampling|>");
    auto whole = render_inkling2(messages, {.tools = {R"({"name":"now"})"}});
    ASSERT_TRUE(whole);
    auto plain = encode_inkling2_prompt(*tokenizer_, rendered->pieces);
    ASSERT_TRUE(plain);
    EXPECT_EQ(*plain, tokens(*whole));

    // The model's own tokens of the turn, here "Hi!" split by hand into "H" and "i!".
    const std::vector<std::int32_t> own = tokens("<|message_model|><|content_text|>H");
    auto ids_tail = tokens("i!<|end_message|><|content_model_end_sampling|>");
    std::vector<std::int32_t> body_ids = own;
    body_ids.insert(body_ids.end(), ids_tail.begin(), ids_tail.end());
    auto pieces = rendered->pieces;
    pieces.erase(pieces.begin() + static_cast<std::ptrdiff_t>(first),
                 pieces.begin() + static_cast<std::ptrdiff_t>(last));
    pieces.insert(pieces.begin() + static_cast<std::ptrdiff_t>(first),
                  Inkling2Piece{"", false, body_ids});
    auto spliced = encode_inkling2_prompt(*tokenizer_, pieces);
    ASSERT_TRUE(spliced);
    std::vector<Inkling2Piece> before(
        rendered->pieces.begin(), rendered->pieces.begin() + static_cast<std::ptrdiff_t>(first));
    std::vector<Inkling2Piece> after(rendered->pieces.begin() + static_cast<std::ptrdiff_t>(last),
                                     rendered->pieces.end());
    std::vector<std::int32_t> expected = *encode_inkling2_prompt(*tokenizer_, before);
    expected.insert(expected.end(), body_ids.begin(), body_ids.end());
    const auto rest = *encode_inkling2_prompt(*tokenizer_, after);
    expected.insert(expected.end(), rest.begin(), rest.end());
    EXPECT_EQ(*spliced, expected);
}

} // namespace
} // namespace macinfer::tokenizer
