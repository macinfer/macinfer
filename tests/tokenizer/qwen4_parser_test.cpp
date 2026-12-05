// Tests for the Qwen 4 output parser (tokenizer/qwen4_parser.hpp). The reference cases come
// from the release's own parse_assistant_response_ids: make_qwen4_tokenizer_fixtures.py writes
// model outputs and what the reference reads from them into tests/fixtures/qwen4/chat.json.
// A byte tokenizer with Qwen 4's control tokens reads them always. The release's tokenizer
// reads the same tokens as the reference when models/qwen4-35b-a3b-fp8 has it.
#include <gtest/gtest.h>

#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "core/file_io.hpp"
#include "test_support.hpp"
#include "tokenizer/qwen4_byte_tokenizer.hpp"
#include "tokenizer/qwen4_parser.hpp"

namespace macinfer::tokenizer {
namespace {

using Json = nlohmann::ordered_json;

Json responses() {
    auto text = read_text_file(test::fixture("qwen4/chat.json"));
    EXPECT_TRUE(text) << text.error().describe();
    return Json::parse(*text)["responses"];
}

// What a parser gave for a whole output: the parts as they streamed, and the end.
struct Read {
    std::string reasoning;
    std::string answer;
    std::string other;
    std::vector<ToolCall> calls; // as the steps gave them
    bool done = false;
    std::string stop_sequence;
};

Read read_all(Qwen4Parser& parser, const std::vector<std::int32_t>& ids, bool finish = true) {
    Read read;
    const auto take = [&](const Qwen4Parser::Step& step) {
        auto& sink = step.part == Qwen4Parser::Part::Reasoning ? read.reasoning
                     : step.part == Qwen4Parser::Part::Answer  ? read.answer
                                                               : read.other;
        sink += step.text;
        read.calls.insert(read.calls.end(), step.tool_calls.begin(), step.tool_calls.end());
        read.done = read.done || step.done;
        if (!step.stop_sequence.empty()) {
            read.stop_sequence = step.stop_sequence;
        }
    };
    for (const std::int32_t id : ids) {
        if (parser.done()) {
            break;
        }
        auto step = parser.push(id);
        EXPECT_TRUE(step) << step.error().describe();
        if (step) {
            take(*step);
        }
    }
    if (finish) {
        take(parser.finish());
    }
    return read;
}

// Checks one fixture case against what the parser read from `ids`.
void expect_as_reference(const BpeTokenizer& tokenizer, const Json& response,
                         const std::vector<std::int32_t>& ids) {
    const std::string name = response["name"];
    auto parser = Qwen4Parser::create(
        tokenizer, {.starts_in_reasoning = response["prefill"].get<std::string>() == "<think>"});
    ASSERT_TRUE(parser) << parser.error().describe();
    const Read read = read_all(*parser, ids);
    if (response.value("error", false)) {
        EXPECT_TRUE(parser->malformed_tool_calls()) << name;
        EXPECT_TRUE(parser->tool_calls().empty()) << name;
        return;
    }
    EXPECT_FALSE(parser->malformed_tool_calls()) << name;
    // The reference gives null for an empty answer.
    EXPECT_EQ(parser->reasoning(), response["reasoning_content"].get<std::string>()) << name;
    EXPECT_EQ(parser->answer(), response["content"].is_null()
                                    ? std::string()
                                    : response["content"].get<std::string>())
        << name;
    // What streamed is what the parser keeps.
    EXPECT_EQ(read.reasoning, parser->reasoning()) << name;
    EXPECT_EQ(read.answer, parser->answer()) << name;
    const Json& calls = response["tool_calls"];
    ASSERT_EQ(parser->tool_calls().size(), calls.size()) << name;
    ASSERT_EQ(read.calls.size(), calls.size()) << name;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const ToolCall& call = parser->tool_calls()[i];
        EXPECT_EQ(call.name, calls[i]["name"].get<std::string>()) << name;
        EXPECT_EQ(Json::parse(call.arguments).dump(), calls[i]["arguments"].dump()) << name;
        EXPECT_TRUE(call.id.empty()) << name;
    }
}

class Qwen4ParserTest : public ::testing::Test {
protected:
    Qwen4ParserTest() : tokenizer_(test::qwen4_byte_tokenizer(dir_)) {}

    std::vector<std::int32_t> ids(const std::string& text) const {
        return *tokenizer_.encode(text, true);
    }
    Qwen4Parser parser(Qwen4ParseOptions options = {}) const {
        auto created = Qwen4Parser::create(tokenizer_, std::move(options));
        if (!created) {
            throw std::runtime_error(created.error().describe());
        }
        return std::move(*created);
    }

    test::TempDir dir_;
    BpeTokenizer tokenizer_;
};

TEST_F(Qwen4ParserTest, ReadsAsTheReference) {
    for (const Json& response : responses()) {
        expect_as_reference(tokenizer_, response, ids(response["text"]));
    }
}

TEST_F(Qwen4ParserTest, EndsAtTheEndTokens) {
    auto p = parser();
    const Read read = read_all(p, ids("Hm.</think>Hi<|im_end|>"), false);
    EXPECT_TRUE(read.done);
    EXPECT_TRUE(p.done());
    EXPECT_TRUE(p.closing_tokens().empty());
    EXPECT_FALSE(p.push(65)); // a token after the end

    // <|endoftext|> ends the turn too, but the conversation still needs <|im_end|>.
    auto q = parser();
    const Read other = read_all(q, ids("Hm.</think>Hi<|endoftext|>"), false);
    EXPECT_TRUE(other.done);
    EXPECT_EQ(other.answer, "Hi");
    EXPECT_EQ(q.closing_tokens(), (std::vector<std::int32_t>{test::kQwen4ImEndId}));
}

TEST_F(Qwen4ParserTest, ClosesATurnThatStoppedEarly) {
    struct Case {
        std::string text;
        bool reasoning;
        Qwen4Parser::Place place;
        std::vector<std::int32_t> closing;
    };
    const std::vector<Case> cases = {
        {"Still thinking",
         true,
         Qwen4Parser::Place::Reasoning,
         {test::kQwen4ThinkCloseId, test::kQwen4ImEndId}},
        {"Done.</think>Half an answ", true, Qwen4Parser::Place::Answer, {test::kQwen4ImEndId}},
        {"Half an answer", false, Qwen4Parser::Place::Answer, {test::kQwen4ImEndId}},
        {"<tool_call>\n<function=f>\n",
         false,
         Qwen4Parser::Place::Call,
         {test::kQwen4ToolCallCloseId, test::kQwen4ImEndId}},
        {"<tool_call>\n<function=f>\n</function>\n</tool_call>\n",
         false,
         Qwen4Parser::Place::AfterCall,
         {test::kQwen4ImEndId}},
    };
    for (const Case& c : cases) {
        auto p = parser({.starts_in_reasoning = c.reasoning});
        read_all(p, ids(c.text));
        EXPECT_FALSE(p.done()) << c.text;
        EXPECT_EQ(p.place(), c.place) << c.text;
        EXPECT_EQ(p.closing_tokens(), c.closing) << c.text;
    }
}

TEST_F(Qwen4ParserTest, ACallWithoutItsEndIsMalformed) {
    auto stopped = parser({.starts_in_reasoning = false});
    read_all(stopped, ids("<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n"));
    EXPECT_TRUE(stopped.malformed_tool_calls());
    EXPECT_TRUE(stopped.tool_calls().empty());

    auto ended = parser({.starts_in_reasoning = false});
    read_all(ended, ids("<tool_call>\n<function=f>\n<|im_end|>"));
    EXPECT_TRUE(ended.malformed_tool_calls());
    EXPECT_TRUE(ended.done());
}

TEST_F(Qwen4ParserTest, AReasoningWithoutItsEndKeepsItsText) {
    // The reference refuses this output. The parser keeps what the model wrote.
    auto p = parser();
    read_all(p, ids("Thinking about it<|im_end|>"));
    EXPECT_EQ(p.reasoning(), "Thinking about it");
    EXPECT_TRUE(p.answer().empty());
    EXPECT_TRUE(p.done());
}

TEST_F(Qwen4ParserTest, AStopSequenceEndsTheAnswer) {
    // The stop sequence comes one byte at a time, over many tokens.
    auto p = parser({.stop_sequences = {"STOP", "END!"}});
    const Read read = read_all(p, ids("STOP in the reasoning.</think>One, two, STOP, three"));
    EXPECT_TRUE(read.done);
    EXPECT_EQ(read.stop_sequence, "STOP");
    EXPECT_EQ(p.reasoning(), "STOP in the reasoning.");
    EXPECT_EQ(p.answer(), "One, two, ");
    EXPECT_EQ(read.answer, "One, two, ");

    // A start of a stop sequence that does not go on is text.
    auto q = parser({.starts_in_reasoning = false, .stop_sequences = {"STOP"}});
    const Read held = read_all(q, ids("ST and STO<|im_end|>"));
    EXPECT_EQ(held.answer, "ST and STO");
    EXPECT_TRUE(held.stop_sequence.empty());

    EXPECT_FALSE(Qwen4Parser::create(tokenizer_, {.stop_sequences = {""}}));
}

TEST_F(Qwen4ParserTest, StreamsTheTextOfACallAsOther) {
    auto p = parser({.starts_in_reasoning = false});
    const Read read = read_all(
        p, ids("Wait.<tool_call>\n<function=f>\n<parameter=x>\nè\n</parameter>\n</function>\n"
               "</tool_call>after<|im_end|>"));
    EXPECT_EQ(read.answer, "Wait.");
    EXPECT_EQ(read.other, "\n<function=f>\n<parameter=x>\nè\n</parameter>\n</function>\nafter");
    ASSERT_EQ(read.calls.size(), 1u);
    EXPECT_EQ(read.calls[0].arguments, R"({"x":"è"})");
}

TEST(Qwen4ToolCall, ReadsTheFormOfTheReference) {
    EXPECT_FALSE(parse_qwen4_tool_call(""));
    EXPECT_FALSE(parse_qwen4_tool_call("<function=f>\n</function>\n")); // no first newline
    EXPECT_FALSE(parse_qwen4_tool_call("\n<function=f>\n</function>")); // no last newline
    EXPECT_FALSE(parse_qwen4_tool_call("\n<function=f></function>\n")); // no newline after >
    // A parameter without its newline before </parameter> is not a parameter.
    auto loose =
        parse_qwen4_tool_call("\n<function=f>\n<parameter=x>\n1</parameter>\n</function>\n");
    ASSERT_TRUE(loose);
    EXPECT_EQ(loose->arguments, "{}");
    // Text around the parameters does not matter. Python's re.finditer gives the same.
    auto noisy = parse_qwen4_tool_call(
        "\n<function=f>\nnoise\n<parameter=a>\n[1, 2]\n</parameter> more\n<parameter=b>\n"
        "x\n</parameter>\n</function>\n");
    ASSERT_TRUE(noisy);
    EXPECT_EQ(noisy->name, "f");
    EXPECT_EQ(noisy->arguments, R"({"a":[1,2],"b":"x"})");
}

class Qwen4ReleaseParser : public ::testing::Test {
protected:
    static std::filesystem::path tokenizer_json() {
        return test::model_dir("qwen4-35b-a3b-fp8") / "tokenizer-compat" / "tokenizer.json";
    }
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
    }
    static inline std::optional<BpeTokenizer> shared_;
};

TEST_F(Qwen4ReleaseParser, ReadsTheReleaseTokensAsTheReference) {
    for (const Json& response : responses()) {
        const auto ids = response["ids"].get<std::vector<std::int32_t>>();
        auto encoded = shared_->encode(response["text"].get<std::string>(), true);
        ASSERT_TRUE(encoded);
        EXPECT_EQ(*encoded, ids) << response["name"];
        expect_as_reference(*shared_, response, ids);
    }
}

} // namespace
} // namespace macinfer::tokenizer
