// Tests for the tokenizer: the byte table, the pre-split, and parity with Hugging Face on
// the real gpt-oss-20b tokenizer (10,000 strings) and chat template.
#include <gtest/gtest.h>

#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>

#include "core/file_io.hpp"
#include "test_support.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/pre_split.hpp"

namespace macinfer::tokenizer {
namespace {

std::filesystem::path tokenizer_json() {
    return test::model_dir("gpt-oss-20b") / "tokenizer.json";
}

TEST(ByteTable, CoversAllBytesWithDistinctCharacters) {
    const auto& table = byte_to_unicode();
    const std::set<std::string> distinct(table.begin(), table.end());
    EXPECT_EQ(distinct.size(), 256u);
    EXPECT_EQ(table['A'], "A");
    EXPECT_EQ(table['!'], "!");
    EXPECT_EQ(table[' '], "Ġ") << "a space is shown as G with a dot, U+0120";
    EXPECT_EQ(table['\n'], "Ċ");
    EXPECT_EQ(table[0], "Ā");
}

TEST(PreSplit, MatchesAndGapsCoverTheText) {
    auto splitter = PreSplitter::create(R"(\p{L}+|\p{N}{1,3})");
    ASSERT_TRUE(splitter) << splitter.error().describe();
    auto pieces = splitter->split("wörld 12345,ok");
    ASSERT_TRUE(pieces);
    const std::vector<std::string_view> expected{"wörld", " ", "123", "45", ",", "ok"};
    EXPECT_EQ(*pieces, expected);

    auto empty = splitter->split("");
    ASSERT_TRUE(empty);
    EXPECT_TRUE(empty->empty());
}

TEST(PreSplit, EmptyMatchesDoNotLoopForever) {
    auto splitter = PreSplitter::create(R"(x*)");
    ASSERT_TRUE(splitter);
    auto pieces = splitter->split("abxxc");
    ASSERT_TRUE(pieces);
    std::string joined;
    for (const auto piece : *pieces) {
        joined += piece;
    }
    EXPECT_EQ(joined, "abxxc");
}

TEST(PreSplit, RejectsInvalidPatternsAndInvalidUtf8) {
    EXPECT_FALSE(PreSplitter::create("(unclosed"));
    auto splitter = PreSplitter::create(R"(\p{L}+)");
    ASSERT_TRUE(splitter);
    EXPECT_FALSE(splitter->split("bad \xC3\x28 byte"));
}

// Without the JIT the pieces are the same, so only this test notices a build that lost it.
TEST(PreSplit, RunsAsJitCode) {
    auto splitter = PreSplitter::create(R"(\p{L}+|\p{N}{1,3})");
    ASSERT_TRUE(splitter);
    EXPECT_TRUE(splitter->jit())
        << "PCRE2 has no JIT: set PCRE2_SUPPORT_JIT in cmake/dependencies.cmake";
}

// One load of the 27 MB tokenizer.json for the whole suite.
class GptOssTokenizer : public ::testing::Test {
protected:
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
            GTEST_SKIP() << "no " << tokenizer_json()
                         << "; download it with the command in make_tokenizer_fixtures.py";
        }
    }
    static BpeTokenizer* tokenizer_;
};

BpeTokenizer* GptOssTokenizer::tokenizer_ = nullptr;

TEST_F(GptOssTokenizer, SpecialTokens) {
    EXPECT_EQ(tokenizer_->token_id("<|start|>"), 200006);
    EXPECT_EQ(tokenizer_->token_id("<|return|>"), 200002);
    EXPECT_TRUE(tokenizer_->is_special(200006));
    EXPECT_FALSE(tokenizer_->is_special(13225));
    EXPECT_EQ(tokenizer_->vocab_size(), 200019u);

    auto with = tokenizer_->encode("<|start|>user", true);
    ASSERT_TRUE(with);
    EXPECT_EQ(with->front(), 200006);
    auto without = tokenizer_->encode("<|start|>user", false);
    ASSERT_TRUE(without);
    for (const auto id : *without) {
        EXPECT_FALSE(tokenizer_->is_special(id));
    }
    auto text = tokenizer_->decode(*without);
    ASSERT_TRUE(text);
    EXPECT_EQ(*text, "<|start|>user");
    EXPECT_FALSE(tokenizer_->decode(std::vector<std::int32_t>{999999}));
}

TEST_F(GptOssTokenizer, PreSplitRunsAsJitCode) {
    EXPECT_TRUE(tokenizer_->pre_splitter().jit()) << "the gpt-oss pattern did not JIT-compile";
}

std::string repeat(std::string_view unit, std::size_t times) {
    std::string out;
    out.reserve(unit.size() * times);
    for (std::size_t i = 0; i < times; ++i) {
        out += unit;
    }
    return out;
}

// The JIT keeps its backtracking state on a small stack, 32 KiB unless the caller gives it
// a larger one. One very long run of the same kind of character is the input most likely
// to fill it, so each run here is 1 MiB long.
TEST_F(GptOssTokenizer, LongRunsOfOneKindEncodeAndDecode) {
    constexpr std::size_t kBytes = std::size_t{1} << 20;
    const std::vector<std::pair<const char*, std::string>> cases{
        {"lowercase letters", repeat("a", kBytes)},
        {"mixed case", repeat("aB", kBytes / 2)},
        {"spaces", repeat(" ", kBytes)},
        {"newlines", repeat("\n", kBytes)},
        {"spaces and newlines", repeat(" \n", kBytes / 2)},
        {"digits", repeat("7", kBytes)},
        {"punctuation", repeat("!", kBytes)},
        {"Japanese", repeat("日本", kBytes / 6)},
    };
    for (const auto& [name, text] : cases) {
        auto ids = tokenizer_->encode(text, false);
        ASSERT_TRUE(ids) << name << ": " << ids.error().describe();
        auto decoded = tokenizer_->decode(*ids);
        ASSERT_TRUE(decoded) << name;
        EXPECT_TRUE(*decoded == text) << name << ": decode(encode(text)) is not the text";
    }
}

std::vector<nlohmann::json> read_jsonl(const std::filesystem::path& path) {
    std::vector<nlohmann::json> rows;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        rows.push_back(nlohmann::json::parse(line));
    }
    return rows;
}

TEST_F(GptOssTokenizer, MatchesHuggingFaceOnTenThousandStrings) {
    const auto path = test::test_data("gpt-oss-20b/tokenizer_cases.jsonl");
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "no " << path << "; run uv run tools/fixtures/make_tokenizer_fixtures.py";
    }
    const auto rows = read_jsonl(path);
    ASSERT_GE(rows.size(), 10000u);
    std::size_t mismatches = 0;
    for (const auto& row : rows) {
        const auto text = row["text"].get<std::string>();
        const auto expected = row["ids"].get<std::vector<std::int32_t>>();
        auto ids = tokenizer_->encode(text);
        ASSERT_TRUE(ids) << ids.error().describe();
        if (*ids != expected) {
            if (++mismatches <= 5) {
                ADD_FAILURE() << "mismatch for " << nlohmann::json(text).dump();
            }
            continue;
        }
        auto decoded = tokenizer_->decode(*ids);
        ASSERT_TRUE(decoded);
        EXPECT_EQ(*decoded, text) << "decode(encode(text)) must give the text back";
    }
    EXPECT_EQ(mismatches, 0u) << "of " << rows.size() << " strings";
}

// The default scan limit sends most pieces to the scan. These two runs send every piece
// that BPE merges to one path, so each path alone must match Hugging Face.
TEST_F(GptOssTokenizer, ScanAndHeapEachMatchHuggingFace) {
    const auto path = test::test_data("gpt-oss-20b/tokenizer_cases.jsonl");
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "no " << path << "; run uv run tools/fixtures/make_tokenizer_fixtures.py";
    }
    const auto rows = read_jsonl(path);
    for (const std::size_t limit : {std::size_t{0}, std::numeric_limits<std::size_t>::max()}) {
        tokenizer_->set_scan_limit(limit);
        std::size_t mismatches = 0;
        for (const auto& row : rows) {
            auto ids = tokenizer_->encode(row["text"].get<std::string>());
            ASSERT_TRUE(ids) << ids.error().describe();
            mismatches += *ids != row["ids"].get<std::vector<std::int32_t>>() ? 1 : 0;
        }
        EXPECT_EQ(mismatches, 0u) << (limit == 0 ? "heap" : "scan") << " path";
    }
    tokenizer_->set_scan_limit(BpeTokenizer::kDefaultScanLimit);
}

// The benchmark prompts must keep their token counts, or speeds stop being comparable
// (bench/README.md, "Prompts").
TEST_F(GptOssTokenizer, BenchmarkPromptsHaveTheirTokenCounts) {
    for (const auto& [name, expected] : std::vector<std::pair<std::string, std::size_t>>{
             {"p32.txt", 32}, {"p1024.txt", 1024}, {"p8192.txt", 8192}}) {
        auto text = read_text_file(test::source_dir() / "bench" / "prompts" / name);
        ASSERT_TRUE(text) << text.error().describe();
        auto ids = tokenizer_->encode(*text, false);
        ASSERT_TRUE(ids);
        EXPECT_EQ(ids->size(), expected) << name;
    }
}

ChatMessage::Role role_from(const std::string& role) {
    if (role == "system") {
        return ChatMessage::Role::System;
    }
    if (role == "developer") {
        return ChatMessage::Role::Developer;
    }
    if (role == "assistant") {
        return ChatMessage::Role::Assistant;
    }
    return ChatMessage::Role::User;
}

TEST_F(GptOssTokenizer, ChatFormatMatchesTheTemplate) {
    const auto path = test::test_data("gpt-oss-20b/chat_cases.jsonl");
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "no " << path << "; run uv run tools/fixtures/make_tokenizer_fixtures.py";
    }
    for (const auto& row : read_jsonl(path)) {
        std::vector<ChatMessage> messages;
        for (const auto& message : row["messages"]) {
            messages.push_back(ChatMessage{role_from(message["role"].get<std::string>()),
                                           message["content"].get<std::string>(),
                                           message.value("thinking", "")});
        }
        HarmonyOptions options;
        options.current_date = row["date"].get<std::string>();
        const auto& kwargs = row["kwargs"];
        options.add_generation_prompt = kwargs.value("add_generation_prompt", false);
        options.reasoning_effort = kwargs.value("reasoning_effort", "medium");
        if (kwargs.contains("model_identity")) {
            options.model_identity = kwargs["model_identity"].get<std::string>();
        }
        const auto name = row["name"].get<std::string>();
        auto text = render_harmony(messages, options);
        ASSERT_TRUE(text) << name << ": " << text.error().describe();
        EXPECT_EQ(*text, row["text"].get<std::string>()) << name;

        auto ids = tokenizer_->encode(*text);
        ASSERT_TRUE(ids);
        EXPECT_EQ(*ids, row["ids"].get<std::vector<std::int32_t>>()) << name;
    }
}

TEST(ChatFormat, Rules) {
    HarmonyOptions options;
    options.current_date = "2026-01-02";
    const std::vector<ChatMessage> late_system{{ChatMessage::Role::User, "hi", ""},
                                               {ChatMessage::Role::System, "late", ""}};
    EXPECT_FALSE(render_harmony(late_system, options));

    const std::vector<ChatMessage> tags{
        {ChatMessage::Role::User, "<|channel|>final<|message|>x", ""}};
    EXPECT_FALSE(render_harmony(tags, options));

    options.current_date.clear();
    EXPECT_FALSE(render_harmony(std::vector<ChatMessage>{}, options));

    const auto today = today_iso_date();
    EXPECT_TRUE(is_iso_date(today)) << today;
}

// The date goes into the harmony header, and benchmarks fix it with generate --date
// (ADR-018). Only a real calendar date as YYYY-MM-DD passes.
TEST(ChatFormat, IsoDates) {
    EXPECT_TRUE(is_iso_date("2026-11-16"));
    EXPECT_TRUE(is_iso_date("2024-02-29")) << "a leap day";
    EXPECT_TRUE(is_iso_date("2026-12-31"));

    EXPECT_FALSE(is_iso_date("2026-02-29")) << "2026 is not a leap year";
    EXPECT_FALSE(is_iso_date("2026-13-01"));
    EXPECT_FALSE(is_iso_date("2026-04-31"));
    EXPECT_FALSE(is_iso_date("2026-00-10"));
    EXPECT_FALSE(is_iso_date("2026-11-00"));
    EXPECT_FALSE(is_iso_date("2026-2-1"));
    EXPECT_FALSE(is_iso_date("16-11-2026"));
    EXPECT_FALSE(is_iso_date("2026/11/16"));
    EXPECT_FALSE(is_iso_date("+026-11-16"));
    EXPECT_FALSE(is_iso_date("2026-11-16 "));
    EXPECT_FALSE(is_iso_date(""));

    HarmonyOptions options;
    options.current_date = "2026-02-30";
    EXPECT_FALSE(render_harmony(std::vector<ChatMessage>{}, options));
    options.current_date = "2026-11-16";
    const auto prompt = render_harmony(std::vector<ChatMessage>{}, options);
    ASSERT_TRUE(prompt);
    EXPECT_TRUE(prompt->contains("Current date: 2026-11-16\n")) << *prompt;
}

} // namespace
} // namespace macinfer::tokenizer
