// Tests for the streaming UTF-8 decoder: the U+FFFD rule against Python on 1,501 byte
// strings, streamed output equal to one decode of all bytes, and token-by-token decode of
// real gpt-oss tokens.
#include <gtest/gtest.h>

#include <fstream>
#include <nlohmann/json.hpp>
#include <random>

#include "test_support.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace macinfer::tokenizer {
namespace {

std::string from_hex(const std::string& hex) {
    std::string out;
    for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
        out.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
    }
    return out;
}

struct Case {
    std::string bytes;
    std::string text; // Python's decode("utf-8", errors="replace"), as UTF-8
};

std::vector<Case> load_cases() {
    std::vector<Case> cases;
    std::ifstream in(test::fixture("utf8/replace_cases.jsonl"));
    for (std::string line; std::getline(in, line);) {
        const auto row = nlohmann::json::parse(line);
        cases.push_back({from_hex(row["bytes"]), from_hex(row["text"])});
    }
    return cases;
}

// U+FFFD, the replacement character, in UTF-8.
std::string fffd() {
    return "\xEF\xBF\xBD";
}

TEST(Utf8, MatchesPythonOnFixtureCases) {
    const auto cases = load_cases();
    ASSERT_GE(cases.size(), 1500u) << "run uv run tools/fixtures/make_utf8_fixtures.py";
    for (const auto& c : cases) {
        ASSERT_EQ(to_valid_utf8(c.bytes), c.text) << "bytes " << nlohmann::json(c.bytes).dump();
    }
}

TEST(Utf8, UnicodeStandardExample) {
    // Unicode Standard, section 3.9: three bad subparts after "a", one after "b", two after
    // "c".
    const std::string bytes = "\x61\xF1\x80\x80\xE1\x80\xC2\x62\x80\x63\x80\xBF\x64";
    EXPECT_EQ(to_valid_utf8(bytes),
              "a" + fffd() + fffd() + fffd() + "b" + fffd() + "c" + fffd() + fffd() + "d");
}

TEST(Utf8Stream, HoldsBackAnUnfinishedCharacter) {
    Utf8Stream stream;
    EXPECT_EQ(stream.push("caf\xC3"), "caf");
    EXPECT_EQ(stream.pending(), 1u);
    EXPECT_EQ(stream.push("\xA9!"), "\xC3\xA9!");
    EXPECT_EQ(stream.pending(), 0u);

    // A 4-byte emoji, U+1F600, one byte at a time.
    EXPECT_EQ(stream.push("\xF0"), "");
    EXPECT_EQ(stream.push("\x9F"), "");
    EXPECT_EQ(stream.push("\x98"), "");
    EXPECT_EQ(stream.push("\x80"), "\xF0\x9F\x98\x80");

    // A stream that ends inside a character.
    EXPECT_EQ(stream.push("x\xE2\x82"), "x");
    EXPECT_EQ(stream.finish(), fffd());
    EXPECT_EQ(stream.pending(), 0u);
}

TEST(Utf8Stream, ABadByteIsNotHeldBack) {
    Utf8Stream stream;
    EXPECT_EQ(stream.push("\xE2\x28"), fffd() + "(") << "E2 needs a continuation byte";
    EXPECT_EQ(stream.push("\xC0"), fffd()) << "C0 never starts a character";
}

TEST(Utf8Stream, StreamingGivesTheSameTextAsOneDecode) {
    std::mt19937_64 rng(11); // NOLINT(bugprone-random-generator-seed): repeatable failures
    for (const auto& c : load_cases()) {
        Utf8Stream stream;
        std::string streamed;
        std::size_t at = 0;
        while (at < c.bytes.size()) {
            const std::size_t length = 1 + rng() % 4;
            streamed += stream.push(std::string_view(c.bytes).substr(at, length));
            at += length;
        }
        streamed += stream.finish();
        ASSERT_EQ(streamed, c.text) << "bytes " << nlohmann::json(c.bytes).dump();
    }
}

TEST(StreamDecoder, GptOssTokensOneAtATime) {
    const auto path = test::model_dir("gpt-oss-20b") / "tokenizer.json";
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "no " << path;
    }
    auto tokenizer = BpeTokenizer::load(path);
    ASSERT_TRUE(tokenizer) << tokenizer.error().describe();

    // Rare characters have no token of their own, so their bytes come in several tokens.
    const std::string text = "Ciao 😀 𝔘𝔫𝔦𝔠𝔬𝔡𝔢, 東京 and ⟦x⟧<|end|>";
    auto ids = tokenizer->encode(text, true);
    ASSERT_TRUE(ids);
    StreamDecoder decoder(*tokenizer);
    std::string streamed;
    int empty_steps = 0;
    for (const auto id : *ids) {
        auto piece = decoder.push(id);
        ASSERT_TRUE(piece) << piece.error().describe();
        empty_steps += piece->empty() ? 1 : 0;
        streamed += *piece;
    }
    streamed += decoder.finish();
    EXPECT_EQ(streamed, text);
    EXPECT_GT(empty_steps, 0) << "some token must end inside a character";

    StreamDecoder skipping(*tokenizer, /*skip_special=*/true);
    std::string without_special;
    for (const auto id : *ids) {
        without_special += skipping.push(id).value_or("?");
    }
    EXPECT_EQ(without_special, "Ciao 😀 𝔘𝔫𝔦𝔠𝔬𝔡𝔢, 東京 and ⟦x⟧");
    EXPECT_FALSE(decoder.push(999'999)) << "an unknown ID is an error";
}

} // namespace
} // namespace macinfer::tokenizer
