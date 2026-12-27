// Tests for Tekken v15 support inside BpeTokenizer (tokenizer/bpe.hpp): loading tekken.json,
// special token offsets, tiktoken BPE merging (scan and heap agreement), ordinary vs special
// encoding, UTF-8 multi-byte round-trips, and StreamDecoder skip_special handling.
#include <gtest/gtest.h>

#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "core/file_io.hpp"
#include "test_support.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/mistral5_test_tokenizer.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace macinfer::tokenizer {
namespace {

TEST(TekkenTokenizerTest, LoadsSpecialTokensAndOffsetsRegularVocab) {
    const test::TempDir dir;
    const BpeTokenizer tok = test::make_test_tekken_tokenizer(dir / "tekken.json");

    EXPECT_EQ(tok.token_id("<s>"), 1);
    EXPECT_EQ(tok.token_id("</s>"), 2);
    EXPECT_EQ(tok.token_id("[INST]"), 3);
    EXPECT_EQ(tok.token_id("[THINK]"), 34);
    EXPECT_EQ(tok.token_id("[/THINK]"), 35);
    EXPECT_EQ(tok.token_id("[MODEL_SETTINGS]"), 36);
    EXPECT_EQ(tok.token_id("<SPECIAL_10>"), 10);
    EXPECT_TRUE(tok.is_special(1));
    EXPECT_TRUE(tok.is_special(34));
    EXPECT_FALSE(tok.is_special(40));
    // Single byte 'A' (65) sits at 40 + 65 = 105.
    EXPECT_EQ(tok.token_id("A"), 105);
    EXPECT_EQ(tok.token_id("hello"), 40 + 256 + 5);
}

TEST(TekkenTokenizerTest, EncodesAndDecodesWithScanAndHeapParity) {
    const test::TempDir dir;
    BpeTokenizer tok = test::make_test_tekken_tokenizer(dir / "tekken.json");

    const std::string text = "hello world! 1234567 café 日本語 [INST] literal";
    auto ordinary = tok.encode(text, /*allow_special=*/false);
    ASSERT_TRUE(ordinary) << ordinary.error().describe();
    // [INST] must NOT become special token 3 when allow_special is false.
    EXPECT_EQ(std::ranges::count(*ordinary, 3), 0);
    auto decoded = tok.decode(*ordinary);
    ASSERT_TRUE(decoded) << decoded.error().describe();
    EXPECT_EQ(*decoded, text);

    // Force heap path (scan_limit = 2) and confirm identical IDs.
    tok.set_scan_limit(2);
    auto heap_ids = tok.encode(text, /*allow_special=*/false);
    ASSERT_TRUE(heap_ids) << heap_ids.error().describe();
    EXPECT_EQ(*heap_ids, *ordinary);

    // With allow_special=true, [INST] becomes token 3.
    auto with_special = tok.encode("[INST]hello[/INST]", /*allow_special=*/true);
    ASSERT_TRUE(with_special) << with_special.error().describe();
    ASSERT_EQ(with_special->size(), 3U);
    EXPECT_EQ((*with_special)[0], 3);
    EXPECT_EQ((*with_special)[1], tok.token_id("hello"));
    EXPECT_EQ((*with_special)[2], 4);
}

TEST(TekkenTokenizerTest, StreamDecoderSkipsControlTokensAndJoinsUtf8) {
    const test::TempDir dir;
    const BpeTokenizer tok = test::make_test_tekken_tokenizer(dir / "tekken.json");

    auto text_ids = tok.encode("café", /*allow_special=*/false);
    ASSERT_TRUE(text_ids);
    std::vector<std::int32_t> stream = {34};
    stream.insert(stream.end(), text_ids->begin(), text_ids->end());
    stream.push_back(35);

    StreamDecoder dec(tok, /*skip_special=*/true);
    std::string out;
    for (const std::int32_t id : stream) {
        auto piece = dec.push(id);
        ASSERT_TRUE(piece);
        out += *piece;
    }
    out += dec.finish();
    EXPECT_EQ(out, "café");
}

TEST(TekkenTokenizerTest, RejectsInvalidAndOverflowingConfigFields) {
    const test::TempDir dir;
    auto write_and_load = [&](const std::string& name, std::string_view content) {
        const auto path = dir / name;
        std::ofstream out(path, std::ios::binary);
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        out.close();
        return BpeTokenizer::load(path);
    };

    const auto bad_special_type = write_and_load(
        "bad_special.json",
        R"({"config":{"pattern":".","default_num_special_tokens":"bad","default_vocab_size":300},"vocab":[]})");
    ASSERT_FALSE(bad_special_type);
    EXPECT_EQ(bad_special_type.error().code, ErrorCode::Format);

    const auto bad_vocab_type = write_and_load(
        "bad_vocab.json",
        R"({"config":{"pattern":".","default_num_special_tokens":10,"default_vocab_size":null},"vocab":[]})");
    ASSERT_FALSE(bad_vocab_type);
    EXPECT_EQ(bad_vocab_type.error().code, ErrorCode::Format);

    const auto overflow_add = write_and_load(
        "overflow_add.json",
        R"({"config":{"pattern":".","default_num_special_tokens":2147483640,"default_vocab_size":2147483647},"vocab":[]})");
    ASSERT_FALSE(overflow_add);
    EXPECT_EQ(overflow_add.error().code, ErrorCode::Format);

    const auto overflow_sub = write_and_load(
        "overflow_sub.json",
        R"({"config":{"pattern":".","default_num_special_tokens":2147483647,"default_vocab_size":-2147483393},"vocab":[]})");
    ASSERT_FALSE(overflow_sub);
    EXPECT_EQ(overflow_sub.error().code, ErrorCode::Format);

    const auto uint64_overflow = write_and_load(
        "uint64_overflow.json",
        R"({"config":{"pattern":".","default_num_special_tokens":18446744073709551615},"vocab":[]})");
    ASSERT_FALSE(uint64_overflow);
    EXPECT_EQ(uint64_overflow.error().code, ErrorCode::Format);

    // 64-bit special token rank that would truncate to 1 in 32-bit int must be rejected.
    const auto special_rank_trunc = write_and_load(
        "special_rank_trunc.json",
        R"({"config":{"pattern":".","default_num_special_tokens":10,"default_vocab_size":266},)"
        R"("special_tokens":[{"rank":4294967297,"token_str":"<BAD>"}],"vocab":[]})");
    ASSERT_FALSE(special_rank_trunc);
    EXPECT_EQ(special_rank_trunc.error().code, ErrorCode::Format);

    // Duplicate token_bytes in Tekken vocab preserves the lowest rank (single byte 'A' stays at
    // rank 65 -> ID 105), and empty token_bytes at rank >= 256 is rejected.
    auto valid_text = read_text_file(dir / "valid_tekken.json");
    if (!valid_text) {
        std::ignore = test::make_test_tekken_tokenizer(dir / "valid_tekken.json");
        valid_text = read_text_file(dir / "valid_tekken.json");
    }
    ASSERT_TRUE(valid_text);
    auto dup_json = nlohmann::json::parse(*valid_text);
    const std::size_t next_rank = dup_json["vocab"].size();
    dup_json["vocab"].push_back({{"rank", next_rank}, {"token_bytes", "QQ=="}}); // duplicate 'A'
    dup_json["config"]["default_vocab_size"] =
        dup_json["config"]["default_num_special_tokens"].get<std::size_t>() + next_rank + 1;
    const auto dup_loaded = write_and_load("dup_vocab.json", dup_json.dump());
    ASSERT_TRUE(dup_loaded) << dup_loaded.error().describe();
    EXPECT_EQ(dup_loaded->token_id("A"), 40 + 65);
    auto encoded_a = dup_loaded->encode("A", /*allow_special=*/false);
    ASSERT_TRUE(encoded_a);
    ASSERT_EQ(encoded_a->size(), 1U);
    EXPECT_EQ((*encoded_a)[0], 40 + 65);

    auto empty_json = nlohmann::json::parse(*valid_text);
    const std::size_t empty_rank = empty_json["vocab"].size();
    empty_json["vocab"].push_back({{"rank", empty_rank}, {"token_bytes", ""}});
    empty_json["config"]["default_vocab_size"] =
        empty_json["config"]["default_num_special_tokens"].get<std::size_t>() + empty_rank + 1;
    const auto empty_loaded = write_and_load("empty_vocab.json", empty_json.dump());
    ASSERT_FALSE(empty_loaded);
    EXPECT_EQ(empty_loaded.error().code, ErrorCode::Format);
}

} // namespace
} // namespace macinfer::tokenizer
