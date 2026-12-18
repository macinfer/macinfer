// Tests for Tekken v15 support inside BpeTokenizer (tokenizer/bpe.hpp): loading tekken.json,
// special token offsets, tiktoken BPE merging (scan and heap agreement), ordinary vs special
// encoding, UTF-8 multi-byte round-trips, and StreamDecoder skip_special handling.
#include <gtest/gtest.h>

#include <string>
#include <vector>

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

} // namespace
} // namespace macinfer::tokenizer
