// Tests for the BPE merge rules on a small synthetic tokenizer.json, so that they run with
// no downloaded model. The gpt-oss parity tests are in tokenizer_test.cpp.
//
// The vocabulary is the 256 single bytes plus a few tokens made of "a" and "b". The pre-split
// pattern keeps every run of a and b as one piece, so a random string of a and b is one
// piece of any length. The scan and the heap merge paths must give the same tokens as a
// slow reference BPE written here with plain strings.
#include <gtest/gtest.h>

#include <fstream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>

#include "core/trace.hpp"
#include "test_support.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace macinfer::tokenizer {
namespace {

using Pair = std::pair<std::string, std::string>;

// In merge rank order: rank 0 first.
const std::vector<Pair>& merge_list() {
    static const std::vector<Pair> merges{{"a", "a"},   {"b", "b"},  {"a", "b"}, {"aa", "aa"},
                                          {"ab", "ab"}, {"aa", "b"}, {"b", "aa"}};
    return merges;
}

// IDs: bytes 0 to 255, then the merge results in rank order (aa 256, bb 257, ab 258,
// aaaa 259, abab 260, aab 261, baa 262), then "ba" 263, which no merge makes, then the
// special token <|end|> 264.
constexpr std::int32_t kAa = 256;
constexpr std::int32_t kBb = 257;
constexpr std::int32_t kAaaa = 259;
constexpr std::int32_t kAbab = 260;
constexpr std::int32_t kAab = 261;
constexpr std::int32_t kBaa = 262;
constexpr std::int32_t kBa = 263;
constexpr std::int32_t kEnd = 264;

nlohmann::json make_tokenizer_json(bool ignore_merges) {
    using nlohmann::json;
    json vocab = json::object();
    const auto& table = byte_to_unicode();
    for (int b = 0; b < 256; ++b) {
        vocab[table[static_cast<std::size_t>(b)]] = b;
    }
    json merges = json::array();
    std::int32_t next = 256;
    for (const auto& [left, right] : merge_list()) {
        vocab[left + right] = next++;
        merges.push_back(json::array({left, right}));
    }
    vocab["ba"] = next++;

    json split = {{"type", "Split"},
                  {"pattern", {{"Regex", "[ab]+|[^ab]+"}}},
                  {"behavior", "Isolated"},
                  {"invert", false}};
    json byte_level = {{"type", "ByteLevel"}, {"use_regex", false}};
    json root;
    root["normalizer"] = nullptr;
    root["pre_tokenizer"] = {{"type", "Sequence"},
                             {"pretokenizers", json::array({split, byte_level})}};
    root["added_tokens"] = json::array({json{{"id", kEnd}, {"content", "<|end|>"}}});
    root["model"] = {
        {"type", "BPE"}, {"ignore_merges", ignore_merges}, {"vocab", vocab}, {"merges", merges}};
    return root;
}

BpeTokenizer load_synthetic(const test::TempDir& dir, bool ignore_merges) {
    const auto path = dir / (ignore_merges ? "ignore.json" : "plain.json");
    std::ofstream(path) << make_tokenizer_json(ignore_merges).dump();
    auto tokenizer = BpeTokenizer::load(path);
    if (!tokenizer) {
        throw std::runtime_error(tokenizer.error().describe()); // gtest reports it as a failure
    }
    return std::move(*tokenizer);
}

// BPE as the textbook says, with strings and no cleverness: merge the lowest-rank pair,
// the leftmost one on a tie, until no pair has a rank.
std::vector<std::int32_t> reference_bpe(const std::string& piece) {
    static const auto vocab = make_tokenizer_json(false)["model"]["vocab"];
    std::map<Pair, int> rank;
    for (std::size_t i = 0; i < merge_list().size(); ++i) {
        rank[merge_list()[i]] = static_cast<int>(i);
    }
    std::vector<std::string> parts;
    for (const char c : piece) {
        parts.emplace_back(1, c);
    }
    while (true) {
        std::size_t best = parts.size();
        int best_rank = std::numeric_limits<int>::max();
        for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
            const auto it = rank.find({parts[i], parts[i + 1]});
            if (it != rank.end() && it->second < best_rank) {
                best = i;
                best_rank = it->second;
            }
        }
        if (best == parts.size()) {
            break;
        }
        parts[best] += parts[best + 1];
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best) + 1);
    }
    std::vector<std::int32_t> ids;
    ids.reserve(parts.size());
    for (const auto& part : parts) {
        ids.push_back(vocab.at(part).get<std::int32_t>());
    }
    return ids;
}

std::vector<std::int32_t> encode(const BpeTokenizer& tokenizer, std::string_view text,
                                 bool allow_special = false) {
    auto ids = tokenizer.encode(text, allow_special);
    EXPECT_TRUE(ids) << ids.error().describe();
    return ids ? *ids : std::vector<std::int32_t>{};
}

using Ids = std::vector<std::int32_t>;

TEST(Bpe, MergesLowestRankFirstAndLeftmostOnATie) {
    const test::TempDir dir;
    auto tokenizer = load_synthetic(dir, false);
    for (const std::size_t limit : {std::size_t{0}, std::numeric_limits<std::size_t>::max()}) {
        tokenizer.set_scan_limit(limit);
        SCOPED_TRACE(limit == 0 ? "heap" : "scan");
        EXPECT_EQ(encode(tokenizer, "aaa"), (Ids{kAa, 'a'})) << "the left pair of a a a merges";
        EXPECT_EQ(encode(tokenizer, "aaaa"), (Ids{kAaaa}));
        EXPECT_EQ(encode(tokenizer, "aab"), (Ids{kAab})) << "a a (rank 0) before a b (rank 2)";
        EXPECT_EQ(encode(tokenizer, "baa"), (Ids{kBaa}));
        EXPECT_EQ(encode(tokenizer, "abab"), (Ids{kAbab}));
        EXPECT_EQ(encode(tokenizer, "ba"), (Ids{'b', 'a'})) << "no merge makes ba";
        EXPECT_EQ(encode(tokenizer, "aaa xbb"), (Ids{kAa, 'a', ' ', 'x', kBb}));
        EXPECT_EQ(encode(tokenizer, "a"), (Ids{'a'}));
        EXPECT_EQ(encode(tokenizer, ""), Ids{});
    }
}

TEST(Bpe, IgnoreMergesTakesAWholePieceThatIsInTheVocabulary) {
    const test::TempDir dir;
    const auto tokenizer = load_synthetic(dir, true);
    EXPECT_EQ(encode(tokenizer, "ba"), (Ids{kBa}));
    EXPECT_EQ(encode(tokenizer, "aaa"), (Ids{kAa, 'a'})) << "aaa is not a token, so BPE runs";
    EXPECT_EQ(tokenizer.token_id("ba"), kBa);
    EXPECT_EQ(tokenizer.token_id("Ġ"), ' ') << "token_id takes the vocabulary form";
    EXPECT_EQ(tokenizer.token_id("<|end|>"), kEnd);
    EXPECT_EQ(tokenizer.token_id("zz"), std::nullopt);
}

TEST(Bpe, SpecialTokensAndDecode) {
    const test::TempDir dir;
    const auto tokenizer = load_synthetic(dir, false);
    EXPECT_EQ(encode(tokenizer, "aa<|end|>bb", true), (Ids{kAa, kEnd, kBb}));
    const auto plain = encode(tokenizer, "aa<|end|>bb", false);
    EXPECT_EQ(plain.size(), 9u) << "aa, the 7 bytes of <|end|>, bb";
    EXPECT_EQ(tokenizer.decode(plain).value_or(""), "aa<|end|>bb");
}

TEST(Bpe, ScanAndHeapMatchTheReferenceOnRandomPieces) {
    const test::TempDir dir;
    auto tokenizer = load_synthetic(dir, false);
    // A fixed seed, so that a failure comes back on every run.
    std::mt19937_64 rng(5); // NOLINT(bugprone-random-generator-seed)
    std::uniform_int_distribution<int> length(1, 120);
    std::bernoulli_distribution letter_a(0.6);
    for (int round = 0; round < 2'000; ++round) {
        std::string piece(static_cast<std::size_t>(length(rng)), 'a');
        for (auto& c : piece) {
            c = letter_a(rng) ? 'a' : 'b';
        }
        const auto expected = reference_bpe(piece);
        tokenizer.set_scan_limit(std::numeric_limits<std::size_t>::max());
        ASSERT_EQ(encode(tokenizer, piece), expected) << "scan, piece " << piece;
        tokenizer.set_scan_limit(0);
        ASSERT_EQ(encode(tokenizer, piece), expected) << "heap, piece " << piece;
    }
}

TEST(Bpe, EncodeIsOneTokenizeInterval) {
    const test::TempDir dir;
    const auto tokenizer = load_synthetic(dir, false);
    const auto before = trace::totals();
    encode(tokenizer, "aaa xbb");
    EXPECT_EQ((trace::totals() - before).count_of(trace::Phase::Tokenize), 1u);
}

TEST(Bpe, LongPieceUsesTheHeap) {
    // 100,000 a: the scan would need about 10^10 steps. The heap needs about 10^6.
    const test::TempDir dir;
    const auto tokenizer = load_synthetic(dir, false);
    const auto ids = encode(tokenizer, std::string(100'000, 'a'));
    EXPECT_EQ(ids, Ids(25'000, kAaaa));
}

nlohmann::json make_sentencepiece_json(nlohmann::json pre_tokenizer, bool metaspace_decoder) {
    using nlohmann::json;
    json vocab = json::object();
    vocab["<unk>"] = 0;
    vocab["<bos>"] = 1;
    vocab["<eos>"] = 2;
    std::int32_t next = 3;
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        vocab[buf] = next++;
    }
    // 259..
    const std::vector<std::string> pieces = {"a",
                                             "b",
                                             "\xE2\x96\x81",
                                             "1",
                                             "2",
                                             "\xC3\xA9",
                                             "aa",
                                             "ab",
                                             "\xE2\x96\x81"
                                             "a",
                                             "\xE2\x96\x81"
                                             "aa",
                                             "\xE2\x96\x81"
                                             "ab",
                                             "a\xE2\x96\x81",
                                             "aa\xE2\x96\x81"};
    for (const auto& p : pieces) {
        vocab[p] = next++;
    }
    const std::int32_t turn_id = next++;
    vocab["<|turn>"] = turn_id;

    json merges = json::array({
        json::array({"a", "a"}),
        json::array({"\xE2\x96\x81", "a"}),
        json::array({"a", "b"}),
        json::array({"\xE2\x96\x81", "aa"}),
        json::array({"\xE2\x96\x81", "ab"}),
        json::array({"a", "\xE2\x96\x81"}),
        json::array({"aa", "\xE2\x96\x81"}),
    });

    json root;
    root["normalizer"] = {
        {"type", "Replace"}, {"pattern", {{"String", " "}}}, {"content", "\xE2\x96\x81"}};
    root["pre_tokenizer"] = std::move(pre_tokenizer);
    if (metaspace_decoder) {
        root["decoder"] = {
            {"type", "Metaspace"}, {"replacement", "\xE2\x96\x81"}, {"prepend_scheme", "never"}};
    } else {
        root["decoder"] = {
            {"type", "Sequence"},
            {"decoders", json::array({json{{"type", "Replace"},
                                           {"pattern", {{"String", "\xE2\x96\x81"}}},
                                           {"content", " "}},
                                      json{{"type", "ByteFallback"}}, json{{"type", "Fuse"}}})}};
    }
    root["added_tokens"] = json::array({
        json{{"id", 0}, {"content", "<unk>"}, {"special", true}},
        json{{"id", 1}, {"content", "<bos>"}, {"special", true}},
        json{{"id", 2}, {"content", "<eos>"}, {"special", true}},
        json{{"id", turn_id}, {"content", "<|turn>"}, {"special", true}},
    });
    root["model"] = {
        {"type", "BPE"},    {"unk_token", "<unk>"},   {"byte_fallback", true},
        {"fuse_unk", true}, {"ignore_merges", false}, {"vocab", vocab},
        {"merges", merges},
    };
    return root;
}

BpeTokenizer load_sp(const test::TempDir& dir, const std::string& name, nlohmann::json pre,
                     bool metaspace_decoder = false) {
    const auto path = dir / (name + ".json");
    std::ofstream(path) << make_sentencepiece_json(std::move(pre), metaspace_decoder).dump();
    auto tokenizer = BpeTokenizer::load(path);
    if (!tokenizer) {
        throw std::runtime_error(tokenizer.error().describe());
    }
    return std::move(*tokenizer);
}

TEST(Bpe, SentencePieceMergedWithPreviousAndByteFallback) {
    const test::TempDir dir;
    auto pre = nlohmann::json{{"type", "Split"},
                              {"pattern", {{"String", "\xE2\x96\x81"}}},
                              {"behavior", "MergedWithPrevious"},
                              {"invert", false}};
    auto tokenizer = load_sp(dir, "sp_mwp", pre);

    const std::int32_t sp = *tokenizer.token_id("\xE2\x96\x81");
    const std::int32_t a = *tokenizer.token_id("a");
    const std::int32_t aa = *tokenizer.token_id("aa");
    const std::int32_t ab = *tokenizer.token_id("ab");
    const std::int32_t aa_sp = *tokenizer.token_id("aa\xE2\x96\x81");
    const std::int32_t e_acute = *tokenizer.token_id("\xC3\xA9");
    const std::int32_t turn = *tokenizer.token_id("<|turn>");

    for (const std::size_t limit : {std::size_t{0}, std::numeric_limits<std::size_t>::max()}) {
        tokenizer.set_scan_limit(limit);
        EXPECT_EQ(encode(tokenizer, "aa ab"), (Ids{aa_sp, ab}));
        EXPECT_EQ(encode(tokenizer, " aa"), (Ids{sp, aa}));
        EXPECT_EQ(encode(tokenizer, "aa  ab"), (Ids{aa_sp, sp, ab}));
        EXPECT_EQ(encode(tokenizer, "aa<|turn> ab", true), (Ids{aa, turn, sp, ab}));
        // 😀 is F0 9F 98 80: not in vocab, so byte fallback emits four <0xXX> tokens.
        const auto emoji_ids = encode(tokenizer, "\xC3\xA9 \xF0\x9F\x98\x80");
        EXPECT_EQ(emoji_ids,
                  (Ids{e_acute, sp, *tokenizer.token_id("<0xF0>"), *tokenizer.token_id("<0x9F>"),
                       *tokenizer.token_id("<0x98>"), *tokenizer.token_id("<0x80>")}));
        EXPECT_EQ(tokenizer.decode(emoji_ids).value_or(""), "\xC3\xA9 \xF0\x9F\x98\x80");
        EXPECT_EQ(tokenizer.decode(encode(tokenizer, "aa  ab")).value_or(""), "aa  ab");
        EXPECT_EQ(encode(tokenizer, "a"), (Ids{a}));
    }
}

TEST(Bpe, SentencePiecePassthroughAndDigitsPreTokenizer) {
    const test::TempDir dir;
    const auto passthrough = load_sp(dir, "sp_none", nullptr);
    const std::int32_t aa = *passthrough.token_id("aa");
    const std::int32_t sp_a = *passthrough.token_id("\xE2\x96\x81"
                                                    "a");
    const std::int32_t sp_aa = *passthrough.token_id("\xE2\x96\x81"
                                                     "aa");
    const std::int32_t b = *passthrough.token_id("b");
    EXPECT_EQ(encode(passthrough, "aa ab"), (Ids{aa, sp_a, b}));
    EXPECT_EQ(encode(passthrough, " aa"), (Ids{sp_aa}));
    EXPECT_EQ(passthrough.decode(encode(passthrough, "aa ab")).value_or(""), "aa ab");

    auto digits_pre = nlohmann::json{
        {"type", "Sequence"},
        {"pretokenizers",
         nlohmann::json::array({nlohmann::json{{"type", "Split"},
                                               {"pattern", {{"Regex", R"([\r\n])"}}},
                                               {"behavior", "Isolated"},
                                               {"invert", false}},
                                nlohmann::json{{"type", "Digits"}, {"individual_digits", true}}})}};
    const auto digits = load_sp(dir, "sp_digits", digits_pre, true);
    const std::int32_t d1 = *digits.token_id("1");
    const std::int32_t d2 = *digits.token_id("2");
    EXPECT_EQ(encode(digits, "12 aa"), (Ids{d1, d2, sp_aa}));
    EXPECT_EQ(digits.decode(encode(digits, "12 aa")).value_or(""), "12 aa");
}

TEST(Bpe, StreamDecoderStripsLeadingSpaceOnceForMetaspaceAlways) {
    const test::TempDir dir;
    auto root = make_sentencepiece_json(nlohmann::json{{"type", "Metaspace"},
                                                       {"replacement", "\xE2\x96\x81"},
                                                       {"prepend_scheme", "always"},
                                                       {"split", true}},
                                        false);
    root["normalizer"] = nullptr;
    root["decoder"] = {
        {"type", "Metaspace"}, {"replacement", "\xE2\x96\x81"}, {"prepend_scheme", "always"}};
    const auto path = dir / "sp_metaspace_always.json";
    std::ofstream(path) << root.dump();
    auto loaded = BpeTokenizer::load(path);
    ASSERT_TRUE(loaded) << loaded.error().describe();

    const auto ids = encode(*loaded, "aa ab");
    const auto full = loaded->decode(ids);
    ASSERT_TRUE(full) << full.error().describe();
    EXPECT_EQ(*full, "aa ab");

    // StreamDecoder must strip the leading space only on the first non-special token so
    // inter-word spaces stay intact.
    StreamDecoder stream(*loaded, /*skip_special=*/true);
    std::string streamed;
    const auto bos = stream.push(*loaded->token_id("<bos>"));
    ASSERT_TRUE(bos);
    streamed += *bos;
    for (const std::int32_t id : ids) {
        const auto chunk = stream.push(id);
        ASSERT_TRUE(chunk) << chunk.error().describe();
        streamed += *chunk;
    }
    streamed += stream.finish();
    EXPECT_EQ(streamed, "aa ab");
}

TEST(Bpe, RejectsMetaspaceAfterSplitAndNegativeIds) {
    const test::TempDir dir;
    auto bad_order = make_sentencepiece_json(
        nlohmann::json{
            {"type", "Sequence"},
            {"pretokenizers",
             nlohmann::json::array({nlohmann::json{{"type", "Digits"}, {"individual_digits", true}},
                                    nlohmann::json{{"type", "Metaspace"},
                                                   {"replacement", "\xE2\x96\x81"},
                                                   {"prepend_scheme", "never"},
                                                   {"split", true}}})}},
        false);
    const auto order_path = dir / "bad_order.json";
    std::ofstream(order_path) << bad_order.dump();
    const auto order_res = BpeTokenizer::load(order_path);
    EXPECT_FALSE(order_res);

    auto neg_id = make_sentencepiece_json(nullptr, false);
    neg_id["model"]["vocab"]["bad"] = -1;
    const auto neg_path = dir / "neg_id.json";
    std::ofstream(neg_path) << neg_id.dump();
    const auto neg_res = BpeTokenizer::load(neg_path);
    EXPECT_FALSE(neg_res);
}

} // namespace
} // namespace macinfer::tokenizer
