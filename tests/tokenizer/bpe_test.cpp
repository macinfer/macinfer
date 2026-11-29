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

} // namespace
} // namespace macinfer::tokenizer
