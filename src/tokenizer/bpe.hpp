// Byte-level and SentencePiece BPE tokenizer, compatible with Hugging Face tokenizer.json
// files (design doc: Repository layout, tokenizer/; ADR-083).
//
// gpt-oss (o200k_harmony), DeepSeek-V4 and Inkling-2-Mini use GPT-2 byte-level BPE. Gemma 4
// uses SentencePiece BPE: a Replace normalizer turns spaces into "▁" (U+2581), optional Split
// or Digits steps cut the text into pieces, each piece starts from UTF-8 characters with
// <0x00> to <0xFF> byte fallback, and the decoder turns "▁" back into spaces.
//
// encode() runs four steps:
//   1. Added tokens such as <|start|> or <|turn> are cut out of the text first. They are
//      never split.
//   2. Any normalizer replacements and pre-split rules run on each remaining segment.
//   3. If the whole piece is a vocabulary entry and ignore_merges is set, it is one token.
//   4. Otherwise BPE starts from single bytes (byte-level) or UTF-8 characters with byte
//      fallback (SentencePiece) and repeatedly merges the adjacent pair with the lowest
//      merge rank, until no adjacent pair has a rank. Equal ranks merge left first, as in
//      Hugging Face.
//
// Speed notes, with measurements in bench/README.md ("Tokenizer"):
//   - The lookup tables are flat open-addressing arrays (hash_tables.hpp), not
//     std::unordered_map.
//   - All pieces of one encode() call share one set of work buffers, so a piece allocates
//     no memory.
//   - A short piece merges with a plain scan for the lowest rank, which is fastest when a
//     piece has a few symbols. A long piece uses a heap, so that a 1 MiB run of letters
//     takes n log n steps and not n squared.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/error.hpp"
#include "tokenizer/hash_tables.hpp"
#include "tokenizer/pre_split.hpp"

namespace macinfer::tokenizer {

// The GPT-2 table: printable bytes map to themselves, the others to code points from
// U+0100 up. Each entry is the UTF-8 encoding of the character for that byte.
const std::array<std::string, 256>& byte_to_unicode();

class BpeTokenizer {
public:
    static Result<BpeTokenizer> load(const std::filesystem::path& tokenizer_json);

    // With allow_special, the text of an added token such as "<|start|>" becomes that token,
    // as in Hugging Face's encode(). Without it, that text is tokenized as ordinary
    // characters.
    Result<std::vector<std::int32_t>> encode(std::string_view text,
                                             bool allow_special = true) const;

    // The bytes of the tokens. A string cut in the middle of a character can end in an
    // incomplete UTF-8 sequence, so stream printing must hold back incomplete bytes.
    Result<std::string> decode(std::span<const std::int32_t> ids) const;

    // Raw decoded bytes of one token, without applying a stream-level leading space strip.
    Result<std::string_view> token_bytes(std::int32_t id) const;
    // True when the decoder strips one leading space from the start of a decoded sequence
    // (Strip or Metaspace with prepend_scheme "always" or "first").
    bool strips_leading_space() const { return strip_leading_space_; }

    // The ID of a token, given in its vocabulary form: special tokens as written, byte-level
    // tokens in their byte-to-unicode form (a space is "Ġ"), SentencePiece tokens in UTF-8
    // with "▁" or "<0xXX>".
    std::optional<std::int32_t> token_id(std::string_view token) const;

    bool is_special(std::int32_t id) const;
    // The pre-split step alone, for benchmarks and tests.
    const PreSplitter& pre_splitter() const { return splitter_; }
    // One past the largest ID, including the special tokens.
    std::size_t vocab_size() const { return id_to_bytes_.size(); }

    struct ReplaceRule {
        std::string from;
        std::string to;
    };

private:
    enum class Mode { ByteLevel, SentencePiece, Tekken };
    enum class PrependScheme { Never, First, Always };

    BpeTokenizer(PreSplitter splitter, Mode mode) : splitter_(std::move(splitter)), mode_(mode) {}

public:
    // Pieces up to this many symbols merge with a scan, longer ones with a heap. Both give
    // the same tokens. The setter is for tests and benchmarks.
    static constexpr std::size_t kDefaultScanLimit = 32;
    void set_scan_limit(std::size_t symbols) { scan_limit_ = symbols; }

private:
    struct Scratch; // work buffers of one encode() call, defined in bpe.cpp

    // Encodes one pre-split piece, with no special tokens in it, and appends the IDs.
    Status encode_piece(std::string_view piece, std::vector<std::int32_t>& out,
                        Scratch& scratch) const;
    // The first position at or after `from` where an added token can start, or npos.
    std::size_t next_added_candidate(std::string_view text, std::size_t from) const;
    void merge_by_scan(std::vector<std::int32_t>& out, Scratch& scratch) const;
    void merge_by_heap(std::vector<std::int32_t>& out, Scratch& scratch) const;
    void merge_tekken_scan(std::string_view piece, std::vector<std::int32_t>& out,
                           Scratch& scratch) const;
    void merge_tekken_heap(std::string_view piece, std::vector<std::int32_t>& out,
                           Scratch& scratch) const;
    Status encode_ordinary(std::string_view text, bool at_start, std::vector<std::int32_t>& out,
                           Scratch& scratch) const;

    PreSplitter splitter_;
    Mode mode_ = Mode::ByteLevel;
    std::vector<ReplaceRule> normalizer_replaces_;
    std::string metaspace_replacement_;
    PrependScheme metaspace_prepend_ = PrependScheme::Never;
    bool strip_leading_space_ = false;
    bool byte_fallback_ = false;
    bool fuse_unk_ = false;
    std::int32_t unk_id_ = -1;
    BytesTable token_ids_;                     // raw bytes (ByteLevel) or UTF-8 token (SP) to ID
    PairTable merges_;                         // (left ID, right ID) to rank and merged ID
    std::array<std::int32_t, 256> byte_ids_{}; // ID of each single byte (or <0xXX> fallback)
    // Fast-path single-character tables for SentencePiece mode (-1 when absent from vocab).
    std::array<std::int32_t, 128> ascii_ids_{};
    std::int32_t metaspace_id_ = -1;
    std::vector<std::string> id_to_bytes_; // decoded raw bytes of each ID
    std::vector<bool> special_ids_;
    // The added tokens, which encode() cuts out of the text first. A position can start one
    // when the text there begins with added_prefix_, the start that all of them share
    // (gpt-oss: "<|"). With no shared start (DeepSeek-V4 or Tekken), any first byte of one
    // qualifies. At such a position, added_trie_ walks matching bytes in O(match_len) so the
    // longest added token wins without hashing every distinct length.
    struct AddedTrieNode {
        std::vector<std::pair<unsigned char, std::uint32_t>> edges;
        std::int32_t token_id = BytesTable::kNotFound;
    };
    void insert_added_trie(std::string_view token, std::int32_t id);

    BytesTable added_ids_; // the text of an added token to its ID
    std::vector<AddedTrieNode> added_trie_;
    std::string added_prefix_;
    std::array<bool, 256> added_first_{};
    bool ignore_merges_ = false;
    std::size_t scan_limit_ = kDefaultScanLimit;
};

} // namespace macinfer::tokenizer
