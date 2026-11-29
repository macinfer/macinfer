// Byte-level BPE tokenizer, compatible with Hugging Face tokenizer.json files (design doc:
// Repository layout, tokenizer/; milestone 2 exit test: a match on 10,000 strings).
//
// gpt-oss (o200k_harmony) and DeepSeek-V4 use this kind of tokenizer. encode() runs four steps:
//   1. Added tokens such as <|start|> or <think> are cut out of the text first. They are
//      never split.
//   2. The pre-split regex cuts the rest into pieces (see pre_split.hpp).
//   3. If the whole piece is a vocabulary entry, it is one token. tokenizer.json calls
//      this ignore_merges. Most pieces of normal text end here, after one table lookup.
//   4. Otherwise BPE starts from single bytes and repeatedly merges the adjacent pair with
//      the lowest merge rank, until no adjacent pair has a rank. Equal ranks merge left
//      first, as in Hugging Face. Every single byte is a token, so no input is ever an
//      unknown token.
//
// tokenizer.json writes each token in the GPT-2 "bytes to unicode" form, where each byte
// is one printable character (a space is "Ġ"). load() turns the vocabulary back into raw
// bytes once, so encode() looks up the bytes of the text as they are.
//
// Speed notes, with measurements in bench/README.md ("Tokenizer"):
//   - The lookup tables are flat open-addressing arrays (hash_tables.hpp), not
//     std::unordered_map.
//   - All pieces of one encode() call share one set of work buffers, so a piece allocates
//     no memory.
//   - A short piece merges with a plain scan for the lowest rank, which is fastest when a
//     piece has a few bytes. A long piece uses a heap, so that a 1 MiB run of letters
//     takes n log n steps and not n squared.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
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

    // The ID of a token, given in its vocabulary form: special tokens as written, normal
    // tokens in their byte-to-unicode form (a space is "Ġ").
    std::optional<std::int32_t> token_id(std::string_view token) const;

    bool is_special(std::int32_t id) const;
    // The pre-split step alone, for benchmarks and tests.
    const PreSplitter& pre_splitter() const { return splitter_; }
    // One past the largest ID, including the special tokens.
    std::size_t vocab_size() const { return id_to_bytes_.size(); }

private:
    BpeTokenizer(PreSplitter splitter) : splitter_(std::move(splitter)) {}

public:
    // Pieces up to this many bytes merge with a scan, longer ones with a heap. Both give the
    // same tokens. The setter is for tests and benchmarks.
    static constexpr std::size_t kDefaultScanLimit = 32;
    void set_scan_limit(std::size_t bytes) { scan_limit_ = bytes; }

private:
    struct Scratch; // work buffers of one encode() call, defined in bpe.cpp

    // Encodes one pre-split piece, with no special tokens in it, and appends the IDs.
    void encode_piece(std::string_view piece, std::vector<std::int32_t>& out,
                      Scratch& scratch) const;
    // The first position at or after `from` where an added token can start, or npos.
    std::size_t next_added_candidate(std::string_view text, std::size_t from) const;
    void merge_by_scan(std::string_view piece, std::vector<std::int32_t>& out,
                       Scratch& scratch) const;
    void merge_by_heap(std::string_view piece, std::vector<std::int32_t>& out,
                       Scratch& scratch) const;
    Status encode_ordinary(std::string_view text, std::vector<std::int32_t>& out,
                           Scratch& scratch) const;

    PreSplitter splitter_;
    BytesTable token_ids_;                     // raw bytes of a normal token to its ID
    PairTable merges_;                         // (left ID, right ID) to rank and merged ID
    std::array<std::int32_t, 256> byte_ids_{}; // ID of each single byte
    std::vector<std::string> id_to_bytes_;     // raw bytes of each ID, for decode
    std::vector<bool> special_ids_;
    // The added tokens, which encode() cuts out of the text first. A position can start one
    // when the text there begins with added_prefix_, the start that all of them share
    // (gpt-oss: "<|"). With no shared start (DeepSeek-V4), any first byte of one qualifies.
    // At such a position, the lookups go from the longest length down, so the longest added
    // token wins, as in Hugging Face.
    BytesTable added_ids_;                   // the text of an added token to its ID
    std::vector<std::size_t> added_lengths_; // the different lengths, longest first
    std::string added_prefix_;
    std::array<bool, 256> added_first_{};
    bool ignore_merges_ = false;
    std::size_t scan_limit_ = kDefaultScanLimit;
};

} // namespace macinfer::tokenizer
