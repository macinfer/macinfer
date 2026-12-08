#include "tokenizer/bpe.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <nlohmann/json.hpp>
#include <unordered_map>

#include "core/file_io.hpp"
#include "core/trace.hpp"

namespace macinfer::tokenizer {
namespace {

std::string utf8_encode(std::uint32_t code_point) {
    std::string out;
    if (code_point < 0x80) {
        out.push_back(static_cast<char>(code_point));
    } else if (code_point < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
        out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
        out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    }
    return out;
}

std::array<std::string, 256> make_byte_to_unicode() {
    // Bytes that are printable and not a space keep their own code point. The other 68
    // bytes get U+0100, U+0101, ... in byte order. This is bytes_to_unicode() from GPT-2.
    std::array<std::string, 256> table;
    std::uint32_t next = 0x100;
    for (std::uint32_t b = 0; b < 256; ++b) {
        const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        table[b] = utf8_encode(printable ? b : next++);
    }
    return table;
}

// Reverse of the GPT-2 byte-to-unicode table: every mapped code point is below U+0144.
constexpr std::size_t kByteToUnicodeLimit = 0x144;

consteval std::array<std::int16_t, kByteToUnicodeLimit> make_codepoint_to_byte() {
    std::array<std::int16_t, kByteToUnicodeLimit> table{};
    table.fill(-1);
    std::uint32_t next = 0x100;
    for (std::uint32_t b = 0; b < 256; ++b) {
        const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        table[printable ? b : next++] = static_cast<std::int16_t>(b);
    }
    return table;
}

constexpr std::array<std::int16_t, kByteToUnicodeLimit> kCodepointToByte = make_codepoint_to_byte();

static_assert(kCodepointToByte['A'] == 'A');
static_assert(kCodepointToByte[' '] == -1);
static_assert(kCodepointToByte[0x120] == ' ');

// Turns a vocabulary entry back into raw bytes.
Result<std::string> to_raw_bytes(std::string_view token) {
    std::string bytes;
    bytes.reserve(token.size());
    std::size_t i = 0;
    while (i < token.size()) {
        const auto lead = static_cast<unsigned char>(token[i]);
        std::uint32_t code_point = kByteToUnicodeLimit;
        if (lead < 0x80U) {
            code_point = lead;
            i += 1;
        } else if ((lead & 0xE0U) == 0xC0U && i + 1 < token.size()) {
            const auto trail = static_cast<unsigned char>(token[i + 1]);
            if ((trail & 0xC0U) == 0x80U) {
                code_point = (static_cast<std::uint32_t>(lead & 0x1FU) << 6U) |
                             static_cast<std::uint32_t>(trail & 0x3FU);
                if (code_point < 0x80U) {
                    code_point = kByteToUnicodeLimit;
                }
            }
            i += 2;
        } else {
            return fail(ErrorCode::Format,
                        "vocabulary entry {} has a character outside the "
                        "byte-level table",
                        token);
        }
        if (code_point >= kByteToUnicodeLimit || kCodepointToByte[code_point] < 0) {
            return fail(ErrorCode::Format,
                        "vocabulary entry {} has a character outside the "
                        "byte-level table",
                        token);
        }
        bytes.push_back(static_cast<char>(kCodepointToByte[code_point]));
    }
    return bytes;
}

// The regex of each Split step, in order. gpt-oss has a Sequence of [Split, ByteLevel],
// DeepSeek-V4 one of [Split, Split, Split, ByteLevel]. ByteLevel must come last, with no regex
// and no added space: then it only maps bytes to the GPT-2 characters, which load() undoes.
Result<std::vector<std::string>> find_split_patterns(const nlohmann::json& pre_tokenizer) {
    std::vector<std::string> patterns;
    bool byte_level = false;
    if (pre_tokenizer.value("type", "") == "Sequence") {
        for (const auto& step : pre_tokenizer["pretokenizers"]) {
            const auto type = step.value("type", "");
            if (byte_level) {
                return fail(ErrorCode::Unsupported, "a {} step after ByteLevel", type);
            }
            if (type == "Split") {
                if (!step.contains("pattern") || !step["pattern"].contains("Regex")) {
                    return fail(ErrorCode::Unsupported, "a Split step without a regex");
                }
                if (step.value("behavior", "") != "Isolated" || step.value("invert", false)) {
                    return fail(ErrorCode::Unsupported, "Split behavior is not Isolated");
                }
                patterns.push_back(step["pattern"]["Regex"].get<std::string>());
            } else if (type == "ByteLevel") {
                if (step.value("use_regex", true)) {
                    return fail(ErrorCode::Unsupported, "ByteLevel with its own regex");
                }
                if (step.value("add_prefix_space", false)) {
                    return fail(ErrorCode::Unsupported, "ByteLevel that adds a space");
                }
                byte_level = true;
            } else {
                return fail(ErrorCode::Unsupported, "pre-tokenizer step {}", type);
            }
        }
    }
    if (patterns.empty() || !byte_level) {
        return fail(ErrorCode::Unsupported, "pre_tokenizer is not Split regexes then ByteLevel");
    }
    return patterns;
}

// No normalizer, or a Sequence of none (DeepSeek-V4): the text goes to the pre-split as it is.
bool normalizer_does_nothing(const nlohmann::json& normalizer) {
    if (normalizer.is_null()) {
        return true;
    }
    return normalizer.is_object() && normalizer.value("type", "") == "Sequence" &&
           normalizer.contains("normalizers") && normalizer["normalizers"].is_array() &&
           normalizer["normalizers"].empty();
}

} // namespace

const std::array<std::string, 256>& byte_to_unicode() {
    static const auto table = make_byte_to_unicode();
    return table;
}

Result<BpeTokenizer> BpeTokenizer::load(const std::filesystem::path& tokenizer_json) {
    auto text = read_text_file(tokenizer_json);
    if (!text) {
        return forward_error(text);
    }
    const auto root = nlohmann::json::parse(*text, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        return fail(ErrorCode::Format, "{} is not valid JSON", tokenizer_json.string());
    }
    const auto& model = root["model"];
    if (model.value("type", "") != "BPE" || !model["vocab"].is_object() ||
        !model["merges"].is_array()) {
        return fail(ErrorCode::Unsupported, "{}: the model is not a BPE model",
                    tokenizer_json.string());
    }
    if (!normalizer_does_nothing(root["normalizer"])) {
        return fail(ErrorCode::Unsupported, "{}: normalizers are not supported",
                    tokenizer_json.string());
    }

    auto patterns = find_split_patterns(root["pre_tokenizer"]);
    if (!patterns) {
        return forward_error(patterns, tokenizer_json.string());
    }
    auto splitter = PreSplitter::create(*patterns);
    if (!splitter) {
        return forward_error(splitter);
    }
    BpeTokenizer tokenizer(std::move(*splitter));
    tokenizer.ignore_merges_ = model.value("ignore_merges", false);

    // tokenizer.json writes each token in the byte-to-unicode form. That form is needed only
    // here, to read the merges. Encode works on raw bytes, so a piece of text is looked up
    // as it is, with no conversion.
    std::unordered_map<std::string, std::int32_t> vocab_form;
    vocab_form.reserve(model["vocab"].size());
    std::int32_t max_id = -1;
    for (const auto& [token, id_value] : model["vocab"].items()) {
        const auto id = id_value.get<std::int32_t>();
        vocab_form.emplace(token, id);
        max_id = std::max(max_id, id);
    }
    // DeepSeek-V4's vocabulary also lists three added tokens, such as <｜begin▁of▁sentence｜>
    // with ID 0. They are not in the byte-to-unicode form, and the added tokens below give
    // them their bytes.
    std::unordered_map<std::string, std::int32_t> added_ids;
    for (const auto& added : root["added_tokens"]) {
        const auto id = added["id"].get<std::int32_t>();
        added_ids.emplace(added["content"].get<std::string>(), id);
        max_id = std::max(max_id, id);
    }
    tokenizer.id_to_bytes_.resize(static_cast<std::size_t>(max_id) + 1);
    tokenizer.special_ids_.assign(static_cast<std::size_t>(max_id) + 1, false);
    tokenizer.token_ids_ = BytesTable(vocab_form.size());
    for (const auto& [token, id] : vocab_form) {
        if (const auto it = added_ids.find(token); it != added_ids.end() && it->second == id) {
            continue;
        }
        auto bytes = to_raw_bytes(token);
        if (!bytes) {
            return forward_error(bytes);
        }
        tokenizer.token_ids_.insert(*bytes, id);
        tokenizer.id_to_bytes_[static_cast<std::size_t>(id)] = std::move(*bytes);
    }

    // Every single byte must be in the vocabulary, or some input could not be encoded.
    for (std::size_t b = 0; b < 256; ++b) {
        const char byte = static_cast<char>(b);
        const auto id = tokenizer.token_ids_.find(std::string_view(&byte, 1));
        if (id == BytesTable::kNotFound) {
            return fail(ErrorCode::Format, "byte {} has no vocabulary entry", b);
        }
        tokenizer.byte_ids_[b] = id;
    }

    // Merges: the position in the list is the rank. Each entry is ["left", "right"] or "left
    // right".
    const auto& merges = model["merges"];
    tokenizer.merges_ = PairTable(merges.size());
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        std::string left;
        std::string right;
        if (merges[rank].is_array()) {
            left = merges[rank][0].get<std::string>();
            right = merges[rank][1].get<std::string>();
        } else {
            const auto line = merges[rank].get<std::string>();
            const auto space = line.find(' ');
            left = line.substr(0, space);
            right = line.substr(space + 1);
        }
        const auto left_it = vocab_form.find(left);
        const auto right_it = vocab_form.find(right);
        const auto result_it = vocab_form.find(left + right);
        if (left_it == vocab_form.end() || right_it == vocab_form.end() ||
            result_it == vocab_form.end()) {
            return fail(ErrorCode::Format, "merge {} uses tokens outside the vocabulary", rank);
        }
        tokenizer.merges_.insert(left_it->second, right_it->second,
                                 {static_cast<std::int32_t>(rank), result_it->second});
    }

    // Added tokens are matched in the raw text and kept whole. Only those that tokenizer.json
    // marks "special" are special: decode() with skip_special drops them, as Hugging Face's
    // skip_special_tokens does. All of gpt-oss's added tokens are special. DeepSeek-V4's
    // <think> and <｜User｜> are not, so they stay in decoded text.
    const auto& added_tokens = root["added_tokens"];
    tokenizer.added_ids_ = BytesTable(std::max<std::size_t>(added_tokens.size(), 1));
    bool first_added = true;
    for (const auto& added : added_tokens) {
        const auto content = added["content"].get<std::string>();
        const auto id = added["id"].get<std::int32_t>();
        if (content.empty()) {
            return fail(ErrorCode::Format, "added token {} has no text", id);
        }
        const auto index = static_cast<std::size_t>(id);
        tokenizer.id_to_bytes_[index] = content;
        tokenizer.special_ids_[index] = added.value("special", true);
        tokenizer.added_ids_.insert(content, id);
        tokenizer.added_lengths_.push_back(content.size());
        tokenizer.added_first_[static_cast<unsigned char>(content[0])] = true;
        if (first_added) {
            tokenizer.added_prefix_ = content;
            first_added = false;
        } else {
            const auto [mismatch, unused] = std::ranges::mismatch(tokenizer.added_prefix_, content);
            tokenizer.added_prefix_.erase(mismatch, tokenizer.added_prefix_.end());
        }
    }
    std::ranges::sort(tokenizer.added_lengths_, std::greater<>());
    const auto repeated = std::ranges::unique(tokenizer.added_lengths_);
    tokenizer.added_lengths_.erase(repeated.begin(), repeated.end());
    return tokenizer;
}

// Work buffers that all pieces of one encode() call share. clear() keeps the memory, so
// after the first few pieces a piece allocates nothing.
struct BpeTokenizer::Scratch {
    // Scan: part i of the piece, and the merge of part i with part i + 1.
    struct Part {
        std::int32_t id;
        PairTable::Merge merge;
    };
    // Heap: symbols in a linked list, so a merge only touches its two neighbors.
    struct Symbol {
        std::int32_t id; // -1 once the symbol merged into its left neighbor
        int prev;
        int next;
    };
    // A possible merge of symbol `left` with the symbol after it.
    struct Candidate {
        std::int32_t rank;
        int left;
        std::int32_t left_id;
        std::int32_t right_id;
        std::int32_t result;
        // Lower rank first; on equal ranks, the leftmost pair first.
        bool operator>(const Candidate& other) const {
            return rank != other.rank ? rank > other.rank : left > other.left;
        }
    };

    std::vector<Part> parts;
    std::vector<Symbol> symbols;
    std::vector<Candidate> heap;
};

void BpeTokenizer::encode_piece(std::string_view piece, std::vector<std::int32_t>& out,
                                Scratch& scratch) const {
    if (piece.empty()) {
        return;
    }
    if (piece.size() == 1) {
        out.push_back(byte_ids_[static_cast<unsigned char>(piece[0])]);
        return;
    }
    if (ignore_merges_) {
        if (const auto id = token_ids_.find(piece); id != BytesTable::kNotFound) {
            out.push_back(id);
            return;
        }
    }
    if (piece.size() <= scan_limit_) {
        merge_by_scan(piece, out, scratch);
    } else {
        merge_by_heap(piece, out, scratch);
    }
}

// Each round scans all pairs for the lowest rank, merges that pair, and looks up the two
// new pairs next to it. A piece of n bytes takes up to n rounds of n steps. For the short
// pieces of normal text this is the fastest method: the parts sit next to each other in
// memory, and there is no heap to keep in order. tiktoken merges the same way.
void BpeTokenizer::merge_by_scan(std::string_view piece, std::vector<std::int32_t>& out,
                                 Scratch& scratch) const {
    auto& parts = scratch.parts;
    parts.clear();
    for (const char c : piece) {
        parts.push_back({byte_ids_[static_cast<unsigned char>(c)], {}});
    }
    for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
        parts[i].merge = merges_.find(parts[i].id, parts[i + 1].id);
    }
    while (true) {
        std::size_t best = parts.size();
        std::int32_t best_rank = std::numeric_limits<std::int32_t>::max();
        for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
            const std::int32_t rank = parts[i].merge.rank;
            if (rank >= 0 && rank < best_rank) { // "<": on a tie the leftmost pair wins
                best = i;
                best_rank = rank;
            }
        }
        if (best == parts.size()) {
            break;
        }
        parts[best].id = parts[best].merge.result;
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best) + 1);
        parts[best].merge = best + 1 < parts.size()
                                ? merges_.find(parts[best].id, parts[best + 1].id)
                                : PairTable::Merge{};
        if (best > 0) {
            parts[best - 1].merge = merges_.find(parts[best - 1].id, parts[best].id);
        }
    }
    for (const auto& part : parts) {
        out.push_back(part.id);
    }
}

// The same merges as merge_by_scan, in the same order, but a min-heap finds the next pair.
// A piece of n bytes takes about n log n steps, so a 1 MiB run of one letter stays fast.
// An entry in the heap can be stale, because one of its symbols merged since it was
// pushed; it then no longer matches the symbols, and the loop skips it.
void BpeTokenizer::merge_by_heap(std::string_view piece, std::vector<std::int32_t>& out,
                                 Scratch& scratch) const {
    auto& symbols = scratch.symbols;
    auto& heap = scratch.heap;
    symbols.clear();
    heap.clear();
    const int n = static_cast<int>(piece.size());
    for (int i = 0; i < n; ++i) {
        symbols.push_back(
            {byte_ids_[static_cast<unsigned char>(piece[static_cast<std::size_t>(i)])], i - 1,
             i + 1 < n ? i + 1 : -1});
    }
    const auto at = [&](int index) -> Scratch::Symbol& {
        return symbols[static_cast<std::size_t>(index)];
    };
    const auto push_pair = [&](int left) {
        if (left < 0 || at(left).next < 0) {
            return;
        }
        const auto& a = at(left);
        const auto& b = at(a.next);
        if (const auto merge = merges_.find(a.id, b.id); merge.rank >= 0) {
            heap.push_back({merge.rank, left, a.id, b.id, merge.result});
            std::ranges::push_heap(heap, std::greater<>{});
        }
    };
    for (int i = 0; i + 1 < n; ++i) {
        push_pair(i);
    }

    while (!heap.empty()) {
        std::ranges::pop_heap(heap, std::greater<>{});
        const Scratch::Candidate top = heap.back();
        heap.pop_back();
        auto& left = at(top.left);
        if (left.id != top.left_id || left.next < 0 || at(left.next).id != top.right_id) {
            continue; // stale: a merged-away symbol has id -1, which no candidate has
        }
        auto& right = at(left.next);
        left.id = top.result;
        left.next = right.next;
        if (right.next >= 0) {
            at(right.next).prev = top.left;
        }
        right.id = -1;
        push_pair(left.prev);
        push_pair(top.left);
    }
    for (int i = 0; i >= 0; i = at(i).next) {
        out.push_back(at(i).id);
    }
}

Status BpeTokenizer::encode_ordinary(std::string_view text, std::vector<std::int32_t>& out,
                                     Scratch& scratch) const {
    auto pieces = splitter_.split(text);
    if (!pieces) {
        return forward_error(pieces);
    }
    for (const auto piece : *pieces) {
        encode_piece(piece, out, scratch);
    }
    return {};
}

Result<std::vector<std::int32_t>> BpeTokenizer::encode(std::string_view text,
                                                       bool allow_special) const {
    const trace::Interval interval(trace::Phase::Tokenize);
    std::vector<std::int32_t> ids;
    Scratch scratch;
    std::size_t start = 0; // start of text not yet encoded
    std::size_t search = 0;
    while (allow_special && !added_lengths_.empty() && search < text.size()) {
        // Find the next position where an added token can start, then the longest added
        // token that starts there.
        const std::size_t at = next_added_candidate(text, search);
        if (at == std::string_view::npos) {
            break;
        }
        std::int32_t match = BytesTable::kNotFound;
        std::size_t length = 0;
        for (const std::size_t candidate : added_lengths_) {
            if (candidate <= text.size() - at) {
                match = added_ids_.find(text.substr(at, candidate));
                if (match != BytesTable::kNotFound) {
                    length = candidate;
                    break;
                }
            }
        }
        if (match == BytesTable::kNotFound) {
            search = at + 1;
            continue;
        }
        if (auto status = encode_ordinary(text.substr(start, at - start), ids, scratch); !status) {
            return forward_error(status);
        }
        ids.push_back(match);
        start = at + length;
        search = start;
    }
    if (auto status = encode_ordinary(text.substr(start), ids, scratch); !status) {
        return forward_error(status);
    }
    return ids;
}

Result<std::string> BpeTokenizer::decode(std::span<const std::int32_t> ids) const {
    std::string text;
    for (const std::int32_t id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= id_to_bytes_.size()) {
            return fail(ErrorCode::InvalidArgument, "token ID {} is outside the vocabulary", id);
        }
        text += id_to_bytes_[static_cast<std::size_t>(id)];
    }
    return text;
}

std::size_t BpeTokenizer::next_added_candidate(std::string_view text, std::size_t from) const {
    if (!added_prefix_.empty()) {
        return text.find(added_prefix_, from);
    }
    for (std::size_t i = from; i < text.size(); ++i) {
        if (added_first_[static_cast<unsigned char>(text[i])]) {
            return i;
        }
    }
    return std::string_view::npos;
}

std::optional<std::int32_t> BpeTokenizer::token_id(std::string_view token) const {
    if (!added_lengths_.empty()) {
        if (const auto id = added_ids_.find(token); id != BytesTable::kNotFound) {
            return id;
        }
    }
    const auto bytes = to_raw_bytes(token);
    if (!bytes) {
        return std::nullopt;
    }
    if (const auto id = token_ids_.find(*bytes); id != BytesTable::kNotFound) {
        return id;
    }
    return std::nullopt;
}

bool BpeTokenizer::is_special(std::int32_t id) const {
    return id >= 0 && static_cast<std::size_t>(id) < special_ids_.size() &&
           special_ids_[static_cast<std::size_t>(id)];
}

} // namespace macinfer::tokenizer
