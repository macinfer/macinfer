// Byte-level and SentencePiece BPE tokenizer (tokenizer/bpe.hpp, ADR-003, ADR-099).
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

// Turns a GPT-2 byte-level vocabulary entry back into raw bytes.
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

// Escapes PCRE2 metacharacters so a literal String Split pattern matches verbatim.
std::string escape_pcre2(std::string_view literal) {
    constexpr std::string_view kMeta = R"(\.^$|?*+()[]{})";
    std::string out;
    out.reserve(literal.size() + 8);
    for (const char c : literal) {
        if (kMeta.find(c) != std::string_view::npos) {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    return out;
}

// Parses a SentencePiece byte-fallback token of the form "<0xHH>" (uppercase hex).
std::optional<unsigned char> parse_byte_token(std::string_view token) {
    if (token.size() != 6 || !token.starts_with("<0x") || token[5] != '>') {
        return std::nullopt;
    }
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') {
            return c - '0';
        }
        if (c >= 'A' && c <= 'F') {
            return 10 + (c - 'A');
        }
        return -1;
    };
    const int hi = hex(token[3]);
    const int lo = hex(token[4]);
    if (hi < 0 || lo < 0) {
        return std::nullopt;
    }
    return static_cast<unsigned char>((hi << 4) | lo);
}

// Length in bytes of one UTF-8 character at pos, or 1 if the lead byte is invalid.
std::size_t utf8_char_length(std::string_view text, std::size_t pos) {
    const auto lead = static_cast<unsigned char>(text[pos]);
    std::size_t len = 1;
    if (lead < 0x80) {
        len = 1;
    } else if ((lead & 0xE0) == 0xC0) {
        len = 2;
    } else if ((lead & 0xF0) == 0xE0) {
        len = 3;
    } else if ((lead & 0xF8) == 0xF0) {
        len = 4;
    } else {
        return 1;
    }
    if (pos + len > text.size()) {
        return 1;
    }
    for (std::size_t i = 1; i < len; ++i) {
        if ((static_cast<unsigned char>(text[pos + i]) & 0xC0) != 0x80) {
            return 1;
        }
    }
    return len;
}

using ReplaceRule = BpeTokenizer::ReplaceRule;

void replace_into(std::string_view src, std::string_view from, std::string_view to,
                  std::string& dst) {
    dst.clear();
    if (to.size() > from.size()) {
        // Reserve extra headroom when 1-byte spaces expand to 3-byte "▁".
        dst.reserve(src.size() + src.size() / 2);
    } else {
        dst.reserve(src.size());
    }
    std::size_t pos = 0;
    if (from.size() == 1) {
        const char target = from[0];
        while (pos < src.size()) {
            const std::size_t hit = src.find(target, pos);
            if (hit == std::string_view::npos) {
                dst.append(src.data() + pos, src.size() - pos);
                break;
            }
            dst.append(src.data() + pos, hit - pos);
            dst.append(to.data(), to.size());
            pos = hit + 1;
        }
        return;
    }
    while (pos < src.size()) {
        const std::size_t hit = src.find(from, pos);
        if (hit == std::string_view::npos) {
            dst.append(src.data() + pos, src.size() - pos);
            break;
        }
        dst.append(src.data() + pos, hit - pos);
        dst.append(to.data(), to.size());
        pos = hit + from.size();
    }
}

void apply_replaces(std::string& text, std::span<const ReplaceRule> ops, std::string& scratch) {
    for (const auto& op : ops) {
        if (op.from.empty() || text.find(op.from) == std::string::npos) {
            continue;
        }
        replace_into(text, op.from, op.to, scratch);
        text.swap(scratch);
    }
}

void apply_replaces(std::string& text, std::span<const ReplaceRule> ops) {
    std::string scratch;
    apply_replaces(text, ops, scratch);
}

Status parse_normalizers(const nlohmann::json& normalizer, std::vector<ReplaceRule>& out) {
    if (normalizer.is_null()) {
        return {};
    }
    if (!normalizer.is_object()) {
        return fail(ErrorCode::Unsupported, "normalizer is not an object");
    }
    const auto type = normalizer.value("type", "");
    if (type == "Sequence") {
        if (!normalizer.contains("normalizers") || !normalizer["normalizers"].is_array()) {
            return fail(ErrorCode::Format, "Sequence normalizer without normalizers array");
        }
        for (const auto& step : normalizer["normalizers"]) {
            if (auto status = parse_normalizers(step, out); !status) {
                return status;
            }
        }
        return {};
    }
    if (type == "Replace") {
        if (!normalizer.contains("pattern") || !normalizer["pattern"].contains("String") ||
            !normalizer.contains("content") || !normalizer["content"].is_string()) {
            return fail(ErrorCode::Unsupported, "Replace normalizer without String pattern");
        }
        const auto from = normalizer["pattern"]["String"].get<std::string>();
        if (from.empty()) {
            return fail(ErrorCode::Format, "Replace normalizer with empty pattern");
        }
        out.push_back({from, normalizer["content"].get<std::string>()});
        return {};
    }
    return fail(ErrorCode::Unsupported, "normalizer type {}", type);
}

struct ParsedPreTokenizer {
    bool is_byte_level = false;
    std::vector<SplitRule> rules;
    std::string metaspace_replacement;
    std::string metaspace_prepend = "never";
};

Status parse_pre_tokenizer_step(const nlohmann::json& step, ParsedPreTokenizer& out) {
    if (step.is_null()) {
        return {};
    }
    if (!step.is_object()) {
        return fail(ErrorCode::Unsupported, "pre_tokenizer step is not an object");
    }
    const auto type = step.value("type", "");
    if (out.is_byte_level) {
        return fail(ErrorCode::Unsupported, "a {} step after ByteLevel", type);
    }
    if (type == "Sequence") {
        if (!step.contains("pretokenizers") || !step["pretokenizers"].is_array()) {
            return fail(ErrorCode::Format, "Sequence pre_tokenizer without pretokenizers");
        }
        for (const auto& child : step["pretokenizers"]) {
            if (auto status = parse_pre_tokenizer_step(child, out); !status) {
                return status;
            }
        }
        return {};
    }
    if (type == "ByteLevel") {
        if (step.value("use_regex", true)) {
            return fail(ErrorCode::Unsupported, "ByteLevel with its own regex");
        }
        if (step.value("add_prefix_space", false)) {
            return fail(ErrorCode::Unsupported, "ByteLevel that adds a space");
        }
        out.is_byte_level = true;
        return {};
    }
    if (type == "Split") {
        if (!step.contains("pattern") || !step["pattern"].is_object()) {
            return fail(ErrorCode::Unsupported, "a Split step without a pattern");
        }
        if (step.value("invert", false)) {
            return fail(ErrorCode::Unsupported, "Split with invert=true");
        }
        std::string pattern;
        if (step["pattern"].contains("Regex") && step["pattern"]["Regex"].is_string()) {
            pattern = step["pattern"]["Regex"].get<std::string>();
        } else if (step["pattern"].contains("String") && step["pattern"]["String"].is_string()) {
            const auto literal = step["pattern"]["String"].get<std::string>();
            if (literal.empty()) {
                return fail(ErrorCode::Format, "Split step with empty String pattern");
            }
            pattern = escape_pcre2(literal);
        } else {
            return fail(ErrorCode::Unsupported, "a Split step without Regex or String");
        }
        const auto behavior_name = step.value("behavior", "");
        SplitBehavior behavior = SplitBehavior::Isolated;
        if (behavior_name == "Isolated") {
            behavior = SplitBehavior::Isolated;
        } else if (behavior_name == "MergedWithPrevious") {
            behavior = SplitBehavior::MergedWithPrevious;
        } else if (behavior_name == "MergedWithNext") {
            behavior = SplitBehavior::MergedWithNext;
        } else {
            return fail(ErrorCode::Unsupported, "Split behavior {}", behavior_name);
        }
        out.rules.push_back({std::move(pattern), behavior});
        return {};
    }
    if (type == "Digits") {
        const bool individual = step.value("individual_digits", false);
        out.rules.push_back({individual ? R"(\p{N})" : R"(\p{N}+)", SplitBehavior::Isolated});
        return {};
    }
    if (type == "Metaspace") {
        // encode_ordinary runs Metaspace space replacement before PreSplitter, so Metaspace
        // cannot appear after an earlier Split or Digits step or be specified twice.
        if (!out.rules.empty() || !out.metaspace_replacement.empty()) {
            return fail(ErrorCode::Unsupported, "Metaspace must come before Split or Digits steps");
        }
        const std::string replacement = step.value("replacement", "\xE2\x96\x81");
        if (replacement.empty()) {
            return fail(ErrorCode::Format, "Metaspace with empty replacement");
        }
        out.metaspace_replacement = replacement;
        out.metaspace_prepend = step.value("prepend_scheme", "always");
        if (out.metaspace_prepend != "always" && out.metaspace_prepend != "first" &&
            out.metaspace_prepend != "never") {
            return fail(ErrorCode::Unsupported, "Metaspace prepend_scheme {}",
                        out.metaspace_prepend);
        }
        if (step.value("split", true)) {
            out.rules.push_back({escape_pcre2(replacement), SplitBehavior::MergedWithNext});
        }
        return {};
    }
    return fail(ErrorCode::Unsupported, "pre-tokenizer step {}", type);
}

struct ParsedDecoder {
    std::vector<ReplaceRule> replaces;
    bool strip_leading_space = false;
};

Status parse_decoder(const nlohmann::json& decoder, ParsedDecoder& out) {
    if (decoder.is_null()) {
        return {};
    }
    if (!decoder.is_object()) {
        return fail(ErrorCode::Unsupported, "decoder is not an object");
    }
    const auto type = decoder.value("type", "");
    if (type == "Sequence") {
        if (!decoder.contains("decoders") || !decoder["decoders"].is_array()) {
            return fail(ErrorCode::Format, "Sequence decoder without decoders array");
        }
        for (const auto& step : decoder["decoders"]) {
            if (auto status = parse_decoder(step, out); !status) {
                return status;
            }
        }
        return {};
    }
    if (type == "Replace") {
        if (!decoder.contains("pattern") || !decoder["pattern"].contains("String") ||
            !decoder.contains("content") || !decoder["content"].is_string()) {
            return fail(ErrorCode::Unsupported, "Replace decoder without String pattern");
        }
        out.replaces.push_back({decoder["pattern"]["String"].get<std::string>(),
                                decoder["content"].get<std::string>()});
        return {};
    }
    if (type == "Metaspace") {
        const std::string replacement = decoder.value("replacement", "\xE2\x96\x81");
        out.replaces.push_back({replacement, " "});
        const std::string prepend = decoder.value("prepend_scheme", "always");
        if (prepend == "always" || prepend == "first") {
            out.strip_leading_space = true;
        }
        return {};
    }
    if (type == "ByteFallback" || type == "Fuse" || type == "ByteLevel") {
        return {};
    }
    if (type == "Strip") {
        if (decoder.value("content", "") == " " && decoder.value("start", 0) == 1 &&
            decoder.value("stop", 0) == 0) {
            out.strip_leading_space = true;
            return {};
        }
        return fail(ErrorCode::Unsupported, "Strip decoder parameters");
    }
    return fail(ErrorCode::Unsupported, "decoder type {}", type);
}

// Decodes a standard RFC 4648 base64 string (used for Tekken token_bytes).
Result<std::string> base64_decode(std::string_view encoded) {
    auto value = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') {
            return c - 'A';
        }
        if (c >= 'a' && c <= 'z') {
            return 26 + (c - 'a');
        }
        if (c >= '0' && c <= '9') {
            return 52 + (c - '0');
        }
        if (c == '+') {
            return 62;
        }
        if (c == '/') {
            return 63;
        }
        return -1;
    };
    if (encoded.size() % 4 != 0) {
        return fail(ErrorCode::Format, "base64 string length {} is not a multiple of 4",
                    encoded.size());
    }
    std::string out;
    out.reserve((encoded.size() / 4) * 3);
    for (std::size_t i = 0; i < encoded.size(); i += 4) {
        const auto c0 = static_cast<unsigned char>(encoded[i]);
        const auto c1 = static_cast<unsigned char>(encoded[i + 1]);
        const auto c2 = static_cast<unsigned char>(encoded[i + 2]);
        const auto c3 = static_cast<unsigned char>(encoded[i + 3]);
        const int v0 = value(c0);
        const int v1 = value(c1);
        if (v0 < 0 || v1 < 0) {
            return fail(ErrorCode::Format, "invalid base64 character");
        }
        out.push_back(static_cast<char>((v0 << 2) | (v1 >> 4)));
        if (c2 == '=') {
            if (c3 != '=' || i + 4 != encoded.size()) {
                return fail(ErrorCode::Format, "invalid base64 padding");
            }
            break;
        }
        const int v2 = value(c2);
        if (v2 < 0) {
            return fail(ErrorCode::Format, "invalid base64 character");
        }
        out.push_back(static_cast<char>(((v1 & 0x0F) << 4) | (v2 >> 2)));
        if (c3 == '=') {
            if (i + 4 != encoded.size()) {
                return fail(ErrorCode::Format, "invalid base64 padding");
            }
            break;
        }
        const int v3 = value(c3);
        if (v3 < 0) {
            return fail(ErrorCode::Format, "invalid base64 character");
        }
        out.push_back(static_cast<char>(((v2 & 0x03) << 6) | v3));
    }
    return out;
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
    if (root.contains("config") && root["config"].is_object() && root.contains("vocab") &&
        root["vocab"].is_array()) {
        const auto& cfg = root["config"];
        if (!cfg.contains("pattern") || !cfg["pattern"].is_string()) {
            return fail(ErrorCode::Format, "{}: tekken config missing pattern",
                        tokenizer_json.string());
        }
        auto splitter = PreSplitter::create(cfg["pattern"].get<std::string>());
        if (!splitter) {
            return forward_error(splitter, tokenizer_json.string());
        }
        const auto& vocab = root["vocab"];
        constexpr std::int64_t kMaxVocab = std::numeric_limits<std::int32_t>::max();
        auto read_cfg_int = [&](const char* key, std::int64_t fallback) -> Result<std::int64_t> {
            if (!cfg.contains(key)) {
                return fallback;
            }
            const auto& field = cfg[key];
            if (!field.is_number_integer()) {
                return fail(ErrorCode::Format, "{}: tekken {} must be an integer",
                            tokenizer_json.string(), key);
            }
            if (field.is_number_unsigned()) {
                const auto uval = field.get<std::uint64_t>();
                if (uval > static_cast<std::uint64_t>(kMaxVocab)) {
                    return fail(ErrorCode::Format, "{}: tekken {} exceeds 32-bit range",
                                tokenizer_json.string(), key);
                }
                return static_cast<std::int64_t>(uval);
            }
            return field.get<std::int64_t>();
        };

        auto num_special_r = read_cfg_int("default_num_special_tokens", 0);
        if (!num_special_r) {
            return std::unexpected(num_special_r.error());
        }
        const std::int64_t num_special_i64 = *num_special_r;
        if (num_special_i64 < 0 || num_special_i64 > kMaxVocab - 256) {
            return fail(ErrorCode::Format, "{}: invalid tekken num_special_tokens {}",
                        tokenizer_json.string(), num_special_i64);
        }
        if (vocab.size() > static_cast<std::size_t>(kMaxVocab)) {
            return fail(ErrorCode::Format, "{}: tekken vocab size {} exceeds 32-bit range",
                        tokenizer_json.string(), vocab.size());
        }
        const std::int64_t default_total =
            static_cast<std::int64_t>(vocab.size()) + num_special_i64;
        auto total_vocab_r = read_cfg_int("default_vocab_size", default_total);
        if (!total_vocab_r) {
            return std::unexpected(total_vocab_r.error());
        }
        const std::int64_t total_vocab_i64 = *total_vocab_r;
        if (total_vocab_i64 < num_special_i64 + 256 || total_vocab_i64 > kMaxVocab) {
            return fail(ErrorCode::Format,
                        "{}: invalid tekken vocab_size {} / num_special_tokens {}",
                        tokenizer_json.string(), total_vocab_i64, num_special_i64);
        }
        const auto num_special = static_cast<int>(num_special_i64);
        const auto total_vocab = static_cast<int>(total_vocab_i64);
        const std::size_t inner_size = static_cast<std::size_t>(total_vocab_i64 - num_special_i64);
        if (inner_size > vocab.size()) {
            return fail(ErrorCode::Format, "{}: tekken vocab has {} entries, need at least {}",
                        tokenizer_json.string(), vocab.size(), inner_size);
        }

        BpeTokenizer tokenizer(std::move(*splitter), Mode::Tekken);
        tokenizer.id_to_bytes_.resize(static_cast<std::size_t>(total_vocab));
        tokenizer.special_ids_.assign(static_cast<std::size_t>(total_vocab), false);
        tokenizer.byte_ids_.fill(-1);
        tokenizer.ascii_ids_.fill(-1);
        tokenizer.token_ids_ = BytesTable(inner_size);

        // Special tokens occupy IDs 0 .. num_special - 1, filled with <SPECIAL_i> if omitted.
        std::vector<std::string> special_names(static_cast<std::size_t>(num_special));
        if (root.contains("special_tokens") && root["special_tokens"].is_array()) {
            for (const auto& entry : root["special_tokens"]) {
                if (!entry.is_object() || !entry.contains("rank") || !entry.contains("token_str") ||
                    !entry["rank"].is_number_integer() || !entry["token_str"].is_string()) {
                    return fail(ErrorCode::Format, "{}: malformed tekken special_tokens entry",
                                tokenizer_json.string());
                }
                const int rank = entry["rank"].get<int>();
                if (rank < 0 || rank >= num_special) {
                    return fail(ErrorCode::Format, "{}: special token rank {} out of range",
                                tokenizer_json.string(), rank);
                }
                special_names[static_cast<std::size_t>(rank)] =
                    entry["token_str"].get<std::string>();
            }
        }
        tokenizer.added_ids_ =
            BytesTable(std::max<std::size_t>(static_cast<std::size_t>(num_special), 1));
        bool first_added = true;
        for (int i = 0; i < num_special; ++i) {
            auto& name = special_names[static_cast<std::size_t>(i)];
            if (name.empty()) {
                name = "<SPECIAL_" + std::to_string(i) + ">";
            }
            const auto idx = static_cast<std::size_t>(i);
            tokenizer.id_to_bytes_[idx] = name;
            tokenizer.special_ids_[idx] = true;
            tokenizer.added_ids_.insert(name, static_cast<std::int32_t>(i));
            tokenizer.added_lengths_.push_back(name.size());
            tokenizer.added_first_[static_cast<unsigned char>(name[0])] = true;
            if (first_added) {
                tokenizer.added_prefix_ = name;
                first_added = false;
            } else {
                const auto [mismatch, unused] =
                    std::ranges::mismatch(tokenizer.added_prefix_, name);
                tokenizer.added_prefix_.erase(mismatch, tokenizer.added_prefix_.end());
            }
        }
        std::ranges::sort(tokenizer.added_lengths_, std::greater<>());
        const auto repeated = std::ranges::unique(tokenizer.added_lengths_);
        tokenizer.added_lengths_.erase(repeated.begin(), repeated.end());

        // Regular tokens occupy IDs num_special .. total_vocab - 1.
        for (std::size_t i = 0; i < inner_size; ++i) {
            const auto& entry = vocab[i];
            if (!entry.is_object() || !entry.contains("rank") || !entry.contains("token_bytes") ||
                !entry["rank"].is_number_integer() || !entry["token_bytes"].is_string()) {
                return fail(ErrorCode::Format, "{}: malformed tekken vocab entry {}",
                            tokenizer_json.string(), i);
            }
            if (entry["rank"].get<std::size_t>() != i) {
                return fail(ErrorCode::Format, "{}: tekken vocab rank mismatch at {}",
                            tokenizer_json.string(), i);
            }
            auto raw = base64_decode(entry["token_bytes"].get<std::string>());
            if (!raw) {
                return forward_error(raw, tokenizer_json.string());
            }
            const std::int32_t id = static_cast<std::int32_t>(i) + num_special;
            if (i < 256) {
                if (raw->size() != 1 || static_cast<unsigned char>((*raw)[0]) != i) {
                    return fail(ErrorCode::Format,
                                "{}: tekken byte token {} does not match its byte value",
                                tokenizer_json.string(), i);
                }
                tokenizer.byte_ids_[i] = id;
            }
            tokenizer.token_ids_.insert(*raw, id);
            tokenizer.id_to_bytes_[static_cast<std::size_t>(id)] = std::move(*raw);
        }
        return tokenizer;
    }
    const auto& model = root["model"];
    if (model.value("type", "") != "BPE" || !model["vocab"].is_object() ||
        !model["merges"].is_array()) {
        return fail(ErrorCode::Unsupported, "{}: the model is not a BPE model",
                    tokenizer_json.string());
    }

    std::vector<ReplaceRule> normalizer_ops;
    if (root.contains("normalizer")) {
        if (auto status = parse_normalizers(root["normalizer"], normalizer_ops); !status) {
            return forward_error(status, tokenizer_json.string());
        }
    }

    ParsedPreTokenizer pre;
    if (root.contains("pre_tokenizer")) {
        if (auto status = parse_pre_tokenizer_step(root["pre_tokenizer"], pre); !status) {
            return forward_error(status, tokenizer_json.string());
        }
    }
    if (pre.is_byte_level) {
        if (!normalizer_ops.empty()) {
            return fail(ErrorCode::Unsupported, "{}: normalizers are not supported with ByteLevel",
                        tokenizer_json.string());
        }
        if (pre.rules.empty()) {
            return fail(ErrorCode::Unsupported,
                        "{}: ByteLevel pre_tokenizer needs Split regexes before it",
                        tokenizer_json.string());
        }
        for (const auto& rule : pre.rules) {
            if (rule.behavior != SplitBehavior::Isolated) {
                return fail(ErrorCode::Unsupported, "{}: Split behavior is not Isolated",
                            tokenizer_json.string());
            }
        }
    }

    PreSplitter splitter = PreSplitter::passthrough();
    if (!pre.rules.empty()) {
        auto created = PreSplitter::create(pre.rules);
        if (!created) {
            return forward_error(created);
        }
        splitter = std::move(*created);
    }

    const Mode mode = pre.is_byte_level ? Mode::ByteLevel : Mode::SentencePiece;
    BpeTokenizer tokenizer(std::move(splitter), mode);
    tokenizer.ignore_merges_ = model.value("ignore_merges", false);
    tokenizer.byte_fallback_ = model.value("byte_fallback", false);
    tokenizer.fuse_unk_ = model.value("fuse_unk", false);
    tokenizer.normalizer_replaces_ = std::move(normalizer_ops);
    if (!pre.metaspace_replacement.empty()) {
        tokenizer.metaspace_replacement_ = pre.metaspace_replacement;
        if (pre.metaspace_prepend == "always") {
            tokenizer.metaspace_prepend_ = PrependScheme::Always;
        } else if (pre.metaspace_prepend == "first") {
            tokenizer.metaspace_prepend_ = PrependScheme::First;
        }
    }

    ParsedDecoder decoder;
    if (mode == Mode::SentencePiece && root.contains("decoder")) {
        if (auto status = parse_decoder(root["decoder"], decoder); !status) {
            return forward_error(status, tokenizer_json.string());
        }
        tokenizer.strip_leading_space_ = decoder.strip_leading_space;
    }

    std::unordered_map<std::string, std::int32_t> vocab_form;
    vocab_form.reserve(model["vocab"].size());
    std::int32_t max_id = -1;
    for (const auto& [token, id_value] : model["vocab"].items()) {
        const auto id = id_value.get<std::int32_t>();
        if (id < 0) {
            return fail(ErrorCode::Format, "vocabulary token {} has negative ID {}", token, id);
        }
        vocab_form.emplace(token, id);
        max_id = std::max(max_id, id);
    }
    if (model.contains("unk_token") && model["unk_token"].is_string()) {
        const auto unk_it = vocab_form.find(model["unk_token"].get<std::string>());
        if (unk_it != vocab_form.end()) {
            tokenizer.unk_id_ = unk_it->second;
        }
    }

    std::unordered_map<std::string, std::int32_t> added_ids;
    const bool has_added = root.contains("added_tokens") && root["added_tokens"].is_array();
    if (has_added) {
        for (const auto& added : root["added_tokens"]) {
            const auto id = added["id"].get<std::int32_t>();
            if (id < 0) {
                return fail(ErrorCode::Format, "added token has negative ID {}", id);
            }
            added_ids.emplace(added["content"].get<std::string>(), id);
            max_id = std::max(max_id, id);
        }
    }

    tokenizer.id_to_bytes_.resize(static_cast<std::size_t>(max_id) + 1);
    tokenizer.special_ids_.assign(static_cast<std::size_t>(max_id) + 1, false);
    tokenizer.token_ids_ = BytesTable(std::max<std::size_t>(vocab_form.size(), 1));

    if (mode == Mode::ByteLevel) {
        // tokenizer.json writes each token in the byte-to-unicode form. That form is needed
        // only here, to read the merges. Encode works on raw bytes, so a piece of text is
        // looked up as it is, with no conversion.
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
    } else {
        // SentencePiece BPE: vocabulary tokens are UTF-8 strings (with "▁" for spaces). Byte
        // fallback tokens "<0x00>" through "<0xFF>" decode to single raw bytes.
        tokenizer.ascii_ids_.fill(-1);
        std::array<bool, 256> seen_byte{};
        for (const auto& [token, id] : vocab_form) {
            if (const auto it = added_ids.find(token); it != added_ids.end() && it->second == id) {
                continue;
            }
            if (tokenizer.byte_fallback_) {
                if (const auto byte = parse_byte_token(token)) {
                    tokenizer.byte_ids_[*byte] = id;
                    seen_byte[*byte] = true;
                    tokenizer.id_to_bytes_[static_cast<std::size_t>(id)] =
                        std::string(1, static_cast<char>(*byte));
                    continue;
                }
            }
            tokenizer.token_ids_.insert(token, id);
            if (token.size() == 1 && static_cast<unsigned char>(token[0]) < 128) {
                tokenizer.ascii_ids_[static_cast<unsigned char>(token[0])] = id;
            } else if (token == "\xE2\x96\x81") {
                tokenizer.metaspace_id_ = id;
            }
            std::string decoded = token;
            apply_replaces(decoded, decoder.replaces);
            tokenizer.id_to_bytes_[static_cast<std::size_t>(id)] = std::move(decoded);
        }
        if (tokenizer.byte_fallback_) {
            for (std::size_t b = 0; b < 256; ++b) {
                if (!seen_byte[b]) {
                    return fail(ErrorCode::Format,
                                "byte_fallback is enabled but <0x{:02X}> is missing", b);
                }
            }
        }
    }

    // Merges: the position in the list is the rank. Each entry is ["left", "right"] or "left
    // right".
    const auto& merges = model["merges"];
    tokenizer.merges_ = PairTable(std::max<std::size_t>(merges.size(), 1));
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
    // skip_special_tokens does.
    const std::size_t added_count = has_added ? root["added_tokens"].size() : 0;
    tokenizer.added_ids_ = BytesTable(std::max<std::size_t>(added_count, 1));
    bool first_added = true;
    if (has_added) {
        for (const auto& added : root["added_tokens"]) {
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
                const auto [mismatch, unused] =
                    std::ranges::mismatch(tokenizer.added_prefix_, content);
                tokenizer.added_prefix_.erase(mismatch, tokenizer.added_prefix_.end());
            }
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

    // Tekken (tiktoken-style) merge work buffers.
    struct TekkenPart {
        std::size_t pos;
        std::int32_t rank;
    };
    struct TekkenNode {
        std::size_t pos;
        std::size_t end;
        int prev;
        int next;
        bool alive;
    };
    struct TekkenCand {
        std::int32_t rank;
        int left;
        std::size_t left_end;
        std::size_t right_end;
        bool operator>(const TekkenCand& other) const {
            return rank != other.rank ? rank > other.rank : left > other.left;
        }
    };

    std::string normalized;
    std::string replace_tmp;
    std::vector<std::int32_t> initial;
    std::vector<Part> parts;
    std::vector<Symbol> symbols;
    std::vector<Candidate> heap;
    std::vector<TekkenPart> tekken_parts;
    std::vector<TekkenNode> tekken_nodes;
    std::vector<TekkenCand> tekken_heap;
};

Status BpeTokenizer::encode_piece(std::string_view piece, std::vector<std::int32_t>& out,
                                  Scratch& scratch) const {
    if (piece.empty()) {
        return {};
    }
    if (mode_ == Mode::Tekken) {
        if (piece.size() == 1) {
            out.push_back(byte_ids_[static_cast<unsigned char>(piece[0])]);
            return {};
        }
        if (const auto id = token_ids_.find(piece); id != BytesTable::kNotFound) {
            out.push_back(id);
            return {};
        }
        if (piece.size() <= scan_limit_) {
            merge_tekken_scan(piece, out, scratch);
        } else {
            merge_tekken_heap(piece, out, scratch);
        }
        return {};
    }
    if (mode_ == Mode::ByteLevel) {
        // Single-byte check runs before ignore_merges_ to avoid a hash lookup on punctuation
        // and whitespace pieces.
        if (piece.size() == 1) {
            out.push_back(byte_ids_[static_cast<unsigned char>(piece[0])]);
            return {};
        }
        if (ignore_merges_) {
            if (const auto id = token_ids_.find(piece); id != BytesTable::kNotFound) {
                out.push_back(id);
                return {};
            }
        }
        if (piece.size() <= scan_limit_) {
            auto& parts = scratch.parts;
            parts.clear();
            for (const char c : piece) {
                parts.push_back({byte_ids_[static_cast<unsigned char>(c)], {}});
            }
            merge_by_scan(out, scratch);
        } else {
            auto& symbols = scratch.symbols;
            symbols.clear();
            const int n = static_cast<int>(piece.size());
            for (int i = 0; i < n; ++i) {
                symbols.push_back(
                    {byte_ids_[static_cast<unsigned char>(piece[static_cast<std::size_t>(i)])],
                     i - 1, i + 1 < n ? i + 1 : -1});
            }
            merge_by_heap(out, scratch);
        }
        return {};
    }

    if (ignore_merges_) {
        if (const auto id = token_ids_.find(piece); id != BytesTable::kNotFound) {
            out.push_back(id);
            return {};
        }
    }
    auto& initial = scratch.initial;
    initial.clear();
    std::size_t pos = 0;
    while (pos < piece.size()) {
        const auto lead = static_cast<unsigned char>(piece[pos]);
        if (lead < 0x80) {
            const std::int32_t id = ascii_ids_[lead];
            if (id >= 0) {
                initial.push_back(id);
            } else if (byte_fallback_) {
                initial.push_back(byte_ids_[lead]);
            } else if (unk_id_ >= 0) {
                if (!fuse_unk_ || initial.empty() || initial.back() != unk_id_) {
                    initial.push_back(unk_id_);
                }
            } else {
                return fail(ErrorCode::Format, "character not in vocabulary and no byte_fallback");
            }
            ++pos;
            continue;
        }
        if (metaspace_id_ >= 0 && pos + 3 <= piece.size() && lead == 0xE2 &&
            static_cast<unsigned char>(piece[pos + 1]) == 0x96 &&
            static_cast<unsigned char>(piece[pos + 2]) == 0x81) {
            initial.push_back(metaspace_id_);
            pos += 3;
            continue;
        }
        const std::size_t len = utf8_char_length(piece, pos);
        const std::string_view ch = piece.substr(pos, len);
        if (const auto id = token_ids_.find(ch); id != BytesTable::kNotFound) {
            initial.push_back(id);
        } else if (byte_fallback_) {
            for (std::size_t i = 0; i < len; ++i) {
                initial.push_back(byte_ids_[static_cast<unsigned char>(ch[i])]);
            }
        } else if (unk_id_ >= 0) {
            if (!fuse_unk_ || initial.empty() || initial.back() != unk_id_) {
                initial.push_back(unk_id_);
            }
        } else {
            return fail(ErrorCode::Format, "character not in vocabulary and no byte_fallback");
        }
        pos += len;
    }
    if (initial.size() <= 1) {
        if (!initial.empty()) {
            out.push_back(initial[0]);
        }
        return {};
    }
    if (initial.size() <= scan_limit_) {
        auto& parts = scratch.parts;
        parts.clear();
        for (const std::int32_t id : initial) {
            parts.push_back({id, {}});
        }
        merge_by_scan(out, scratch);
    } else {
        auto& symbols = scratch.symbols;
        symbols.clear();
        const int n = static_cast<int>(initial.size());
        for (int i = 0; i < n; ++i) {
            symbols.push_back(
                {initial[static_cast<std::size_t>(i)], i - 1, i + 1 < n ? i + 1 : -1});
        }
        merge_by_heap(out, scratch);
    }
    return {};
}

// Each round scans all pairs for the lowest rank, merges that pair, and looks up the two
// new pairs next to it. A piece of n symbols takes up to n rounds of n steps. For the short
// pieces of normal text this is the fastest method: the parts sit next to each other in
// memory, and there is no heap to keep in order. tiktoken merges the same way.
void BpeTokenizer::merge_by_scan(std::vector<std::int32_t>& out, Scratch& scratch) const {
    auto& parts = scratch.parts;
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
// A piece of n symbols takes about n log n steps, so a 1 MiB run of one letter stays fast.
// An entry in the heap can be stale, because one of its symbols merged since it was
// pushed; it then no longer matches the symbols, and the loop skips it.
void BpeTokenizer::merge_by_heap(std::vector<std::int32_t>& out, Scratch& scratch) const {
    auto& symbols = scratch.symbols;
    auto& heap = scratch.heap;
    heap.clear();
    const int n = static_cast<int>(symbols.size());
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

void BpeTokenizer::merge_tekken_scan(std::string_view piece, std::vector<std::int32_t>& out,
                                     Scratch& scratch) const {
    constexpr std::int32_t kNoRank = std::numeric_limits<std::int32_t>::max();
    auto& parts = scratch.tekken_parts;
    parts.clear();
    const std::size_t n = piece.size();
    parts.reserve(n + 1);
    const auto rank_of = [&](std::size_t a, std::size_t b) -> std::int32_t {
        const auto id = token_ids_.find(piece.substr(parts[a].pos, parts[b].pos - parts[a].pos));
        return id != BytesTable::kNotFound ? id : kNoRank;
    };
    for (std::size_t i = 0; i <= n; ++i) {
        parts.push_back({i, kNoRank});
    }
    for (std::size_t i = 0; i + 2 < parts.size(); ++i) {
        parts[i].rank = rank_of(i, i + 2);
    }
    while (parts.size() > 2) {
        std::size_t best = parts.size();
        std::int32_t best_rank = kNoRank;
        for (std::size_t i = 0; i + 2 < parts.size(); ++i) {
            if (parts[i].rank < best_rank) {
                best = i;
                best_rank = parts[i].rank;
            }
        }
        if (best == parts.size()) {
            break;
        }
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best) + 1);
        parts[best].rank = best + 2 < parts.size() ? rank_of(best, best + 2) : kNoRank;
        if (best > 0) {
            parts[best - 1].rank = rank_of(best - 1, best + 1);
        }
    }
    for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
        const std::string_view span = piece.substr(parts[i].pos, parts[i + 1].pos - parts[i].pos);
        out.push_back(token_ids_.find(span));
    }
}

void BpeTokenizer::merge_tekken_heap(std::string_view piece, std::vector<std::int32_t>& out,
                                     Scratch& scratch) const {
    auto& nodes = scratch.tekken_nodes;
    auto& heap = scratch.tekken_heap;
    nodes.clear();
    heap.clear();
    const int n = static_cast<int>(piece.size());
    nodes.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const auto pos = static_cast<std::size_t>(i);
        nodes.push_back({pos, pos + 1, i - 1, i + 1 < n ? i + 1 : -1, true});
    }
    const auto at = [&](int idx) -> Scratch::TekkenNode& {
        return nodes[static_cast<std::size_t>(idx)];
    };
    const auto push_pair = [&](int left) {
        if (left < 0 || !at(left).alive || at(left).next < 0) {
            return;
        }
        const auto& a = at(left);
        const auto& b = at(a.next);
        const auto id = token_ids_.find(piece.substr(a.pos, b.end - a.pos));
        if (id != BytesTable::kNotFound) {
            heap.push_back({id, left, a.end, b.end});
            std::ranges::push_heap(heap, std::greater<>{});
        }
    };
    for (int i = 0; i + 1 < n; ++i) {
        push_pair(i);
    }
    while (!heap.empty()) {
        std::ranges::pop_heap(heap, std::greater<>{});
        const Scratch::TekkenCand top = heap.back();
        heap.pop_back();
        auto& left = at(top.left);
        if (!left.alive || left.end != top.left_end || left.next < 0 ||
            at(left.next).end != top.right_end) {
            continue;
        }
        auto& right = at(left.next);
        left.end = right.end;
        left.next = right.next;
        if (right.next >= 0) {
            at(right.next).prev = top.left;
        }
        right.alive = false;
        push_pair(left.prev);
        push_pair(top.left);
    }
    for (int i = 0; i >= 0; i = at(i).next) {
        const auto& node = at(i);
        out.push_back(token_ids_.find(piece.substr(node.pos, node.end - node.pos)));
    }
}

Status BpeTokenizer::encode_ordinary(std::string_view text, bool at_start,
                                     std::vector<std::int32_t>& out, Scratch& scratch) const {
    if (text.empty()) {
        return {};
    }
    std::string_view input = text;
    if (!normalizer_replaces_.empty() || !metaspace_replacement_.empty()) {
        if (normalizer_replaces_.size() == 1 && metaspace_replacement_.empty()) {
            // Fast path for Gemma's single Replace(" ", "▁") normalizer: one pass straight
            // into scratch.normalized, or zero copy when no space occurs.
            const auto& op = normalizer_replaces_[0];
            if (!op.from.empty() && text.find(op.from) != std::string_view::npos) {
                replace_into(text, op.from, op.to, scratch.normalized);
                input = scratch.normalized;
            }
        } else {
            scratch.normalized.assign(text);
            if (!normalizer_replaces_.empty()) {
                apply_replaces(scratch.normalized, normalizer_replaces_, scratch.replace_tmp);
            }
            if (!metaspace_replacement_.empty()) {
                const std::array<ReplaceRule, 1> space_op{{{" ", metaspace_replacement_}}};
                apply_replaces(scratch.normalized, space_op, scratch.replace_tmp);
                const bool prepend = metaspace_prepend_ == PrependScheme::Always ||
                                     (metaspace_prepend_ == PrependScheme::First && at_start);
                if (prepend && !scratch.normalized.starts_with(metaspace_replacement_)) {
                    scratch.normalized.insert(0, metaspace_replacement_);
                }
            }
            input = scratch.normalized;
        }
    }
    if (splitter_.pattern_count() == 0) {
        return encode_piece(input, out, scratch);
    }
    auto pieces = splitter_.split(input);
    if (!pieces) {
        return forward_error(pieces);
    }
    for (const auto piece : *pieces) {
        if (auto status = encode_piece(piece, out, scratch); !status) {
            return status;
        }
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
        if (auto status = encode_ordinary(text.substr(start, at - start), start == 0, ids, scratch);
            !status) {
            return forward_error(status);
        }
        ids.push_back(match);
        start = at + length;
        search = start;
    }
    if (auto status = encode_ordinary(text.substr(start), start == 0, ids, scratch); !status) {
        return forward_error(status);
    }
    return ids;
}

Result<std::string_view> BpeTokenizer::token_bytes(std::int32_t id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_bytes_.size()) {
        return fail(ErrorCode::InvalidArgument, "token ID {} is outside the vocabulary", id);
    }
    return id_to_bytes_[static_cast<std::size_t>(id)];
}

Result<std::string> BpeTokenizer::decode(std::span<const std::int32_t> ids) const {
    std::size_t total = 0;
    for (const std::int32_t id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= id_to_bytes_.size()) {
            return fail(ErrorCode::InvalidArgument, "token ID {} is outside the vocabulary", id);
        }
        total += id_to_bytes_[static_cast<std::size_t>(id)].size();
    }
    std::string text;
    text.reserve(total);
    for (const std::int32_t id : ids) {
        text += id_to_bytes_[static_cast<std::size_t>(id)];
    }
    if (strip_leading_space_ && !text.empty() && text.front() == ' ') {
        text.erase(0, 1);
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
    if (mode_ == Mode::Tekken) {
        if (const auto id = token_ids_.find(token); id != BytesTable::kNotFound) {
            return id;
        }
        return std::nullopt;
    }
    if (mode_ == Mode::SentencePiece) {
        if (byte_fallback_) {
            if (const auto byte = parse_byte_token(token)) {
                return byte_ids_[*byte];
            }
        }
        if (const auto id = token_ids_.find(token); id != BytesTable::kNotFound) {
            return id;
        }
        return std::nullopt;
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
