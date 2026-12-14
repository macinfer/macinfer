#include "tokenizer/stream_decoder.hpp"

#include <array>

namespace macinfer::tokenizer {
namespace {

constexpr std::string_view kReplacement = "\xEF\xBF\xBD"; // U+FFFD in UTF-8

struct LeadByte {
    int length = 0;            // bytes in the whole sequence; 0 means not a lead byte
    unsigned char low = 0x80;  // allowed range of the second byte
    unsigned char high = 0xBF; // (Unicode Standard, table 3-7)
};

// The second-byte ranges exclude overlong forms (E0 80..9F, F0 80..8F), surrogates
// (ED A0..BF) and code points above U+10FFFF (F4 90..BF).
LeadByte lead_byte(unsigned char b) {
    if (b >= 0xC2 && b <= 0xDF) {
        return {2, 0x80, 0xBF};
    }
    if (b == 0xE0) {
        return {3, 0xA0, 0xBF};
    }
    if (b == 0xED) {
        return {3, 0x80, 0x9F};
    }
    if (b >= 0xE1 && b <= 0xEF) {
        return {3, 0x80, 0xBF};
    }
    if (b == 0xF0) {
        return {4, 0x90, 0xBF};
    }
    if (b >= 0xF1 && b <= 0xF3) {
        return {4, 0x80, 0xBF};
    }
    if (b == 0xF4) {
        return {4, 0x80, 0x8F};
    }
    return {}; // 80..C1 and F5..FF never start a character
}

// Appends the valid text of bytes to out, with U+FFFD for each bad maximal subpart. If
// at_end is false, an unfinished sequence at the end is not consumed. Returns the number
// of bytes consumed.
std::size_t decode(std::string_view bytes, bool at_end, std::string& out) {
    std::size_t i = 0;
    while (i < bytes.size()) {
        const auto b0 = static_cast<unsigned char>(bytes[i]);
        if (b0 < 0x80) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        const LeadByte lead = lead_byte(b0);
        if (lead.length == 0) {
            out += kReplacement;
            ++i;
            continue;
        }
        // Check the bytes after the lead byte, one at a time.
        int k = 1;
        bool bad = false;
        for (; k < lead.length; ++k) {
            if (i + static_cast<std::size_t>(k) >= bytes.size()) {
                if (!at_end) {
                    return i; // unfinished: wait for more bytes
                }
                bad = true; // the stream ended inside the character
                break;
            }
            const auto b = static_cast<unsigned char>(bytes[i + static_cast<std::size_t>(k)]);
            const unsigned char low = k == 1 ? lead.low : 0x80;
            const unsigned char high = k == 1 ? lead.high : 0xBF;
            if (b < low || b > high) {
                bad = true;
                break;
            }
        }
        if (bad) {
            // One U+FFFD for the k valid bytes so far. The byte that failed is read again
            // as the start of the next sequence.
            out += kReplacement;
            i += static_cast<std::size_t>(k);
            continue;
        }
        out.append(bytes.substr(i, static_cast<std::size_t>(lead.length)));
        i += static_cast<std::size_t>(lead.length);
    }
    return i;
}

} // namespace

std::string Utf8Stream::push(std::string_view bytes) {
    pending_.append(bytes);
    std::string out;
    const std::size_t used = decode(pending_, /*at_end=*/false, out);
    pending_.erase(0, used);
    return out;
}

std::string Utf8Stream::finish() {
    std::string out;
    decode(pending_, /*at_end=*/true, out);
    pending_.clear();
    return out;
}

std::string to_valid_utf8(std::string_view bytes) {
    std::string out;
    decode(bytes, /*at_end=*/true, out);
    return out;
}

Result<std::string> StreamDecoder::push(std::int32_t id) {
    if (skip_special_ && tokenizer_->is_special(id)) {
        return std::string{};
    }
    auto bytes = tokenizer_->token_bytes(id);
    if (!bytes) {
        return forward_error(bytes);
    }
    std::string_view chunk = *bytes;
    if (!started_) {
        started_ = true;
        if (tokenizer_->strips_leading_space() && !chunk.empty() && chunk.front() == ' ') {
            chunk.remove_prefix(1);
        }
    }
    return stream_.push(chunk);
}

} // namespace macinfer::tokenizer
