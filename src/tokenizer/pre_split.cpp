#define PCRE2_CODE_UNIT_WIDTH 8
#include "tokenizer/pre_split.hpp"

#include <array>
#include <memory>
#include <pcre2.h>
#include <string>

#include "core/log.hpp"

namespace macinfer::tokenizer {
namespace {

std::string pcre2_message(int code) {
    std::array<PCRE2_UCHAR, 256> buffer{};
    pcre2_get_error_message(code, buffer.data(), buffer.size());
    return reinterpret_cast<const char*>(buffer.data());
}

// Length in bytes of the UTF-8 character that starts with this byte.
std::size_t utf8_length(unsigned char lead) {
    if (lead < 0x80) {
        return 1;
    }
    if ((lead >> 5) == 0x6) {
        return 2;
    }
    if ((lead >> 4) == 0xE) {
        return 3;
    }
    return 4;
}

struct MatchDataDeleter {
    void operator()(pcre2_match_data* data) const { pcre2_match_data_free(data); }
};
using MatchData = std::unique_ptr<pcre2_match_data, MatchDataDeleter>;

bool has_jit(const pcre2_code* code) {
    std::size_t jit_bytes = 0;
    return pcre2_pattern_info(code, PCRE2_INFO_JITSIZE, &jit_bytes) == 0 && jit_bytes > 0;
}

// Cuts one text with one pattern and appends the pieces. With utf_checked, the caller already
// checked that the text is valid UTF-8 and starts and ends at whole characters, so PCRE2
// skips its own check.
Status split_with(const pcre2_code* code, SplitBehavior behavior, pcre2_match_data* match,
                  std::string_view text, bool utf_checked, std::vector<std::string_view>& pieces) {
    const auto* subject = reinterpret_cast<PCRE2_SPTR>(text.data());
    std::size_t gap_start = 0; // start of text not yet emitted
    std::size_t offset = 0;
    // The first call is pcre2_match, which checks that the whole text is valid UTF-8. Later
    // calls skip that check, which would otherwise run over the whole text on every match.
    // With the JIT they call pcre2_jit_match, which also skips the other argument checks of
    // pcre2_match: 15% faster here. It is safe because the text passed the UTF-8 check, and
    // every offset is at the start of a character.
    const bool jit_code = has_jit(code);
    bool first = !utf_checked;
    while (offset <= text.size()) {
        const int rc = first || !jit_code
                           ? pcre2_match(code, subject, text.size(), offset,
                                         first ? 0 : PCRE2_NO_UTF_CHECK, match, nullptr)
                           : pcre2_jit_match(code, subject, text.size(), offset, 0, match, nullptr);
        first = false;
        if (rc == PCRE2_ERROR_NOMATCH) {
            break;
        }
        if (rc < 0) {
            return fail(ErrorCode::InvalidArgument, "pre-split: {}", pcre2_message(rc));
        }
        const PCRE2_SIZE* positions = pcre2_get_ovector_pointer(match);
        const std::size_t start = positions[0];
        const std::size_t end = positions[1];
        if (end > start) {
            switch (behavior) {
            case SplitBehavior::Isolated:
                if (start > gap_start) {
                    pieces.push_back(text.substr(gap_start, start - gap_start));
                }
                pieces.push_back(text.substr(start, end - start));
                gap_start = end;
                break;
            case SplitBehavior::MergedWithPrevious:
                pieces.push_back(text.substr(gap_start, end - gap_start));
                gap_start = end;
                break;
            case SplitBehavior::MergedWithNext:
                if (start > gap_start) {
                    pieces.push_back(text.substr(gap_start, start - gap_start));
                }
                gap_start = start;
                break;
            }
            offset = end;
        } else {
            // An empty match makes no piece; the gap goes on. Step over one whole UTF-8
            // character, or the loop never ends.
            if (start >= text.size()) {
                break;
            }
            offset = start + utf8_length(static_cast<unsigned char>(text[start]));
        }
    }
    if (gap_start < text.size()) {
        pieces.push_back(text.substr(gap_start));
    }
    return {};
}

} // namespace

Result<PreSplitter> PreSplitter::create(std::string_view pattern) {
    const std::array<std::string, 1> one{std::string(pattern)};
    return create(one);
}

Result<PreSplitter> PreSplitter::create(std::span<const std::string> patterns) {
    if (patterns.empty()) {
        return fail(ErrorCode::InvalidArgument, "pre-split: no pattern");
    }
    std::vector<SplitRule> rules;
    rules.reserve(patterns.size());
    for (const auto& pattern : patterns) {
        rules.push_back({pattern, SplitBehavior::Isolated});
    }
    return create(rules);
}

Result<PreSplitter> PreSplitter::create(std::span<const SplitRule> rules) {
    if (rules.empty()) {
        return fail(ErrorCode::InvalidArgument, "pre-split: no pattern");
    }
    // The splitter frees the patterns that compiled so far, also when a later one fails.
    PreSplitter splitter({}, {});
    for (const auto& rule : rules) {
        int error_code = 0;
        PCRE2_SIZE error_offset = 0;
        // UTF: the pattern and the subject are UTF-8. UCP: \s, \w, \d and the POSIX classes
        // use Unicode properties, as Hugging Face's regex engine does.
        pcre2_code* code =
            pcre2_compile(reinterpret_cast<PCRE2_SPTR>(rule.pattern.data()), rule.pattern.size(),
                          PCRE2_UTF | PCRE2_UCP, &error_code, &error_offset, nullptr);
        if (code == nullptr) {
            return fail(ErrorCode::Format, "pre-split pattern, offset {}: {}", error_offset,
                        pcre2_message(error_code));
        }
        splitter.codes_.push_back(code);
        splitter.behaviors_.push_back(rule.behavior);
        // Without the JIT, pcre2_match still works, through the interpreter, about five times
        // slower. The JIT fails when PCRE2 was built without it (PCRE2_SUPPORT_JIT in
        // cmake/dependencies.cmake), or when macOS refuses memory that is both writable and
        // executable: a program signed with the hardened runtime needs the allow-jit
        // entitlement.
        if (const int rc = pcre2_jit_compile(code, PCRE2_JIT_COMPLETE); rc != 0) {
            log_warn("pre-split: no PCRE2 JIT ({}), the tokenizer runs about five times slower",
                     pcre2_message(rc));
        }
    }
    return splitter;
}

PreSplitter PreSplitter::passthrough() {
    return PreSplitter({}, {});
}

bool PreSplitter::jit() const {
    for (const auto* code : codes_) {
        if (!has_jit(code)) {
            return false;
        }
    }
    return !codes_.empty();
}

PreSplitter::PreSplitter(PreSplitter&& other) noexcept
    : codes_(std::move(other.codes_)), behaviors_(std::move(other.behaviors_)) {
    other.codes_.clear();
    other.behaviors_.clear();
}

PreSplitter& PreSplitter::operator=(PreSplitter&& other) noexcept {
    if (this != &other) {
        free_codes();
        codes_ = std::move(other.codes_);
        behaviors_ = std::move(other.behaviors_);
        other.codes_.clear();
        other.behaviors_.clear();
    }
    return *this;
}

PreSplitter::~PreSplitter() {
    free_codes();
}

void PreSplitter::free_codes() {
    for (auto* code : codes_) {
        pcre2_code_free(code);
    }
    codes_.clear();
    behaviors_.clear();
}

Result<std::vector<std::string_view>> PreSplitter::split(std::string_view text) const {
    std::vector<std::string_view> pieces;
    if (codes_.empty()) {
        if (!text.empty()) {
            pieces.push_back(text);
        }
        return pieces;
    }
    std::vector<std::string_view> next;
    for (std::size_t i = 0; i < codes_.size(); ++i) {
        // Match data holds the match positions. One per call keeps split() safe to call from
        // several threads on the same PreSplitter.
        const MatchData match(pcre2_match_data_create_from_pattern(codes_[i], nullptr));
        if (i == 0) {
            // The first pattern checks that the text is valid UTF-8. Its pieces start and end
            // at whole characters, so the later patterns skip the check.
            if (auto status =
                    split_with(codes_[i], behaviors_[i], match.get(), text, false, pieces);
                !status) {
                return forward_error(status);
            }
            continue;
        }
        next.clear();
        for (const auto piece : pieces) {
            if (auto status = split_with(codes_[i], behaviors_[i], match.get(), piece, true, next);
                !status) {
                return forward_error(status);
            }
        }
        pieces.swap(next);
    }
    return pieces;
}

} // namespace macinfer::tokenizer
