// The pre-split step of the tokenizer (design doc: Toolchain, "Regex" row).
//
// Before BPE runs, regular expressions from tokenizer.json cut the text into pieces: a word
// with its leading space, a number of up to 3 digits, a run of punctuation, a run of
// whitespace. BPE then works inside each piece and never merges across two pieces.
//
// gpt-oss has one pattern. DeepSeek-V4 has three that run one after the other: the first cuts
// out numbers of 1 to 3 digits, the second runs of Chinese and Japanese characters, and the
// third cuts every piece that is left as gpt-oss's pattern does. Each later pattern sees one
// piece at a time, as Hugging Face's Sequence of Split steps does: a lookahead such as
// (?!\S) stops at the end of the piece, not at the end of the text.
//
// The patterns use Unicode classes such as \p{L} (any letter) and \p{N} (any digit), which
// std::regex does not support. PCRE2 runs them in UTF mode with Unicode properties, and
// compiles them to machine code with its JIT for speed.
#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"

// The PCRE2 type, declared here so that this header does not need pcre2.h.
struct pcre2_real_code_8;

namespace macinfer::tokenizer {

// How a Split step places each match relative to surrounding text, matching Hugging Face
// tokenizers.
enum class SplitBehavior {
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
};

struct SplitRule {
    std::string pattern;
    SplitBehavior behavior = SplitBehavior::Isolated;
};

class PreSplitter {
public:
    static Result<PreSplitter> create(std::string_view pattern);
    // Several patterns that run in this order. Each one cuts every piece of the one before.
    static Result<PreSplitter> create(std::span<const std::string> patterns);
    static Result<PreSplitter> create(std::span<const SplitRule> rules);
    // A splitter with no patterns that returns the input as one piece.
    static PreSplitter passthrough();

    PreSplitter(PreSplitter&& other) noexcept;
    PreSplitter& operator=(PreSplitter&& other) noexcept;
    PreSplitter(const PreSplitter&) = delete;
    PreSplitter& operator=(const PreSplitter&) = delete;
    ~PreSplitter();

    // Cuts text into consecutive pieces that cover all of it. The text must be valid UTF-8.
    Result<std::vector<std::string_view>> split(std::string_view text) const;

    // True when every pattern runs as JIT machine code. False means that some run in the
    // PCRE2 interpreter, which gives the same pieces at about a fifth of the speed.
    bool jit() const;
    std::size_t pattern_count() const { return codes_.size(); }

private:
    PreSplitter(std::vector<pcre2_real_code_8*> codes, std::vector<SplitBehavior> behaviors)
        : codes_(std::move(codes)), behaviors_(std::move(behaviors)) {}
    void free_codes();

    std::vector<pcre2_real_code_8*> codes_;
    std::vector<SplitBehavior> behaviors_;
};

} // namespace macinfer::tokenizer
