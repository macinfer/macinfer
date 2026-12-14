// The chat format of Gemma 4 (design doc: Repository layout, tokenizer/; ADR-099).
//
// Matches models/gemma-4-26b-a4b-it/chat_template.jinja:
//   <bos>
//   <|turn>system\n[<|think|>\n][system text][<|tool>...<tool|>]<turn|>\n
//   <|turn>user\nHello<turn|>\n
//   <|turn>model\n[<|channel>thought\n<channel|>]
//
// Safe tokens: render_gemma4_pieces() marks special tokens written by the template, and
// encode_gemma4_prompt() encodes client text with allow_special=false so pasted text that
// contains "<|turn>" or "<turn|>" stays ordinary tokens.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"

namespace macinfer::tokenizer {

inline constexpr std::string_view kGemma4Bos = "<bos>";
inline constexpr std::string_view kGemma4Eos = "<eos>";
inline constexpr std::string_view kGemma4StartTurn = "<|turn>";
inline constexpr std::string_view kGemma4EndTurn = "<turn|>";
inline constexpr std::string_view kGemma4StartChannel = "<|channel>";
inline constexpr std::string_view kGemma4EndChannel = "<channel|>";
inline constexpr std::string_view kGemma4Think = "<|think|>";
inline constexpr std::string_view kGemma4StartTool = "<|tool>";
inline constexpr std::string_view kGemma4EndTool = "<tool|>";
inline constexpr std::string_view kGemma4StartToolCall = "<|tool_call>";
inline constexpr std::string_view kGemma4EndToolCall = "<tool_call|>";
inline constexpr std::string_view kGemma4StartToolResponse = "<|tool_response>";
inline constexpr std::string_view kGemma4EndToolResponse = "<tool_response|>";
inline constexpr std::string_view kGemma4Escape = "<|\"|>";

struct Gemma4ChatOptions {
    bool enable_thinking = false;
    bool preserve_thinking = false;
    bool add_generation_prompt = true;
    // OpenAI-style tool specs: {"type": "function", "function": {"name", "description",
    // "parameters": ...}}.
    std::vector<std::string> tools{};
};

struct Gemma4Piece {
    std::string text;
    bool special = false;
    // Already-encoded token IDs (used when splicing remembered assistant turns).
    std::vector<std::int32_t> ids{};
};

struct Gemma4Rendered {
    std::vector<Gemma4Piece> pieces;
    // Piece index right after the system turn (system text, thinking tag, and tools).
    std::size_t base_piece = 0;
    // Piece index right before any non-persisted generation-prompt suffix (such as
    // <|channel>thought\n<channel|> when thinking is disabled), or pieces.size() if none.
    std::size_t reusable_piece = 0;
    // For each input message, the [first, last) piece range of an assistant turn body that
    // can be spliced with remembered model tokens; {0, 0} when not spliceable.
    std::vector<std::pair<std::size_t, std::size_t>> bodies;
    // True when the generation prompt ended inside <|channel>thought\n (after a tool response
    // with thinking enabled).
    bool starts_in_thinking = false;
};

// Formats one OpenAI/Anthropic function JSON object into a Gemma 4 <|tool>...<tool|> spec,
// or std::nullopt when the JSON is invalid or has no name.
std::optional<std::string> gemma4_tool_spec(std::string_view function);

// Renders messages into pieces along with system-prefix and assistant-body ranges for server
// prompt reuse.
Result<Gemma4Rendered> render_gemma4_turns(std::span<const ChatMessage> messages,
                                           const Gemma4ChatOptions& options = {});

// Renders messages into template-special and ordinary-text pieces.
Result<std::vector<Gemma4Piece>> render_gemma4_pieces(std::span<const ChatMessage> messages,
                                                      const Gemma4ChatOptions& options = {});

// Renders the same prompt as a single string matching apply_chat_template.
Result<std::string> render_gemma4(std::span<const ChatMessage> messages,
                                  const Gemma4ChatOptions& options = {});

// Encodes pieces safely: special pieces map to their added token IDs; runs of ordinary text
// encode with allow_special=false.
Result<std::vector<std::int32_t>> encode_gemma4_prompt(const BpeTokenizer& tokenizer,
                                                       std::span<const Gemma4Piece> pieces);

} // namespace macinfer::tokenizer
