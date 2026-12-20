// The chat format of Mistral 5 NemoChonk (Tekken v15; design doc: Repository layout, tokenizer/).
//
// Ports the Mistral v15 chat template (mistral-common):
//   - Starts with "<s>".
//   - System / developer messages wrap in "[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]".
//   - Before the first user turn:
//       - optional "[AVAILABLE_TOOLS]<json array>[/AVAILABLE_TOOLS]"
//       - "[MODEL_SETTINGS]{\"reasoning_effort\": \"<none|low|high|max>\"}[/MODEL_SETTINGS]"
//   - User turns wrap in "[INST]...[/INST]" (consecutive user turns join with "\n\n").
//   - Assistant turns hold optional "[THINK]...[/THINK]", answer text, zero or more
//     "[TOOL_CALLS]<name>[ARGS]<json>", and "</s>".
//   - Tool result turns wrap in "[TOOL_RESULTS]...[/TOOL_RESULTS]", sorted into the preceding
//     assistant turn's tool-call order when call IDs match.
//
// Control tokens and ordinary text travel in separate pieces so control strings in user text
// encode as plain text.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/error.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"

namespace macinfer::tokenizer {

inline constexpr std::string_view kMistral5Bos = "<s>";
inline constexpr std::string_view kMistral5Eos = "</s>";
inline constexpr std::string_view kMistral5InstOpen = "[INST]";
inline constexpr std::string_view kMistral5InstClose = "[/INST]";
inline constexpr std::string_view kMistral5ToolsOpen = "[AVAILABLE_TOOLS]";
inline constexpr std::string_view kMistral5ToolsClose = "[/AVAILABLE_TOOLS]";
inline constexpr std::string_view kMistral5ToolResultsOpen = "[TOOL_RESULTS]";
inline constexpr std::string_view kMistral5ToolResultsClose = "[/TOOL_RESULTS]";
inline constexpr std::string_view kMistral5ToolCalls = "[TOOL_CALLS]";
inline constexpr std::string_view kMistral5Args = "[ARGS]";
inline constexpr std::string_view kMistral5SystemOpen = "[SYSTEM_PROMPT]";
inline constexpr std::string_view kMistral5SystemClose = "[/SYSTEM_PROMPT]";
inline constexpr std::string_view kMistral5ThinkOpen = "[THINK]";
inline constexpr std::string_view kMistral5ThinkClose = "[/THINK]";
inline constexpr std::string_view kMistral5SettingsOpen = "[MODEL_SETTINGS]";
inline constexpr std::string_view kMistral5SettingsClose = "[/MODEL_SETTINGS]";

struct Mistral5ChatOptions {
    // "low", "high", or "max". NemoChonk defaults to "high".
    std::string reasoning_effort = "high";
    // When false, MODEL_SETTINGS emits {"reasoning_effort": "none"}.
    bool thinking = true;
    // Tool definitions as JSON objects (OpenAI {"type":"function","function":{...}} or bare
    // function objects).
    std::vector<std::string> tools{};
    // Kept for parity with other families; Mistral v15 starts generation immediately after
    // [/INST] or [/TOOL_RESULTS].
    bool add_generation_prompt = true;
};

struct Mistral5Piece {
    std::string text;
    bool control = false;
    std::vector<std::int32_t> ids{};
};

struct Mistral5Rendered {
    std::vector<Mistral5Piece> pieces;
    // Per message, the [first, last) piece range of an assistant turn's body (excluding "</s>").
    std::vector<std::pair<std::size_t, std::size_t>> bodies;
};

bool is_mistral5_effort(std::string_view effort);

// Normalizes one tool definition to Mistral v15's function object JSON (for tool reference
// expansion), or returns std::nullopt if the input is not a JSON object.
std::optional<std::string> mistral5_tool_spec(std::string_view tool);

Result<std::vector<Mistral5Piece>> render_mistral5_pieces(std::span<const ChatMessage> messages,
                                                          const Mistral5ChatOptions& options = {});

Result<Mistral5Rendered> render_mistral5_turns(std::span<const ChatMessage> messages,
                                               const Mistral5ChatOptions& options = {});

Result<std::string> render_mistral5(std::span<const ChatMessage> messages,
                                    const Mistral5ChatOptions& options = {});

Result<std::vector<std::int32_t>> encode_mistral5_prompt(const BpeTokenizer& tokenizer,
                                                         std::span<const Mistral5Piece> pieces);

} // namespace macinfer::tokenizer
