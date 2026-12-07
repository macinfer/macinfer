// The chat format of GLM-5.3-Flash (design doc: Repository layout, tokenizer/; issue #26 Stage 5).
//
// Ports chat_template.jinja from zai-org/GLM-5.3-Flash:
//   - Starts with "[gMASK]<sop><|system|>Reasoning Effort: <Low|High|Max>".
//   - Optional tools block under "<|system|>" with one JSON line per tool inside <tools></tools>.
//   - Turns use "<|system|>", "<|user|>", "<|assistant|>", and "<|observation|>".
//   - Assistant turns hold "<think>{reasoning}</think>{answer}" followed by zero or more
//     "<tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value>...</tool_call>" blocks.
//   - Generation prompt appends "<|assistant|><think>" (or "<|assistant|><think></think>" when
//     thinking is disabled).
//
// Control segments and user-text segments are encoded separately so pasted control tokens stay
// plain text.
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

inline constexpr std::string_view kGlm5NextGmask = "[gMASK]";
inline constexpr std::string_view kGlm5NextSop = "<sop>";
inline constexpr std::string_view kGlm5NextSystem = "<|system|>";
inline constexpr std::string_view kGlm5NextUser = "<|user|>";
inline constexpr std::string_view kGlm5NextAssistant = "<|assistant|>";
inline constexpr std::string_view kGlm5NextObservation = "<|observation|>";
inline constexpr std::string_view kGlm5NextEndOfText = "<|endoftext|>";
inline constexpr std::string_view kGlm5NextThinkOpen = "<think>";
inline constexpr std::string_view kGlm5NextThinkClose = "</think>";
inline constexpr std::string_view kGlm5NextToolCallOpen = "<tool_call>";
inline constexpr std::string_view kGlm5NextToolCallClose = "</tool_call>";

struct Glm5NextChatOptions {
    // "low", "high", or "max". The release template defaults to "max".
    std::string reasoning_effort = "max";
    // When false, the generation prompt closes the think block immediately ("<think></think>").
    bool thinking = true;
    // Tool definitions as JSON objects (OpenAI {"type":"function","function":{...}} or bare
    // function objects).
    std::vector<std::string> tools{};
    // Ends the prompt with the start of an assistant turn.
    bool add_generation_prompt = true;
};

struct Glm5NextPiece {
    std::string text;
    bool control = false;
    std::vector<std::int32_t> ids{};
};

struct Glm5NextRendered {
    std::vector<Glm5NextPiece> pieces;
    // Per message, the [first, last) piece range of an assistant turn's body (after "<think>").
    std::vector<std::pair<std::size_t, std::size_t>> bodies;
};

bool is_glm5_next_effort(std::string_view effort);

// Formats one tool as GLM-5.3-Flash's <tools> line (unwrapping "function" and dropping
// "defer_loading" and "strict"), or returns std::nullopt if the input is not a JSON object.
std::optional<std::string> glm5_next_tool_spec(std::string_view tool);

Result<std::vector<Glm5NextPiece>> render_glm5_next_pieces(std::span<const ChatMessage> messages,
                                                           const Glm5NextChatOptions& options = {});

Result<Glm5NextRendered> render_glm5_next_turns(std::span<const ChatMessage> messages,
                                                const Glm5NextChatOptions& options = {});

Result<std::string> render_glm5_next(std::span<const ChatMessage> messages,
                                     const Glm5NextChatOptions& options = {});

Result<std::vector<std::int32_t>> encode_glm5_next_prompt(const BpeTokenizer& tokenizer,
                                                          std::span<const Glm5NextPiece> pieces);

} // namespace macinfer::tokenizer
