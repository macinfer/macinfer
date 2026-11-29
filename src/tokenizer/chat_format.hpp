// The harmony chat format of gpt-oss (design doc: Repository layout, tokenizer/).
//
// A chat model reads one long string in which special tokens mark each message:
//     <|start|>user<|message|>Hello<|end|><|start|>assistant
// The model card ships the rules as a Jinja template (chat_template.jinja). This file
// implements the part of that template that inference needs: a system header, optional
// developer instructions, and user and assistant turns, with no tools. The tests compare
// the output with transformers' apply_chat_template, character for character.
#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"

namespace macinfer::tokenizer {

// A call of a tool in an assistant turn. The formats of DeepSeek-V4 and Inkling-2-Mini render
// tools.
struct ToolCall {
    std::string id;        // the client's name for the call; tool results refer to it
    std::string name;      // the tool
    std::string arguments; // a JSON object as text, as OpenAI and DeepSeek pass it
};

// A part of a user turn that carries tool results. The formats of DeepSeek-V4 and
// Inkling-2-Mini render them.
struct ContentBlock {
    enum class Kind { Text, ToolResult, Unsupported };
    Kind kind = Kind::Text;
    // Text: the text. ToolResult: the result as one text. Unsupported: the block's type,
    // which the prompt names in its place.
    std::string text;
    std::string tool_use_id; // ToolResult: the id of the call that it answers
};

struct ChatMessage {
    enum class Role { System, Developer, User, Assistant };
    Role role = Role::User;
    std::string content;
    // The assistant's reasoning (the "analysis" channel). The template keeps it only for a
    // final assistant turn when no generation prompt follows.
    std::string thinking;
    // DeepSeek-V4 only. A system message's tools: each one's schema (name, description,
    // parameters) as one line of JSON, as python_json() writes it.
    std::vector<std::string> tools{};
    // DeepSeek-V4 and Inkling-2-Mini. An assistant turn's tool calls, after its content.
    std::vector<ToolCall> tool_calls{};
    // DeepSeek-V4 and Inkling-2-Mini. A user turn with tool results. When it is not empty,
    // the turn renders these blocks instead of `content`.
    std::vector<ContentBlock> blocks{};
};

struct HarmonyOptions {
    std::string model_identity = "You are ChatGPT, a large language model trained by OpenAI.";
    std::string knowledge_cutoff = "2024-06";
    // YYYY-MM-DD. The template uses today's date. Tests and benchmarks pass a fixed date,
    // because the model's answer depends on it (ADR-018).
    std::string current_date;
    std::string reasoning_effort = "medium"; // low, medium or high
    // Ends the prompt with "<|start|>assistant", so the model writes the next turn.
    bool add_generation_prompt = true;
};

// A system or developer message is only allowed as the first message; it becomes the
// "# Instructions" block of the developer message, as in the template.
Result<std::string> render_harmony(std::span<const ChatMessage> messages,
                                   const HarmonyOptions& options);

// Today's local date as YYYY-MM-DD.
std::string today_iso_date();

// True for a real calendar date written as YYYY-MM-DD: 2024-02-29 passes, 2026-02-29 and
// 2026-2-1 do not. render_harmony accepts only this form for the current date.
bool is_iso_date(std::string_view text);

} // namespace macinfer::tokenizer
