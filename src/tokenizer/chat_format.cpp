#include "tokenizer/chat_format.hpp"

#include <array>
#include <chrono>
#include <ctime>
#include <format>

namespace macinfer::tokenizer {
namespace {

using Role = ChatMessage::Role;

// The template refuses channel tags inside a message, because they would let the text
// of one message open a new one.
Status check_no_channel_tags(const std::string& text) {
    if (text.find("<|channel|>analysis<|message|>") != std::string::npos ||
        text.find("<|channel|>final<|message|>") != std::string::npos) {
        return fail(ErrorCode::InvalidArgument, "a message contains harmony channel tags");
    }
    return {};
}

} // namespace

Result<std::string> render_harmony(std::span<const ChatMessage> messages,
                                   const HarmonyOptions& options) {
    if (!is_iso_date(options.current_date)) {
        return fail(ErrorCode::InvalidArgument,
                    "the harmony header needs the current date as YYYY-MM-DD, got \"{}\"",
                    options.current_date);
    }
    std::string out;
    out += "<|start|>system<|message|>";
    out += options.model_identity + "\n";
    out += "Knowledge cutoff: " + options.knowledge_cutoff + "\n";
    out += "Current date: " + options.current_date + "\n\n";
    out += "Reasoning: " + options.reasoning_effort + "\n\n";
    out += "# Valid channels: analysis, commentary, final. Channel must be included for every "
           "message.";
    out += "<|end|>";

    std::size_t first = 0;
    if (!messages.empty() &&
        (messages[0].role == Role::System || messages[0].role == Role::Developer)) {
        if (!messages[0].content.empty()) {
            out += "<|start|>developer<|message|># Instructions\n\n";
            out += messages[0].content;
            out += "\n\n<|end|>";
        }
        first = 1;
    }

    for (std::size_t i = first; i < messages.size(); ++i) {
        const ChatMessage& message = messages[i];
        if (auto status = check_no_channel_tags(message.content); !status) {
            return forward_error(status);
        }
        if (auto status = check_no_channel_tags(message.thinking); !status) {
            return forward_error(status);
        }
        const bool last = i + 1 == messages.size();
        switch (message.role) {
        case Role::User:
            out += "<|start|>user<|message|>" + message.content + "<|end|>";
            break;
        case Role::Assistant:
            if (last && !options.add_generation_prompt) {
                // A finished final turn. <|return|> marks the end of generation.
                if (!message.thinking.empty()) {
                    out += "<|start|>assistant<|channel|>analysis<|message|>" + message.thinking +
                           "<|end|>";
                }
                out += "<|start|>assistant<|channel|>final<|message|>" + message.content +
                       "<|return|>";
            } else {
                // Earlier turns drop the reasoning, as the template does for inference.
                out +=
                    "<|start|>assistant<|channel|>final<|message|>" + message.content + "<|end|>";
            }
            break;
        case Role::System:
        case Role::Developer:
            return fail(ErrorCode::InvalidArgument,
                        "a system or developer message is only allowed first (message {})", i);
        }
    }
    if (options.add_generation_prompt) {
        out += "<|start|>assistant";
    }
    return out;
}

std::string today_iso_date() {
    // Apple's libc++ has no time zone database yet (std::chrono::zoned_time), so the local
    // date comes from the C library.
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    return std::format("{:04}-{:02}-{:02}", local.tm_year + 1900, local.tm_mon + 1, local.tm_mday);
}

bool is_iso_date(std::string_view text) {
    if (text.size() != 10 || text[4] != '-' || text[7] != '-') {
        return false;
    }
    // Year, month and day, read digit by digit. A sign or a space is not a digit, so
    // "+026-11-16" and "2026-11- 6" fail here.
    std::array<unsigned, 3> fields{};
    std::size_t field = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (i == 4 || i == 7) {
            ++field;
            continue;
        }
        if (text[i] < '0' || text[i] > '9') {
            return false;
        }
        fields[field] = fields[field] * 10 + static_cast<unsigned>(text[i] - '0');
    }
    // The calendar types know the month lengths and the leap years.
    const std::chrono::year_month_day date{std::chrono::year{static_cast<int>(fields[0])},
                                           std::chrono::month{fields[1]},
                                           std::chrono::day{fields[2]}};
    return date.ok();
}

} // namespace macinfer::tokenizer
