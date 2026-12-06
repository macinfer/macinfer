// The server's own answers (server/shared/answers.hpp; design doc: Architecture; `macinfer
// serve`).
#include "server/shared/answers.hpp"

#include <nlohmann/json.hpp>

#include "tokenizer/python_json.hpp"

namespace macinfer::server::shared {

std::string canonical_answer(const tokenizer::ChatMessage& turn) {
    // A unit separator (0x1F) between the parts: a model rarely writes it, so different
    // turns do not join into the same string.
    std::string out = "R";
    out += turn.thinking;
    out += "\x1f"
           "C";
    out += turn.content;
    for (const tokenizer::ToolCall& call : turn.tool_calls) {
        out += "\x1f"
               "T";
        out += call.name;
        out += "\x1f";
        // Arguments as Python's JSON of their parsed value, so that the parser's text and a
        // client's JSON object of the same values give the same string.
        const auto parsed = nlohmann::ordered_json::parse(call.arguments, nullptr, false);
        out += parsed.is_discarded() ? call.arguments : tokenizer::python_json(parsed);
    }
    return out;
}

std::string visible_answer(const tokenizer::ChatMessage& turn) {
    tokenizer::ChatMessage visible = turn;
    visible.thinking.clear();
    return canonical_answer(visible);
}

void TokenHash::add(std::span<const std::int32_t> tokens) {
    for (const std::int32_t token : tokens) {
        auto bits = static_cast<std::uint32_t>(token);
        for (int byte = 0; byte < 4; ++byte) {
            value_ ^= bits & 0xFFU;
            value_ *= 0x100000001b3ULL;
            bits >>= 8;
        }
    }
}

void AnswerMemory::remember(std::string id, std::string canonical, std::vector<std::int32_t> body,
                            std::string visible, std::uint64_t prompt) {
    const std::lock_guard lock(mutex_);
    entries_.push_back(
        {std::move(id), std::move(canonical), std::move(body), std::move(visible), prompt});
    while (entries_.size() > capacity_) {
        entries_.pop_front();
    }
}

std::optional<std::vector<std::int32_t>> AnswerMemory::find(std::string_view id,
                                                            std::string_view canonical) const {
    const std::lock_guard lock(mutex_);
    // The newest first: a client sends back the last answers most often.
    for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        if (!id.empty() && it->id == id && it->canonical == canonical) {
            return it->body;
        }
    }
    for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        if (it->canonical == canonical) {
            return it->body;
        }
    }
    return std::nullopt;
}

std::optional<std::vector<std::int32_t>> AnswerMemory::find_after(std::string_view visible,
                                                                  std::uint64_t prompt) const {
    const std::lock_guard lock(mutex_);
    for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        if (!it->visible.empty() && it->visible == visible && it->prompt == prompt) {
            return it->body;
        }
    }
    return std::nullopt;
}

std::size_t AnswerMemory::size() const {
    const std::lock_guard lock(mutex_);
    return entries_.size();
}

} // namespace macinfer::server::shared
