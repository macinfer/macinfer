#include "server/inkling2/answers.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <span>

#include "tokenizer/inkling2_chat.hpp"
#include "tokenizer/python_json.hpp"

namespace macinfer::server::inkling2 {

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

void AnswerMemory::remember(std::string id, std::string canonical, std::vector<std::int32_t> body) {
    const std::lock_guard lock(mutex_);
    entries_.push_back({std::move(id), std::move(canonical), std::move(body)});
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

std::size_t AnswerMemory::size() const {
    const std::lock_guard lock(mutex_);
    return entries_.size();
}

Result<PromptTokens> prompt_tokens(const MessagesRequest& request,
                                   const tokenizer::BpeTokenizer& tokenizer,
                                   const AnswerMemory& answers) {
    auto rendered = tokenizer::render_inkling2_turns(request.messages, request.chat);
    if (!rendered) {
        return forward_error(rendered);
    }
    PromptTokens out;
    // The bodies to replace, from the last to the first, so the earlier ranges stay valid.
    for (std::size_t i = request.messages.size(); i-- > 0;) {
        const auto [first, last] = rendered->bodies[i];
        if (first == last) {
            continue;
        }
        const std::string id = i < request.answer_keys.size() ? request.answer_keys[i] : "";
        auto body = answers.find(id, canonical_answer(request.messages[i]));
        if (!body) {
            continue;
        }
        auto& pieces = rendered->pieces;
        const auto at = pieces.begin() + static_cast<std::ptrdiff_t>(first);
        pieces.erase(at, pieces.begin() + static_cast<std::ptrdiff_t>(last));
        pieces.insert(pieces.begin() + static_cast<std::ptrdiff_t>(first),
                      tokenizer::Inkling2Piece{"", false, std::move(*body)});
        ++out.spliced;
    }
    // Two parts, split at the role token of the first message that is not a system message.
    // encode_inkling2_prompt() ends a run of text at each added token anyway, so the two parts
    // give the same tokens as one call.
    const std::span<const tokenizer::Inkling2Piece> pieces(rendered->pieces);
    const auto first_turn = std::ranges::find_if(pieces, [](const tokenizer::Inkling2Piece& p) {
        return !p.ids.empty() || (p.special && (p.text == tokenizer::kInkling2User ||
                                                p.text == tokenizer::kInkling2Model ||
                                                p.text == tokenizer::kInkling2Tool));
    });
    const auto split = static_cast<std::size_t>(first_turn - pieces.begin());
    auto head = tokenizer::encode_inkling2_prompt(tokenizer, pieces.first(split));
    if (!head) {
        return forward_error(head);
    }
    auto tail = tokenizer::encode_inkling2_prompt(tokenizer, pieces.subspan(split));
    if (!tail) {
        return forward_error(tail);
    }
    out.base = head->size();
    out.tokens = std::move(*head);
    out.tokens.insert(out.tokens.end(), tail->begin(), tail->end());
    return out;
}

} // namespace macinfer::server::inkling2
