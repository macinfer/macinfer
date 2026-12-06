#include "server/answers.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>

#include "tokenizer/deepseek_chat.hpp"
#include "tokenizer/python_json.hpp"

namespace macinfer::server {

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

void AnswerMemory::remember(std::string id, std::string canonical, Answer answer,
                            std::string visible, std::uint64_t prompt) {
    const std::lock_guard lock(mutex_);
    entries_.push_back(
        {std::move(id), std::move(canonical), std::move(answer), std::move(visible), prompt});
    while (entries_.size() > capacity_) {
        entries_.pop_front();
    }
}

std::optional<AnswerMemory::Answer> AnswerMemory::find(std::string_view id,
                                                       std::string_view canonical) const {
    const std::lock_guard lock(mutex_);
    // The newest first: a client sends back the last answers most often.
    for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        if (!id.empty() && it->id == id && it->canonical == canonical) {
            return it->answer;
        }
    }
    for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        if (it->canonical == canonical) {
            return it->answer;
        }
    }
    return std::nullopt;
}

std::optional<AnswerMemory::Answer> AnswerMemory::find_after(std::string_view visible,
                                                             std::uint64_t prompt) const {
    const std::lock_guard lock(mutex_);
    for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        if (!it->visible.empty() && it->visible == visible && it->prompt == prompt) {
            return it->answer;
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
    auto rendered = tokenizer::render_deepseek_v4_turns(request.messages, request.chat);
    if (!rendered) {
        return forward_error(rendered);
    }
    const std::span<const tokenizer::PromptPiece> pieces(rendered->pieces);
    // The base ends at the first user token: the system prompt and the tools come before it.
    const auto first_user = std::ranges::find_if(pieces, [](const tokenizer::PromptPiece& p) {
        return p.special && p.text == tokenizer::kDeepseekUser;
    });
    const auto split = static_cast<std::size_t>(first_user - pieces.begin());

    // The pieces go into tokens from the first to the last, so the tokens before each answer
    // are known when its turn comes: find_after() needs their hash. Each cut lies at an added
    // token (the first user token, and both ends of an answer's body), where encode_prompt()
    // ends a run of text anyway, so the parts give the same tokens as one call.
    PromptTokens out;
    TokenHash hash;
    std::size_t done = 0; // the pieces in out.tokens
    const auto encode_until = [&](std::size_t end) -> Status {
        while (done < end) {
            const std::size_t stop = done < split && split < end ? split : end;
            auto ids = tokenizer::encode_prompt(tokenizer, pieces.subspan(done, stop - done));
            if (!ids) {
                return forward_error(ids);
            }
            hash.add(*ids);
            out.tokens.insert(out.tokens.end(), ids->begin(), ids->end());
            done = stop;
            if (done == split) {
                out.base = out.tokens.size();
            }
        }
        return {};
    };
    if (split == 0) {
        out.base = 0;
    }
    for (std::size_t i = 0; i < request.messages.size(); ++i) {
        const auto [first, last] = rendered->bodies[i];
        if (first == last) {
            continue;
        }
        if (auto encoded = encode_until(first); !encoded) {
            return forward_error(encoded);
        }
        const std::string id = i < request.answer_keys.size() ? request.answer_keys[i] : "";
        auto answer = answers.find(id, canonical_answer(request.messages[i]));
        if (!answer && request.find_answers_by_text) {
            answer = answers.find_after(visible_answer(request.messages[i]), hash.value());
        }
        if (!answer || answer->thinking != request.chat.thinking) {
            continue; // encode_until() encodes the client's copy of the turn
        }
        hash.add(answer->body);
        out.tokens.insert(out.tokens.end(), answer->body.begin(), answer->body.end());
        done = last;
        ++out.spliced;
    }
    if (auto encoded = encode_until(pieces.size()); !encoded) {
        return forward_error(encoded);
    }
    return out;
}

} // namespace macinfer::server
