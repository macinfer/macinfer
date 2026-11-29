// A scripted fake model for tests of the generation loop and the session: it "wants" to
// write a fixed list of tokens, with no GPU and no weights.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "generate/generate.hpp"

namespace macinfer::generate {

// A fake model that "wants" to write a fixed list of tokens: each call returns logits with
// the highest value at the next token of the script. It records what each call read.
class ScriptedModel {
public:
    ScriptedModel(std::vector<std::int32_t> script, std::size_t vocab_size)
        : script_(std::move(script)), logits_(vocab_size, 0.0f) {}

    Result<std::span<const float>> operator()(std::span<const std::int32_t> tokens) {
        calls_.emplace_back(tokens.begin(), tokens.end());
        if (next_ >= script_.size()) {
            return fail(ErrorCode::InvalidArgument, "the script has no more tokens");
        }
        std::ranges::fill(logits_, 0.0f);
        logits_[static_cast<std::size_t>(script_[next_++])] = 30.0f;
        return std::span<const float>(logits_);
    }

    const std::vector<std::vector<std::int32_t>>& calls() const { return calls_; }

private:
    std::vector<std::int32_t> script_;
    std::size_t next_ = 0;
    std::vector<float> logits_;
    std::vector<std::vector<std::int32_t>> calls_;
};

inline ModelStep step_of(ScriptedModel& model) {
    return [&model](std::span<const std::int32_t> tokens) { return model(tokens); };
}

} // namespace macinfer::generate
