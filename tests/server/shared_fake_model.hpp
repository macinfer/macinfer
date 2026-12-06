// A scripted model for the tests of the shared server of `macinfer serve`: no GPU and no weights.
// The tests of each family use it with that family's format and tokenizer.
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <span>
#include <vector>

#include "server/shared/engine.hpp"

namespace macinfer::server::shared {

// A model that "wants" to write a script: its logits always have their top at the script's
// current token, and each decode step moves to the next one. So a prompt read in several
// pieces still starts the answer at the script's first token. It records what each call read.
class FakeModel {
public:
    explicit FakeModel(std::size_t vocab) : logits_(vocab, 0.0f) {}

    void script(std::vector<std::int32_t> tokens) {
        script_ = std::move(tokens);
        next_ = 0;
    }
    // With state_copies, the model offers the copies of its rolling state that checkpoints
    // need. The copies hold nothing: the script decides the logits anyway. Without them, a
    // prompt that leaves the model's path starts over at position 0.
    EngineModel engine(std::int64_t max_context, bool state_copies = true) {
        EngineModel model;
        if (state_copies) {
            model.state.save_rolling = [] { return std::vector<std::byte>(16); };
            model.state.restore_rolling = [this](std::span<const std::byte>,
                                                 std::int64_t position) -> Status {
                restores.push_back(position);
                return {};
            };
        }
        model.state.read = [this](std::span<const std::int32_t> tokens) {
            reads.emplace_back(tokens.begin(), tokens.end());
            if (on_read) {
                on_read();
            }
            return step();
        };
        model.decode = [this](std::span<const std::int32_t> tokens) {
            decodes.insert(decodes.end(), tokens.begin(), tokens.end());
            if (on_decode) {
                on_decode();
            }
            ++next_;
            return step();
        };
        model.reset = [this] { ++resets; };
        model.max_context = max_context;
        model.cache = [this] {
            const auto steps = static_cast<std::uint64_t>(decodes.size());
            return CacheCounters{.bytes = 1000, .hits = 3 * steps, .misses = steps};
        };
        return model;
    }

    std::vector<std::vector<std::int32_t>> reads;
    std::vector<std::int32_t> decodes;
    std::vector<std::int64_t> restores;
    int resets = 0;
    std::function<void()> on_read;
    std::function<void()> on_decode;

private:
    Result<std::span<const float>> step() {
        std::ranges::fill(logits_, 0.0f);
        const std::size_t at = std::min(next_, script_.size() - 1);
        logits_[static_cast<std::size_t>(script_[at])] = 30.0f;
        return std::span<const float>(logits_);
    }

    std::vector<std::int32_t> script_;
    std::size_t next_ = 0;
    std::vector<float> logits_;
};

} // namespace macinfer::server::shared
