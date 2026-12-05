// A scripted model for the tests of the shared server of `macinfer serve`
// (qwen4_server_test.cpp): no GPU and no weights. A copy of inkling2_fake_model.hpp for the
// engine types of server/shared/.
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
    // The model offers copies of its rolling state, as checkpoints need. The copies hold
    // nothing: the script decides the logits anyway.
    EngineModel engine(std::int64_t max_context) {
        EngineModel model;
        model.state.save_rolling = [] { return std::vector<std::byte>(16); };
        model.state.restore_rolling = [this](std::span<const std::byte>,
                                             std::int64_t position) -> Status {
            restores.push_back(position);
            return {};
        };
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
