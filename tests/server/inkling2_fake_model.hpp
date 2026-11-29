// A scripted model and a test fixture for the tests of `macinfer serve` with Inkling-2-Mini
// (inkling2_server_test.cpp, inkling2_control_test.cpp): no GPU and no weights, only
// Inkling-2-Mini's tokenizer. This is a copy of fake_model.hpp for the engine types of
// server/inkling2/.
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include "server/inkling2/engine.hpp"
#include "test_support.hpp"
#include "tokenizer/bpe.hpp"

namespace macinfer::server::inkling2 {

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

// Loads Inkling-2-Mini's tokenizer once per test suite, and skips the tests without it.
class Inkling2ServerFixture : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        const auto path = macinfer::test::model_dir("inkling-2-mini") / "tokenizer.json";
        if (std::filesystem::exists(path)) {
            auto loaded = tokenizer::BpeTokenizer::load(path);
            ASSERT_TRUE(loaded) << loaded.error().describe();
            tokenizer_ = new tokenizer::BpeTokenizer(std::move(*loaded));
        }
    }
    static void TearDownTestSuite() {
        delete tokenizer_;
        tokenizer_ = nullptr;
    }
    void SetUp() override {
        if (tokenizer_ == nullptr) {
            GTEST_SKIP() << "needs models/inkling-2-mini/tokenizer.json";
        }
    }
    // The tokens of a text that holds the format's added tokens.
    std::vector<std::int32_t> encode(std::string_view text) const {
        auto ids = tokenizer_->encode(text);
        EXPECT_TRUE(ids);
        return ids ? *ids : std::vector<std::int32_t>{};
    }
    // All updates of a job, until the engine closes its channel.
    static std::vector<Update> drain(Job& job) {
        std::vector<Update> out;
        while (auto update = job.updates.pop(std::chrono::seconds(10))) {
            out.push_back(std::move(*update));
        }
        return out;
    }

    inline static tokenizer::BpeTokenizer* tokenizer_ = nullptr;
};

} // namespace macinfer::server::inkling2
