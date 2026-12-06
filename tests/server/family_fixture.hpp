// Test fixtures for the shared server of `macinfer serve` with the format and the downloaded
// tokenizer of one model family: DeepSeek-V4 or Inkling-2-Mini. No GPU and no weights, only the
// tokenizer. The tests skip without it. The Qwen 4 tests use a byte tokenizer instead
// (qwen4_server_test.cpp).
#pragma once

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "server/deepseek_v4/format.hpp"
#include "server/inkling2/format.hpp"
#include "server/shared/engine.hpp"
#include "server/shared/format.hpp"
#include "server/shared_fake_model.hpp"
#include "test_support.hpp"
#include "tokenizer/bpe.hpp"

namespace macinfer::server::shared {

// The model folder whose tokenizer.json the tests read, and the format.
struct DeepseekV4Family {
    static constexpr std::string_view kFolder = "deepseek-v4-flash-0731";
    static std::shared_ptr<const ChatFormat> format() {
        static const auto made = deepseek_v4::deepseek_format();
        return made;
    }
};
struct Inkling2Family {
    static constexpr std::string_view kFolder = "inkling-2-mini";
    static std::shared_ptr<const ChatFormat> format() {
        static const auto made = inkling2::inkling2_format();
        return made;
    }
};

// Loads the family's tokenizer once per test suite, and skips the tests without it.
template <class Family> class FamilyFixture : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        const auto path =
            macinfer::test::model_dir(std::string(Family::kFolder)) / "tokenizer.json";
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
            GTEST_SKIP() << "needs models/" << Family::kFolder << "/tokenizer.json";
        }
    }

    static const ChatFormat& format() { return *Family::format(); }
    static std::shared_ptr<const ChatFormat> format_ptr() { return Family::format(); }

    // The tokens of a text that holds the format's added tokens.
    std::vector<std::int32_t> encode(std::string_view text) const {
        auto ids = tokenizer_->encode(text);
        EXPECT_TRUE(ids);
        return ids ? *ids : std::vector<std::int32_t>{};
    }
    // The format's parser for a request, or for a request with the defaults.
    std::unique_ptr<OutputParser> parser(const MessagesRequest& request = {}) const {
        auto made = format().parser(request, *tokenizer_);
        EXPECT_TRUE(made) << made.error().describe();
        return made ? std::move(*made) : nullptr;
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

using DeepseekV4Fixture = FamilyFixture<DeepseekV4Family>;
using Inkling2Fixture = FamilyFixture<Inkling2Family>;

} // namespace macinfer::server::shared
