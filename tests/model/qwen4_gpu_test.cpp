// Tests for the Qwen 4 GPU runner (model/qwen4/gpu_runner.hpp) on the fixture script's small
// model: the runner decodes the fixture's tokens one at a time from a repack, and the logits
// of every token match the CPU reference with bfloat16 caches. reset() starts over, and the
// runner refuses a token outside the vocabulary. A prompt pass on float inputs matches decode,
// in one pass and in many, and decode goes on after it with the same state. The state copies
// of prompt reuse bring the runner back to an earlier position, with the same logits.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <iostream>
#include <optional>
#include <vector>

#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "model/qwen4/gpu_runner.hpp"
#include "model/qwen4/model.hpp"
#include "model/qwen4/weights.hpp"
#include "model/qwen4_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::qwen4 {
namespace {

// A model folder with the small model's config.json and its repack.
void make_folder(const std::filesystem::path& dir) {
    const auto source = dir / "checkpoint";
    std::filesystem::create_directories(source);
    std::filesystem::copy_file(test::fixture("qwen4/small_model.safetensors"),
                               source / "model.safetensors");
    std::filesystem::copy_file(test::fixture("qwen4/small_config.json"), dir / "config.json");
    auto checkpoint = Checkpoint::open(source);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    const auto config = test::small_qwen4_config();
    ASSERT_TRUE(write_ngram_table(*checkpoint, dir / "macinfer"));
    auto stats = experts::repack(*checkpoint, repack_spec(config), dir / "macinfer");
    ASSERT_TRUE(stats) << stats.error().describe();
}

class Qwen4Gpu : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(MACINFER_METALLIB_PATH)) {
            GTEST_SKIP() << "no " << MACINFER_METALLIB_PATH
                         << ": the build found no Metal compiler";
        }
        make_folder(dir_.path());
        if (HasFatalFailure()) {
            return;
        }
        auto runner = GpuRunner::open(dir_.path(), {.metallib = MACINFER_METALLIB_PATH});
        ASSERT_TRUE(runner) << runner.error().describe();
        runner_ = std::move(*runner);
    }

    test::TempDir dir_;
    std::unique_ptr<GpuRunner> runner_;
};

TEST_F(Qwen4Gpu, MatchesTheCpuReferenceTokenByToken) {
    const test::SmallQwen4 small;
    auto config = small.config;
    config.bf16_kv_cache = true; // as the GPU keeps its caches
    std::vector<const LayerWeights*> layers;
    for (const auto& store : small.layers) {
        layers.push_back(&store.weights());
    }
    Model cpu(config, small.model->weights(), layers);
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    const auto vocab = static_cast<std::size_t>(config.vocab_size);
    float worst = 0.0f;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        auto expected = cpu.forward(std::span(tokens).subspan(t, 1));
        ASSERT_TRUE(expected) << expected.error().describe();
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        const std::vector<float> actual(logits->begin(), logits->end());
        worst = std::max(worst, test::max_row_error(actual, *expected, vocab));
        test::expect_close_rows(actual, *expected, vocab, 1e-4f, std::format("token {}", t));
    }
    std::cout << "largest row error of the logits: " << worst << "\n";
    EXPECT_EQ(runner_->position(), static_cast<std::int64_t>(tokens.size()));
    const auto stats = runner_->store_stats();
    EXPECT_GT(stats.hits + stats.misses, 0U);
}

TEST_F(Qwen4Gpu, ResetStartsOver) {
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    std::vector<std::vector<float>> first;
    for (std::size_t t = 0; t < 6; ++t) {
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        first.emplace_back(logits->begin(), logits->end());
    }
    runner_->reset();
    EXPECT_EQ(runner_->position(), 0);
    for (std::size_t t = 0; t < 6; ++t) {
        auto logits = runner_->decode(tokens[t]);
        ASSERT_TRUE(logits) << logits.error().describe();
        EXPECT_EQ(std::vector<float>(logits->begin(), logits->end()), first[t]) << "token " << t;
    }
}

// The logits after reading `prompt`, then after each token of `after`, read one at a time.
std::vector<std::vector<float>> logits_after(GpuRunner& runner,
                                             std::span<const std::int32_t> prompt,
                                             std::span<const std::int32_t> after, bool pass) {
    std::vector<std::vector<float>> out;
    if (pass) {
        auto logits = runner.prompt(prompt);
        EXPECT_TRUE(logits) << logits.error().describe();
        if (!logits) {
            return out;
        }
        out.emplace_back(logits->begin(), logits->end());
    } else if (!prompt.empty()) {
        std::span<const float> logits;
        for (const std::int32_t token : prompt) {
            auto step = runner.decode(token);
            EXPECT_TRUE(step) << step.error().describe();
            if (!step) {
                return out;
            }
            logits = *step;
        }
        out.emplace_back(logits.begin(), logits.end());
    }
    for (const std::int32_t token : after) {
        auto step = runner.decode(token);
        EXPECT_TRUE(step) << step.error().describe();
        if (!step) {
            return out;
        }
        out.emplace_back(step->begin(), step->end());
    }
    return out;
}

TEST_F(Qwen4Gpu, PromptPassMatchesDecode) {
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    ASSERT_GE(tokens.size(), 29U);
    // 24 tokens pass the indexer's budget of 2 groups, so its top-k picks.
    const auto prompt = std::span(tokens).first(24);
    const auto after = std::span(tokens).subspan(24, 5);
    const auto expected = logits_after(*runner_, prompt, after, false);
    auto pass_runner = GpuRunner::open(
        dir_.path(), {.metallib = MACINFER_METALLIB_PATH, .prompt_float_inputs = true});
    ASSERT_TRUE(pass_runner) << pass_runner.error().describe();
    const auto actual = logits_after(**pass_runner, prompt, after, true);
    ASSERT_EQ(actual.size(), expected.size());
    const auto vocab = static_cast<std::size_t>(runner_->config().vocab_size);
    float worst = 0.0f;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        worst = std::max(worst, test::max_row_error(actual[i], expected[i], vocab));
        test::expect_close_rows(actual[i], expected[i], vocab, 1e-4f,
                                i == 0 ? std::string("after the pass")
                                       : std::format("decode token {} after the pass", i));
    }
    std::cout << "largest row error of a pass on float inputs: " << worst << "\n";
    const PromptProfile profile = (*pass_runner)->prompt_profile();
    EXPECT_EQ(profile.passes, 1U) << "the prompt went token by token";
    EXPECT_EQ(profile.tokens, prompt.size());
    EXPECT_EQ((*pass_runner)->position(), 29);
}

TEST_F(Qwen4Gpu, PromptPassesInChunksMatchDecode) {
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    // Passes of 7 tokens: 4 passes, then a last token too few for a pass, read by decode.
    const auto prompt = std::span(tokens).first(29);
    const auto expected = logits_after(*runner_, prompt, {}, false);
    auto pass_runner = GpuRunner::open(
        dir_.path(),
        {.metallib = MACINFER_METALLIB_PATH, .prompt_pass_tokens = 7, .prompt_float_inputs = true});
    ASSERT_TRUE(pass_runner) << pass_runner.error().describe();
    const auto actual = logits_after(**pass_runner, prompt, {}, true);
    ASSERT_EQ(actual.size(), 1U);
    const auto vocab = static_cast<std::size_t>(runner_->config().vocab_size);
    test::expect_close_rows(actual[0], expected[0], vocab, 1e-4f, "after the passes");
    EXPECT_EQ((*pass_runner)->prompt_profile().passes, 4U);
    EXPECT_EQ((*pass_runner)->position(), 29);
}

TEST_F(Qwen4Gpu, PromptPassOnHalfInputs) {
    // Half inputs round the large products' inputs to 11 bits, which can tip the near ties of
    // the small model's random weights. So this checks only that the logits are numbers; the
    // real-weight test checks the top tokens.
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    auto logits = runner_->prompt(std::span(tokens).first(24));
    ASSERT_TRUE(logits) << logits.error().describe();
    EXPECT_TRUE(std::ranges::all_of(*logits, [](float v) { return std::isfinite(v); }));
    EXPECT_EQ(runner_->prompt_profile().passes, 1U);
    EXPECT_EQ(runner_->position(), 24);
}

// A rolling copy saved at position 14 brings the runner back there: the same tokens give the
// same logits, bit for bit. After a reset, the saved entries and the rolling copy do the same.
TEST_F(Qwen4Gpu, StateCopiesGoBackToAnEarlierPosition) {
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    constexpr std::int64_t kAt = 14; // past the indexer's budget, and inside a group
    const auto head = std::span(tokens).first(kAt);
    const auto tail = std::span(tokens).subspan(kAt, 9);
    for (const std::int32_t token : head) {
        ASSERT_TRUE(runner_->decode(token));
    }
    const auto rolling = runner_->save_rolling();
    std::vector<std::byte> entries(runner_->entry_bytes(0, kAt));
    ASSERT_TRUE(runner_->save_entries(0, kAt, entries));
    const auto first = logits_after(*runner_, {}, tail, false);

    ASSERT_TRUE(runner_->restore_rolling(rolling, kAt));
    EXPECT_EQ(runner_->position(), kAt);
    EXPECT_EQ(logits_after(*runner_, {}, tail, false), first) << "after restore_rolling";

    runner_->reset();
    ASSERT_TRUE(runner_->restore_entries(0, kAt, entries));
    ASSERT_TRUE(runner_->restore_rolling(rolling, kAt));
    EXPECT_EQ(logits_after(*runner_, {}, tail, false), first) << "after a reset and both copies";

    EXPECT_FALSE(runner_->restore_rolling(std::span(rolling).first(8), kAt));
    EXPECT_FALSE(runner_->save_entries(0, kAt, std::span(entries).first(8)));
}

// A reset keeps the entries: a server's parked conversation leaves them in the model's buffers
// (generate/prefix_state.hpp). So after a reset, the rolling copy alone brings the runner back.
TEST_F(Qwen4Gpu, AResetKeepsTheEntries) {
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    constexpr std::int64_t kAt = 14;
    const auto head = std::span(tokens).first(kAt);
    const auto tail = std::span(tokens).subspan(kAt, 9);
    for (const std::int32_t token : head) {
        ASSERT_TRUE(runner_->decode(token));
    }
    const auto rolling = runner_->save_rolling();
    const auto first = logits_after(*runner_, {}, tail, false);

    runner_->reset();
    EXPECT_EQ(runner_->position(), 0);
    ASSERT_TRUE(runner_->restore_rolling(rolling, kAt));
    EXPECT_EQ(logits_after(*runner_, {}, tail, false), first) << "after a reset";
}

// A server that starts again loads a saved conversation into a runner that never ran a step:
// the copies go in first, then a prompt pass reads the rest of the prompt, and decode goes on.
TEST_F(Qwen4Gpu, AFreshRunnerTakesASavedState) {
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    constexpr std::int64_t kAt = 14;
    const auto head = std::span(tokens).first(kAt);
    const auto rest = std::span(tokens).subspan(kAt, 6);
    const auto after = std::span(tokens).subspan(kAt + 6, 4);
    for (const std::int32_t token : head) {
        ASSERT_TRUE(runner_->decode(token));
    }
    const auto rolling = runner_->save_rolling();
    std::vector<std::byte> entries(runner_->entry_bytes(0, kAt));
    ASSERT_TRUE(runner_->save_entries(0, kAt, entries));
    const auto expected = logits_after(*runner_, rest, after, false);

    auto fresh = GpuRunner::open(dir_.path(),
                                 {.metallib = MACINFER_METALLIB_PATH, .prompt_float_inputs = true});
    ASSERT_TRUE(fresh) << fresh.error().describe();
    ASSERT_TRUE((*fresh)->restore_entries(0, kAt, entries));
    ASSERT_TRUE((*fresh)->restore_rolling(rolling, kAt));
    const auto actual = logits_after(**fresh, rest, after, true);
    ASSERT_EQ(actual.size(), expected.size());
    const auto vocab = static_cast<std::size_t>(runner_->config().vocab_size);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        test::expect_close_rows(actual[i], expected[i], vocab, 1e-4f,
                                i == 0 ? std::string("after the pass")
                                       : std::format("decode token {} after the pass", i));
    }
    EXPECT_EQ((*fresh)->prompt_profile().passes, 1U);
    EXPECT_EQ((*fresh)->position(), kAt + 10);
}

// A wait that gives up, as when the GPU takes too long, fails the step while the GPU still
// runs its work. The next call waits for that work and starts again at position 0 with a clean
// state: the same tokens give the same logits as before, bit for bit.
TEST_F(Qwen4Gpu, AFailedStepStartsAgainClean) {
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    const auto head = std::span(tokens).first(12);
    const auto expected = logits_after(*runner_, {}, head, false);

    runner_->reset();
    runner_->fail_a_wait_after(12); // past the first token
    bool failed = false;
    for (const std::int32_t token : head) {
        if (!runner_->decode(token)) {
            failed = true;
            break;
        }
    }
    ASSERT_TRUE(failed) << "no wait gave up";
    ASSERT_GT(runner_->position(), 0);
    std::vector<std::byte> entries(runner_->entry_bytes(0, 1));
    EXPECT_FALSE(runner_->save_entries(0, 1, entries)) << "the entries are not valid now";
    // The next call waits for the failed step's work, and starts again at position 0.
    ASSERT_TRUE(runner_->decode(head[0]));
    EXPECT_EQ(runner_->position(), 1);
    runner_->reset();
    EXPECT_EQ(logits_after(*runner_, {}, head, false), expected);
}

// A pass that fails keeps the slots that it borrowed from the expert cache until the GPU is
// done with them, then gives them back: the next pass borrows them again, with the same logits.
TEST_F(Qwen4Gpu, AFailedPassGivesItsSlotsBack) {
    const test::Qwen4Fixture run("small_run");
    const auto tokens = run.ints("tokens");
    const auto prompt = std::span(tokens).first(24);
    auto first = runner_->prompt(prompt);
    ASSERT_TRUE(first) << first.error().describe();
    const std::vector<float> expected(first->begin(), first->end());
    ASSERT_EQ(runner_->prompt_profile().passes, 1U);

    runner_->reset();
    runner_->fail_a_wait_after(3);
    EXPECT_FALSE(runner_->prompt(prompt));
    EXPECT_EQ(runner_->lent_slots(), 0U) << "the failed pass kept its loan";
    runner_->reset();
    auto again = runner_->prompt(prompt);
    ASSERT_TRUE(again) << again.error().describe();
    EXPECT_EQ(std::vector<float>(again->begin(), again->end()), expected);
    EXPECT_EQ(runner_->prompt_profile().passes, 2U) << "the second pass found no slots to borrow";
}

TEST_F(Qwen4Gpu, RefusesATokenOutsideTheVocabulary) {
    auto logits = runner_->decode(runner_->config().vocab_size);
    ASSERT_FALSE(logits);
    EXPECT_EQ(logits.error().code, ErrorCode::InvalidArgument);
    EXPECT_EQ(runner_->position(), 0);
}

} // namespace
} // namespace macinfer::qwen4
