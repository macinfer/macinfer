// Tests for the greedy gate: the two best tokens of a step, the recording of a greedy run,
// the near-tie rule of the comparison, and the golden file. A fake model with chosen gaps
// and the synthetic byte tokenizer stand in for the model and gpt-oss's tokenizer.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <limits>

#include "generate/greedy_gate.hpp"
#include "generate/session.hpp"
#include "test_support.hpp"
#include "tokenizer/byte_tokenizer.hpp"

namespace macinfer::generate {
namespace {

constexpr std::int32_t kReturn = 200002;

// A fake model that writes a fixed list of steps. Each call returns logits where the step's
// token is 10 and its runner-up is 10 minus the step's gap. Every other logit is 0.
class StepModel {
public:
    StepModel(std::vector<GreedyStep> script, std::size_t vocab_size)
        : script_(std::move(script)), logits_(vocab_size, 0.0f) {}

    Result<std::span<const float>> operator()(std::span<const std::int32_t>) {
        if (next_ >= script_.size()) {
            return fail(ErrorCode::InvalidArgument, "the script has no more steps");
        }
        const GreedyStep& step = script_[next_++];
        std::ranges::fill(logits_, 0.0f);
        logits_[static_cast<std::size_t>(step.token)] = 10.0f;
        logits_[static_cast<std::size_t>(step.runner_up)] = 10.0f - step.gap;
        return std::span<const float>(logits_);
    }

    ModelStep step() {
        return [this](std::span<const std::int32_t> tokens) { return (*this)(tokens); };
    }

private:
    std::vector<GreedyStep> script_;
    std::size_t next_ = 0;
    std::vector<float> logits_;
};

// A golden case of three tokens. The second one was a near tie between 7 and 8.
GreedyCase golden() {
    return {.name = "three",
            .prompt = "Hi",
            .prompt_ids = {1, 2, 3},
            .steps = {{.token = 5, .runner_up = 6, .gap = 2.0f},
                      {.token = 7, .runner_up = 8, .gap = 0.0004f},
                      {.token = 9, .runner_up = 4, .gap = 1.5f}}};
}

std::vector<GreedyStep> tokens(std::initializer_list<std::int32_t> ids) {
    std::vector<GreedyStep> steps;
    for (const std::int32_t id : ids) {
        steps.push_back({.token = id});
    }
    return steps;
}

TEST(GreedyGate, TopTwoFindsTheTwoBestTokensAndTheirGap) {
    const std::vector<float> logits = {1.0f, 5.0f, 3.0f, 4.5f};
    const GreedyStep step = top_two(logits);
    EXPECT_EQ(step.token, 1);
    EXPECT_EQ(step.runner_up, 3);
    EXPECT_FLOAT_EQ(step.gap, 0.5f);
}

TEST(GreedyGate, TopTwoBreaksATieByTheLowerIdAndSkipsNan) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> tie = {2.0f, 7.0f, 7.0f, 1.0f};
    EXPECT_EQ(top_two(tie).token, 1);
    EXPECT_EQ(top_two(tie).runner_up, 2);
    EXPECT_EQ(top_two(tie).gap, 0.0f);

    const std::vector<float> with_nan = {nan, 1.0f, 3.0f, nan};
    EXPECT_EQ(top_two(with_nan).token, 2);
    EXPECT_EQ(top_two(with_nan).runner_up, 1);
    EXPECT_FLOAT_EQ(top_two(with_nan).gap, 2.0f);

    const std::vector<float> one = {4.0f};
    EXPECT_EQ(top_two(one).token, 0);
    EXPECT_TRUE(std::isinf(top_two(one).gap));
}

// The steps of a model answer, written as text with its special tokens. Each step gets a
// different runner-up and gap.
std::vector<GreedyStep> answer(const tokenizer::BpeTokenizer& tokenizer, const std::string& text) {
    std::vector<GreedyStep> steps;
    for (const std::int32_t id : *tokenizer.encode(text, true)) {
        const float gap = 0.25f * static_cast<float>(steps.size() + 1);
        steps.push_back({.token = id, .runner_up = id == 33 ? 34 : 33, .gap = gap});
    }
    return steps;
}

TEST(GreedyGate, RecordGreedyKeepsEachStepAndThePrompt) {
    const test::TempDir dir;
    const auto tokenizer = test::byte_tokenizer(dir);
    const auto script = answer(tokenizer, "<|channel|>final<|message|>Hi<|return|>");
    StepModel model(script, tokenizer.vocab_size());
    GreedyCase input{.name = "hi", .prompt = "Hi there", .effort = "high", .date = "2026-01-02"};

    auto run = record_greedy(tokenizer, model.step(), input, 64, std::vector{kReturn});
    ASSERT_TRUE(run) << run.error().describe();
    EXPECT_EQ(run->name, "hi");
    EXPECT_EQ(run->effort, "high");
    ASSERT_EQ(run->steps.size(), script.size()); // the stop token ends the run
    for (std::size_t i = 0; i < script.size(); ++i) {
        EXPECT_EQ(run->steps[i].token, script[i].token) << i;
        EXPECT_EQ(run->steps[i].runner_up, script[i].runner_up) << i;
        EXPECT_FLOAT_EQ(run->steps[i].gap, script[i].gap) << i;
    }

    // The prompt is the harmony conversation with the case's effort and date.
    SessionOptions options;
    options.reasoning_effort = "high";
    options.current_date = "2026-01-02";
    auto text = render_prompt("Hi there", options);
    ASSERT_TRUE(text);
    EXPECT_NE(text->find("Reasoning: high"), std::string::npos);
    EXPECT_EQ(run->prompt_ids, *tokenizer.encode(*text, true));
}

TEST(GreedyGate, RecordGreedyStopsAtTheTokenLimit) {
    const test::TempDir dir;
    const auto tokenizer = test::byte_tokenizer(dir);
    StepModel model(answer(tokenizer, "<|channel|>final<|message|>Hello<|return|>"),
                    tokenizer.vocab_size());
    auto run = record_greedy(tokenizer, model.step(), {.name = "x", .prompt = "x"}, 4, {});
    ASSERT_TRUE(run) << run.error().describe();
    EXPECT_EQ(run->steps.size(), 4u);
}

TEST(GreedyGate, TheSameTokensPass) {
    const auto verdict = compare_greedy(golden(), tokens({5, 7, 9}), 64);
    EXPECT_TRUE(verdict.pass) << verdict.message;
    EXPECT_EQ(verdict.compared, 3u); // the golden run has only 3 tokens
    EXPECT_EQ(verdict.matched, 3u);
    EXPECT_FALSE(verdict.split);
}

TEST(GreedyGate, ASplitToTheRunnerUpAtANearTiePasses) {
    // After the split the texts go apart, so the third token does not count.
    const auto verdict = compare_greedy(golden(), tokens({5, 8, 1}), 64);
    EXPECT_TRUE(verdict.pass) << verdict.message;
    EXPECT_TRUE(verdict.split);
    EXPECT_EQ(verdict.matched, 1u);
    EXPECT_NE(verdict.message.find("token 1"), std::string::npos) << verdict.message;
}

TEST(GreedyGate, ASplitWithAWideGapFails) {
    const auto verdict = compare_greedy(golden(), tokens({6, 7, 9}), 64);
    EXPECT_FALSE(verdict.pass);
    EXPECT_FALSE(verdict.split);
    EXPECT_EQ(verdict.matched, 0u);
    EXPECT_NE(verdict.message.find("token 0"), std::string::npos) << verdict.message;
}

TEST(GreedyGate, ASplitToAnotherTokenThanTheRunnerUpFails) {
    EXPECT_FALSE(compare_greedy(golden(), tokens({5, 3, 9}), 64).pass);
}

TEST(GreedyGate, TheNearTieLimitDecides) {
    // The gap of the second token is 0.0004: below a limit of 0.001, above one of 0.0001.
    EXPECT_TRUE(compare_greedy(golden(), tokens({5, 8, 9}), 64, 1e-3f).pass);
    EXPECT_FALSE(compare_greedy(golden(), tokens({5, 8, 9}), 64, 1e-4f).pass);
}

TEST(GreedyGate, ARunThatEndsEarlyFails) {
    const auto verdict = compare_greedy(golden(), tokens({5, 7}), 64);
    EXPECT_FALSE(verdict.pass);
    EXPECT_EQ(verdict.matched, 2u);
}

TEST(GreedyGate, OnlyTheFirstCountTokensCount) {
    EXPECT_TRUE(compare_greedy(golden(), tokens({5, 7, 1}), 2).pass);
}

TEST(GreedyGate, AGoldenFileReadsBackAsItWasWritten) {
    const test::TempDir dir;
    const std::vector<GreedyCase> cases = {golden(), {.name = "empty", .prompt = "Ciao 😀"}};
    ASSERT_TRUE(write_greedy_cases(dir / "golden.jsonl", cases));

    auto back = read_greedy_cases(dir / "golden.jsonl");
    ASSERT_TRUE(back) << back.error().describe();
    ASSERT_EQ(back->size(), 2u);
    const GreedyCase& first = (*back)[0];
    EXPECT_EQ(first.name, "three");
    EXPECT_EQ(first.effort, "low");
    EXPECT_EQ(first.date, "2026-11-16");
    EXPECT_EQ(first.prompt_ids, golden().prompt_ids);
    ASSERT_EQ(first.steps.size(), 3u);
    EXPECT_EQ(first.steps[1].runner_up, 8);
    EXPECT_EQ(first.steps[1].gap, 0.0004f); // a float survives the round trip exactly
    EXPECT_EQ((*back)[1].prompt, "Ciao 😀");
}

TEST(GreedyGate, APromptsFileHasNoSteps) {
    const test::TempDir dir;
    std::ofstream(dir / "prompts.jsonl")
        << R"({"name":"a","prompt":"One"})" << "\n\n"
        << R"({"name":"b","prompt":"Two","effort":"medium","date":"2026-03-04"})" << "\n";
    auto cases = read_greedy_cases(dir / "prompts.jsonl");
    ASSERT_TRUE(cases) << cases.error().describe();
    ASSERT_EQ(cases->size(), 2u);
    EXPECT_TRUE((*cases)[0].steps.empty());
    EXPECT_EQ((*cases)[0].effort, "low");
    EXPECT_EQ((*cases)[1].effort, "medium");
    EXPECT_EQ((*cases)[1].date, "2026-03-04");
}

TEST(GreedyGate, ABrokenLineNamesItsNumber) {
    const test::TempDir dir;
    std::ofstream(dir / "bad.jsonl") << R"({"name":"a","prompt":"One"})" << "\n"
                                     << R"({"prompt":"Two"})" << "\n";
    auto missing = read_greedy_cases(dir / "bad.jsonl");
    ASSERT_FALSE(missing);
    EXPECT_EQ(missing.error().code, ErrorCode::Format);
    EXPECT_NE(missing.error().message.find("line 2"), std::string::npos);

    std::ofstream(dir / "lengths.jsonl")
        << R"({"name":"a","prompt":"x","prompt_ids":[1],"tokens":[2,3],"runner_up":[4],)"
        << R"("gaps":[0.5,0.5]})" << "\n";
    auto lengths = read_greedy_cases(dir / "lengths.jsonl");
    ASSERT_FALSE(lengths);
    EXPECT_EQ(lengths.error().code, ErrorCode::Format);

    EXPECT_EQ(read_greedy_cases(dir / "none.jsonl").error().code, ErrorCode::NotFound);
}

} // namespace
} // namespace macinfer::generate
