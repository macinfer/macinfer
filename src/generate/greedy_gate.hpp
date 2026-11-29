// The greedy gate (design doc: Correctness and testing, "Greedy generation"; milestone 3).
//
// A greedy run picks the token with the highest logit at each step. So two engines that
// compute the same function write the same tokens. The gate compares the first new tokens
// of a run with golden tokens from a reference run, prompt by prompt.
//
// Two correct engines still round in different places. Where the reference's two best
// tokens almost tie, the other engine can pick the second one, and from there the two texts
// go apart. So a split passes when two things hold at the first different token:
//   - the reference's two best logits differ by less than the near-tie limit, and
//   - the run picked the reference's second-best token.
// After a split the gate stops comparing that prompt, because the inputs now differ.
//
// The golden tokens live in a JSON Lines file, one prompt per line:
//   {"name":"p32","prompt":"Explain how ...","effort":"low","date":"2026-11-16",
//    "prompt_ids":[200006,...],"tokens":[200005,...],"runner_up":[...],"gaps":[2.71,...]}
// tokens[i] is the i-th new token, runner_up[i] the second-best token at that step, and
// gaps[i] the logit of tokens[i] minus the logit of runner_up[i]. A file of prompts only
// (name and prompt, optional effort and date) is the input of the tool that writes the
// golden file (tools/golden).
#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "core/error.hpp"
#include "generate/generate.hpp"
#include "tokenizer/bpe.hpp"

namespace macinfer::generate {

// The design doc's limit for a near tie, on the logits, because the sampler picks by logits.
// It fits two exact paths, which differ only in the rounding of their sums.
inline constexpr float kNearTieGap = 1e-3f;

// The limit for a run that reads its prompt in passes on half inputs (ADR-039). Those inputs
// tip router near ties in some prompt tokens, so a prompt token can use another expert, and
// later logits move (ADR-031). With the 1e-3 limit, the gate then passed or failed by chance.
// A real fault moves the logits by much more than 0.1, and 3.8% of the golden tokens of the
// gate have a gap below 0.1, so the gate still sees a fault.
inline constexpr float kPromptPassNearTieGap = 0.1f;

// One step of a greedy run: the token that it picked, the second-best token, and the
// distance between their logits. A tie gives a gap of 0 and the lower token ID.
struct GreedyStep {
    std::int32_t token = 0;
    std::int32_t runner_up = 0;
    float gap = 0;
};

// One prompt of the gate and the greedy run of one engine on it.
struct GreedyCase {
    std::string name{};
    std::string prompt{};                   // the user message of a harmony conversation
    std::string effort = "low";             // the reasoning effort of the harmony system message
    std::string date = "2026-11-16";        // the date of the system message (ADR-018)
    std::vector<std::int32_t> prompt_ids{}; // the whole harmony prompt as tokens
    std::vector<GreedyStep> steps{};        // the new tokens, the stop token included
};

// The best and the second-best token of one row of logits. NaN values never win.
GreedyStep top_two(std::span<const float> logits);

// Runs the prompt of `input` greedily on `model`, from an empty KV cache, for at most
// max_new_tokens tokens. Returns a copy of `input` with prompt_ids and steps filled in.
Result<GreedyCase> record_greedy(const tokenizer::BpeTokenizer& tokenizer, const ModelStep& model,
                                 const GreedyCase& input, int max_new_tokens,
                                 std::span<const std::int32_t> stop_tokens);

struct GreedyVerdict {
    bool pass = false;
    std::size_t compared = 0; // golden tokens that the run had to match
    std::size_t matched = 0;  // equal tokens from the start
    bool split = false;       // the run took the reference's runner-up at a near tie
    std::string message;      // why the run failed, or where it split; empty otherwise
};

// Compares the first `count` new tokens of a run with the golden run of the same prompt.
GreedyVerdict compare_greedy(const GreedyCase& golden, std::span<const GreedyStep> run,
                             std::size_t count, float near_tie = kNearTieGap);

// Reads a golden file, or a file of prompts only.
Result<std::vector<GreedyCase>> read_greedy_cases(const std::filesystem::path& path);
Status write_greedy_cases(const std::filesystem::path& path, std::span<const GreedyCase> cases);

} // namespace macinfer::generate
