// The DSpark drafter of DeepSeek-V4 on the CPU (design doc: Models and weight formats). It
// ports DSparkBlock, DSparkAttention and Transformer.forward_spec of DeepSeek's reference code
// (inference/model.py). The engine does not decode with it (ADR-041). bench_v4_dspark uses it
// to measure how often its drafts are right before speculative decoding gets built (ADR-063).
//
// The drafter guesses block_size tokens at once from two inputs:
//
//   main_hidden  the main model's state at each position: the mean of the hc streams after
//                each target layer, one target after the other (dspark_main_hidden()).
//   next token   the main model's own next token, at the position after the last one.
//
// observe() takes main_hidden of each position in order. It makes one vector of it,
// main_x = main_norm(main_proj(main_hidden)). From main_x, each stage writes a key-value row
// into its window ring of sliding_window rows, as the attention of a window layer does with
// its own input.
//
// draft() runs a block of block_size tokens: the next token, then noise tokens, at the
// block_size positions after the last observed one. Each stage is a decoder layer
// (layer.hpp) with its own attention, experts and hyper-connections. Its attention reads the
// window ring and the kv rows of the whole block: a block token also sees the tokens after it.
// After the last stage, the main model's output head gives one row of logits per position.
// The Markov head then adds a bias that comes from the token before the position: the next
// token for position 0, and the draft of position i - 1 for position i. The draft of a
// position is its largest logit, so the drafts are made one after the other. A confidence
// head gives one value per draft, from the position's hidden state and the Markov head's
// embedding of the token before it.
//
// Speed. The drafter multiplies its dense matrices with one to five tokens, thousands of
// times. So create() decodes them to float32 once: for DeepSeek-V4-Flash that takes about
// 3.9 GB, the output head 2.1 GB of it. The routed experts stay FP4 in the mapped checkpoint,
// and the experts of a stage run in parallel (moe.hpp).
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "model/deepseek_v4/config.hpp"
#include "model/deepseek_v4/weights.hpp"

namespace macinfer::deepseek_v4 {

// The drafter's input at one position, from the token's streams after every layer of the main
// model: layer_streams [num_layers][hc][hidden]. Writes out [targets][hidden]: for each target
// layer, the mean of its hc streams, as h.mean(dim=2) of Transformer.forward.
void dspark_main_hidden(const DeepseekV4Config& config, std::span<const float> layer_streams,
                        std::span<float> out);

struct DsparkDraft {
    std::vector<std::int32_t> tokens;  // [block_size]: the draft for each block position
    std::vector<float> confidence;     // [block_size]: the confidence head's value per draft
    std::vector<std::int32_t> experts; // [stages][block_size][experts_per_token]
};

class DsparkDrafter {
public:
    // weights and the files behind lookup must outlive the drafter. lookup finds the
    // embedding: the drafter reads one row for each block token.
    static Result<DsparkDrafter> create(const DeepseekV4Config& config,
                                        const DsparkWeights& weights, const TensorLookup& lookup);
    ~DsparkDrafter();
    DsparkDrafter(DsparkDrafter&&) noexcept;
    DsparkDrafter& operator=(DsparkDrafter&&) noexcept;

    // main_hidden of `position`: [targets * hidden]. The positions come in order from 0.
    Status observe(std::span<const float> main_hidden, std::int64_t position);
    // The drafts of the block after the last observed position p: next_token at p + 1, then
    // block_size - 1 noise tokens. Needs one observed position or more.
    Result<DsparkDraft> draft(std::int32_t next_token);
    // Starts a new sequence at position 0.
    void reset();

    // The positions observed so far.
    std::int64_t observed() const;
    // The logits of the last draft with the Markov bias: [block_size][vocab]. For tests.
    std::span<const float> last_logits() const;

private:
    struct State;
    explicit DsparkDrafter(std::unique_ptr<State> state);

    std::unique_ptr<State> state_;
};

} // namespace macinfer::deepseek_v4
