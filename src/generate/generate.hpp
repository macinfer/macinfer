// The token loop of text generation (design doc: Benchmark against other engines,
// "Metrics"; milestone 3).
//
// One generation has two phases:
//   prefill  The model reads the whole prompt in one call and returns the logits of the
//            last prompt token. The sampler picks the first new token from them.
//   decode   The model reads the token that it just produced and returns the logits for
//            the next one. One call per new token.
// The loop ends at a stop token, at the token limit, or when the caller asks.
//
// The model is a plain function here, so this file does not depend on the forward pass.
// The gpt-oss forward pass provides it later; the tests use a scripted model.
//
// The speeds follow the design doc's metrics. Prefill speed is prompt tokens divided by the
// prefill time. Decode speed counts only the tokens after the first one, because the first
// token comes out of the prefill call. So 256 new tokens are 255 decode calls.
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "sampler/sampler.hpp"

namespace macinfer::generate {

// Reads new tokens and returns the logits of the last one: one value per vocabulary entry.
// The span must stay valid until the next call. On Apple silicon it can point straight
// into the shared Metal buffer that the GPU wrote.
using ModelStep =
    std::function<Result<std::span<const float>>(std::span<const std::int32_t> tokens)>;

// Called after each new token, the stop token included. Return false to stop.
using OnToken = std::function<bool(std::int32_t token)>;

struct GenerateOptions {
    int max_new_tokens = 256;
    std::vector<std::int32_t> stop_tokens; // generation_config.json "eos_token_id"
    sampler::SamplerConfig sampling;
};

enum class StopReason { StopToken, MaxTokens, Caller };

struct GenerateStats {
    int prompt_tokens = 0;
    int new_tokens = 0;
    double prefill_seconds = 0; // the prompt call and the first sample: time to first token
    double decode_seconds = 0;  // every later model call and sample

    double prefill_tokens_per_second() const;
    double decode_tokens_per_second() const; // (new_tokens - 1) / decode_seconds
};

struct GenerateResult {
    std::vector<std::int32_t> tokens; // the new tokens, with the stop token at the end
    StopReason stop = StopReason::MaxTokens;
    GenerateStats stats;
};

Result<GenerateResult> generate(const ModelStep& model, std::span<const std::int32_t> prompt,
                                const GenerateOptions& options, const OnToken& on_token = {});

} // namespace macinfer::generate
