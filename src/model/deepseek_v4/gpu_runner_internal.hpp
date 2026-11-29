// The parts of the DeepSeek-V4 GPU runner that its two source files share: the GPU addresses
// of a layer's weights and caches, and small helpers. gpu_runner.cpp holds the decode path,
// gpu_runner_prompt.cpp the prompt passes (ADR-053). Only these two files include it.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "model/deepseek_v4/gpu_runner.hpp"

namespace macinfer::deepseek_v4 {

inline constexpr std::size_t kThreads = 256; // threadgroup size of the element-wise kernels
// The bytes of one value in the window rings and the compressed entries: bfloat16, the format
// of the reference's cache (ADR-082). The rows are built in float32 and converted.
inline constexpr std::size_t kCacheValueBytes = 2;
inline constexpr std::uint32_t kKvBlock = 64; // the FP8 round trip of a kv row works on 64
// The CPU polls the timeline for up to this long while a command buffer runs, then sleeps.
// A sleeping thread wakes up about 0.1 ms after the GPU signals (ADR-021). A longer poll
// costs GPU speed: with 2 ms, the GPU's busy time per token rose by half on the M5 Pro,
// probably because CPU and GPU share one power budget (ADR-051).
inline constexpr auto kSpin = std::chrono::microseconds(200);

// Prompt passes (ADR-053): the attention runs in sub-batches of this many tokens, and the
// experts' scratch holds this many rows of (token, expert) choices. A group holds at most one
// row per token, so the scratch holds at least prompt_pass_tokens rows. On the M5 Pro, a
// scratch of 4,096 rows made a 2,048-token pass read 5% more than one of 8,192: smaller chunks
// leave less room for the next layer's guesses.
inline constexpr std::uint32_t kPassSubTokens = 512;
inline constexpr std::uint32_t kPassExpertRows = 8192;

inline std::size_t groups_of(std::size_t values, std::size_t per_group = kThreads) {
    return (values + per_group - 1) / per_group;
}

inline std::uint32_t u32(std::int64_t value) {
    return static_cast<std::uint32_t>(value);
}

// The score by which the router picks each expert, as MoE::route() computes it from the
// logits: the score function, plus the bias that steers the choice.
inline void rank_scores(ScoreFunction function, std::span<const float> logits,
                        std::span<const float> bias, std::span<float> out) {
    float best = logits[0];
    for (const float x : logits) {
        best = std::max(best, x);
    }
    float sum = 0.0f;
    for (std::size_t e = 0; e < logits.size(); ++e) {
        const float x = logits[e];
        switch (function) {
        case ScoreFunction::Softmax:
            out[e] = std::exp(x - best);
            sum += out[e];
            break;
        case ScoreFunction::Sigmoid:
            out[e] = 1.0f / (1.0f + std::exp(-x));
            break;
        case ScoreFunction::SqrtSoftplus:
            out[e] = std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x)));
            break;
        }
    }
    for (std::size_t e = 0; e < logits.size(); ++e) {
        out[e] = (function == ScoreFunction::Softmax ? out[e] / sum : out[e]) + bias[e];
    }
}

template <class T> inline MTL::GPUAddress GpuRunner::param(const T& value) {
    auto address = params_->push(value);
    // The arena has room for several tokens' parameters, and forward() resets it per token.
    return address ? *address : 0;
}

struct GpuRunner::CompressorGpu {
    MTL::GPUAddress wkv = 0;   // BF16 [width][hidden]
    MTL::GPUAddress wgate = 0; // BF16 [width][hidden]
    MTL::GPUAddress ape = 0;   // F32 [ratio][width]
    MTL::GPUAddress norm = 0;  // BF16 [dim]
    MTL::GPUAddress state_kv = 0;
    MTL::GPUAddress state_score = 0;
    MTL::GPUAddress entries = 0; // bfloat16 [max_context / ratio][dim]
    std::uint32_t ratio = 0;
    std::uint32_t dim = 0;
    std::uint32_t width = 0; // dim, or 2 * dim for the overlapping chunks of ratio 4
    std::uint32_t rows = 0;  // ratio, or 2 * ratio
    bool rotate = false;     // the indexer's: Hadamard and FP4 instead of FP8
    std::int64_t chunk = -1; // the chunk to emit in this pass, or -1
};

struct GpuRunner::LayerGpu {
    struct Fp8 {
        MTL::GPUAddress codes = 0;
        MTL::GPUAddress scales = 0;
        std::uint32_t rows = 0;
        std::uint32_t cols = 0;
    };
    AttentionKind kind = AttentionKind::Window;
    bool hash = false;
    MTL::GPUAddress hc_attn_fn = 0, hc_attn_base = 0, hc_attn_scale = 0;
    MTL::GPUAddress hc_ffn_fn = 0, hc_ffn_base = 0, hc_ffn_scale = 0;
    MTL::GPUAddress attn_norm = 0, ffn_norm = 0, q_norm = 0, kv_norm = 0, sink = 0;
    Fp8 wq_a, wq_b, wkv, wo_a, wo_b;
    CompressorGpu compressor;
    CompressorGpu index_compressor;
    Fp8 index_wq_b;
    MTL::GPUAddress weights_proj = 0;
    MTL::GPUAddress gate = 0, gate_bias = 0, tid2eid = 0;
    // The matrix that the prefetch runs for this layer's guess: the guess predictor's, or the
    // router's own (ADR-064).
    MTL::GPUAddress guess = 0;
    Fp8 shared_w1, shared_w2, shared_w3;
    MTL::GPUAddress ring = 0; // the window's kv: bfloat16 [sliding_window][head_dim]
};

} // namespace macinfer::deepseek_v4
