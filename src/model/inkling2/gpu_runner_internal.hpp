// The parts of the Inkling-2-Mini GPU runner that its two source files share: the GPU
// addresses of a layer's weights and of a layer run's caches, and small helpers.
// gpu_runner.cpp holds the decode path, gpu_runner_prompt.cpp the prompt passes (ADR-074).
// Only these two files include it.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "kernels/inkling2_params.h"
#include "model/inkling2/gpu_runner.hpp"

namespace macinfer::inkling2 {

inline constexpr std::size_t kThreads = 256; // threadgroup size of the element-wise kernels
inline constexpr std::size_t kRowsPerGroup = MACINFER_INKLING2_ROWS_PER_GROUP;
// The bytes of one value in the KV caches: bfloat16, the format of the reference's cache
// (ADR-080). The arithmetic of the kernels stays float32.
inline constexpr std::size_t kCacheValueBytes = 2;
// The CPU polls the timeline for this long while a command buffer runs, then sleeps, as the
// DeepSeek-V4 runner does (ADR-051).
inline constexpr auto kSpin = std::chrono::microseconds(200);

// Prompt passes (ADR-074): the experts' scratch holds this many rows of (token, expert)
// choices, as in the DeepSeek-V4 runner (ADR-053). A group holds at most one row per token.
inline constexpr std::uint32_t kPromptExpertRows = 8192;

inline std::size_t groups_of(std::size_t values, std::size_t per_group = kThreads) {
    return (values + per_group - 1) / per_group;
}

inline std::uint32_t u32(std::int64_t value) {
    return static_cast<std::uint32_t>(value);
}

template <class T> inline MTL::GPUAddress GpuRunner::param(const T& value) {
    auto address = params_->push(value);
    // The arena holds a token's parameters many times over, and forward() resets it.
    return address ? *address : 0;
}

// The GPU addresses of one layer's weights. A loop layer's runs share them.
struct GpuRunner::LayerGpu {
    bool global = false;
    bool nvfp4 = true; // the experts' format, from the repack
    // The block-residual queries: [1 or 3][hidden], 0 for layer 0, and [hidden].
    MTL::GPUAddress attn_query = 0, mlp_query = 0;
    // BF16 norm weights: attn_norm in window layers, q, k and v norms in global layers.
    MTL::GPUAddress attn_norm = 0, q_norm = 0, k_norm = 0, v_norm = 0, mlp_norm = 0;
    // BF16 matrices of the attention.
    MTL::GPUAddress wq = 0, wk = 0, wv = 0, wr = 0, gate = 0, wo = 0, sink = 0;
    MTL::GPUAddress k_taps = 0, v_taps = 0; // global layers: [kv_heads * taps][hidden]
    // Float32: the scales of the length limits and the relative profiles [rel_dim][extent].
    MTL::GPUAddress q_scale = 0, rel_scale = 0, rel_proj = 0;
    // The relative profiles transposed, [extent][rel_dim], for the tiled attention (ADR-075).
    MTL::GPUAddress rel_profiles = 0;
    // Float32 convolution weights: [channels][taps] in window layers, [taps][channels] in
    // global layers.
    MTL::GPUAddress k_conv = 0, v_conv = 0, attn_conv = 0, mlp_conv = 0;
    MTL::GPUAddress router = 0;      // BF16 [experts][hidden]
    MTL::GPUAddress router_bias = 0; // F32 [experts]
    std::vector<float> bias;         // the same bias for the CPU, which ranks the guesses
    // Loop layers: the message gates of the query, key, value and expert inputs, BF16.
    std::array<MTL::GPUAddress, 4> gate_down{}, gate_forget{}, gate_gain{};
    // NVFP4: amax[expert] / outer_scale_denominator of w13 and w2, for the products.
    std::array<std::vector<float>, 2> factors;
    // The parts of an expert record (experts.json).
    std::array<std::uint64_t, 4> part_offsets{};
};

// The GPU addresses of one layer run's caches and states.
struct GpuRunner::RunGpu {
    int layer = 0;
    int pass = 0;
    bool global = false;
    std::uint32_t rows = 0;               // the rows of the KV cache: the window, or max_context
    MTL::GPUAddress keys = 0, values = 0; // bfloat16 [rows][kv_heads * head_dim]
    // The convolution states: the last taps - 1 inputs.
    MTL::GPUAddress k_state = 0, v_state = 0, attn_state = 0, mlp_state = 0;
    // For the CPU: the keys, then the values, then the four states, all next to each other.
    std::byte* keys_data = nullptr;
    std::size_t cache_bytes = 0; // the bytes of the keys, and again of the values
    std::byte* states = nullptr;
    std::size_t state_bytes = 0;
};

} // namespace macinfer::inkling2
