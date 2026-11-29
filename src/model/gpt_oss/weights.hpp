// The gpt-oss weights by role, and the decode byte budget (design doc: Models and weight
// formats; Speed roadmap, "Kernels at the memory limit").
//
// bind_weights() looks up every fixed tensor that the forward pass will read and checks
// its dtype and shape against config.json. The forward pass then works with these handles
// and never looks up a name. The forward pass itself needs the Metal kernels, which need
// the Metal compiler, so it is not here yet.
//
// decode_byte_budget() counts the bytes that one decode step reads. At batch 1 decode is
// bound by memory bandwidth, so bytes per token divided by bandwidth is the speed limit.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "model/gpt_oss/config.hpp"
#include "model/weights.hpp"

namespace macinfer::gpt_oss {

struct LayerWeights {
    const WeightTensor* input_norm = nullptr;
    const WeightTensor* post_attention_norm = nullptr;
    const WeightTensor* q_weight = nullptr;
    const WeightTensor* q_bias = nullptr;
    const WeightTensor* k_weight = nullptr;
    const WeightTensor* k_bias = nullptr;
    const WeightTensor* v_weight = nullptr;
    const WeightTensor* v_bias = nullptr;
    const WeightTensor* o_weight = nullptr;
    const WeightTensor* o_bias = nullptr;
    const WeightTensor* sinks = nullptr; // one learned attention sink per head
    const WeightTensor* router_weight = nullptr;
    const WeightTensor* router_bias = nullptr;
};

struct GptOssWeights {
    const WeightTensor* embedding = nullptr;
    const WeightTensor* final_norm = nullptr;
    const WeightTensor* lm_head = nullptr;
    std::vector<LayerWeights> layers;
};

Result<GptOssWeights> bind_weights(const WeightStore& store, const GptOssConfig& config);

struct DecodeByteBudget {
    std::uint64_t attention = 0; // q, k, v and o projections with biases, all layers
    std::uint64_t routers = 0;
    std::uint64_t norms = 0;
    std::uint64_t experts = 0; // experts_per_token expert payloads per layer
    std::uint64_t lm_head = 0;
    std::uint64_t embedding_row = 0; // one row of the embedding table
    std::uint64_t total() const {
        return attention + routers + norms + experts + lm_head + embedding_row;
    }
};

// tensor_bytes gives the byte size of a checkpoint tensor by name, or nothing when it is
// missing. The expert payload per expert is the sum of its six parts. The KV cache reads
// are not counted: they grow with the context.
Result<DecodeByteBudget> decode_byte_budget(
    const GptOssConfig& config,
    const std::function<std::optional<std::uint64_t>(std::string_view)>& tensor_bytes);

} // namespace macinfer::gpt_oss
