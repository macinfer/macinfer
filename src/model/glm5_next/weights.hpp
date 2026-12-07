// Reads the weights of GLM-5.3-Flash from its FP8 release checkpoint (design doc: Models and
// weight formats). Stage 2 of issue #26 loads text tensors for the CPU reference.
//
// Release checkpoint names:
//   model.language_model.embed_tokens.weight                     BF16 [vocab, hidden]
//   model.language_model.norm.weight                             BF16 [hidden]
//   lm_head.weight                                               BF16 [vocab, hidden]
//   model.language_model.layers.<i>.hc_{attn,ffn}_{fn,base,scale}
//   model.language_model.layers.<i>.self_attn.*                  KDA (BF16+F32) or DSA (FP8+BF16)
//   model.language_model.layers.<i>.mlp.*                        dense FP8 MLP (0..2) or MoE
//   (3..44)
//
// Vision tensors (model.visual.*) and MTP drafter layers (layer >= num_layers, e.g. layers.45.*)
// are ignored by the text loader.
#pragma once

#include <cstdint>
#include <string_view>

#include "core/error.hpp"
#include "model/glm5_next/config.hpp"
#include "model/glm5_next/layer.hpp"
#include "model/tensor_store.hpp"

namespace macinfer::glm5_next {

inline constexpr std::string_view kTextPrefix = "model.language_model.";
inline constexpr std::string_view kVisionPrefix = "model.visual.";

class LayerWeightStore {
public:
    static Result<LayerWeightStore> load(const TensorLookup& lookup, const Glm5NextConfig& config,
                                         int layer, FileMaps* maps = nullptr);

    const LayerWeights& weights() const { return weights_; }
    std::uint64_t size_bytes() const { return buffers_.size_bytes(); }

private:
    LayerWeightStore() = default;

    TensorBuffers buffers_;
    LayerWeights weights_;
};

struct ModelWeights {
    Bf16Matrix embed;            // [vocab][hidden]
    std::span<const float> norm; // [hidden]
    Bf16Matrix head;             // [vocab][hidden]
};

class ModelWeightStore {
public:
    static Result<ModelWeightStore> load(const TensorLookup& lookup, const Glm5NextConfig& config,
                                         FileMaps* maps = nullptr);

    const ModelWeights& weights() const { return weights_; }
    std::uint64_t size_bytes() const { return buffers_.size_bytes(); }

private:
    ModelWeightStore() = default;

    TensorBuffers buffers_;
    ModelWeights weights_;
};

} // namespace macinfer::glm5_next
