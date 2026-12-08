// Reads the weights of GLM-5.3-Flash from its FP8 release checkpoint or repack (design doc: Models
// and weight formats). Stage 2 of issue #26 loads text tensors for the CPU reference, and Stage 3
// adds the repack layout and RepackedExperts loader.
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
// are ignored by the text loader and left out of the repack.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "core/file_io.hpp"
#include "experts/expert_file.hpp"
#include "experts/repack.hpp"
#include "model/glm5_next/config.hpp"
#include "model/glm5_next/layer.hpp"
#include "model/tensor_store.hpp"

namespace macinfer::glm5_next {

inline constexpr std::string_view kTextPrefix = "model.language_model.";
inline constexpr std::string_view kVisionPrefix = "model.visual.";
inline constexpr std::string_view kMtpPrefix = "mtp.";

// The stored parts of a routed expert, in the order of use: each matrix's FP8 codes, then its
// float32 block scales.
inline constexpr std::array<std::string_view, 6> kExpertParts{
    "gate_proj.weight",         "gate_proj.weight_scale_inv", "up_proj.weight",
    "up_proj.weight_scale_inv", "down_proj.weight",           "down_proj.weight_scale_inv"};

// The repack specification of GLM-5.3-Flash (experts/repack.hpp). Dense layers (0 to 2 in the
// release) stay in fixed.safetensors. MoE layers (3 to 44) pack one contiguous record per expert
// into experts.bin, with the six parts of kExpertParts on 4 KiB boundaries. Vision tensors and
// MTP drafter layers (layer >= num_layers) stay out of both output files.
experts::RepackSpec repack_spec(const Glm5NextConfig& config);

// The routed experts of a repack: experts.bin mapped into memory, with the index of experts.json.
class RepackedExperts {
public:
    // Opens <dir>/experts.json and maps <dir>/experts.bin. Makes sure that every MoE layer's parts
    // match the configuration.
    static Result<RepackedExperts> open(const std::filesystem::path& dir,
                                        const Glm5NextConfig& config);

    // The bytes of one part of one expert, a span into the mapped file. layer is the model layer
    // index (must be an MoE layer). part is an index into kExpertParts.
    std::span<const std::uint8_t> part(int layer, int expert, std::size_t part) const;
    // The index of model layer inside experts.json, or -1 for a dense layer.
    int expert_layer_index(int layer) const;
    std::uint64_t slot_size() const { return index_.slot_size(); }

private:
    RepackedExperts() = default;

    experts::ExpertIndex index_;
    MappedFile data_;
    std::vector<int> layer_to_index_;        // model layer -> index in index_.layers, or -1
    std::array<std::uint64_t, 6> offsets_{}; // byte offset of each part inside a record
    std::array<std::uint64_t, 6> sizes_{};   // byte size of each part inside a record
};

class LayerWeightStore {
public:
    // Reads every tensor of the layer and checks its dtype and shape against the config.
    // maps: keep the large tensors in the mapped files, which must outlive the store.
    // experts: take routed experts of MoE layers from a repack, which must outlive the store.
    static Result<LayerWeightStore> load(const TensorLookup& lookup, const Glm5NextConfig& config,
                                         int layer, FileMaps* maps = nullptr,
                                         const RepackedExperts* experts = nullptr);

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
