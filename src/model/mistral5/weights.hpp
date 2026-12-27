// Reads Mistral 5 weights from a consolidated safetensors checkpoint or a MacInfer repack
// (design doc: Models and weight formats).
//
// Release checkpoints store text sublayers as `layers.<sublayer>.*` (BF16 fixed projections,
// BF16/F32 norms and logits, and packed MXFP4 U8 routed experts with E8M0 U8 scales). Vision
// tensors, MTP drafter tensors (`mtp_*`), and optional NVIDIA MXFP8 hint scales
// (`*.qscale_weight`, `*.qscale_act`) are ignored and excluded from the repack.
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
#include "model/mistral5/config.hpp"
#include "model/mistral5/layer.hpp"
#include "model/tensor_store.hpp"

namespace macinfer::mistral5 {

// The stored parts of one routed expert in experts.bin, in the order of use.
inline constexpr std::array<std::string_view, 4> kExpertParts{"w1.weight", "w1.weight_scale",
                                                              "w2.weight", "w2.weight_scale"};

// Repack specification for Mistral 5 (experts/repack.hpp).
// Dense FFN sublayers and standalone mixers stay in fixed.safetensors. MoE sublayers pack one
// contiguous record per expert into experts.bin, with the four MXFP4 parts of kExpertParts on
// 4 KiB boundaries. Vision, MTP, and qscale_weight tensors are left out of both output files.
experts::RepackSpec repack_spec(const Mistral5Config& config);

// Mapped routed experts of a Mistral 5 repack (experts.bin + experts.json).
class RepackedExperts {
public:
    static Result<RepackedExperts> open(const std::filesystem::path& dir,
                                        const Mistral5Config& config);

    // Returns the bytes of one part of one expert in MoE sublayer `ffn_sublayer`.
    std::span<const std::uint8_t> part(int ffn_sublayer, int expert, std::size_t part) const;
    // Returns the index inside experts.json for `ffn_sublayer`, or -1 if not an MoE sublayer.
    int expert_layer_index(int ffn_sublayer) const;
    std::uint64_t slot_size() const { return index_.slot_size(); }

private:
    RepackedExperts() = default;

    experts::ExpertIndex index_;
    MappedFile data_;
    std::vector<int> sublayer_to_index_;     // sublayer -> index in index_.layers, or -1
    std::array<std::uint64_t, 4> offsets_{}; // byte offset of each part inside one record
    std::array<std::uint64_t, 4> sizes_{};   // byte size of each part inside one record
};

class BlockWeightStore {
public:
    static Result<BlockWeightStore> load(const TensorLookup& lookup, const Mistral5Config& config,
                                         int block_index, FileMaps* maps = nullptr,
                                         const RepackedExperts* experts = nullptr,
                                         bool load_experts = true);

    const BlockWeights& weights() const { return weights_; }
    std::uint64_t size_bytes() const { return buffers_.size_bytes(); }

private:
    BlockWeightStore() = default;

    TensorBuffers buffers_;
    BlockWeights weights_;
};

struct ModelWeights {
    Bf16Matrix embed;                     // [vocab][hidden]
    std::span<const float> readout_logit; // [num_streams]
    std::span<const float> norm;          // [hidden]
    Bf16Matrix head;                      // [vocab][hidden]
};

class ModelWeightStore {
public:
    static Result<ModelWeightStore> load(const TensorLookup& lookup, const Mistral5Config& config,
                                         FileMaps* maps = nullptr);

    const ModelWeights& weights() const { return weights_; }
    std::uint64_t size_bytes() const { return buffers_.size_bytes(); }

private:
    ModelWeightStore() = default;

    TensorBuffers buffers_;
    ModelWeights weights_;
};

} // namespace macinfer::mistral5
