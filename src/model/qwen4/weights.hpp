// Reads the weights of Qwen 4 from the FP8 release's checkpoint (design doc: Models and
// weight formats). Milestone 11 loads them for the CPU reference.
//
// The release names every text tensor "model.language_model.<name>", and the output head
// "lm_head.weight":
//
//   layers.<i>.attn_hyper_connection.*      the gated residual before the attention block:
//   layers.<i>.mlp_hyper_connection.*       hc_norm, input_mix_weight_down and _up,
//                                           block_inject_weight
//   layers.<i>.linear_attn.*                the Gated DeltaNet: in_proj_qkv, in_proj_z,
//                                           in_proj_b, in_proj_a, conv1d, A_log, dt_bias,
//                                           norm, out_proj
//   layers.<i>.self_attn.*                  the sparse attention: q_proj, k_proj, v_proj,
//                                           o_proj, q_norm, k_norm, and the indexer's
//                                           index_qk_proj, q_layernorm and k_layernorm
//   layers.<i>.mlp.gate                     the router
//   layers.<i>.mlp.experts.<e>.<part>       gate_proj, up_proj and down_proj: FP8 weight and
//                                           float32 weight_scale_inv
//   layers.<i>.mlp.shared_expert.*          the shared expert, and shared_expert_gate
//   layers.<i>.ple.*                        the n-gram layer: the table in shards
//                                           (ple_embedding.ngram_embedding.shard_<k>.weight)
//                                           with one weight_scale, the hash constants, and
//                                           key_proj, value_proj, the norms and conv1d
//   hyper_connection_mixer.*                the last mix of the streams
//
// The engine reads the text model only: the vision tower (model.visual.*) and the
// multi-token prediction layer (mtp.*) stay in the checkpoint. The loader decodes the small
// tensors to float32. The large ones stay in their stored format, as copies or as spans into
// the mapped files (FileMaps).
//
// The experts can also come from a repack (experts/repack.hpp): one record per expert in
// experts.bin, and the text tensors that stay in RAM in fixed.safetensors. The n-gram table
// (20.5 GB for Qwen4-35B-A3B, of which a token reads 16 rows) goes into its own file,
// ngram.safetensors, with the release's names: fixed.safetensors keeps only what is resident.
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
#include "model/qwen4/config.hpp"
#include "model/qwen4/layer.hpp"
#include "model/tensor_store.hpp"

namespace macinfer::qwen4 {

// The prefix of every text tensor of the release.
inline constexpr std::string_view kTextPrefix = "model.language_model.";
// The tensors that the engine does not read: the vision tower and the multi-token
// prediction layer.
inline constexpr std::string_view kVisionPrefix = "model.visual.";
inline constexpr std::string_view kMtpPrefix = "mtp.";

// The stored parts of an expert, in the order of use: each matrix's FP8 codes, then its
// float32 block scales.
inline constexpr std::array<std::string_view, 6> kExpertParts{
    "gate_proj.weight",         "gate_proj.weight_scale_inv", "up_proj.weight",
    "up_proj.weight_scale_inv", "down_proj.weight",           "down_proj.weight_scale_inv"};

// The repack of Qwen 4 (experts/repack.hpp). The release stores one tensor per layer,
// expert and part, for example "model.language_model.layers.3.mlp.experts.17.up_proj.weight".
// A record holds the six parts of kExpertParts: for Qwen4-35B-A3B, 3 MiB of codes and 768
// bytes of scales, each part on a 4 KiB boundary.
experts::RepackSpec repack_spec(const Qwen4Config& config);

// The file of the repack that holds the n-gram table.
inline constexpr std::string_view kNgramFile = "ngram.safetensors";

// True for the tensors of the n-gram table: its shards and its scale.
bool is_ngram_table(std::string_view name);

// Writes <out_dir>/ngram.safetensors with the n-gram table of the checkpoint, unchanged.
// macinfer-repack runs it before the repack, whose experts.json comes last and marks a
// complete repack. repack_spec() leaves the table out of fixed.safetensors.
Status write_ngram_table(const Checkpoint& checkpoint, const std::filesystem::path& out_dir);

// Compares every byte of <out_dir>/ngram.safetensors with the checkpoint.
Status verify_ngram_table(const Checkpoint& checkpoint, const std::filesystem::path& out_dir);

// The lookup of a repack: fixed.safetensors first, then ngram.safetensors. Both files must
// outlive the lookup.
TensorLookup repack_lookup(const SafetensorsFile& fixed, const SafetensorsFile& ngram);

// The experts of a repack: experts.bin mapped into memory, with the index of experts.json.
class RepackedExperts {
public:
    // Opens <dir>/experts.json and maps <dir>/experts.bin. Checks the parts of every layer
    // against the configuration.
    static Result<RepackedExperts> open(const std::filesystem::path& dir,
                                        const Qwen4Config& config);

    // The bytes of one part of one expert, a span into the mapped file. part: an index into
    // kExpertParts.
    std::span<const std::uint8_t> part(int layer, int expert, std::size_t part) const;
    std::uint64_t slot_size() const { return index_.slot_size(); }

private:
    RepackedExperts() = default;

    experts::ExpertIndex index_;
    MappedFile data_;
    std::array<std::uint64_t, 6> offsets_{}; // the place of each part inside a record
    std::array<std::uint64_t, 6> sizes_{};
};

class LayerWeightStore {
public:
    // Reads every tensor of the layer and checks its dtype and shape against the config.
    // maps: keep the large tensors in the mapped files, which must outlive the store.
    // experts: take the experts from a repack, which must outlive the store. Then the
    // lookup needs no expert tensors: it can be the repack's fixed.safetensors.
    static Result<LayerWeightStore> load(const TensorLookup& lookup, const Qwen4Config& config,
                                         int layer, FileMaps* maps = nullptr,
                                         const RepackedExperts* experts = nullptr);

    // Spans into the store or the mapped files. They stay valid while the store lives, also
    // after a move.
    const LayerWeights& weights() const { return weights_; }
    std::uint64_t size_bytes() const { return buffers_.size_bytes(); }

private:
    LayerWeightStore() = default;

    TensorBuffers buffers_;
    LayerWeights weights_;
};

// The weights outside the layers.
struct ModelWeights {
    Bf16Matrix embed;               // [vocab][hidden]
    GatedResidualWeights final_mix; // no injection
    Bf16Matrix head;                // [vocab][hidden]
};

class ModelWeightStore {
public:
    static Result<ModelWeightStore> load(const TensorLookup& lookup, const Qwen4Config& config,
                                         FileMaps* maps = nullptr);

    const ModelWeights& weights() const { return weights_; }
    std::uint64_t size_bytes() const { return buffers_.size_bytes(); }

private:
    ModelWeightStore() = default;

    TensorBuffers buffers_;
    ModelWeights weights_;
};

} // namespace macinfer::qwen4
