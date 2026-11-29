// Reads the weights of Inkling-2-Mini from the release's checkpoint (design doc: Models and
// weight formats). Milestone 10 loads them for the CPU reference (ADR-066).
//
// The release names every text tensor "model.llm.<name>", with Thinking Machines' names,
// for example "layers.3.attn.wq_du.weight". transformers renames them at load time
// (conversion_mapping.py, "inkling2_loop_text"). The names below are the release's:
//
//   layers.<i>.attn.wq_du, wk_dv, wv_dv     the query, key and value projections
//   layers.<i>.attn.wr_du, rel_logits_proj  the relative states and their profiles
//   layers.<i>.attn.gate_attn, wo_ud        the output gate and the output projection
//   layers.<i>.attn.k_sconv, v_sconv        the key and value convolutions: "weight" in
//                                           window layers, "static_w" and "weight_proj" in
//                                           global layers
//   layers.<i>.attn_sconv, mlp_sconv        the convolutions of the two outputs
//   layers.<i>.controllers.<part>           the message gates of the loop layers, with
//                                           part "attn" for the queries, "k", "v", "mlp"
//   attn_res.attn_queries.<i>               the attention mix of layer i + 1
//   attn_res.mlp_queries.<i>, output_query  the expert mix of layer i, and the last mix
//   middle_cycle_cross_pass_queries         the query and expert messages of each loop
//                                           layer, then its key and value messages in
//   middle_cycle_cross_pass_kv_queries      this second tensor
//
// Formats: the dense weights are BF16, the block-residual queries and the router bias
// float32. The experts are NVFP4 or MXFP8 per layer: the loader reads the format from the
// dtype of the stored codes. The loader decodes the small tensors to float32. The large ones
// stay in their stored format, as copies or as spans into the mapped files (FileMaps).
//
// The experts can also come from a repack (experts/repack.hpp, ADR-068): one record per
// expert in experts.bin, and every other text tensor in fixed.safetensors.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "core/file_io.hpp"
#include "experts/expert_file.hpp"
#include "experts/repack.hpp"
#include "model/inkling2/config.hpp"
#include "model/inkling2/layer.hpp"
#include "model/inkling2/linear.hpp"
#include "model/tensor_store.hpp"

namespace macinfer::inkling2 {

// The prefix of every text tensor of the release.
inline constexpr std::string_view kTextPrefix = "model.llm.";
// The prefix of the vision tower's tensors. The engine runs the text model only (ADR-066).
inline constexpr std::string_view kVisionPrefix = "model.visual.";

enum class ExpertFormat { Nvfp4, Mxfp8 };

// The stored parts of an expert, in the order of use: the gate and up matrix, then the down
// matrix, each as its codes and then its scales. Both formats use these names. Only the
// dtypes and the sizes differ.
inline constexpr std::array<std::string_view, 4> kExpertParts{"w13_weight", "w13_weight_scale",
                                                              "w2_weight", "w2_weight_scale"};

// The repack of Inkling-2-Mini (experts/repack.hpp, ADR-068). The release stores one tensor
// per layer and part, with the expert as the first dimension, for example
// "model.llm.layers.3.mlp.experts.w13_weight". A record holds the four parts of
// kExpertParts. So a layer's record size comes from its format: NVFP4 records are about half
// as large as MXFP8 records.
//
// The NVFP4 factors (w13_weight_amax, w2_weight_amax and their denominators) go into
// fixed.safetensors, not into the records. They have 4 bytes per expert, and a record gives
// each part at least 4 KiB. The vision tower goes into neither file.
experts::RepackSpec repack_spec(const Inkling2Config& config);

// One index per expert format (ADR-076): <dir>/nvfp4/experts.json and <dir>/mxfp8/experts.json
// list the layers of that format only, and both read the records of <dir>/experts.bin. The GPU
// runner opens one expert store from each, so each store's slots have its format's record
// size. The repack writes them. If an older repack has no such index, the runner writes it.
inline constexpr std::array<std::string_view, 2> kFormatDirs{"nvfp4", "mxfp8"};

// Splits <dir>/experts.json by format into the two indexes. If the file of an index exists and
// lists the same layers, it stays as it is. A missing or stale file, for example after a new
// repack, gets written. Returns the two folders, NVFP4 first. If every layer has the same
// format, it writes nothing and returns no folder.
Result<std::vector<std::filesystem::path>> write_format_indexes(const std::filesystem::path& dir);

// The experts of a repack: experts.bin mapped into memory, with the index of experts.json.
class RepackedExperts {
public:
    // Opens <dir>/experts.json and maps <dir>/experts.bin. Checks the parts of every layer
    // against the configuration and the format of the layer.
    static Result<RepackedExperts> open(const std::filesystem::path& dir,
                                        const Inkling2Config& config);

    // The format of a layer, from the dtype of its stored codes.
    ExpertFormat format(int layer) const { return formats_[static_cast<std::size_t>(layer)]; }
    // The bytes of one part of one expert, a span into the mapped file. part: an index into
    // kExpertParts.
    std::span<const std::uint8_t> part(int layer, int expert, std::size_t part) const;
    std::uint64_t record_size(int layer) const;
    // The size of the largest record: an NVFP4 record fills only part of a slot of this size.
    std::uint64_t slot_size() const { return index_.slot_size(); }

private:
    RepackedExperts() = default;

    // The place of a part inside its record.
    struct PartPlace {
        std::uint64_t offset = 0;
        std::uint64_t size = 0;
    };

    experts::ExpertIndex index_;
    MappedFile data_;
    std::vector<ExpertFormat> formats_;                 // per layer
    std::vector<std::array<PartPlace, 4>> part_places_; // per layer
};

class LayerWeightStore {
public:
    // Reads every tensor of the layer and checks its dtype and shape against the config.
    // maps: keep the large tensors in the mapped files, which must outlive the store.
    // experts: take the experts' codes and scales from a repack, which must outlive the
    // store. Then the lookup needs no expert codes: it can be the repack's
    // fixed.safetensors, which also holds the NVFP4 factors.
    static Result<LayerWeightStore> load(const TensorLookup& lookup, const Inkling2Config& config,
                                         int layer, FileMaps* maps = nullptr,
                                         const RepackedExperts* experts = nullptr);

    // Spans into the store or the mapped files. They stay valid while the store lives, also
    // after a move.
    const LayerWeights& weights() const { return weights_; }
    ExpertFormat expert_format() const { return format_; }
    // The bytes that the store holds itself, without the mapped bytes.
    std::uint64_t size_bytes() const { return buffers_.size_bytes(); }

private:
    LayerWeightStore() = default;

    TensorBuffers buffers_;
    LayerWeights weights_;
    ExpertFormat format_ = ExpertFormat::Nvfp4;
};

// The weights outside the layers.
struct ModelWeights {
    Bf16Matrix embed;                    // [vocab][hidden]
    std::span<const float> embed_norm;   // [hidden]
    std::span<const float> output_query; // [hidden], the last block mix
    std::span<const float> norm;         // [hidden]
    Bf16Matrix head;                     // [unpadded_vocab][hidden]
    // [loop layers][4][hidden]: the message queries of each loop layer, in the order query,
    // key, value, experts.
    std::vector<float> message_queries;
};

class ModelWeightStore {
public:
    static Result<ModelWeightStore> load(const TensorLookup& lookup, const Inkling2Config& config,
                                         FileMaps* maps = nullptr);

    const ModelWeights& weights() const { return weights_; }
    std::uint64_t size_bytes() const { return buffers_.size_bytes(); }

private:
    ModelWeightStore() = default;

    TensorBuffers buffers_;
    ModelWeights weights_;
};

} // namespace macinfer::inkling2
