// Reads the weights of DeepSeek-V4 from the checkpoint (design doc: Models and weight
// formats). Milestone 8 loads them for the CPU reference (ADR-042).
//
// The checkpoint already uses the names of DeepSeek's reference code, for example
// "layers.2.attn.wq_a.weight". Its formats:
//
//   F8_E4M3 + F8_E8M0   the attention projections, the indexer's wq_b and the shared
//                       expert: codes, with one scale per 128 x 128 tile ("<name>.scale")
//   I8 + F8_E8M0        the routed experts: two FP4 E2M1 codes per byte, low nibble first,
//                       with one scale per 32 values of a row
//   BF16                the norms, the compressors' wkv and wgate, the indexer's
//                       weights_proj, the router, the embedding and the output head
//   F32                 the hyper-connection mixes, the attention sinks, the compressors'
//                       "ape" and the router bias
//   I64                 tid2eid of the hash layers
//
// The loader decodes the small BF16 tensors to float32 and copies the F32 and I64 ones.
// The large ones stay in their stored format: the FP8 and FP4 codes, their scales and the
// BF16 output head. Without FileMaps, the loader copies them into the store: one layer of
// DeepSeek-V4-Flash takes about 3.6 GB. With FileMaps, they stay in the mapped checkpoint
// files, and the OS file cache reads them from the SSD when a product needs them. Then all
// 43 layers fit in the RAM of a 24 GB Mac: their decoded tensors take about 2 GB (ADR-045).
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "core/file_io.hpp"
#include "core/safetensors.hpp"
#include "experts/expert_file.hpp"
#include "experts/repack.hpp"
#include "model/deepseek_v4/config.hpp"
#include "model/deepseek_v4/hyper_connections.hpp"
#include "model/deepseek_v4/layer.hpp"
#include "model/deepseek_v4/linear.hpp"
#include "model/tensor_store.hpp"

namespace macinfer::deepseek_v4 {

// The generic tensor lookup, file maps and buffers live in model/tensor_store.hpp.
using macinfer::FileMaps;
using macinfer::lookup_in;
using macinfer::TensorBuffers;
using macinfer::TensorLookup;

// The repack of DeepSeek-V4 (experts/repack.hpp, ADR-046). The checkpoint stores one
// tensor per expert and part, with an expert's scales far from its codes. A record holds
// the parts in the order of use: w1 (gate), w3 (up), w2 (down), each as its FP4 codes and
// then its E8M0 scales. The DSpark stages ("mtp.*") stay out of both output files: the
// engine does not run them (ADR-041), and fixed.safetensors stays in RAM.
experts::RepackSpec repack_spec(const DeepseekV4Config& config);

// The routed experts of a repack: experts.bin mapped into memory, with the index of
// experts.json. The engine's GPU path reads the same records into its slot pool.
class RepackedExperts {
public:
    // Opens <dir>/experts.json and maps <dir>/experts.bin. Checks every record's parts
    // against the configuration.
    static Result<RepackedExperts> open(const std::filesystem::path& dir,
                                        const DeepseekV4Config& config);

    // One expert's matrices: spans into the mapped file.
    RoutedExpertWeights expert(int layer, int expert) const;
    std::uint64_t record_size(int layer) const;

private:
    RepackedExperts() = default;

    experts::ExpertIndex index_;
    MappedFile data_;
    // The record offsets of the six parts, the same for every layer of V4-Flash, and the
    // matrix sizes.
    std::vector<std::array<std::uint64_t, 6>> part_offsets_; // per layer
    std::size_t inter_ = 0;
    std::size_t hidden_ = 0;
};

class LayerWeightStore {
public:
    // Reads every tensor of the layer, and checks its dtype and shape against the config.
    // maps: keep the FP8 and FP4 bytes in the mapped files, which must outlive the store.
    // experts: take the routed experts from a repack, which must outlive the store. Then
    // the lookup needs no expert tensors: it can be the repack's fixed.safetensors.
    static Result<LayerWeightStore> load(const TensorLookup& lookup, const DeepseekV4Config& config,
                                         int layer, FileMaps* maps = nullptr,
                                         const RepackedExperts* experts = nullptr);
    // The weights of a DSpark stage (dspark.hpp): the tensors "mtp.<stage>.*", with the same
    // names as a layer's. A stage is a window layer with scored routing. Its routed experts
    // come from the checkpoint, because the repack leaves them out.
    static Result<LayerWeightStore> load_dspark_stage(const TensorLookup& lookup,
                                                      const DeepseekV4Config& config, int stage,
                                                      FileMaps* maps = nullptr);

    // Spans into the store or the mapped files: they stay valid while the store lives,
    // also after a move.
    const LayerWeights& weights() const { return weights_; }
    // The bytes that the store holds itself, without the mapped bytes.
    std::uint64_t size_bytes() const { return buffers_.size_bytes(); }

private:
    LayerWeightStore() = default;
    // layer: the layer number for the config, num_layers + stage for a DSpark stage.
    static Result<LayerWeightStore> load_tensors(const TensorLookup& lookup,
                                                 const DeepseekV4Config& config, int layer,
                                                 const std::string& prefix, FileMaps* maps,
                                                 const RepackedExperts* experts);

    TensorBuffers buffers_;
    std::vector<RoutedExpertWeights> experts_;
    LayerWeights weights_;
};

// The weights after the last layer: the last hyper-connection mix, the norm and the output
// head.
struct HeadWeights {
    HcWeights hc_head;           // hc_head_fn [hc][hc * hidden], hc_head_base [hc], scale [1]
    std::span<const float> norm; // [hidden]
    Bf16Matrix head;             // [vocab][hidden]
};

class HeadWeightStore {
public:
    static Result<HeadWeightStore> load(const TensorLookup& lookup, const DeepseekV4Config& config,
                                        FileMaps* maps = nullptr);

    const HeadWeights& weights() const { return weights_; }
    std::uint64_t size_bytes() const { return buffers_.size_bytes(); }

private:
    HeadWeightStore() = default;

    TensorBuffers buffers_;
    HeadWeights weights_;
};

// The weights of the DSpark drafter (dspark.hpp, ADR-063), from the tensors "mtp.*" of the
// checkpoint. Stage 0 holds main_proj and main_norm, and the last stage holds the parts
// after the stages. The drafter shares the main model's embedding and output head.
struct DsparkWeights {
    std::vector<LayerWeights> stages;
    Fp8Matrix main_proj;               // [hidden][targets * hidden]
    std::span<const float> main_norm;  // [hidden]
    HcWeights hc_head;                 // hc_head_* of the last stage
    std::span<const float> norm;       // [hidden], of the last stage
    Bf16Matrix head;                   // the main model's output head: [vocab][hidden]
    Bf16Matrix markov_embed;           // markov_w1: [vocab][rank], a row per previous token
    Bf16Matrix markov_head;            // markov_w2: [vocab][rank]
    std::span<const float> confidence; // [hidden + rank], one output value
};

class DsparkWeightStore {
public:
    // Fails when the config has no DSpark stages. maps works as for LayerWeightStore.
    static Result<DsparkWeightStore> load(const TensorLookup& lookup,
                                          const DeepseekV4Config& config, FileMaps* maps = nullptr);

    const DsparkWeights& weights() const { return weights_; }
    std::uint64_t size_bytes() const;

private:
    DsparkWeightStore() = default;

    TensorBuffers buffers_;
    std::vector<LayerWeightStore> stages_;
    DsparkWeights weights_;
};

// The embedding rows of the tokens, decoded from BF16: [tokens][hidden].
Result<std::vector<float>> embed_tokens(const TensorLookup& lookup, const DeepseekV4Config& config,
                                        std::span<const std::int32_t> token_ids);

} // namespace macinfer::deepseek_v4
