// Reads the weights of Gemma 4 from a Hugging Face checkpoint (design doc: Models and weight
// formats; ADR-099).
//
// google/gemma-4-26B-A4B-it names text tensors "model.language_model.<name>". A standalone
// Gemma4ForCausalLM checkpoint uses "model.<name>". The loader checks which prefix is present.
// Vision tower tensors ("model.vision_tower.*") are ignored.
//
// All weight matrices stay in BF16 (either mapped via FileMaps or copied into TensorBuffers).
// Small 1D norm, router scale, and layer_scalar tensors are decoded to float32 at load time.
// When tie_word_embeddings is true, lm_head shares embed_tokens.weight directly.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>

#include "core/error.hpp"
#include "core/file_io.hpp"
#include "experts/expert_file.hpp"
#include "experts/repack.hpp"
#include "model/gemma4/config.hpp"
#include "model/gemma4/layer.hpp"
#include "model/gemma4/linear.hpp"
#include "model/tensor_store.hpp"

namespace macinfer::gemma4 {

inline constexpr std::string_view kTextPrefix = "model.language_model.";
inline constexpr std::string_view kStandalonePrefix = "model.";
inline constexpr std::array<std::string_view, 2> kExpertParts{"gate_up_proj", "down_proj"};

// Repack layout for google/gemma-4-26B-A4B-it (ADR-099): packs BF16 gate_up_proj and
// down_proj into one page-aligned record per expert and leaves out vision tower tensors.
experts::RepackSpec repack_spec(const Gemma4Config& config);

// The repacked BF16 experts in <dir>/experts.bin and <dir>/experts.json.
class RepackedExperts {
public:
    static Result<RepackedExperts> open(const std::filesystem::path& dir,
                                        const Gemma4Config& config);

    // Bytes of part 0 (gate_up_proj) or part 1 (down_proj) of one expert, in mapped memory.
    std::span<const std::uint8_t> part(int layer, int expert, std::size_t part) const;
    std::uint64_t record_size(int layer) const;
    std::uint64_t slot_size() const { return index_.slot_size(); }

private:
    RepackedExperts() = default;

    struct PartPlace {
        std::uint64_t offset = 0;
        std::uint64_t size = 0;
    };

    experts::ExpertIndex index_;
    MappedFile data_;
    std::array<PartPlace, 2> part_places_{};
};

class LayerWeightStore {
public:
    static Result<LayerWeightStore> load(const TensorLookup& lookup, const Gemma4Config& config,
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
    Bf16Matrix head;             // [vocab][hidden], tied to embed when tie_word_embeddings
};

class ModelWeightStore {
public:
    static Result<ModelWeightStore> load(const TensorLookup& lookup, const Gemma4Config& config,
                                         FileMaps* maps = nullptr);

    const ModelWeights& weights() const { return weights_; }
    std::uint64_t size_bytes() const { return buffers_.size_bytes(); }

private:
    ModelWeightStore() = default;

    TensorBuffers buffers_;
    ModelWeights weights_;
};

} // namespace macinfer::gemma4
