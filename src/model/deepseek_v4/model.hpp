// The whole DeepSeek-V4 model on the CPU (design doc: Models and weight formats). Milestone 8
// ports Transformer.forward of DeepSeek's reference code (ADR-042, ADR-045).
//
// A pass of tokens goes through these steps:
//
//   streams = hc copies of each token's embedding row
//   streams = layer(streams) for each of the num_layers decoder layers (layer.hpp)
//   y       = hc_head(streams) of the last token, then the RMS norm
//   logits  = head(y): one value per vocabulary entry, float32
//
// The reference also computes the logits of the last token only. The DSpark stages after
// the last layer stay out (ADR-041).
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "model/deepseek_v4/config.hpp"
#include "model/deepseek_v4/hyper_connections.hpp"
#include "model/deepseek_v4/layer.hpp"
#include "model/deepseek_v4/weights.hpp"

namespace macinfer::deepseek_v4 {

class Model {
public:
    // Loads the head and every layer through lookup. The files behind lookup, and maps and
    // experts when given, must outlive the model. With maps, the FP8 and FP4 bytes stay in
    // the mapped files. With experts, the routed experts come from a repack (weights.hpp).
    static Result<Model> load(const TensorLookup& lookup, const DeepseekV4Config& config,
                              FileMaps* maps = nullptr, const RepackedExperts* experts = nullptr);

    // A pass of tokens at positions start, start + 1, ... Writes the logits of the last
    // token: [vocab_size]. The first pass starts at position 0, and each pass continues
    // where the previous one ended.
    Status forward(std::span<const std::int32_t> token_ids, std::int64_t start,
                   std::span<float> logits);

    const DeepseekV4Config& config() const { return *config_; }
    // The streams of the last token of the last pass after each layer:
    // [num_layers][hc][hidden]. For tests.
    std::span<const float> last_token_streams() const { return last_token_streams_; }
    // The bytes that the model holds itself, without the mapped bytes.
    std::uint64_t size_bytes() const;

private:
    Model() = default;

    // On the heap, so its address stays the same when the model moves: the layers keep a
    // pointer to it.
    std::unique_ptr<DeepseekV4Config> config_;
    TensorLookup lookup_;
    std::vector<LayerWeightStore> stores_;
    std::vector<DecoderLayer> layers_;
    std::unique_ptr<HeadWeightStore> head_;
    std::vector<float> last_token_streams_;
};

} // namespace macinfer::deepseek_v4
