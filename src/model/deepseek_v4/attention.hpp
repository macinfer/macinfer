// The attention of DeepSeek-V4 on the CPU (design doc: Models and weight formats).
// Milestone 8 ports Attention.forward of DeepSeek's reference code (ADR-042).
//
// V4 attention is multi-query attention. Each token has one vector of head_dim values,
// "kv", that serves as both its key and its value. Each query head reads the kv of the
// last sliding_window positions, its own included. Each head also has a learned "sink"
// logit: it takes part in the softmax sum but adds no value. Compressed layers add the
// entries of their compressor (compressor.hpp) to the keys: an entry is visible to a
// token when its chunk ends at or before the token. HCA layers read every visible entry.
// CSA layers read the index_topk visible entries that the Lightning Indexer
// (indexer.hpp) picks.
//
// The steps for a pass of tokens:
//   q   = wq_b(q_norm(wq_a(x))), then each head divided by its RMS, then RoPE on the last
//         rope_head_dim values of each head
//   kv  = kv_norm(wkv(x)), then RoPE on its last rope_head_dim values and an FP8 round
//         trip of the others in blocks of 64
//   o   = softmax over the window and the sink of (q . kv) / sqrt(head_dim), times kv
//   o   = o with the inverse RoPE on the last rope_head_dim values of each head
//   out = wo_b(wo_a(o)). wo_a splits the heads into o_groups groups, and each group has
//         its own o_lora_rank x (heads / o_groups * head_dim) matrix.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "model/deepseek_v4/compressor.hpp"
#include "model/deepseek_v4/config.hpp"
#include "model/deepseek_v4/indexer.hpp"
#include "model/deepseek_v4/linear.hpp"
#include "model/deepseek_v4/rope.hpp"

namespace macinfer::deepseek_v4 {

// One layer's attention weights. The norms are BF16 in the checkpoint, decoded to float32.
struct AttentionWeights {
    Fp8Matrix wq_a;                   // [q_lora_rank][hidden]
    std::span<const float> q_norm;    // [q_lora_rank]
    Fp8Matrix wq_b;                   // [heads * head_dim][q_lora_rank]
    Fp8Matrix wkv;                    // [head_dim][hidden]
    std::span<const float> kv_norm;   // [head_dim]
    std::span<const float> attn_sink; // [heads]
    Fp8Matrix wo_a;                   // [o_groups * o_lora_rank][heads / o_groups * head_dim]
    Fp8Matrix wo_b;                   // [hidden][o_groups * o_lora_rank]
    CompressorWeights compressor;     // CSA and HCA layers
    IndexerWeights indexer;           // CSA layers
};

class AttentionLayer {
public:
    static Result<AttentionLayer> create(const DeepseekV4Config& config, int layer,
                                         const AttentionWeights& weights);

    // x: [tokens][hidden] at the positions start, start + 1, ... Writes out
    // [tokens][hidden]. The first call starts at position 0, and each call continues where
    // the previous one ended.
    void forward(std::span<const float> x, std::int64_t start, std::span<float> out);

    // The compressor and the indexer of the layer, or nullptr. For tests.
    const Compressor* compressor() const { return compressor_ ? &*compressor_ : nullptr; }
    const Indexer* indexer() const { return indexer_ ? &*indexer_ : nullptr; }
    // The entries that each token of the last pass read: [tokens][index_topk], -1 after
    // the last one. CSA layers only. For tests.
    std::span<const std::int32_t> last_chosen() const { return chosen_; }

private:
    AttentionLayer(const DeepseekV4Config& config, int layer, const AttentionWeights& weights,
                   RopeTable rope);

    // The kv of a position: from this pass, or from the window ring for earlier positions.
    std::span<const float> kv_row(std::int64_t position, std::int64_t start,
                                  std::span<const float> pass_kv) const;

    const DeepseekV4Config* config_;
    AttentionWeights weights_;
    RopeTable rope_;
    std::optional<Compressor> compressor_;
    std::optional<Indexer> indexer_;
    std::vector<std::int32_t> chosen_;
    // The kv of the last sliding_window positions. Position p is in row p % window.
    std::vector<float> window_ring_;
    std::int64_t next_position_ = 0;
};

} // namespace macinfer::deepseek_v4
