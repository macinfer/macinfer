// The Lightning Indexer of DeepSeek-V4 on the CPU (design doc: Models and weight formats).
// Milestone 8 ports Indexer of DeepSeek's reference code (ADR-042).
//
// In a CSA layer, a query reads the sliding window plus at most index_topk compressed
// entries. The indexer picks those entries. It has its own small heads (index_heads heads
// of index_head_dim values) and its own compressor, whose entries ("index keys") cover the
// same chunks of 4 tokens as the attention's entries. For the token at position p, the
// entries of the chunks that end at or before p are visible, and each gets the score
//
//   score(entry) = sum over heads h of relu(q_h . key) * w_h
//
// where q_h comes from the attention's low-rank query (wq_b) and w_h from the token itself
// (weights_proj). The indexer picks the index_topk entries with the highest scores. Both q
// and the keys go through a Hadamard transform and an FP4 round trip first, as in the
// reference, which trained the indexer with that precision.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "model/deepseek_v4/compressor.hpp"
#include "model/deepseek_v4/config.hpp"
#include "model/deepseek_v4/linear.hpp"
#include "model/deepseek_v4/rope.hpp"

namespace macinfer::deepseek_v4 {

struct IndexerWeights {
    Fp8Matrix wq_b;                      // [index_heads * index_head_dim][q_lora_rank]
    std::span<const float> weights_proj; // [index_heads][hidden], BF16 in the checkpoint
    CompressorWeights compressor;        // entries of index_head_dim values
};

class Indexer {
public:
    // rope: the table of the layer, which the indexer shares with the attention.
    Indexer(const DeepseekV4Config& config, const IndexerWeights& weights, RopeTable rope);

    // x: [tokens][hidden] and qr: [tokens][q_lora_rank], the attention's low-rank query
    // after q_norm, at positions start, start + 1, ... Runs the compressor, then writes
    // the picked entries of each token into chosen: [tokens][index_topk], ordered by
    // falling score, with -1 after the last one when fewer entries are visible.
    void forward(std::span<const float> x, std::span<const float> qr, std::int64_t start,
                 std::vector<std::int32_t>& chosen);

    // The scores of the last token of the last pass, one per visible entry. For tests.
    std::span<const float> last_scores() const { return last_scores_; }
    const Compressor& compressor() const { return compressor_; }

private:
    std::size_t hidden_;
    std::size_t heads_;
    std::size_t head_dim_;
    std::size_t rope_dim_;
    std::size_t topk_;
    int ratio_;
    IndexerWeights weights_;
    RopeTable rope_;
    Compressor compressor_;
    std::vector<float> last_scores_;
};

} // namespace macinfer::deepseek_v4
