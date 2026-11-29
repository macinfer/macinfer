// The token compressor of DeepSeek-V4 on the CPU (design doc: Models and weight formats).
// Milestone 8 ports Compressor of DeepSeek's reference code (ADR-042).
//
// A compressed layer keeps one extra cache entry for each `ratio` tokens, next to its
// sliding window. The compressor makes that entry from the chunk of tokens
// [c * ratio, (c + 1) * ratio): each token gives a candidate vector (wkv) and a score for
// each value of it (wgate, plus a learned score per place in the chunk, "ape"). For each
// value separately, a softmax over the tokens of the chunk weighs the candidates, and the
// weighted sum is the entry. CSA layers (ratio 4) overlap their chunks: wkv and wgate give
// two halves, and an entry mixes the first halves of the previous chunk with the second
// halves of its own chunk. HCA layers (ratio 128) do not overlap.
//
// Then the entry goes through the RMS norm, RoPE at the position of its chunk's first
// token, and the same low-precision step as the window cache: an FP8 round trip of the
// values without RoPE. The Lightning Indexer has its own compressor ("rotate"), whose
// entries get a Hadamard transform and an FP4 round trip instead.
//
// The reference has two code paths, one for a prompt from position 0 and one for a single
// decode token. Both compute the same entries. This port feeds the tokens of any pass
// through the decode path's state one by one, so a pass may start anywhere.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "model/deepseek_v4/config.hpp"
#include "model/deepseek_v4/rope.hpp"

namespace macinfer::deepseek_v4 {

// The weights of one compressor. wkv and wgate are BF16 in the checkpoint, decoded to
// float32. width = head_dim for HCA, 2 * head_dim for the overlapping CSA chunks.
struct CompressorWeights {
    std::span<const float> wkv;   // [width][hidden]
    std::span<const float> wgate; // [width][hidden]
    std::span<const float> ape;   // [ratio][width]
    std::span<const float> norm;  // [head_dim]
};

class Compressor {
public:
    // head_dim: the size of an entry. rotate: the Indexer's compressor, with the Hadamard
    // transform and the FP4 round trip. rope: the table of the layer (compressed layers
    // use the YaRN table).
    Compressor(const DeepseekV4Config& config, int ratio, std::size_t head_dim, bool rotate,
               const CompressorWeights& weights, RopeTable rope);

    // x: [tokens][hidden] at positions start, start + 1, ... The first call starts at
    // position 0, and each call continues where the previous one ended. Adds an entry for
    // each chunk that the pass completes.
    void forward(std::span<const float> x, std::int64_t start);

    int ratio() const { return ratio_; }
    std::size_t head_dim() const { return head_dim_; }
    // All entries so far: [count()][head_dim]. Entry c covers the chunk that starts at
    // position c * ratio.
    std::size_t count() const { return entries_.size() / head_dim_; }
    std::span<const float> entries() const { return entries_; }

private:
    // Makes the entry of chunk c from the state, and appends it.
    void emit(std::int64_t chunk);

    std::size_t hidden_;
    int ratio_;
    std::size_t head_dim_;
    std::size_t rope_dim_;
    bool overlap_;
    bool rotate_;
    bool bf16_; // round each entry to bfloat16, the cache's format (ADR-082)
    float eps_;
    CompressorWeights weights_;
    RopeTable rope_;
    // The candidates and scores of the open chunk, [rows][width]. With overlap, rows
    // [0, ratio) hold the previous chunk and rows [ratio, 2 ratio) the open one. Scores
    // start at -infinity: the first chunk has no previous chunk.
    std::vector<float> state_kv_;
    std::vector<float> state_score_;
    std::vector<float> entries_;
    std::int64_t next_position_ = 0;
};

} // namespace macinfer::deepseek_v4
