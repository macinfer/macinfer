// The two RoPE tables of DeepSeek-V4 (design doc: Models and weight formats). Milestone 8
// ports them from precompute_freqs_cis and apply_rotary_emb of DeepSeek's reference code
// (ADR-042).
//
// V4 rotates the last rope_head_dim values of a head. A pair is two neighbor values,
// (x0, x1), (x2, x3) and so on, not one value from each half of the head as in gpt-oss.
// Window layers use rope_theta without YaRN. Compressed layers (CSA and HCA) use
// compress_rope_theta with YaRN.
//
// The reference computes the frequencies and the angles in float32 and keeps a table of
// one row per position. This port computes a row when it needs one, with the same float32
// steps, so a long context costs no table memory.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "model/deepseek_v4/config.hpp"

namespace macinfer::deepseek_v4 {

class RopeTable {
public:
    // The table of window layers and the table of compressed layers.
    static RopeTable window(const DeepseekV4Config& config);
    static RopeTable compressed(const DeepseekV4Config& config);
    // The table that a layer uses, from its attention kind.
    static RopeTable for_layer(const DeepseekV4Config& config, int layer);

    // One inverse frequency per pair: rope_head_dim / 2 values.
    std::span<const float> inverse_frequencies() const { return inverse_frequencies_; }

    // The cos and sin of each pair's angle at a position, as in a row of the reference's
    // freqs_cis table. Both spans hold one value per pair.
    void angles(std::int64_t position, std::span<float> cos, std::span<float> sin) const;

    // Rotates x (rope_head_dim values) for a position, in place. inverse = true rotates
    // back: the reference does that to the attention output of compressed layers.
    void rotate(std::span<float> x, std::int64_t position, bool inverse = false) const;

private:
    RopeTable(int dim, float base, int original_seq_len, float factor, float beta_fast,
              float beta_slow);

    std::vector<float> inverse_frequencies_;
};

} // namespace macinfer::deepseek_v4
