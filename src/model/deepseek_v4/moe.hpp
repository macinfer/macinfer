// The experts of DeepSeek-V4 on the CPU (design doc: Models and weight formats). Milestone 8
// ports Gate, Expert and MoE of DeepSeek's reference code (ADR-042).
//
// Each token goes through experts_per_token routed experts and one shared expert:
//
//   routing   The router gives each expert a score: sqrt(softplus(x . gate_e)) for the
//             released models. Hash layers (the first num_hash_layers) take the token's
//             experts from a fixed table, tid2eid[token]. The other layers take the
//             experts with the highest score + bias. The bias only picks: the weight of
//             a picked expert is its score without the bias, divided by the sum over the
//             picked experts, times routed_scaling_factor.
//   expert    a SwiGLU block: gate = w1 x, up = w3 x, both clamped at swiglu_limit (up
//             on both sides, gate from above), h = silu(gate) * up. A routed expert
//             multiplies h by its routing weight before w2, as the reference does. The
//             routed experts are FP4 and the shared expert is FP8. Each product rounds its
//             input to FP8 first.
//   sum       out = the routed outputs in expert order, plus the shared output, in
//             float32. The routed experts run in parallel on the CPU cores, and the sum
//             keeps the expert order, so the cores do not change the result.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "model/deepseek_v4/config.hpp"
#include "model/deepseek_v4/linear.hpp"

namespace macinfer::deepseek_v4 {

struct RoutedExpertWeights {
    Fp4Matrix w1; // [moe_intermediate_size][hidden]
    Fp4Matrix w2; // [hidden][moe_intermediate_size]
    Fp4Matrix w3; // [moe_intermediate_size][hidden]
};

struct SharedExpertWeights {
    Fp8Matrix w1;
    Fp8Matrix w2;
    Fp8Matrix w3;
};

struct MoeWeights {
    std::span<const float> gate;           // [experts][hidden], BF16 in the checkpoint
    std::span<const float> gate_bias;      // [experts], scored layers only
    std::span<const std::int64_t> tid2eid; // [vocab][experts_per_token], hash layers only
    std::span<const RoutedExpertWeights> experts;
    SharedExpertWeights shared;
};

// The experts of each token and their weights: [tokens][experts_per_token] each, in the
// order of the router (falling score for scored layers, the table's order for hash layers).
struct Routing {
    std::vector<std::int32_t> experts;
    std::vector<float> weights;
};

class MoeLayer {
public:
    static Result<MoeLayer> create(const DeepseekV4Config& config, int layer,
                                   const MoeWeights& weights);

    // x: [tokens][hidden], the input after ffn_norm; token_ids: [tokens], needed by hash
    // layers. Writes out [tokens][hidden].
    void forward(std::span<const float> x, std::span<const std::int32_t> token_ids,
                 std::span<float> out);

    Routing route(std::span<const float> x, std::span<const std::int32_t> token_ids) const;
    // The routing of the last forward pass. For tests.
    const Routing& last_routing() const { return routing_; }

private:
    MoeLayer(const DeepseekV4Config& config, bool hash, const MoeWeights& weights);

    const DeepseekV4Config* config_;
    bool hash_;
    MoeWeights weights_;
    Routing routing_;
};

} // namespace macinfer::deepseek_v4
