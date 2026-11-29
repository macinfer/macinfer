// The small operations of Inkling-2-Mini on the CPU (design doc: Models and weight formats).
// Milestone 10 ports them from the inkling2_loop code of transformers (ADR-066): the norms,
// the length limits, the short convolutions, the block residuals and the loop's message
// gates.
//
// Every function works on a pass of tokens: x holds one row per token.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "model/inkling2/linear.hpp"

namespace macinfer::inkling2 {

// The epsilon of the norms that have no config value: the block residuals and the message
// inputs. transformers fixes it at 1e-6.
inline constexpr float kResidualNormEps = 1e-6f;

// 1 / sqrt(mean(x^2) + eps). The sum runs in double, as in the DeepSeek-V4 port (ADR-043):
// it is the closest common value to the float32 sums of every order.
float inverse_rms(std::span<const float> x, float eps);

// x = weight * (x * inverse_rms(x)) for each row of weight.size() values, in place.
void rms_norm(std::span<float> x, std::span<const float> weight, float eps);
// x = x * inverse_rms(x) for each row of `dim` values, in place: the norm with no weight of
// the values and of the block residuals.
void unit_rms_norm(std::span<float> x, std::size_t dim, float eps);

// If a row of `dim` values is longer than `limit`, scales it down to an L2 norm of `limit`:
// x * min(limit / (|x| + 1e-6), 1).
void l2_clip(std::span<float> x, std::size_t dim, float limit);

// Rounds each value to the nearest bfloat16 value, ties to even, and keeps it as float32.
// The reference's KV cache holds bfloat16 (ADR-080): its length limits end with
// .to(bfloat16) before cache.update(). The GPU's conversion rounds the same way.
void round_to_bf16(std::span<float> x);

// The log scaling of the global layers: 1 + alpha * log(max((position + 1) / floor, 1)).
float log_scale(long position, int floor, float alpha);

// tanh(x / cap) * cap.
float softcap(float x, float cap);

// A short causal convolution of `taps` taps on each of `channels` channels. The state keeps
// the inputs of the last taps - 1 tokens, zero before the first token. A pass updates it.
class ConvState {
public:
    ConvState() = default;
    ConvState(std::size_t channels, std::size_t taps);

    // [taps - 1 + tokens][channels]: the kept inputs, then x.
    std::vector<float> context(std::span<const float> x) const;
    // Keeps the last taps - 1 rows of context.
    void advance(std::span<const float> context);

    std::size_t channels() const { return channels_; }
    std::size_t taps() const { return taps_; }

private:
    std::size_t channels_ = 0;
    std::size_t taps_ = 0;
    std::vector<float> history_; // [taps - 1][channels]
};

// The convolution with fixed taps: weight is [channels][taps] as the BF16 tensor of shape
// [channels, 1, taps], tap taps - 1 on the current token. The result is
// (conv(x) + x) / sqrt(taps + 1), in place on x.
void short_conv(ConvState& state, std::span<const float> weight, std::span<float> x);

// The convolution of the keys and values of a global layer. A tap is the sum of a fixed
// weight per channel and a weight per token and head from weight_proj(input).
// static_weight: [taps][channels], tap 0 on the current token. weight_proj: [heads * taps]
// rows on the layer input, heads * taps values per token, ordered head then tap. The result
// is (conv(x) + x) / sqrt(2 * taps + 1), in place on x.
void dynamic_conv(ConvState& state, std::span<const float> static_weight,
                  const Bf16Matrix& weight_proj, std::size_t heads, std::span<const float> input,
                  std::span<float> x);

// The block residuals: an attention over the depth of the model. sources is
// [count][tokens][dim]: the block sums, then the running sum of the current block. Each
// source is normalized with unit_rms_norm. For each token and query q ([queries][dim]), the
// result is the mix of the normalized sources with the weights softmax(q . source / sqrt(dim)).
// out: [queries][tokens][dim].
void block_mix(std::span<const float> sources, std::size_t count, std::size_t dim,
               std::span<const float> queries, std::span<float> out);

// The weights of one message gate of a loop layer.
struct MessageGateWeights {
    Bf16Matrix down;   // [rank][2 * hidden]
    Bf16Matrix forget; // [hidden][rank]
    Bf16Matrix gain;   // [hidden][rank]
};

// The message gate: (1 - tanh(forget(g))) * x + tanh(gain(g)) * message, with
// g = down([unit_rms_norm(x), unit_rms_norm(message)]). In place on x.
void message_gate(const MessageGateWeights& w, std::span<float> x, std::span<const float> message,
                  std::size_t hidden);

} // namespace macinfer::inkling2
