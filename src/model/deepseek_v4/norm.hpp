// The RMS norm of DeepSeek-V4 on the CPU (design doc: Models and weight formats). Milestone 8
// ports RMSNorm and the per-head norm of the queries from DeepSeek's reference code
// (ADR-042). The attention, the compressor and every layer norm use it.
#pragma once

#include <span>

namespace macinfer::deepseek_v4 {

// 1 / sqrt(mean(x^2) + eps). The sum runs in double: torch sums float32 values in blocks,
// in another order, and the double sum is closer to every float32 order than one float32
// order is to another. That matters, because a norm often feeds an FP8 rounding, where a
// value one float32 step away can round to another FP8 value.
float inverse_rms(std::span<const float> x, float eps);

// RMSNorm of the reference on each row of x, in place: x = weight * (x * inverse_rms(x)).
// A row has weight.size() values.
void rms_norm(std::span<float> x, std::span<const float> weight, float eps);

} // namespace macinfer::deepseek_v4
