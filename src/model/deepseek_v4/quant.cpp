#include "model/deepseek_v4/quant.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>

namespace macinfer::deepseek_v4 {
namespace {

// Rounds a >= 0 to the grid of a float format with `mantissa_bits` mantissa bits and
// `min_exponent` as the exponent of its smallest normal number. Below that exponent the
// grid step stays 2^(min_exponent - mantissa_bits): the subnormal numbers. a / step is
// exact, because step is a power of two, so std::nearbyint gives the round to nearest,
// ties to even of the hardware casts.
float round_to_grid(float a, int mantissa_bits, int min_exponent) {
    if (a == 0.0f) {
        return 0.0f;
    }
    int exponent = 0;
    std::frexp(a, &exponent); // a = m * 2^exponent with m in [0.5, 1)
    exponent = std::max(exponent - 1, min_exponent);
    const float step = std::ldexp(1.0f, exponent - mantissa_bits);
    return std::nearbyint(a / step) * step;
}

// One block of an FP8 or FP4 round trip: the shared part of act_quant and fp4_act_quant.
template <class Round>
void round_trip_block(std::span<float> block, float min_amax, float inverse_limit, float limit,
                      Round round) {
    float amax = 0.0f;
    for (const float value : block) {
        amax = std::max(amax, std::fabs(value));
    }
    // The kernel multiplies by the float32 constant 1 / limit; it does not divide.
    const float scale = pow2_ceil(std::max(amax, min_amax) * inverse_limit);
    for (float& value : block) {
        value = round(std::clamp(value / scale, -limit, limit)) * scale;
    }
}

} // namespace

float pow2_ceil(float x) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    const auto exponent = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127;
    const bool exact = (bits & 0x7FFFFFU) == 0;
    const auto result = static_cast<std::uint32_t>(exponent + (exact ? 0 : 1) + 127) << 23U;
    return std::bit_cast<float>(result);
}

float round_to_e4m3(float x) noexcept {
    // E4M3: 3 mantissa bits, smallest normal 2^-6, largest value 448.
    return std::copysign(std::min(round_to_grid(std::fabs(x), 3, -6), 448.0f), x);
}

float round_to_e2m1(float x) noexcept {
    // E2M1: 1 mantissa bit, smallest normal 2^0, largest value 6.
    return std::copysign(std::min(round_to_grid(std::fabs(x), 1, 0), 6.0f), x);
}

void fp8_round_trip(std::span<float> x, std::size_t block) {
    assert(block > 0 && x.size() % block == 0);
    for (std::size_t begin = 0; begin < x.size(); begin += block) {
        round_trip_block(x.subspan(begin, block), 1e-4f, 1.0f / 448.0f, 448.0f, round_to_e4m3);
    }
}

void fp4_round_trip(std::span<float> x) {
    constexpr std::size_t kBlock = 32;
    assert(x.size() % kBlock == 0);
    const float min_amax = 6.0f * std::ldexp(1.0f, -126);
    for (std::size_t begin = 0; begin < x.size(); begin += kBlock) {
        round_trip_block(x.subspan(begin, kBlock), min_amax, 1.0f / 6.0f, 6.0f, round_to_e2m1);
    }
}

void hadamard_transform(std::span<float> x) {
    const std::size_t n = x.size();
    assert(std::has_single_bit(n));
    // The butterflies of the fast Walsh-Hadamard transform. Step h pairs value j with
    // value j + h. Starting at h = 1 gives the Sylvester order, H(2n) = [[H, H], [H, -H]].
    for (std::size_t h = 1; h < n; h *= 2) {
        for (std::size_t start = 0; start < n; start += 2 * h) {
            for (std::size_t j = start; j < start + h; ++j) {
                const float a = x[j];
                const float b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    // Python computes n ** -0.5 in double and passes it to the kernel as a float.
    const auto scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(n)));
    for (float& value : x) {
        value *= scale;
    }
}

void round_to_bf16(std::span<float> x) {
    for (float& value : x) {
        auto bits = std::bit_cast<std::uint32_t>(value);
        if ((bits & 0x7f800000U) == 0x7f800000U) {
            // Infinity stays. A NaN keeps a quiet NaN: rounding could carry it into infinity.
            bits = (bits & 0x007fffffU) != 0 ? (bits | 0x00400000U) : bits;
        } else {
            bits += 0x7fffU + ((bits >> 16) & 1U); // to nearest, ties to even
        }
        value = std::bit_cast<float>(bits & 0xffff0000U);
    }
}

} // namespace macinfer::deepseek_v4
