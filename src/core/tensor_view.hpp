// Element types and non-owning tensor views (design doc: Models and weight formats).
//
// DType names match the strings in safetensors headers, so the reader can map them
// one to one. A TensorView points at bytes that someone else owns: a buffer read
// from disk, or the contents of a Metal buffer. It never copies.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mdspan>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "core/error.hpp"

namespace macinfer {

enum class DType : std::uint8_t {
    Bool,
    U8,
    I8,
    U16,
    I16,
    F16,
    BF16,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
    F8_E4M3, // OCP FP8, 4 exponent bits, 3 mantissa bits, no infinity ("E4M3FN")
    F8_E5M2, // OCP FP8, 5 exponent bits, 2 mantissa bits
    F8_E8M0, // power-of-two scale: 2^(code - 127), the MX block scale format
    F4,      // FP4 E2M1, two values per byte
};

namespace detail {

struct DTypeInfo {
    DType dtype;
    std::string_view name;
    std::uint32_t bits;
};

// The names are the dtype strings of the safetensors format, ordered to match DType.
inline constexpr std::array<DTypeInfo, 17> kDTypes{{
    {DType::Bool, "BOOL", 8},
    {DType::U8, "U8", 8},
    {DType::I8, "I8", 8},
    {DType::U16, "U16", 16},
    {DType::I16, "I16", 16},
    {DType::F16, "F16", 16},
    {DType::BF16, "BF16", 16},
    {DType::U32, "U32", 32},
    {DType::I32, "I32", 32},
    {DType::F32, "F32", 32},
    {DType::U64, "U64", 64},
    {DType::I64, "I64", 64},
    {DType::F64, "F64", 64},
    {DType::F8_E4M3, "F8_E4M3", 8},
    {DType::F8_E5M2, "F8_E5M2", 8},
    {DType::F8_E8M0, "F8_E8M0", 8},
    {DType::F4, "F4", 4},
}};

consteval bool dtypes_match_indices() {
    for (std::size_t i = 0; i < kDTypes.size(); ++i) {
        if (std::to_underlying(kDTypes[i].dtype) != i) {
            return false;
        }
    }
    return true;
}

static_assert(dtypes_match_indices());

} // namespace detail

inline constexpr std::string_view dtype_name(DType dtype) noexcept {
    const auto index = static_cast<std::size_t>(std::to_underlying(dtype));
    return index < detail::kDTypes.size() ? detail::kDTypes[index].name : "?";
}

inline constexpr std::optional<DType> dtype_from_name(std::string_view name) noexcept {
    for (const auto& entry : detail::kDTypes) {
        if (entry.name == name) {
            return entry.dtype;
        }
    }
    return std::nullopt;
}

// Bits per element: 4 for F4, 8 for the one-byte types, and so on.
inline constexpr std::uint32_t dtype_bits(DType dtype) noexcept {
    const auto index = static_cast<std::size_t>(std::to_underlying(dtype));
    return index < detail::kDTypes.size() ? detail::kDTypes[index].bits : 0;
}

// Number of elements of a shape. Fails on a negative dimension or on overflow.
Result<std::uint64_t> element_count(std::span<const std::int64_t> shape);

// Number of bytes that a tensor of this dtype and shape occupies. Fails when the
// bit count is not a whole number of bytes, for example an odd number of F4 values.
Result<std::uint64_t> tensor_bytes(DType dtype, std::span<const std::int64_t> shape);

struct TensorView {
    std::span<const std::byte> bytes;
    DType dtype = DType::U8;
    std::vector<std::int64_t> shape;

    std::uint64_t numel() const {
        auto count = element_count(shape);
        return count ? *count : 0;
    }

    // Typed access. T must have the size of the dtype, for example std::uint16_t
    // for BF16. Returns an empty span when the sizes do not match.
    template <class T> std::span<const T> as() const {
        if (sizeof(T) * 8 != dtype_bits(dtype) ||
            reinterpret_cast<std::uintptr_t>(bytes.data()) % alignof(T) != 0) {
            return {};
        }
        return {reinterpret_cast<const T*>(bytes.data()), bytes.size() / sizeof(T)};
    }

    // A rows x cols view of a 2D tensor, for example a weight matrix.
    template <class T> std::mdspan<const T, std::dextents<std::size_t, 2>> as_matrix() const {
        auto flat = as<T>();
        if (shape.size() != 2 || flat.empty()) {
            return {};
        }
        return std::mdspan<const T, std::dextents<std::size_t, 2>>(
            flat.data(), static_cast<std::size_t>(shape[0]), static_cast<std::size_t>(shape[1]));
    }
};

} // namespace macinfer
