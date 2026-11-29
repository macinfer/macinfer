// Element types and non-owning tensor views (design doc: Models and weight formats).
//
// DType names match the strings in safetensors headers, so the reader can map them
// one to one. A TensorView points at bytes that someone else owns: a buffer read
// from disk, or the contents of a Metal buffer. It never copies.
#pragma once

#include <cstddef>
#include <cstdint>
#include <mdspan>
#include <optional>
#include <span>
#include <string_view>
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

std::string_view dtype_name(DType dtype) noexcept;
std::optional<DType> dtype_from_name(std::string_view name) noexcept;

// Bits per element: 4 for F4, 8 for the one-byte types, and so on.
std::uint32_t dtype_bits(DType dtype) noexcept;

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
