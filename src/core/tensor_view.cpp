#include "core/tensor_view.hpp"

#include <array>
#include <limits>
#include <utility>

namespace macinfer {
namespace {

struct DTypeName {
    DType dtype;
    std::string_view name;
    std::uint32_t bits;
};

// The names are the dtype strings of the safetensors format.
constexpr std::array<DTypeName, 17> kDTypes{{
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

} // namespace

std::string_view dtype_name(DType dtype) noexcept {
    for (const auto& entry : kDTypes) {
        if (entry.dtype == dtype) {
            return entry.name;
        }
    }
    return "?";
}

std::optional<DType> dtype_from_name(std::string_view name) noexcept {
    for (const auto& entry : kDTypes) {
        if (entry.name == name) {
            return entry.dtype;
        }
    }
    return std::nullopt;
}

std::uint32_t dtype_bits(DType dtype) noexcept {
    for (const auto& entry : kDTypes) {
        if (entry.dtype == dtype) {
            return entry.bits;
        }
    }
    return 0;
}

Result<std::uint64_t> element_count(std::span<const std::int64_t> shape) {
    std::uint64_t count = 1;
    for (const std::int64_t dim : shape) {
        if (dim < 0) {
            return fail(ErrorCode::Format, "negative dimension {}", dim);
        }
        const auto udim = static_cast<std::uint64_t>(dim);
        if (udim != 0 && count > std::numeric_limits<std::uint64_t>::max() / udim) {
            return fail(ErrorCode::Format, "element count overflows 64 bits");
        }
        count *= udim;
    }
    return count;
}

Result<std::uint64_t> tensor_bytes(DType dtype, std::span<const std::int64_t> shape) {
    auto count = element_count(shape);
    if (!count) {
        return forward_error(count);
    }
    const std::uint64_t bits = dtype_bits(dtype);
    if (*count > std::numeric_limits<std::uint64_t>::max() / bits) {
        return fail(ErrorCode::Format, "byte count overflows 64 bits");
    }
    const std::uint64_t total_bits = *count * bits;
    if (total_bits % 8 != 0) {
        return fail(ErrorCode::Format, "{} values of {} do not fill whole bytes", *count,
                    dtype_name(dtype));
    }
    return total_bits / 8;
}

} // namespace macinfer
