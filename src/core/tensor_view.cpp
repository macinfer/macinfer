#include "core/tensor_view.hpp"

#include <limits>

namespace macinfer {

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
