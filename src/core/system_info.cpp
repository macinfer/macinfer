// The RAM size and the macOS version of this Mac (ADR-086; design doc: Profiling and
// benchmarks).
#include "core/system_info.hpp"

#include <array>
#include <sys/sysctl.h>
#include <sys/types.h>

namespace macinfer {

std::optional<std::uint64_t> physical_ram_bytes() {
    std::uint64_t bytes = 0;
    std::size_t size = sizeof(bytes);
    if (::sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) != 0 || size != sizeof(bytes) ||
        bytes == 0) {
        return std::nullopt;
    }
    return bytes;
}

std::optional<std::string> macos_version() {
    std::array<char, 64> text{};
    std::size_t size = text.size();
    if (::sysctlbyname("kern.osproductversion", text.data(), &size, nullptr, 0) != 0 || size <= 1) {
        return std::nullopt;
    }
    // size counts the closing zero byte.
    return std::string(text.data(), size - 1);
}

} // namespace macinfer
