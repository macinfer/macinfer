// The RAM size and the macOS version of this Mac, which `macinfer bench` reports next to its
// speeds (ADR-086; design doc: Profiling and benchmarks). A speed means little without the
// machine that gave it, and Metal's device information has neither of these two facts.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace macinfer {

// The physical RAM in bytes, from sysctl hw.memsize. Nothing when the call fails.
std::optional<std::uint64_t> physical_ram_bytes();

// The macOS version, for example "27.2.1", from sysctl kern.osproductversion. Nothing when
// the call fails.
std::optional<std::string> macos_version();

} // namespace macinfer
