#include "core/chip_specs.hpp"

#include <array>

namespace macinfer {
namespace {

struct ChipSpec {
    std::string_view name;
    double gb_per_s = 0;
    // For a chip with two versions: the GPU core count of the smaller version, and the
    // bandwidth of the larger one. 0 for a chip with one version.
    int small_gpu_cores = 0;
    double large_gb_per_s = 0;
};

// Checked on 2026-11-15 against Apple's tech specs and newsroom pages, and spec databases
// where Apple gives no page. The plain M1 came before the M1 Pro, the oldest supported chip
// (ADR-010), so it is not listed.
constexpr std::array kChips = {
    ChipSpec{"Apple M1 Pro", 200},
    ChipSpec{"Apple M1 Max", 400},
    ChipSpec{"Apple M1 Ultra", 800},
    ChipSpec{"Apple M2", 100},
    ChipSpec{"Apple M2 Pro", 200},
    ChipSpec{"Apple M2 Max", 400},
    ChipSpec{"Apple M2 Ultra", 800},
    ChipSpec{"Apple M3", 100},
    ChipSpec{"Apple M3 Pro", 150},
    ChipSpec{"Apple M3 Max", 300, 30, 400}, // 30-core GPU: 300 GB/s; 40-core GPU: 400 GB/s
    ChipSpec{"Apple M3 Ultra", 819},
    ChipSpec{"Apple M4", 120},
    ChipSpec{"Apple M4 Pro", 273},
    ChipSpec{"Apple M4 Max", 410, 32, 546}, // 32-core GPU: 410 GB/s; 40-core GPU: 546 GB/s
    ChipSpec{"Apple M5", 153},
    ChipSpec{"Apple M5 Pro", 307},
    ChipSpec{"Apple M5 Max", 460, 32, 614}, // 32-core GPU: 460 GB/s; 40-core GPU: 614 GB/s
};

} // namespace

std::optional<double> spec_ram_gb_per_s(std::string_view name, int gpu_cores) {
    for (const ChipSpec& chip : kChips) {
        if (chip.name != name) {
            continue;
        }
        if (chip.small_gpu_cores == 0) {
            return chip.gb_per_s;
        }
        if (gpu_cores <= 0) {
            return std::nullopt; // two versions, and nothing says which one this is
        }
        return gpu_cores <= chip.small_gpu_cores ? chip.gb_per_s : chip.large_gb_per_s;
    }
    return std::nullopt;
}

} // namespace macinfer
