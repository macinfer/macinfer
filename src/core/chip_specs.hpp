// Apple's published RAM bandwidth of each Apple silicon chip (ADR-011; design doc:
// Profiling, "The measured limit").
//
// The engine supports every Mac from the M1 Pro on (ADR-010), and their RAM bandwidth goes
// from 150 GB/s (M3 Pro) to 819 GB/s (M3 Ultra). `macinfer plan` and `profile-report`
// divide bytes by this number, so it must belong to the Mac that runs them. Until the
// calibration kernel measures it, the table below gives Apple's figure. A spec figure is
// the peak of the memory bus. Real reads reach less, so it is a limit, not a prediction.
#pragma once

#include <optional>
#include <string_view>

namespace macinfer {

// Apple's RAM bandwidth figure for a chip, in GB/s. name is the Metal device name, for
// example "Apple M1 Pro". Some Max chips come in two versions with different memory buses:
// gpu_cores picks the version, and with gpu_cores 0 (unknown) those chips give nothing.
// A chip that is not in the table also gives nothing.
std::optional<double> spec_ram_gb_per_s(std::string_view name, int gpu_cores);

} // namespace macinfer
