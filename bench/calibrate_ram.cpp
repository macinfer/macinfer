// Benchmark: the real read speed of the GPU from RAM (design doc: Profiling, "The measured
// limit"). The calibrate_read kernel reads a buffer once and adds it up, so its GB/s is the
// fastest rate at which a kernel can stream weights on this Mac. Apple's figure for the chip
// (core/chip_specs, ADR-011) is the peak of the memory bus, and the result shows how much of
// it a kernel gets.
//
//   bench_calibrate_ram [--gb N] [--runs N] [--metallib <file>]
//
// A grid that is too small cannot keep enough reads in flight, and a very large one adds
// scheduling work, so the program tries several grid sizes and keeps the best. Every run
// checks the kernel's sum against the CPU's sum. Build it with the release preset, and run
// it on the power adapter with other apps closed.
#include <algorithm>
#include <cstdint>
#include <print>
#include <string>
#include <vector>

#include "args.hpp"
#include "core/chip_specs.hpp"
#include "metal/calibrate.hpp"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/foundation.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"

namespace {

constexpr double kGB = 1e9;

double median(std::vector<double> values) {
    std::ranges::sort(values);
    return values[values.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    using namespace macinfer;
    double gb = 4.0;
    int runs = 10;
    std::string metallib = MACINFER_METALLIB_PATH;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--gb" && has_value) {
            gb = bench::parse_double(argv[++i], "--gb");
        } else if (arg == "--runs" && has_value) {
            runs = static_cast<int>(bench::parse_int(argv[++i], "--runs"));
        } else if (arg == "--metallib" && has_value) {
            metallib = argv[++i];
        } else {
            std::println(stderr,
                         "usage: bench_calibrate_ram [--gb N] [--runs N] [--metallib <file>]");
            return 2;
        }
    }
    if (gb < 0.1 || gb > 32 || runs < 1) {
        std::println(stderr, "error: --gb must be 0.1 to 32 and --runs at least 1");
        return 2;
    }

    const metal::ScopedPool pool;
    auto device = metal::Device::create_default();
    if (!device) {
        std::println(stderr, "error: {}", device.error().describe());
        return 1;
    }
    const metal::DeviceInfo info = device->info();
    const std::uint64_t bytes = static_cast<std::uint64_t>(gb * kGB) / 16 * 16;
    // The buffer must fit in the GPU's working set with room to spare, or macOS pages
    // memory in and out during the run and the number measures the SSD instead.
    if (bytes > info.recommended_max_working_set / 2 || bytes > info.max_buffer_length) {
        std::println(stderr,
                     "error: {:.1f} GB is too large here: the GPU working set is {:.1f} GB and "
                     "the largest buffer {:.1f} GB",
                     static_cast<double>(bytes) / kGB,
                     static_cast<double>(info.recommended_max_working_set) / kGB,
                     static_cast<double>(info.max_buffer_length) / kGB);
        return 2;
    }

    auto pipelines = metal::PipelineCache::load_metallib(*device, metallib);
    auto queue = metal::CommandQueue::create(*device, "calibrate");
    if (!pipelines || !queue) {
        std::println(stderr, "error: {}",
                     (!pipelines ? pipelines.error() : queue.error()).describe());
        return 1;
    }

    // Threadgroups of 256 threads, from one per GPU core up to 64 per core.
    const int cores = info.gpu_cores > 0 ? info.gpu_cores : 8;
    std::vector<std::uint32_t> grids;
    for (const int per_core : {1, 4, 16, 64}) {
        grids.push_back(static_cast<std::uint32_t>(cores * per_core));
    }
    auto calibrator = metal::ReadCalibrator::create(*device, *pipelines, *queue, grids.back());
    auto data = device->new_shared_buffer(bytes, "calibrate data");
    auto residency = metal::ResidencySet::create(*device, "calibrate data", 1);
    if (!calibrator || !data || !residency) {
        std::println(stderr, "error: {}",
                     (!calibrator ? calibrator.error() : (!data ? data.error() : residency.error()))
                         .describe());
        return 1;
    }

    // Every 32-bit word differs, so a kernel that reads one place twice or skips a place
    // gets another sum. Writing the buffer also maps all its pages before the first run.
    auto* words = static_cast<std::uint32_t*>((*data)->contents());
    for (std::uint64_t i = 0; i < bytes / 4; ++i) {
        words[i] = static_cast<std::uint32_t>(i) * 2'654'435'761u;
    }
    const std::uint32_t expected = metal::wrapping_word_sum(words, bytes);
    residency->add(data->get());
    residency->commit();
    residency->request_residency();
    queue->add_residency_set(*residency);

    std::println("device: {}, {} GPU cores", info.name, info.gpu_cores);
    std::println("buffer: {:.2f} GB, {} runs per grid after one warm-up run",
                 static_cast<double>(bytes) / kGB, runs);
    std::println("{:>12}  {:>10}  {:>10}", "threadgroups", "best GB/s", "median GB/s");
    double best = 0;
    for (const std::uint32_t groups : grids) {
        std::vector<double> rates;
        for (int r = 0; r <= runs; ++r) {
            auto run = calibrator->run(*queue, *data->get(), bytes, groups);
            if (!run) {
                std::println(stderr, "error: {}", run.error().describe());
                return 1;
            }
            if (run->sum != expected) {
                std::println(stderr, "error: the kernel's sum {:#x} is not the CPU's {:#x}",
                             run->sum, expected);
                return 1;
            }
            if (r > 0) { // run 0 warms up the caches of the GPU and the page tables
                rates.push_back(static_cast<double>(bytes) / run->gpu_seconds / kGB);
            }
        }
        const double top = *std::ranges::max_element(rates);
        best = std::max(best, top);
        std::println("{:>12}  {:>10.1f}  {:>10.1f}", groups, top, median(rates));
    }

    std::println("measured RAM read limit: {:.1f} GB/s", best);
    if (const auto spec = spec_ram_gb_per_s(info.name, info.gpu_cores)) {
        std::println("Apple's figure for this chip: {:.0f} GB/s; the kernel reaches {:.0f}% of it",
                     *spec, 100.0 * best / *spec);
    }
    return 0;
}
