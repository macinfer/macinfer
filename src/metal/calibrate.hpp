// The RAM read calibration (design doc: Profiling, "The measured limit").
//
// Apple publishes one RAM bandwidth figure per chip (core/chip_specs, ADR-011). That figure
// is the peak of the memory bus, and a kernel gets less. The calibrate_read kernel
// (kernels/calibrate.h) streams a buffer through the GPU as fast as it can and adds it up.
// Its bytes per second is the real read limit of this Mac, the number that a decode kernel
// can at best reach. bench_calibrate_ram runs it at several grid sizes and prints the best.
#pragma once

#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>

#include "core/error.hpp"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"

namespace macinfer::metal {

struct ReadRun {
    double gpu_seconds = 0; // from the GPU start to the GPU end of the one dispatch
    std::uint32_t sum = 0;  // the kernel's sum of every 32-bit word, with wrap-around
};

// The sum that calibrate_read must return for these bytes: every 32-bit word added, with
// wrap-around at 2^32. bytes must be a multiple of 4.
std::uint32_t wrapping_word_sum(const void* data, std::size_t bytes);

class ReadCalibrator {
public:
    static constexpr std::uint32_t kThreadsPerGroup = 256;

    // max_threadgroups is the largest grid that run() accepts. The calibrator adds its own
    // small buffers to the queue's residency.
    static Result<ReadCalibrator> create(const Device& device, PipelineCache& pipelines,
                                         CommandQueue& queue, std::uint32_t max_threadgroups);

    // One dispatch of calibrate_read over the first `bytes` of data, a multiple of 16. The
    // caller makes data resident on the queue. Waits for the GPU, and returns its time and
    // the sum.
    Result<ReadRun> run(CommandQueue& queue, const MTL::Buffer& data, std::uint64_t bytes,
                        std::uint32_t threadgroups);

private:
    ReadCalibrator(MTL::ComputePipelineState* pipeline, NS::SharedPtr<MTL4::ArgumentTable> table,
                   NS::SharedPtr<MTL::Buffer> partial, NS::SharedPtr<MTL::Buffer> count,
                   ResidencySet residency, std::uint32_t max_threadgroups)
        : pipeline_(pipeline), table_(std::move(table)), partial_(std::move(partial)),
          count_(std::move(count)), residency_(std::move(residency)),
          max_threadgroups_(max_threadgroups) {}

    MTL::ComputePipelineState* pipeline_; // owned by the pipeline cache
    NS::SharedPtr<MTL4::ArgumentTable> table_;
    NS::SharedPtr<MTL::Buffer> partial_; // one uint per SIMD group
    NS::SharedPtr<MTL::Buffer> count_;   // the kernel's `count`: Metal 4 binds no bytes
    ResidencySet residency_;
    std::uint32_t max_threadgroups_;
};

} // namespace macinfer::metal
