// GPU timestamps between kernels (design doc: Profiling, "GPU time per kernel").
//
// The timing log of the queue gives the GPU time of a whole segment. To find the slow
// kernel inside a segment, the encoder writes a GPU timestamp after each kernel into a
// counter heap: a small block of memory that the driver manages. After the GPU finishes,
// the CPU resolves the heap. Each entry is a count of GPU clock ticks, and the device's
// timestamp frequency turns ticks into seconds. The difference of two neighbors is the
// time of the kernel between them.
//
// A precise timestamp waits for all earlier work in the encoder and can split the encoder
// in two, which slows the run. So the engine writes them only with --profile. The relaxed
// kind is cheaper, but Metal may move it to the edge of the encoder, which makes it useless
// for single kernels.
//
// Measured on the M1 Pro (macOS 27.2.1): precise timestamps separate two kernel dispatches
// in one encoder, but not two copy commands. Two timestamps around a copy got the same
// value, the end of the encoder. So time kernels this way, and not copies.
#pragma once

#include <Metal/Metal.hpp>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "metal/device.hpp"

namespace macinfer::metal {

class TimestampHeap {
public:
    static Result<TimestampHeap> create(const Device& device, std::size_t count,
                                        std::string_view label);

    // Writes the GPU time into entry `index` once the work encoded before it has finished.
    void write(MTL4::ComputeCommandEncoder* encoder, std::size_t index, bool precise = true) const;
    // The same at the command buffer level, outside any encoder.
    void write(MTL4::CommandBuffer* buffer, std::size_t index) const;

    // Entries first .. first + count - 1, in seconds of GPU time, after the GPU finished the
    // work that wrote them. An entry that nothing wrote since the last invalidate() is empty.
    // The seconds have no fixed zero: only differences mean something.
    std::vector<std::optional<double>> resolve(std::size_t first, std::size_t count) const;

    // Empties entries, so that a heap used again does not report old times. Call it only
    // when no GPU work that writes the heap is still running.
    void invalidate(std::size_t first, std::size_t count) const;

    std::size_t size() const { return count_; }
    double ticks_per_second() const { return ticks_per_second_; }
    MTL4::CounterHeap* get() const { return heap_.get(); }

private:
    TimestampHeap(NS::SharedPtr<MTL4::CounterHeap> heap, std::size_t count, std::size_t entry_bytes,
                  double ticks_per_second)
        : heap_(std::move(heap)), count_(count), entry_bytes_(entry_bytes),
          ticks_per_second_(ticks_per_second) {}

    NS::SharedPtr<MTL4::CounterHeap> heap_;
    std::size_t count_ = 0;
    std::size_t entry_bytes_ = 0;
    double ticks_per_second_ = 0;
};

} // namespace macinfer::metal
