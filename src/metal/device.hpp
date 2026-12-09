// The Metal device and its memory limits (design doc: Expert streaming, "Expert table and
// slot pool", and day one in the design doc).
//
// On Apple silicon the CPU and the GPU share one RAM. A buffer in shared storage mode is
// one block of that RAM that both sides read and write, with no copy. The engine puts
// every weight and every expert slot in shared buffers: the reader threads write expert
// bytes with pread, and the kernels read the same bytes.
//
// recommendedMaxWorkingSetSize is how much memory the GPU can use before macOS starts to
// push other memory out. The slot pool is sized from it.
#pragma once

#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "core/error.hpp"

namespace macinfer::metal {

struct DeviceInfo {
    std::string name;
    bool unified_memory = false;
    bool supports_metal4 = false;
    std::uint64_t recommended_max_working_set = 0; // bytes
    std::uint64_t max_buffer_length = 0;           // bytes, the largest single MTLBuffer
    std::uint64_t current_allocated = 0;           // bytes this process has allocated on the GPU
    int gpu_cores = 0; // from the I/O registry, as System Information shows it; 0 if unknown
};

class Device {
public:
    // The default GPU. Fails when there is none, or when it does not support Metal 4.
    static Result<Device> create_default();

    MTL::Device* get() const { return device_.get(); }
    DeviceInfo info() const;

    // A buffer in shared storage mode. Its contents() pointer is valid for the CPU, and
    // its gpuAddress() is valid for kernels. The memory starts zeroed.
    Result<NS::SharedPtr<MTL::Buffer>> new_shared_buffer(std::size_t bytes,
                                                         std::string_view label) const;

    // Wraps existing page-aligned memory (such as an mmap region) without copying. The
    // caller must keep the backing memory mapped until the returned buffer is destroyed.
    Result<NS::SharedPtr<MTL::Buffer>>
    new_shared_buffer_no_copy(const void* pointer, std::size_t bytes, std::string_view label) const;

private:
    explicit Device(NS::SharedPtr<MTL::Device> device) : device_(std::move(device)) {}

    NS::SharedPtr<MTL::Device> device_;
};

} // namespace macinfer::metal
