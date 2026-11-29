// The fixed weights in GPU memory (design doc: Expert streaming, "On-disk layout": the
// engine loads the fixed weights once at startup and keeps them in RAM).
//
// Fixed weights are everything except the experts: embeddings, attention, routers, norms
// and the output layer. They are read on every token, so they never leave RAM. The loader
// reads fixed.safetensors straight into shared Metal buffers with pread, so the bytes go
// from the SSD to GPU-visible memory in one copy, and puts the buffers in a residency set.
#pragma once

#include <Metal/Metal.hpp>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "core/tensor_view.hpp"
#include "metal/device.hpp"
#include "metal/residency.hpp"

namespace macinfer {

struct WeightTensor {
    std::string name;
    DType dtype = DType::U8;
    std::vector<std::int64_t> shape;
    MTL::Buffer* buffer = nullptr;
    std::uint64_t offset = 0; // inside buffer
    std::uint64_t size = 0;   // bytes

    std::uint64_t gpu_address() const { return buffer->gpuAddress() + offset; }
    std::span<const std::byte> bytes() const {
        return {static_cast<const std::byte*>(buffer->contents()) + offset,
                static_cast<std::size_t>(size)};
    }
    TensorView view() const { return TensorView{bytes(), dtype, shape}; }
};

class WeightStore {
public:
    // Every tensor starts at a multiple of this many bytes inside its buffer.
    static constexpr std::uint64_t kAlignment = 256;

    // max_buffer_bytes caps each buffer below maxBufferLength; 0 means no extra cap.
    static Result<WeightStore> load(const metal::Device& device, const std::filesystem::path& path,
                                    std::uint64_t max_buffer_bytes = 0);

    const WeightTensor* find(std::string_view name) const;

    // The tensor, after a check of its dtype and shape. A wrong shape usually means a
    // config.json that does not belong to these weights.
    Result<const WeightTensor*> require(std::string_view name, DType dtype,
                                        const std::vector<std::int64_t>& shape) const;

    std::size_t tensor_count() const { return tensors_.size(); }
    std::uint64_t total_bytes() const { return total_bytes_; }
    std::size_t buffer_count() const { return buffers_.size(); }
    metal::ResidencySet& residency() { return residency_; }

private:
    explicit WeightStore(metal::ResidencySet residency) : residency_(std::move(residency)) {}

    metal::ResidencySet residency_;
    std::vector<NS::SharedPtr<MTL::Buffer>> buffers_;
    std::map<std::string, WeightTensor, std::less<>> tensors_;
    std::uint64_t total_bytes_ = 0;
};

} // namespace macinfer
