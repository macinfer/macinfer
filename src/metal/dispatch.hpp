// Encoding kernel dispatches in Metal 4 (design doc: Kernels).
//
// Metal 4 binds a kernel's buffers through an argument table: slot i of the table holds the
// GPU address of [[buffer(i)]]. The encoder copies the table's bindings at each dispatch, so
// one table serves every dispatch of an encoder, with new addresses before each one.
//
// Metal 4 also has no setBytes: a kernel's small parameters (sizes, flags) must live in a
// buffer. ParamArena is that buffer. Each dispatch copies its parameter struct to the next
// free place and binds its address. The arena is reused only after the GPU has finished
// the command buffers that read it.
//
// The dispatches of one encoder may run at the same time. A step that reads what the step
// before it wrote must come after a barrier.
#pragma once

#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <span>
#include <string_view>
#include <type_traits>

#include "core/error.hpp"
#include "metal/device.hpp"

namespace macinfer::metal {

class ParamArena {
public:
    static Result<ParamArena> create(const Device& device, std::size_t bytes,
                                     std::string_view label);

    // Copies value to the next 16-byte aligned place and returns its GPU address. Fails when
    // the arena is full.
    template <class T> Result<MTL::GPUAddress> push(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        const std::size_t at = (used_ + 15) / 16 * 16;
        if (at + sizeof(T) > buffer_->length()) {
            return fail(ErrorCode::OutOfMemory, "the parameter arena of {} bytes is full",
                        buffer_->length());
        }
        std::memcpy(static_cast<std::byte*>(buffer_->contents()) + at, &value, sizeof(T));
        used_ = at + sizeof(T);
        return buffer_->gpuAddress() + at;
    }

    // Starts over at the first byte. Call it only when no command buffer in flight reads the
    // arena.
    void reset() { used_ = 0; }

    MTL::Buffer* buffer() const { return buffer_.get(); }
    std::size_t used() const { return used_; }

private:
    explicit ParamArena(NS::SharedPtr<MTL::Buffer> buffer) : buffer_(std::move(buffer)) {}

    NS::SharedPtr<MTL::Buffer> buffer_;
    std::size_t used_ = 0;
};

// An argument table with room for kMaxBindings buffers.
inline constexpr std::size_t kMaxBindings = 16;
Result<NS::SharedPtr<MTL4::ArgumentTable>> new_argument_table(const Device& device);

// Binds args to slots 0, 1, ... of table and dispatches `groups` threadgroups of `threads`
// threads, all in one dimension.
void dispatch(MTL4::ComputeCommandEncoder* encoder, MTL4::ArgumentTable* table,
              MTL::ComputePipelineState* pipeline, std::initializer_list<MTL::GPUAddress> args,
              std::size_t groups, std::size_t threads);

// The same with a grid of groups.width x groups.height threadgroups, for kernels whose
// threadgroups each compute one tile of a matrix.
void dispatch(MTL4::ComputeCommandEncoder* encoder, MTL4::ArgumentTable* table,
              MTL::ComputePipelineState* pipeline, std::initializer_list<MTL::GPUAddress> args,
              MTL::Size groups, std::size_t threads);
void dispatch(MTL4::ComputeCommandEncoder* encoder, MTL4::ArgumentTable* table,
              MTL::ComputePipelineState* pipeline, std::span<const MTL::GPUAddress> args,
              MTL::Size groups, std::size_t threads);

// Makes the dispatches after it wait until the dispatches before it have finished and their
// writes are visible.
void barrier(MTL4::ComputeCommandEncoder* encoder);

} // namespace macinfer::metal
