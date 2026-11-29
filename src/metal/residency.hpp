// Residency sets (design doc: Expert streaming, "Expert table and slot pool").
//
// In Metal 4 a command buffer can only touch memory that a residency set makes resident.
// The engine uses a few sets with large allocations: one for the fixed weights and one
// for the expert slot pool. The pool is one set with one or more big buffers, so the GPU
// can always read every slot, whatever expert the slot holds at the moment.
#pragma once

#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/error.hpp"
#include "metal/device.hpp"

namespace macinfer::metal {

class ResidencySet {
public:
    static Result<ResidencySet> create(const Device& device, std::string_view label,
                                       std::size_t initial_capacity = 16);

    // Adds and removes take effect at the next commit().
    void add(const MTL::Allocation* allocation) { set_->addAllocation(allocation); }
    void remove(const MTL::Allocation* allocation) { set_->removeAllocation(allocation); }
    void commit() { set_->commit(); }

    // Asks Metal to make the memory resident now, so that the first command buffer does
    // not wait for it.
    void request_residency() { set_->requestResidency(); }

    std::uint64_t allocated_size() const { return set_->allocatedSize(); }
    std::size_t allocation_count() const { return set_->allocationCount(); }
    MTL::ResidencySet* get() const { return set_.get(); }

private:
    explicit ResidencySet(NS::SharedPtr<MTL::ResidencySet> set) : set_(std::move(set)) {}

    NS::SharedPtr<MTL::ResidencySet> set_;
};

} // namespace macinfer::metal
