// The slot pool (design doc: Expert streaming, "Expert table and slot pool").
//
// Shared GPU memory cut into equal slots, one expert per slot. The reader threads write an
// expert into a slot with pread, through the slot's CPU pointer, and the kernels read the
// same bytes through the slot's GPU address. Unified memory makes both views the same RAM,
// so loading an expert is one copy from the SSD and nothing more.
//
// Metal limits the size of one buffer (maxBufferLength), so a large pool is several
// buffers, and a slot never crosses two of them. All buffers are in one residency set, so
// the GPU can read every slot at any time, whichever expert the slot holds.
//
// The pool can give a whole buffer back to macOS while the engine runs (ADR-056). Its slots
// keep their indexes but have no memory any more. The expert store makes sure that nothing
// uses them before and after.
#pragma once

#include <Metal/Metal.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/error.hpp"
#include "metal/device.hpp"
#include "metal/residency.hpp"

namespace macinfer::experts {

class SlotPool {
public:
    // slot_size must be a multiple of 16 KiB, so every slot starts on a page boundary.
    // max_buffer_bytes caps each buffer below maxBufferLength; 0 means no extra cap. With
    // block_bytes above 0, each buffer holds the fewest whole slots that reach block_bytes,
    // as far as the caps allow, so that the pool can give memory back in blocks of about
    // that size (ADR-056).
    static Result<SlotPool> create(const metal::Device& device, std::uint64_t slot_size,
                                   std::size_t num_slots, std::uint64_t max_buffer_bytes = 0,
                                   std::uint64_t block_bytes = 0);

    // How many slots fit in a byte budget.
    static std::size_t slots_for_budget(std::uint64_t budget_bytes, std::uint64_t slot_size) {
        return slot_size == 0 ? 0 : static_cast<std::size_t>(budget_bytes / slot_size);
    }

    // The slot must be live: its buffer was not given back.
    std::byte* data(int slot) const;
    std::uint64_t gpu_address(int slot) const;
    MTL::Buffer* buffer(int slot) const;
    std::uint64_t offset_in_buffer(int slot) const;

    // The slot indexes go from 0 to num_slots() - 1. Slots of a buffer that went back keep
    // their indexes, so num_slots() never changes; live_slots() counts those with memory.
    std::size_t num_slots() const { return num_slots_; }
    std::size_t live_slots() const { return live_slots_; }
    std::uint64_t slot_size() const { return slot_size_; }
    std::uint64_t total_bytes() const { return slot_size_ * num_slots_; }
    std::uint64_t live_bytes() const { return slot_size_ * live_slots_; }
    std::size_t buffer_count() const { return buffers_.size(); }
    // Slots s and s + 1 lie next to each other in memory unless s + 1 starts a new buffer,
    // at a multiple of this.
    std::size_t slots_per_buffer() const { return slots_per_buffer_; }
    std::size_t buffer_of(int slot) const { return buffer_index(slot); }
    std::size_t first_slot(std::size_t buffer) const { return buffer * slots_per_buffer_; }
    std::size_t slots_in(std::size_t buffer) const {
        return std::min(slots_per_buffer_, num_slots_ - first_slot(buffer));
    }
    bool live(std::size_t buffer) const { return buffers_[buffer].get() != nullptr; }
    bool live_slot(int slot) const { return live(buffer_index(slot)); }

    // Takes the buffer out of the residency set and frees its memory. No command buffer may
    // still read its slots and no read may still write them.
    void give_back(std::size_t buffer);
    metal::ResidencySet& residency() { return residency_; }
    // For a command queue that reads the slots: CommandQueue::add_residency_set().
    const metal::ResidencySet& residency() const { return residency_; }

private:
    SlotPool(metal::ResidencySet residency) : residency_(std::move(residency)) {}

    std::size_t buffer_index(int slot) const {
        return static_cast<std::size_t>(slot) / slots_per_buffer_;
    }

    metal::ResidencySet residency_;
    std::vector<NS::SharedPtr<MTL::Buffer>> buffers_;
    std::uint64_t slot_size_ = 0;
    std::size_t num_slots_ = 0;
    std::size_t live_slots_ = 0;
    std::size_t slots_per_buffer_ = 0;
};

} // namespace macinfer::experts
