#include "experts/slot_pool.hpp"

#include <algorithm>
#include <format>

#include "experts/expert_file.hpp"

namespace macinfer::experts {

Result<SlotPool> SlotPool::create(const metal::Device& device, std::uint64_t slot_size,
                                  std::size_t num_slots, std::uint64_t max_buffer_bytes,
                                  std::uint64_t block_bytes) {
    if (slot_size == 0 || slot_size % kRecordAlignment != 0) {
        return fail(ErrorCode::InvalidArgument, "slot size {} is not a multiple of {}", slot_size,
                    kRecordAlignment);
    }
    if (num_slots == 0) {
        return fail(ErrorCode::InvalidArgument, "the pool needs at least one slot");
    }
    std::uint64_t buffer_limit = device.get()->maxBufferLength();
    if (max_buffer_bytes > 0) {
        buffer_limit = std::min(buffer_limit, max_buffer_bytes);
    }
    std::uint64_t per_buffer = buffer_limit / slot_size;
    if (block_bytes > 0) {
        per_buffer = std::min(per_buffer, (block_bytes + slot_size - 1) / slot_size);
    }
    if (per_buffer == 0) {
        return fail(ErrorCode::OutOfMemory, "one slot of {} bytes does not fit in a buffer",
                    slot_size);
    }

    auto residency = metal::ResidencySet::create(device, "expert slot pool");
    if (!residency) {
        return forward_error(residency);
    }
    SlotPool pool(std::move(*residency));
    pool.slot_size_ = slot_size;
    pool.num_slots_ = num_slots;
    pool.live_slots_ = num_slots;
    pool.slots_per_buffer_ = static_cast<std::size_t>(per_buffer);

    for (std::size_t first = 0; first < num_slots; first += pool.slots_per_buffer_) {
        const std::size_t count = std::min(pool.slots_per_buffer_, num_slots - first);
        auto buffer = device.new_shared_buffer(
            static_cast<std::size_t>(count * slot_size),
            std::format("expert slots {} to {}", first, first + count - 1));
        if (!buffer) {
            return forward_error(buffer);
        }
        pool.residency_.add(buffer->get());
        pool.buffers_.push_back(std::move(*buffer));
    }
    pool.residency_.commit();
    pool.residency_.request_residency();
    return pool;
}

void SlotPool::give_back(std::size_t buffer) {
    if (!live(buffer)) {
        return;
    }
    // The set stops making the memory resident at the commit. The buffer's last reference
    // goes with the reset, and Metal frees its memory then.
    residency_.remove(buffers_[buffer].get());
    residency_.commit();
    buffers_[buffer].reset();
    live_slots_ -= slots_in(buffer);
}

std::byte* SlotPool::data(int slot) const {
    auto* base = static_cast<std::byte*>(buffers_[buffer_index(slot)]->contents());
    return base + offset_in_buffer(slot);
}

std::uint64_t SlotPool::gpu_address(int slot) const {
    return buffers_[buffer_index(slot)]->gpuAddress() + offset_in_buffer(slot);
}

MTL::Buffer* SlotPool::buffer(int slot) const {
    return buffers_[buffer_index(slot)].get();
}

std::uint64_t SlotPool::offset_in_buffer(int slot) const {
    return static_cast<std::uint64_t>(static_cast<std::size_t>(slot) % slots_per_buffer_) *
           slot_size_;
}

} // namespace macinfer::experts
