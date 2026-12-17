#include "experts/expert_table.hpp"

#include <cassert>

namespace macinfer::experts {

ExpertTable::ExpertTable(const ExpertIndex& index, std::size_t num_slots)
    : owners_(num_slots), free_pos_(num_slots, -1), resident_ids_(index.layers.size()),
      slot_flags_(num_slots, 0) {
    layer_offsets_.reserve(index.layers.size() + 1);
    std::size_t total_experts = 0;
    for (const auto& layer : index.layers) {
        layer_offsets_.push_back(total_experts);
        total_experts += static_cast<std::size_t>(layer.num_experts);
    }
    layer_offsets_.push_back(total_experts);

    entries_.resize(total_experts);
    resident_pos_.assign(total_experts, -1);
    for (std::size_t l = 0; l < index.layers.size(); ++l) {
        const auto& layer = index.layers[l];
        const std::size_t base = layer_offsets_[l];
        for (std::size_t e = 0; e < static_cast<std::size_t>(layer.num_experts); ++e) {
            entries_[base + e].file_offset = layer.offsets[e];
            entries_[base + e].size_bytes = static_cast<std::uint32_t>(layer.record_size);
        }
    }

    // Push in reverse, so that slot 0 is the first one handed out.
    free_.reserve(num_slots);
    for (int slot = static_cast<int>(num_slots) - 1; slot >= 0; --slot) {
        push_free(slot);
    }
}

void ExpertTable::push_free(int slot) {
    assert(free_pos_[index(slot)] < 0);
    free_pos_[index(slot)] = static_cast<int>(free_.size());
    free_.push_back(slot);
}

void ExpertTable::remove_free(int slot) {
    const int pos = free_pos_[index(slot)];
    assert(pos >= 0);
    const int last = free_.back();
    free_[static_cast<std::size_t>(pos)] = last;
    free_pos_[index(last)] = pos;
    free_.pop_back();
    free_pos_[index(slot)] = -1;
}

void ExpertTable::assign(int slot, ExpertId id) {
    const std::size_t flat = flat_index(id);
    ExpertEntry& entry = entries_[flat];
    assert(!owners_[index(slot)] && entry.slot < 0);
    owners_[index(slot)] = id;
    entry.slot = slot;
    auto& resident = resident_ids_[index(id.layer)];
    resident_pos_[flat] = static_cast<int>(resident.size());
    resident.push_back(id.expert);
    remove_free(slot);
}

void ExpertTable::release(int slot) {
    const auto owner = owners_[index(slot)];
    if (!owner) {
        return;
    }
    const std::size_t layer = index(owner->layer);
    const std::size_t flat = layer_offsets_[layer] + index(owner->expert);
    ExpertEntry& entry = entries_[flat];
    entry.slot = -1;
    entry.loading = false;
    entry.prefetched = false;
    entry.in_use_until = 0;

    auto& resident = resident_ids_[layer];
    const int pos = resident_pos_[flat];
    assert(pos >= 0);
    const int moved = resident.back();
    resident[static_cast<std::size_t>(pos)] = moved;
    resident_pos_[layer_offsets_[layer] + index(moved)] = pos;
    resident.pop_back();
    resident_pos_[flat] = -1;

    owners_[index(slot)].reset();
    push_free(slot);
}

void ExpertTable::lend(int slot) {
    assert(!owners_[index(slot)] && !lent(slot));
    remove_free(slot);
    slot_flags_[index(slot)] |= kFlagLent;
    lent_count_ += 1;
}

void ExpertTable::take_back(int slot) {
    assert(lent(slot));
    slot_flags_[index(slot)] &= static_cast<std::uint8_t>(~kFlagLent);
    lent_count_ -= 1;
    push_free(slot);
}

void ExpertTable::retire(int slot) {
    assert(!owners_[index(slot)] && !lent(slot) && !retired(slot));
    remove_free(slot);
    slot_flags_[index(slot)] |= kFlagRetired;
    retired_count_ += 1;
}

std::optional<int> ExpertTable::free_slot() const {
    if (free_.empty()) {
        return std::nullopt;
    }
    return free_.back();
}

} // namespace macinfer::experts
