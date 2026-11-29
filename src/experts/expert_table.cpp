#include "experts/expert_table.hpp"

#include <algorithm>
#include <cassert>

namespace macinfer::experts {

ExpertTable::ExpertTable(const ExpertIndex& index, std::size_t num_slots)
    : owners_(num_slots), resident_(index.layers.size(), 0), lent_(num_slots, false),
      retired_(num_slots, false) {
    for (const auto& layer : index.layers) {
        std::vector<ExpertEntry> entries(static_cast<std::size_t>(layer.num_experts));
        for (std::size_t e = 0; e < entries.size(); ++e) {
            entries[e].file_offset = layer.offsets[e];
            entries[e].size_bytes = static_cast<std::uint32_t>(layer.record_size);
        }
        layers_.push_back(std::move(entries));
    }
    // Push in reverse, so that slot 0 is the first one handed out.
    for (int slot = static_cast<int>(num_slots) - 1; slot >= 0; --slot) {
        free_.push_back(slot);
    }
}

void ExpertTable::assign(int slot, ExpertId id) {
    ExpertEntry& entry = at(id);
    assert(!owners_[index(slot)] && entry.slot < 0);
    owners_[index(slot)] = id;
    entry.slot = slot;
    resident_[index(id.layer)] += 1;
    free_.erase(std::ranges::find(free_, slot));
}

void ExpertTable::release(int slot) {
    const auto owner = owners_[index(slot)];
    if (!owner) {
        return;
    }
    ExpertEntry& entry = at(*owner);
    entry.slot = -1;
    entry.loading = false;
    entry.prefetched = false;
    entry.in_use_until = 0;
    resident_[index(owner->layer)] -= 1;
    owners_[index(slot)].reset();
    free_.push_back(slot);
}

void ExpertTable::lend(int slot) {
    assert(!owners_[index(slot)] && !lent_[index(slot)]);
    free_.erase(std::ranges::find(free_, slot));
    lent_[index(slot)] = true;
    lent_count_ += 1;
}

void ExpertTable::take_back(int slot) {
    assert(lent_[index(slot)]);
    lent_[index(slot)] = false;
    lent_count_ -= 1;
    free_.push_back(slot);
}

void ExpertTable::retire(int slot) {
    assert(!owners_[index(slot)] && !lent_[index(slot)] && !retired_[index(slot)]);
    free_.erase(std::ranges::find(free_, slot));
    retired_[index(slot)] = true;
    retired_count_ += 1;
}

std::optional<int> ExpertTable::free_slot() const {
    if (free_.empty()) {
        return std::nullopt;
    }
    return free_.back();
}

} // namespace macinfer::experts
