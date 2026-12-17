// The expert table (design doc: Expert streaming, "Expert table and slot pool").
//
// One entry per (layer, expert). Like the block table of PagedAttention, it maps a logical
// name to a physical place: where the expert's record is on the SSD, and which slot of the
// RAM pool holds it, if any. The kernels never see the table. They get slot indexes.
//
// Entries sit in one flat array indexed by layer offset so lookups avoid a second heap
// indirection and score halving sweeps contiguous memory. Each layer also keeps a compact
// list of currently resident expert IDs, and the free-slot stack keeps a reverse index array,
// so eviction scans touch only resident experts and slot updates stay O(1).
//
// The table only stores state. The cache policy decides what changes, and the expert store
// changes it. Both run on one thread, so the table has no lock of its own.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "experts/expert_file.hpp"

namespace macinfer::experts {

struct ExpertId {
    int layer = 0;
    int expert = 0;
    bool operator==(const ExpertId&) const = default;
};

struct ExpertEntry {
    // Ordered by alignment so two entries fit cleanly in one 64-byte cache line (32 bytes each).
    std::uint64_t file_offset = 0;  // start of the expert's record in experts.bin
    std::uint64_t in_use_until = 0; // timeline value of the last command buffer that reads the slot
    std::uint32_t size_bytes = 0;   // record size, the same for every expert of a layer
    std::int32_t slot = -1;         // slot in the pool, or -1 when the expert is only on the SSD
    float score = 0.0f;             // use count, halved every halving period
    bool loading = false;           // a read into the slot is still running
    bool prefetched = false;        // a prefetch loaded it, and nothing has used it yet
};
static_assert(sizeof(ExpertEntry) == 32);

class ExpertTable {
public:
    ExpertTable(const ExpertIndex& index, std::size_t num_slots);

    ExpertEntry& at(ExpertId id) { return entries_[flat_index(id)]; }
    const ExpertEntry& at(ExpertId id) const { return entries_[flat_index(id)]; }

    std::span<ExpertEntry> entries() { return entries_; }
    std::span<const ExpertEntry> entries() const { return entries_; }

    std::span<ExpertEntry> layer_entries(int layer) {
        const std::size_t l = index(layer);
        const std::size_t begin = layer_offsets_[l];
        return std::span<ExpertEntry>(entries_.data() + begin, layer_offsets_[l + 1] - begin);
    }
    std::span<const ExpertEntry> layer_entries(int layer) const {
        const std::size_t l = index(layer);
        const std::size_t begin = layer_offsets_[l];
        return std::span<const ExpertEntry>(entries_.data() + begin, layer_offsets_[l + 1] - begin);
    }

    int num_layers() const { return static_cast<int>(resident_ids_.size()); }
    int num_experts(int layer) const {
        const std::size_t l = index(layer);
        return static_cast<int>(layer_offsets_[l + 1] - layer_offsets_[l]);
    }
    std::size_t num_slots() const { return owners_.size(); }

    // The expert in a slot, or nothing when the slot is free.
    std::optional<ExpertId> owner(int slot) const { return owners_[index(slot)]; }

    // Puts an expert into a free slot.
    void assign(int slot, ExpertId id);
    // Empties a slot. The expert goes back to "only on the SSD".
    void release(int slot);

    std::optional<int> free_slot() const;
    std::size_t free_count() const { return free_.size(); }

    // A free slot that the expert store lends out (ADR-054) leaves the free slots: no expert
    // can take it until it comes back. take_back() makes it free again.
    void lend(int slot);
    void take_back(int slot);
    bool lent(int slot) const { return (slot_flags_[index(slot)] & kFlagLent) != 0; }
    std::size_t lent_count() const { return lent_count_; }
    // A free slot whose memory went back to macOS (ADR-056) leaves the free slots for good.
    void retire(int slot);
    bool retired(int slot) const { return (slot_flags_[index(slot)] & kFlagRetired) != 0; }
    std::size_t retired_count() const { return retired_count_; }
    // Number of slots that hold experts of this layer.
    int resident_count(int layer) const {
        return static_cast<int>(resident_ids_[index(layer)].size());
    }
    // Resident expert indexes of this layer, in no fixed order.
    std::span<const int> resident_experts(int layer) const { return resident_ids_[index(layer)]; }

private:
    static constexpr std::uint8_t kFlagLent = 1u << 0;
    static constexpr std::uint8_t kFlagRetired = 1u << 1;

    static std::size_t index(int value) { return static_cast<std::size_t>(value); }
    std::size_t flat_index(ExpertId id) const {
        return layer_offsets_[index(id.layer)] + index(id.expert);
    }
    void push_free(int slot);
    void remove_free(int slot);

    std::vector<ExpertEntry> entries_;
    std::vector<std::size_t> layer_offsets_; // size num_layers + 1
    std::vector<std::optional<ExpertId>> owners_;
    std::vector<int> free_;                      // stack of free slots
    std::vector<int> free_pos_;                  // slot -> index in free_, or -1
    std::vector<std::vector<int>> resident_ids_; // per-layer resident expert indexes
    std::vector<int> resident_pos_;        // flat expert index -> index in resident_ids_[layer]
    std::vector<std::uint8_t> slot_flags_; // kFlagLent | kFlagRetired per slot
    std::size_t lent_count_ = 0;
    std::size_t retired_count_ = 0;
};

} // namespace macinfer::experts
