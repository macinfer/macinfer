// The expert table (design doc: Expert streaming, "Expert table and slot pool").
//
// One entry per (layer, expert). Like the block table of PagedAttention, it maps a logical
// name to a physical place: where the expert's record is on the SSD, and which slot of the
// RAM pool holds it, if any. The kernels never see the table. They get slot indexes.
//
// The table only stores state. The cache policy decides what changes, and the expert store
// changes it. Both run on one thread, so the table has no lock of its own.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "experts/expert_file.hpp"

namespace macinfer::experts {

struct ExpertId {
    int layer = 0;
    int expert = 0;
    bool operator==(const ExpertId&) const = default;
};

struct ExpertEntry {
    std::uint64_t file_offset = 0;  // start of the expert's record in experts.bin
    std::uint32_t size_bytes = 0;   // record size, the same for every expert of a layer
    std::int32_t slot = -1;         // slot in the pool, or -1 when the expert is only on the SSD
    float score = 0.0f;             // use count, halved every halving period
    std::uint64_t in_use_until = 0; // timeline value of the last command buffer that reads the slot
    bool loading = false;           // a read into the slot is still running
    bool prefetched = false;        // a prefetch loaded it, and nothing has used it yet
};

class ExpertTable {
public:
    ExpertTable(const ExpertIndex& index, std::size_t num_slots);

    ExpertEntry& at(ExpertId id) { return layers_[index(id.layer)][index(id.expert)]; }
    const ExpertEntry& at(ExpertId id) const { return layers_[index(id.layer)][index(id.expert)]; }

    int num_layers() const { return static_cast<int>(layers_.size()); }
    int num_experts(int layer) const { return static_cast<int>(layers_[index(layer)].size()); }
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
    bool lent(int slot) const { return lent_[index(slot)]; }
    std::size_t lent_count() const { return lent_count_; }
    // A free slot whose memory went back to macOS (ADR-056) leaves the free slots for good.
    void retire(int slot);
    bool retired(int slot) const { return retired_[index(slot)]; }
    std::size_t retired_count() const { return retired_count_; }
    // Number of slots that hold experts of this layer.
    int resident_count(int layer) const { return resident_[index(layer)]; }

private:
    static std::size_t index(int value) { return static_cast<std::size_t>(value); }

    std::vector<std::vector<ExpertEntry>> layers_;
    std::vector<std::optional<ExpertId>> owners_;
    std::vector<int> free_; // stack of free slots
    std::vector<int> resident_;
    std::vector<bool> lent_;
    std::size_t lent_count_ = 0;
    std::vector<bool> retired_;
    std::size_t retired_count_ = 0;
};

} // namespace macinfer::experts
