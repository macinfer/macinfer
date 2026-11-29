#include "tokenizer/hash_tables.hpp"

#include <limits>
#include <stdexcept>

namespace macinfer::tokenizer {
namespace {

// The smallest power of two that keeps the load at one half or less.
std::size_t slot_count_for(std::size_t keys) {
    std::size_t count = 2;
    while (count < 2 * keys) {
        count *= 2;
    }
    return count;
}

int log2_of(std::size_t power_of_two) {
    int bits = 0;
    while ((std::size_t{1} << bits) < power_of_two) {
        ++bits;
    }
    return bits;
}

} // namespace

BytesTable::BytesTable(std::size_t keys) : slots_(slot_count_for(keys)), mask_(slots_.size() - 1) {}

void BytesTable::insert(std::string_view key, std::int32_t value) {
    if (value < 0) {
        throw std::invalid_argument("BytesTable values must be 0 or more");
    }
    const std::uint64_t h = hash_bytes(key);
    const auto tag = static_cast<std::uint32_t>(h >> 32);
    for (std::size_t i = h & mask_;; i = (i + 1) & mask_) {
        Slot& slot = slots_[i];
        if (slot.value < 0) {
            break;
        }
        if (slot.tag == tag && key_of(slot) == key) {
            slot.value = value;
            return;
        }
    }
    if (keys_.size() + key.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("BytesTable keys are over 4 GiB");
    }
    if (2 * (size_ + 1) > slots_.size()) {
        grow();
    }
    const Slot slot{tag, static_cast<std::uint32_t>(keys_.size()),
                    static_cast<std::uint32_t>(key.size()), value};
    keys_.append(key);
    place(slot, h);
    ++size_;
}

void BytesTable::place(const Slot& slot, std::uint64_t hash) {
    for (std::size_t i = hash & mask_;; i = (i + 1) & mask_) {
        if (slots_[i].value < 0) {
            slots_[i] = slot;
            return;
        }
    }
}

void BytesTable::grow() {
    const std::vector<Slot> old = std::move(slots_);
    slots_.assign(old.size() * 2, Slot{});
    mask_ = slots_.size() - 1;
    for (const Slot& slot : old) {
        if (slot.value >= 0) {
            place(slot, hash_bytes(key_of(slot)));
        }
    }
}

PairTable::PairTable(std::size_t keys)
    : slots_(slot_count_for(keys)), mask_(slots_.size() - 1), shift_(64 - log2_of(slots_.size())) {}

void PairTable::insert(std::int32_t left, std::int32_t right, Merge merge) {
    if (merge.rank < 0) {
        throw std::invalid_argument("PairTable ranks must be 0 or more");
    }
    const std::uint64_t key = pack(left, right);
    for (std::size_t i = first_slot(key);; i = (i + 1) & mask_) {
        Slot& slot = slots_[i];
        if (slot.merge.rank < 0) {
            break;
        }
        if (slot.key == key) {
            slot.merge = merge;
            return;
        }
    }
    if (2 * (size_ + 1) > slots_.size()) {
        grow();
    }
    place(Slot{key, merge});
    ++size_;
}

void PairTable::place(const Slot& slot) {
    for (std::size_t i = first_slot(slot.key);; i = (i + 1) & mask_) {
        if (slots_[i].merge.rank < 0) {
            slots_[i] = slot;
            return;
        }
    }
}

void PairTable::grow() {
    const std::vector<Slot> old = std::move(slots_);
    slots_.assign(old.size() * 2, Slot{});
    mask_ = slots_.size() - 1;
    shift_ = 64 - log2_of(slots_.size());
    for (const Slot& slot : old) {
        if (slot.merge.rank >= 0) {
            place(slot);
        }
    }
}

} // namespace macinfer::tokenizer
