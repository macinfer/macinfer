// The two lookup tables of the BPE tokenizer (design doc: Repository layout, tokenizer/).
//
//   BytesTable: the raw bytes of a token to its ID. One lookup per piece of text.
//   PairTable:  two adjacent token IDs to their merge rank and the merged ID. One lookup
//               per pair of neighbors during BPE.
//
// Both tables are filled once when the tokenizer loads and then only read. That makes a
// simpler design possible than std::unordered_map, which keeps each entry in its own heap
// node and chains the nodes of a bucket with pointers. There, one lookup follows two or
// three pointers to scattered memory, and each one can be a cache miss.
//
// Here each table is one flat array of slots ("open addressing"). The hash of a key picks a
// slot. If that slot holds another key, the lookup tries the next slot, then the next,
// until it finds the key or an empty slot ("linear probing"). The array has at least twice
// as many slots as keys, so an empty slot is near, and the next slot is usually in the same
// 64-byte cache line.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace macinfer::tokenizer {

// A fast 64-bit hash of a short byte string. It reads 8 bytes at a time and mixes each
// word with one multiply and one shift. The last step is the finalizer of MurmurHash3,
// which spreads every input bit over all output bits. Not for hostile input: these tables
// are fixed, so a bad hash only makes lookups slower, never wrong.
inline std::uint64_t hash_bytes(std::string_view bytes) {
    constexpr std::uint64_t kMultiplier = 0x9E3779B97F4A7C15ULL; // 2^64 / golden ratio
    std::uint64_t h = bytes.size() * kMultiplier;
    const char* p = bytes.data();
    std::size_t left = bytes.size();
    while (left >= 8) {
        std::uint64_t word = 0;
        std::memcpy(&word, p, 8);
        h = (h ^ word) * kMultiplier;
        h ^= h >> 32;
        p += 8;
        left -= 8;
    }
    if (left > 0) {
        std::uint64_t word = 0;
        std::memcpy(&word, p, left);
        h = (h ^ word) * kMultiplier;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33;
    return h;
}

class BytesTable {
public:
    static constexpr std::int32_t kNotFound = -1;

    BytesTable() = default;
    // Room for this many keys at a load of at most one half.
    explicit BytesTable(std::size_t keys);

    // Values must be 0 or more. A key that is already in the table gets the new value.
    void insert(std::string_view key, std::int32_t value);

    std::int32_t find(std::string_view key) const {
        const std::uint64_t h = hash_bytes(key);
        // The low bits pick the slot. The high 32 bits are kept in the slot as a tag, so
        // that most wrong slots are rejected without a look at the key bytes.
        const auto tag = static_cast<std::uint32_t>(h >> 32);
        for (std::size_t i = h & mask_;; i = (i + 1) & mask_) {
            const Slot& slot = slots_[i];
            if (slot.value < 0) {
                return kNotFound;
            }
            // memcmp must not see a null pointer, even with length 0, and an empty
            // string_view can hold one.
            if (slot.tag == tag && slot.length == key.size() &&
                (key.empty() ||
                 std::memcmp(keys_.data() + slot.offset, key.data(), key.size()) == 0)) {
                return slot.value;
            }
        }
    }

    std::size_t size() const { return size_; }
    std::size_t slot_count() const { return slots_.size(); }

private:
    struct Slot {
        std::uint32_t tag = 0;
        std::uint32_t offset = 0; // of the key in keys_
        std::uint32_t length = 0;
        std::int32_t value = kNotFound; // kNotFound marks an empty slot
    };

    std::string_view key_of(const Slot& slot) const {
        return {keys_.data() + slot.offset, slot.length};
    }
    void place(const Slot& slot, std::uint64_t hash); // into the first empty slot
    void grow();

    std::vector<Slot> slots_{1};
    std::size_t mask_ = 0; // slot count minus one; the slot count is a power of two
    std::string keys_;     // all keys, one after the other
    std::size_t size_ = 0;
};

class PairTable {
public:
    struct Merge {
        std::int32_t rank = -1; // -1: the pair has no merge
        std::int32_t result = -1;
    };

    PairTable() = default;
    explicit PairTable(std::size_t keys);

    // merge.rank must be 0 or more. A pair that is already in the table gets the new merge.
    void insert(std::int32_t left, std::int32_t right, Merge merge);

    Merge find(std::int32_t left, std::int32_t right) const {
        const std::uint64_t key = pack(left, right);
        for (std::size_t i = first_slot(key);; i = (i + 1) & mask_) {
            const Slot& slot = slots_[i];
            if (slot.merge.rank < 0 || slot.key == key) {
                return slot.merge; // an empty slot has rank -1
            }
        }
    }

    std::size_t size() const { return size_; }
    std::size_t slot_count() const { return slots_.size(); }

private:
    static std::uint64_t pack(std::int32_t left, std::int32_t right) {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32) |
               static_cast<std::uint32_t>(right);
    }

    struct Slot {
        std::uint64_t key = 0;
        Merge merge;
    };

    std::size_t first_slot(std::uint64_t key) const {
        // Fibonacci hashing: one multiply, and the top bits of the product pick the slot.
        return static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ULL) >> shift_);
    }
    void place(const Slot& slot); // into the first empty slot
    void grow();

    std::vector<Slot> slots_{2};
    std::size_t mask_ = 1;
    int shift_ = 63; // 64 minus log2 of the slot count
    std::size_t size_ = 0;
};

} // namespace macinfer::tokenizer
