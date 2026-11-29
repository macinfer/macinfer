// Tests for the tokenizer's flat hash tables: every key is found with its value, absent
// keys are not found, and the tables grow correctly from empty.
#include <gtest/gtest.h>

#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "tokenizer/hash_tables.hpp"

namespace macinfer::tokenizer {
namespace {

// Random byte strings of 0 to 40 bytes, all 256 byte values included.
std::vector<std::string> random_keys(std::size_t count, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> length(0, 40);
    std::uniform_int_distribution<int> byte(0, 255);
    std::unordered_map<std::string, int> unique;
    std::vector<std::string> keys;
    while (keys.size() < count) {
        std::string key(static_cast<std::size_t>(length(rng)), '\0');
        for (auto& c : key) {
            c = static_cast<char>(byte(rng));
        }
        if (unique.emplace(key, 0).second) {
            keys.push_back(std::move(key));
        }
    }
    return keys;
}

TEST(HashBytes, LengthChangesTheHash) {
    // Short keys are padded with zero bytes before they are mixed, so the length must
    // count too, or "a" and "a\0" would collide every time.
    EXPECT_NE(hash_bytes(std::string_view("a", 1)), hash_bytes(std::string_view("a\0", 2)));
    EXPECT_NE(hash_bytes(""), hash_bytes(std::string_view("\0", 1)));
    EXPECT_NE(hash_bytes("12345678"), hash_bytes("123456789"));
}

TEST(BytesTable, FindsEveryKeyAndNoOtherKey) {
    const auto keys = random_keys(20'000, 1);
    BytesTable table(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        table.insert(keys[i], static_cast<std::int32_t>(i));
    }
    EXPECT_EQ(table.size(), keys.size());
    EXPECT_GE(table.slot_count(), 2 * keys.size()) << "the load must stay at one half or less";
    for (std::size_t i = 0; i < keys.size(); ++i) {
        ASSERT_EQ(table.find(keys[i]), static_cast<std::int32_t>(i)) << "key " << i;
    }
    std::unordered_map<std::string, int> present;
    for (const auto& key : keys) {
        present.emplace(key, 0);
    }
    for (const auto& key : random_keys(20'000, 2)) {
        if (!present.contains(key)) {
            ASSERT_EQ(table.find(key), BytesTable::kNotFound);
        }
    }
}

TEST(BytesTable, GrowsFromEmptyAndOverwritesDuplicates) {
    BytesTable table;
    EXPECT_EQ(table.find("x"), BytesTable::kNotFound);
    const auto keys = random_keys(5'000, 3);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        table.insert(keys[i], static_cast<std::int32_t>(i));
    }
    table.insert(keys[7], 123'456);
    EXPECT_EQ(table.size(), keys.size());
    EXPECT_EQ(table.find(keys[7]), 123'456);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        if (i != 7) {
            ASSERT_EQ(table.find(keys[i]), static_cast<std::int32_t>(i));
        }
    }
    EXPECT_THROW(table.insert("negative", -1), std::invalid_argument);
}

TEST(BytesTable, EmptyKey) {
    // A default string_view has a null data pointer.
    BytesTable table;
    table.insert("x", 1);
    EXPECT_EQ(table.find(std::string_view{}), BytesTable::kNotFound);
    table.insert(std::string_view{}, 42);
    EXPECT_EQ(table.find(std::string_view{}), 42);
    EXPECT_EQ(table.find(""), 42);
    EXPECT_EQ(table.find("x"), 1);
}

TEST(PairTable, FindsEveryPairAndNoOtherPair) {
    // A fixed seed, so that a failure comes back on every run.
    std::mt19937_64 rng(4); // NOLINT(bugprone-random-generator-seed)
    std::uniform_int_distribution<std::int32_t> id(0, 300'000);
    std::unordered_map<std::uint64_t, PairTable::Merge> expected;
    PairTable table(10'000);
    while (expected.size() < 10'000) {
        const std::int32_t left = id(rng);
        const std::int32_t right = id(rng);
        const PairTable::Merge merge{static_cast<std::int32_t>(expected.size()), id(rng)};
        const auto key =
            (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
        if (expected.emplace(key, merge).second) {
            table.insert(left, right, merge);
        }
    }
    EXPECT_EQ(table.size(), expected.size());
    for (const auto& [key, merge] : expected) {
        const auto found = table.find(static_cast<std::int32_t>(key >> 32),
                                      static_cast<std::int32_t>(key & 0xFFFFFFFF));
        ASSERT_EQ(found.rank, merge.rank);
        ASSERT_EQ(found.result, merge.result);
    }
    for (int i = 0; i < 10'000; ++i) {
        const std::int32_t left = id(rng);
        const std::int32_t right = id(rng);
        const auto key =
            (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
        if (!expected.contains(key)) {
            ASSERT_LT(table.find(left, right).rank, 0);
        }
    }
}

TEST(PairTable, GrowsFromEmptyAndOverwritesDuplicates) {
    PairTable table;
    EXPECT_LT(table.find(1, 2).rank, 0);
    for (std::int32_t i = 0; i < 3'000; ++i) {
        table.insert(i, i + 1, {i, i * 2});
    }
    table.insert(5, 6, {99, 100});
    EXPECT_EQ(table.size(), 3'000u);
    EXPECT_EQ(table.find(5, 6).rank, 99);
    EXPECT_EQ(table.find(5, 6).result, 100);
    for (std::int32_t i = 0; i < 3'000; ++i) {
        if (i != 5) {
            ASSERT_EQ(table.find(i, i + 1).result, i * 2);
        }
    }
    EXPECT_LT(table.find(6, 5).rank, 0) << "the order of the pair matters";
    EXPECT_THROW(table.insert(1, 1, {-1, 0}), std::invalid_argument);
}

} // namespace
} // namespace macinfer::tokenizer
