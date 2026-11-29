// Tests for StateSlots (generate/state_slots.hpp): a slot gives back what was saved, the
// slots outlast the object that wrote them, the least recently used slot goes first, and
// files that are not complete slots go when the folder opens.
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

#include "generate/state_slots.hpp"
#include "test_support.hpp"

namespace macinfer::generate {
namespace {

std::vector<std::byte> filled(std::size_t size, int seed) {
    std::vector<std::byte> out(size);
    for (std::size_t i = 0; i < size; ++i) {
        out[i] = static_cast<std::byte>((static_cast<std::size_t>(seed) * 31 + i) & 0xFF);
    }
    return out;
}

// A conversation of `size` tokens, chunks of 4 positions with 2 bytes per position, a
// rolling state of 8 bytes, and checkpoints at 3 (with logits) and 6.
struct Saved {
    std::vector<std::int32_t> tokens;
    std::vector<Checkpoint> checkpoints;
    std::vector<std::byte> rolling;
    int seed = 0;

    StateSlots::Conversation view() const {
        return {.tokens = tokens,
                .checkpoints = checkpoints,
                .rolling = rolling,
                .chunk = 4,
                .chunk_entries = [this](std::size_t k) -> Result<std::vector<std::byte>> {
                    const std::size_t to = std::min((k + 1) * 4, tokens.size());
                    return filled((to - k * 4) * 2, seed + static_cast<int>(k));
                }};
    }
};
Saved conversation(std::size_t size, int seed) {
    Saved out{.tokens = std::vector<std::int32_t>(size), .rolling = filled(8, seed), .seed = seed};
    for (std::size_t i = 0; i < size; ++i) {
        out.tokens[i] = static_cast<std::int32_t>(i) + seed;
    }
    out.checkpoints.push_back({.position = 3, .rolling = filled(8, seed + 50), .logits = {1.5f}});
    out.checkpoints.push_back({.position = 6, .rolling = filled(8, seed + 60)});
    return out;
}

TEST(StateSlots, ASlotGivesBackWhatWasSaved) {
    test::TempDir folder;
    auto slots = StateSlots::open({.folder = folder.path(), .max_bytes = 1 << 20});
    ASSERT_TRUE(slots) << slots.error().describe();
    const Saved saved = conversation(10, 0);
    auto id = slots->save(saved.view(), std::nullopt);
    ASSERT_TRUE(id) << id.error().describe();

    const StateSlots::Slot* slot = slots->find(*id);
    ASSERT_NE(slot, nullptr);
    EXPECT_EQ(slot->tokens, saved.tokens);
    ASSERT_EQ(slot->checkpoints.size(), 2U);
    EXPECT_EQ(slot->checkpoints[0].position, 3U);
    EXPECT_TRUE(slot->checkpoints[0].logits);
    EXPECT_FALSE(slot->checkpoints[1].logits);

    auto point = slots->read_checkpoint(*id, 0);
    ASSERT_TRUE(point);
    EXPECT_EQ(point->position, 3U);
    EXPECT_EQ(point->rolling, saved.checkpoints[0].rolling);
    EXPECT_EQ(point->logits, std::vector<float>{1.5f});
    EXPECT_EQ(*slots->read_rolling(*id), saved.rolling);

    // Position 5 needs the chunks [0, 4) and [4, 8), and all 10 the last one [8, 10) too.
    for (const std::size_t to : {5U, 10U}) {
        std::vector<std::size_t> ranges;
        ASSERT_TRUE(slots->read_entries(
            *id, to, [&](std::size_t from, std::size_t end, std::span<const std::byte> bytes) {
                EXPECT_EQ(std::vector<std::byte>(bytes.begin(), bytes.end()),
                          filled((end - from) * 2, static_cast<int>(from / 4)));
                ranges.push_back(from);
                ranges.push_back(end);
                return Status{};
            }));
        const std::vector<std::size_t> expected = to == 5
                                                      ? std::vector<std::size_t>{0, 4, 4, 8}
                                                      : std::vector<std::size_t>{0, 4, 4, 8, 8, 10};
        EXPECT_EQ(ranges, expected);
    }
}

TEST(StateSlots, SlotsOutlastTheirWriter) {
    test::TempDir folder;
    std::uint64_t first = 0;
    {
        auto slots = StateSlots::open({.folder = folder.path(), .max_bytes = 1 << 20});
        ASSERT_TRUE(slots);
        first = *slots->save(conversation(10, 0).view(), std::nullopt);
        ASSERT_TRUE(slots->save(conversation(7, 100).view(), std::nullopt));
    }
    // A save that did not finish, and a file that is not a slot.
    std::ofstream(folder.path() / "0000000000000009.slot.tmp") << "half";
    std::ofstream(folder.path() / "0000000000000008.slot") << "not a slot";

    auto slots = StateSlots::open({.folder = folder.path(), .max_bytes = 1 << 20});
    ASSERT_TRUE(slots);
    ASSERT_EQ(slots->slots().size(), 2U);
    EXPECT_EQ(slots->find(first)->tokens, conversation(10, 0).tokens);
    EXPECT_FALSE(std::filesystem::exists(folder.path() / "0000000000000009.slot.tmp"));
    EXPECT_FALSE(std::filesystem::exists(folder.path() / "0000000000000008.slot"));
    auto next = slots->save(conversation(7, 200).view(), std::nullopt);
    ASSERT_TRUE(next) << next.error().describe();
    EXPECT_EQ(*next, 3U) << "after the largest id of a slot in the folder";
    // A checkpoint past the conversation's end makes no slot.
    EXPECT_FALSE(slots->save(conversation(5, 300).view(), std::nullopt));
    EXPECT_EQ(slots->slots().size(), 3U);
}

TEST(StateSlots, TheLeastRecentlyUsedSlotGoesFirst) {
    test::TempDir folder;
    auto probe = StateSlots::open({.folder = folder.path() / "probe", .max_bytes = 1 << 20});
    const std::uint64_t one = probe->find(*probe->save(conversation(10, 0).view(), {}))->bytes;

    auto slots = StateSlots::open({.folder = folder.path() / "slots", .max_bytes = 2 * one});
    ASSERT_TRUE(slots);
    const auto a = *slots->save(conversation(10, 0).view(), std::nullopt);
    const auto b = *slots->save(conversation(10, 1).view(), std::nullopt);
    slots->touch(a);
    const auto c = *slots->save(conversation(10, 2).view(), std::nullopt);
    EXPECT_NE(slots->find(a), nullptr);
    EXPECT_EQ(slots->find(b), nullptr) << "b was used least recently";
    EXPECT_NE(slots->find(c), nullptr);
    EXPECT_EQ(slots->total_bytes(), 2 * one);

    // The order lasts across a reopen: a goes next, then c.
    auto again = StateSlots::open({.folder = folder.path() / "slots", .max_bytes = 2 * one});
    ASSERT_TRUE(again);
    (void)*again->save(conversation(10, 3).view(), std::nullopt);
    EXPECT_EQ(again->find(a), nullptr);
    EXPECT_NE(again->find(c), nullptr);

    auto small = StateSlots::open({.folder = folder.path() / "small", .max_bytes = one - 1});
    EXPECT_FALSE(small->save(conversation(10, 0).view(), std::nullopt)) << "over the limit";
    EXPECT_TRUE(small->slots().empty());
}

TEST(StateSlots, ALongerConversationReplacesItsSlot) {
    test::TempDir folder;
    auto slots =
        StateSlots::open({.folder = folder.path(), .max_bytes = 1 << 20, .max_positions = 12});
    ASSERT_TRUE(slots);
    const auto first = *slots->save(conversation(10, 0).view(), std::nullopt);
    const auto longer = *slots->save(conversation(14, 0).view(), first);
    EXPECT_EQ(slots->find(first), nullptr);
    ASSERT_EQ(slots->slots().size(), 1U);
    EXPECT_EQ(slots->slots()[0].id, longer);
    EXPECT_FALSE(slots->fits(slots->slots()[0])) << "14 positions, the context holds 12";
}

} // namespace
} // namespace macinfer::generate
