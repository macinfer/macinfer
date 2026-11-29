// Tests for the grouping of a prefill pass's tokens by expert (experts/token_groups.hpp).
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "experts/token_groups.hpp"

namespace macinfer::experts {
namespace {

// 3 tokens, 2 experts each, out of 5: expert 4 and 1 for token 0, and so on.
TEST(TokenGroups, GroupsByExpertWithTheTokensInOrder) {
    const std::vector<std::int32_t> ids = {4, 1, 1, 0, 4, 1};
    auto groups = group_tokens(ids, 2, 5);
    ASSERT_TRUE(groups) << groups.error().describe();
    ASSERT_EQ(groups->groups.size(), 3u) << "experts 0, 1 and 4; experts 2 and 3 have no rows";
    EXPECT_EQ(groups->groups[0].expert, 0);
    EXPECT_EQ(groups->groups[0].first, 0u);
    EXPECT_EQ(groups->groups[0].count, 1u);
    EXPECT_EQ(groups->groups[1].expert, 1);
    EXPECT_EQ(groups->groups[1].first, 1u);
    EXPECT_EQ(groups->groups[1].count, 3u);
    EXPECT_EQ(groups->groups[2].expert, 4);
    EXPECT_EQ(groups->groups[2].first, 4u);
    EXPECT_EQ(groups->groups[2].count, 2u);
    // Expert 0: token 1. Expert 1: tokens 0, 1, 2. Expert 4: tokens 0, 2.
    EXPECT_EQ(groups->tokens, (std::vector<std::uint32_t>{1, 0, 1, 2, 0, 2}));
    // Token 0 picked 4 then 1: rows 4 and 1. Token 1 picked 1 then 0: rows 2 and 0.
    EXPECT_EQ(groups->rows, (std::vector<std::uint32_t>{4, 1, 2, 0, 5, 3}));
}

// Every choice has one row, and that row holds the choice's token in the choice's group.
TEST(TokenGroups, EveryChoiceHasItsOwnRow) {
    constexpr std::size_t kTokens = 50;
    constexpr std::size_t kK = 4;
    std::vector<std::int32_t> ids;
    for (std::size_t t = 0; t < kTokens; ++t) {
        for (std::size_t r = 0; r < kK; ++r) {
            ids.push_back(static_cast<std::int32_t>((t * 7 + r * 3) % 32));
        }
    }
    auto groups = group_tokens(ids, kK, 32);
    ASSERT_TRUE(groups);
    std::vector<int> seen(ids.size(), 0);
    for (std::size_t choice = 0; choice < ids.size(); ++choice) {
        const auto row = groups->rows[choice];
        ASSERT_LT(row, ids.size());
        ++seen[row];
        EXPECT_EQ(groups->tokens[row], choice / kK);
        bool in_group = false;
        for (const auto& g : groups->groups) {
            if (g.expert == ids[choice]) {
                in_group = row >= g.first && row < g.first + g.count;
            }
        }
        EXPECT_TRUE(in_group) << "choice " << choice;
    }
    EXPECT_EQ(seen, std::vector<int>(ids.size(), 1));
}

TEST(TokenGroups, RefusesBadIds) {
    EXPECT_FALSE(group_tokens(std::vector<std::int32_t>{0, 5}, 2, 5)) << "id 5 of 5 experts";
    EXPECT_FALSE(group_tokens(std::vector<std::int32_t>{0, -1}, 2, 5));
    EXPECT_FALSE(group_tokens(std::vector<std::int32_t>{0, 1, 2}, 2, 5)) << "not whole tokens";
    auto empty = group_tokens(std::vector<std::int32_t>{}, 2, 5);
    ASSERT_TRUE(empty);
    EXPECT_TRUE(empty->groups.empty());
}

} // namespace
} // namespace macinfer::experts
