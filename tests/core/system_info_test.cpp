// Tests for the RAM size and the macOS version of this Mac (core/system_info.hpp): both are
// there on every supported Mac, and they have the form that `macinfer bench` prints.
#include <gtest/gtest.h>

#include <regex>

#include "core/system_info.hpp"

namespace macinfer {
namespace {

TEST(SystemInfo, RamIsAWholeNumberOfGigabytes) {
    const auto bytes = physical_ram_bytes();
    ASSERT_TRUE(bytes);
    constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
    EXPECT_GE(*bytes, 8 * kGiB) << "every supported Mac has 8 GB or more";
    EXPECT_EQ(*bytes % kGiB, 0U) << "Apple sells RAM in whole gigabytes";
}

TEST(SystemInfo, MacosVersionIsDottedNumbers) {
    const auto version = macos_version();
    ASSERT_TRUE(version);
    EXPECT_TRUE(std::regex_match(*version, std::regex(R"(\d+(\.\d+){0,2})"))) << *version;
}

} // namespace
} // namespace macinfer
