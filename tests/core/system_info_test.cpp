// Tests for the RAM size and the macOS version of this Mac (core/system_info.hpp): both are
// there on every Mac, also a virtual one, and the version has the form that `macinfer bench`
// prints.
#include <gtest/gtest.h>

#include <regex>

#include "core/system_info.hpp"

namespace macinfer {
namespace {

// Only a lower bound: a virtual Mac gets any RAM size that its host gives it. The macOS runner
// of GitHub Actions has 7 GB, less than any real Mac that MacInfer supports.
TEST(SystemInfo, RamIsAtLeastOneGigabyte) {
    const auto bytes = physical_ram_bytes();
    ASSERT_TRUE(bytes);
    EXPECT_GE(*bytes, std::uint64_t{1} << 30);
}

TEST(SystemInfo, MacosVersionIsDottedNumbers) {
    const auto version = macos_version();
    ASSERT_TRUE(version);
    EXPECT_TRUE(std::regex_match(*version, std::regex(R"(\d+(\.\d+){0,2})"))) << *version;
}

} // namespace
} // namespace macinfer
