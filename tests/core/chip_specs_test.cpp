// Tests for the table of Apple's RAM bandwidth figures (ADR-011): exact names, the two
// versions of a Max chip picked by GPU core count, and nothing for an unknown chip.
#include <gtest/gtest.h>

#include "core/chip_specs.hpp"

namespace macinfer {
namespace {

TEST(ChipSpecs, ChipsWithOneVersion) {
    EXPECT_EQ(spec_ram_gb_per_s("Apple M1 Pro", 16), 200.0);
    EXPECT_EQ(spec_ram_gb_per_s("Apple M1 Pro", 14), 200.0) << "both M1 Pro versions";
    EXPECT_EQ(spec_ram_gb_per_s("Apple M1 Pro", 0), 200.0) << "the core count is not needed";
    EXPECT_EQ(spec_ram_gb_per_s("Apple M3 Pro", 18), 150.0);
    EXPECT_EQ(spec_ram_gb_per_s("Apple M4 Pro", 20), 273.0);
    EXPECT_EQ(spec_ram_gb_per_s("Apple M5 Pro", 20), 307.0);
    EXPECT_EQ(spec_ram_gb_per_s("Apple M3 Ultra", 80), 819.0);
}

TEST(ChipSpecs, MaxChipsWithTwoVersions) {
    EXPECT_EQ(spec_ram_gb_per_s("Apple M3 Max", 30), 300.0);
    EXPECT_EQ(spec_ram_gb_per_s("Apple M3 Max", 40), 400.0);
    EXPECT_EQ(spec_ram_gb_per_s("Apple M4 Max", 32), 410.0);
    EXPECT_EQ(spec_ram_gb_per_s("Apple M4 Max", 40), 546.0);
    EXPECT_EQ(spec_ram_gb_per_s("Apple M5 Max", 32), 460.0);
    EXPECT_EQ(spec_ram_gb_per_s("Apple M5 Max", 40), 614.0);
    EXPECT_EQ(spec_ram_gb_per_s("Apple M5 Max", 0), std::nullopt)
        << "without the core count, the version is unknown";
}

TEST(ChipSpecs, UnknownChips) {
    EXPECT_EQ(spec_ram_gb_per_s("Apple M1", 8), std::nullopt) << "older than the M1 Pro";
    EXPECT_EQ(spec_ram_gb_per_s("Apple M9 Pro", 20), std::nullopt);
    EXPECT_EQ(spec_ram_gb_per_s("apple m1 pro", 16), std::nullopt) << "names match exactly";
    EXPECT_EQ(spec_ram_gb_per_s("", 0), std::nullopt);
}

} // namespace
} // namespace macinfer
