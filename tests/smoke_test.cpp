// Checks of the build setup only. They do not test engine code.
#include <gtest/gtest.h>

#include <Metal/Metal.hpp>

#include "core/version.hpp"

TEST(Toolchain, VersionIsSet) {
    EXPECT_FALSE(macinfer::version().empty());
}

// Passes when the metal-cpp headers, its implementation file and the frameworks are wired.
TEST(Toolchain, MetalDeviceExists) {
    MTL::Device* device = MTL::CreateSystemDefaultDevice();
    ASSERT_NE(device, nullptr);
    device->release();
}
