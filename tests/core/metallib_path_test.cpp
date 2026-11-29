// Tests for runtime engine.metallib resolution (core/metallib_path.hpp).
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

#include "core/metallib_path.hpp"
#include "test_support.hpp"

namespace macinfer {
namespace {

void touch_file(const std::filesystem::path& path) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path);
    out << "stub";
}

TEST(MetallibPath, ExplicitPathWinsOverEverything) {
    const test::TempDir dir;
    touch_file(dir / "bin" / "engine.metallib");
    const auto resolved = resolve_metallib_path(dir / "custom.metallib", "/env/engine.metallib",
                                                dir / "bin", dir / "build" / "engine.metallib");
    EXPECT_EQ(resolved, dir / "custom.metallib");
}

TEST(MetallibPath, EnvVarWinsOverInstallAndBuildPaths) {
    const test::TempDir dir;
    touch_file(dir / "bin" / "engine.metallib");
    const auto resolved = resolve_metallib_path({}, "/env/engine.metallib", dir / "bin",
                                                dir / "build" / "engine.metallib");
    EXPECT_EQ(resolved, std::filesystem::path("/env/engine.metallib"));
}

TEST(MetallibPath, FindsMetallibBesideExecutableFirst) {
    const test::TempDir dir;
    const auto beside = dir / "bin" / "engine.metallib";
    const auto share = dir / "share" / "macinfer" / "engine.metallib";
    touch_file(beside);
    touch_file(share);
    const auto resolved =
        resolve_metallib_path({}, {}, dir / "bin", dir / "build" / "engine.metallib");
    EXPECT_EQ(resolved, beside);
}

TEST(MetallibPath, FindsInstalledShareMetallib) {
    const test::TempDir dir;
    const auto share = dir / "share" / "macinfer" / "engine.metallib";
    touch_file(share);
    std::filesystem::create_directories(dir / "bin");
    const auto resolved =
        resolve_metallib_path({}, {}, dir / "bin", dir / "build" / "engine.metallib");
    EXPECT_EQ(std::filesystem::weakly_canonical(resolved),
              std::filesystem::weakly_canonical(share));
}

TEST(MetallibPath, FallsBackToBuildPathWhenNothingInstalled) {
    const test::TempDir dir;
    const auto build_lib = dir / "build" / "engine.metallib";
    const auto resolved = resolve_metallib_path({}, {}, dir / "bin", build_lib);
    EXPECT_EQ(resolved, build_lib);
}

} // namespace
} // namespace macinfer
