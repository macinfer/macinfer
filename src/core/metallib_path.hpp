// Locates engine.metallib at runtime so installed binaries do not depend on the build folder
// (design doc: Toolchain, Kernels).
//
// Search order:
// 1. Explicit path argument, if non-empty.
// 2. MACINFER_METALLIB environment variable, if set and non-empty.
// 3. <executable_dir>/engine.metallib (standalone release folder).
// 4. <executable_dir>/../share/macinfer/engine.metallib (CMake and Homebrew install layout).
// 5. MACINFER_METALLIB_PATH (the build directory fallback for local builds and tests).
#pragma once

#include <filesystem>
#include <string_view>

namespace macinfer {

// The folder of the running binary, with links followed. A Homebrew link in bin/ resolves to
// the Cellar folder, which also holds macinfer-repack. Empty when macOS gives no path.
std::filesystem::path current_executable_dir();

// Resolves engine.metallib using explicit_path, MACINFER_METALLIB, the running executable's
// directory, and finally MACINFER_METALLIB_PATH.
std::filesystem::path find_metallib(const std::filesystem::path& explicit_path = {});

// Pure resolver used by find_metallib() and unit tests.
std::filesystem::path resolve_metallib_path(const std::filesystem::path& explicit_path,
                                            std::string_view env_path,
                                            const std::filesystem::path& executable_dir,
                                            const std::filesystem::path& build_path);

} // namespace macinfer
