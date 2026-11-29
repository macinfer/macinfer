// Runtime lookup for engine.metallib (design doc: Toolchain, Kernels).
#include "core/metallib_path.hpp"

#include <cstdint>
#include <cstdlib>
#include <mach-o/dyld.h>
#include <string>

namespace macinfer {
namespace {

// Directory of the running binary, following symlinks so Homebrew bin/ symlinks resolve into
// their Cellar prefix and find ../share/macinfer/engine.metallib.
std::filesystem::path current_executable_dir() {
    std::uint32_t size = 0;
    (void)_NSGetExecutablePath(nullptr, &size);
    if (size == 0) {
        return {};
    }
    std::string raw(size, '\0');
    if (_NSGetExecutablePath(raw.data(), &size) != 0) {
        return {};
    }
    // Strip trailing null bytes written by _NSGetExecutablePath.
    raw.resize(std::char_traits<char>::length(raw.c_str()));
    if (raw.empty()) {
        return {};
    }
    std::error_code error;
    const auto canonical = std::filesystem::weakly_canonical(raw, error);
    const std::filesystem::path resolved = error ? std::filesystem::path(raw) : canonical;
    return resolved.parent_path();
}

} // namespace

std::filesystem::path resolve_metallib_path(const std::filesystem::path& explicit_path,
                                            std::string_view env_path,
                                            const std::filesystem::path& executable_dir,
                                            const std::filesystem::path& build_path) {
    if (!explicit_path.empty()) {
        return explicit_path;
    }
    if (!env_path.empty()) {
        return std::filesystem::path(env_path);
    }
    namespace fs = std::filesystem;
    std::error_code error;
    if (!executable_dir.empty()) {
        const fs::path beside_binary = executable_dir / "engine.metallib";
        if (fs::is_regular_file(beside_binary, error)) {
            return beside_binary;
        }
        error.clear();
        const fs::path installed = executable_dir / ".." / "share" / "macinfer" / "engine.metallib";
        if (fs::is_regular_file(installed, error)) {
            const fs::path normalized = fs::weakly_canonical(installed, error);
            return error ? installed.lexically_normal() : normalized;
        }
    }
    return build_path;
}

std::filesystem::path find_metallib(const std::filesystem::path& explicit_path) {
    const char* env = std::getenv("MACINFER_METALLIB");
    const std::string_view env_view = env != nullptr ? std::string_view(env) : std::string_view{};
    return resolve_metallib_path(explicit_path, env_view, current_executable_dir(),
                                 MACINFER_METALLIB_PATH);
}

} // namespace macinfer
