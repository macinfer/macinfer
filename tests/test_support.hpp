// Helpers shared by the tests: paths to fixtures and models, and temporary folders.
#pragma once

#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <unistd.h>

#include "core/file_io.hpp"

namespace macinfer::test {

// CMake passes the source folder, so tests find their fixtures from any working folder.
inline std::filesystem::path source_dir() {
    return MACINFER_SOURCE_DIR;
}

// Small reference files that the repository keeps, under tests/fixtures/.
inline std::filesystem::path fixture(const std::string& relative) {
    return source_dir() / "tests" / "fixtures" / relative;
}

// Large generated reference files, under tests/data/. Git keeps them, the .safetensors
// files through Git LFS.
inline std::filesystem::path test_data(const std::string& relative) {
    return source_dir() / "tests" / "data" / relative;
}

// True when a file is a Git LFS pointer instead of its data: the clone ran without git-lfs.
// `git lfs pull` fetches the data.
inline bool is_lfs_pointer(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::string start(40, '\0');
    in.read(start.data(), static_cast<std::streamsize>(start.size()));
    return start.starts_with("version https://git-lfs.github.com/spec/");
}

// Downloaded model files, under models/.
inline std::filesystem::path model_dir(const std::string& name) {
    return source_dir() / "models" / name;
}

// True when the checkpoint of a model folder is on disk: model.safetensors.index.json and
// every shard that its weight_map names, or one model.safetensors. A folder can keep only its
// repack (macinfer/) after the shards go to free space, because the runners read only the
// repack. A test that reads the checkpoint then skips.
inline bool checkpoint_on_disk(const std::filesystem::path& dir) {
    std::ifstream in(dir / "model.safetensors.index.json");
    if (!in) {
        return std::filesystem::exists(dir / "model.safetensors");
    }
    const auto index = nlohmann::json::parse(in, nullptr, false);
    if (!index.is_object() || !index.contains("weight_map") || !index["weight_map"].is_object()) {
        return false;
    }
    std::set<std::string> shards;
    for (const auto& [name, shard] : index["weight_map"].items()) {
        if (!shard.is_string()) {
            return false;
        }
        shards.insert(shard.get<std::string>());
    }
    for (const std::string& shard : shards) {
        if (!std::filesystem::exists(dir / shard)) {
            return false;
        }
    }
    return !shards.empty();
}

// A new empty folder that is deleted with everything in it when the object dies.
class TempDir {
public:
    TempDir() {
        auto pattern = (std::filesystem::temp_directory_path() / "macinfer-test-XXXXXX").string();
        if (::mkdtemp(pattern.data()) == nullptr) {
            std::abort();
        }
        path_ = pattern;
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    const std::filesystem::path& path() const { return path_; }
    std::filesystem::path operator/(const std::string& name) const { return path_ / name; }

private:
    std::filesystem::path path_;
};

} // namespace macinfer::test
