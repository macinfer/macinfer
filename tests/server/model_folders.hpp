// Small model folders for the tests of server/catalog.hpp and `macinfer models`: a config.json
// with a model_type, and for a repacked folder the two files that experts::is_repacked() reads.
#pragma once

#include <gtest/gtest.h>

#include <filesystem>
#include <format>
#include <fstream>
#include <string_view>

#include "experts/expert_file.hpp"

namespace macinfer::test {

inline void write_file(const std::filesystem::path& path, std::string_view text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

// A folder with a config.json. A repacked folder also gets macinfer/experts.json, an index
// with no layers, and an empty macinfer/fixed.safetensors. No weights: nothing loads them.
inline void write_model_folder(const std::filesystem::path& dir, std::string_view model_type,
                               bool repacked) {
    std::filesystem::create_directories(dir);
    write_file(dir / "config.json", std::format(R"({{"model_type": "{}"}})", model_type));
    if (repacked) {
        std::filesystem::create_directories(dir / "macinfer");
        const auto written =
            experts::write_expert_index(dir / "macinfer" / "experts.json", experts::ExpertIndex{});
        EXPECT_TRUE(written) << written.error().describe();
        write_file(dir / "macinfer" / "fixed.safetensors", "");
    }
}

} // namespace macinfer::test
