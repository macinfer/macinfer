// Shared fixture helper for Mistral 5 CPU, repack, and GPU tests.
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/safetensors.hpp"
#include "model/mistral5/config.hpp"
#include "model/mistral5/model.hpp"
#include "model/mistral5/weights.hpp"

namespace macinfer::mistral5::test {

inline std::filesystem::path fixture_dir() {
    return std::filesystem::path(MACINFER_SOURCE_DIR) / "tests/fixtures/mistral5";
}

struct LoadedFixture {
    Mistral5Config config;
    std::unique_ptr<SafetensorsFile> model_file;
    std::unique_ptr<SafetensorsFile> run_file;
    std::optional<ModelWeightStore> model_weights;
    std::vector<BlockWeightStore> block_stores;

    std::vector<const BlockWeights*> block_ptrs() const {
        std::vector<const BlockWeights*> ptrs;
        ptrs.reserve(block_stores.size());
        for (const auto& store : block_stores) {
            ptrs.push_back(&store.weights());
        }
        return ptrs;
    }

    std::vector<float> run_f32(std::string_view name) const {
        const TensorInfo* info = run_file->find(name);
        EXPECT_NE(info, nullptr) << "missing fixture tensor: " << name;
        if (info == nullptr) {
            return {};
        }
        auto raw = run_file->read_all(*info);
        EXPECT_TRUE(raw.has_value());
        if (!raw) {
            return {};
        }
        std::vector<float> out(raw->size() / sizeof(float));
        std::memcpy(out.data(), raw->data(), raw->size());
        return out;
    }

    std::vector<std::int32_t> run_i32(std::string_view name) const {
        const TensorInfo* info = run_file->find(name);
        EXPECT_NE(info, nullptr) << "missing fixture tensor: " << name;
        if (info == nullptr) {
            return {};
        }
        auto raw = run_file->read_all(*info);
        EXPECT_TRUE(raw.has_value());
        if (!raw) {
            return {};
        }
        std::vector<std::int32_t> out(raw->size() / sizeof(std::int32_t));
        std::memcpy(out.data(), raw->data(), raw->size());
        return out;
    }
};

inline LoadedFixture load_fixture() {
    LoadedFixture f;
    const auto dir = fixture_dir();
    auto cfg = Mistral5Config::load(dir / "small_params.json");
    EXPECT_TRUE(cfg.has_value()) << (cfg ? "" : cfg.error().describe());
    f.config = std::move(*cfg);

    auto mf = SafetensorsFile::open(dir / "small_model.safetensors");
    EXPECT_TRUE(mf.has_value()) << (mf ? "" : mf.error().describe());
    f.model_file = std::make_unique<SafetensorsFile>(std::move(*mf));

    auto rf = SafetensorsFile::open(dir / "small_run.safetensors");
    EXPECT_TRUE(rf.has_value()) << (rf ? "" : rf.error().describe());
    f.run_file = std::make_unique<SafetensorsFile>(std::move(*rf));

    const auto lookup = lookup_in(*f.model_file);
    auto mw = ModelWeightStore::load(lookup, f.config);
    EXPECT_TRUE(mw.has_value()) << (mw ? "" : mw.error().describe());
    f.model_weights.emplace(std::move(*mw));

    f.block_stores.reserve(static_cast<std::size_t>(f.config.num_blocks));
    for (int b = 0; b < f.config.num_blocks; ++b) {
        auto bw = BlockWeightStore::load(lookup, f.config, b);
        EXPECT_TRUE(bw.has_value()) << (bw ? "" : bw.error().describe());
        f.block_stores.push_back(std::move(*bw));
    }
    return f;
}

inline float max_abs_diff(std::span<const float> a, std::span<const float> b) {
    EXPECT_EQ(a.size(), b.size());
    float best = 0.0f;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        best = std::max(best, std::abs(a[i] - b[i]));
    }
    return best;
}

} // namespace macinfer::mistral5::test
