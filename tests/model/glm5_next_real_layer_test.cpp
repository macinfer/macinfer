// Tests for real GLM-5.3-Flash layers on the CPU against transformers 5.26.0: layer 0 (dense KDA),
// layer 3 (MoE DSA), and layer 4 (MoE KDA). Needs a repacked zai-org/GLM-5.3-Flash checkpoint and
// reference outputs (MACINFER_GLM5_REAL_LAYERS or tests/data/glm-5.3-flash/layers.safetensors),
// and runs in the release build only.
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <string>
#include <vector>

#include "core/quant.hpp"
#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "model/glm5_next/layer.hpp"
#include "model/glm5_next/weights.hpp"
#include "model/glm5_next_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::glm5_next {
namespace {

template <class T>
std::vector<T> read_tensor(const SafetensorsFile& file, const std::string& name, DType dtype) {
    const TensorInfo* tensor = file.find(name);
    EXPECT_NE(tensor, nullptr) << name;
    if (tensor == nullptr || tensor->dtype != dtype) {
        return {};
    }
    auto bytes = file.read_all(*tensor);
    EXPECT_TRUE(bytes) << name;
    if (!bytes) {
        return {};
    }
    std::vector<T> values(bytes->size() / sizeof(T));
    std::memcpy(values.data(), bytes->data(), bytes->size());
    return values;
}

std::filesystem::path find_real_model_dir() {
    const auto repo_dir = test::model_dir("glm-5.3-flash");
    if (experts::is_repacked(repo_dir / "macinfer")) {
        return repo_dir;
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        const auto home_dir =
            std::filesystem::path(home) / ".macinfer" / "models" / "glm-5.3-flash";
        if (experts::is_repacked(home_dir / "macinfer")) {
            return home_dir;
        }
    }
    return {};
}

std::filesystem::path find_real_data_path() {
    if (const char* env = std::getenv("MACINFER_GLM5_REAL_LAYERS");
        env != nullptr && *env != '\0') {
        return env;
    }
    return test::test_data("glm-5.3-flash/layers.safetensors");
}

TEST(Glm5NextRealLayer, MatchesTheReference) {
#ifndef NDEBUG
    GTEST_SKIP() << "real layers take too long in a debug build; run the release build: "
                    "ctest --preset release -R Glm5NextRealLayer";
#endif
    const auto dir = find_real_model_dir();
    const auto data_path = find_real_data_path();
    if (dir.empty() || !std::filesystem::exists(data_path)) {
        GTEST_SKIP() << "needs repacked glm-5.3-flash and " << data_path;
    }
    if (test::is_lfs_pointer(data_path)) {
        GTEST_SKIP() << data_path << " is a Git LFS pointer. Run git lfs pull";
    }
    const auto repack = dir / "macinfer";
    auto config = Glm5NextConfig::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto fixed = SafetensorsFile::open(repack / "fixed.safetensors");
    ASSERT_TRUE(fixed) << fixed.error().describe();
    auto experts = RepackedExperts::open(repack, *config);
    ASSERT_TRUE(experts) << experts.error().describe();
    auto data = SafetensorsFile::open(data_path);
    ASSERT_TRUE(data) << data.error().describe();

    FileMaps maps;
    const auto lookup = lookup_in(*fixed);
    auto model = ModelWeightStore::load(lookup, *config, &maps);
    ASSERT_TRUE(model) << model.error().describe();

    const auto tokens = read_tensor<std::int32_t>(*data, "tokens", DType::I32);
    ASSERT_FALSE(tokens.empty());
    const auto hidden = static_cast<std::size_t>(config->hidden_size);
    const auto hc = static_cast<std::size_t>(config->hc_mult);
    const auto width = hc * hidden;

    std::vector<float> streams(tokens.size() * width);
    const auto& embed = model->weights().embed;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const std::uint8_t* src =
            embed.bytes.data() + static_cast<std::size_t>(tokens[t]) * hidden * 2;
        for (std::size_t i = 0; i < hidden; ++i) {
            std::uint16_t raw = 0;
            std::memcpy(&raw, src + i * 2, 2);
            const float val = bf16_to_float(raw);
            for (std::size_t s = 0; s < hc; ++s) {
                streams[t * width + s * hidden + i] = val;
            }
        }
    }

    for (const int layer : {0, 3, 4}) {
        auto store = LayerWeightStore::load(lookup, *config, layer, &maps, &*experts);
        ASSERT_TRUE(store) << store.error().describe();
        LayerState state(*config, layer);
        std::vector<float> out = streams;
        run_layer(store->weights(), *config, layer, state, out, nullptr);

        const auto expected =
            read_tensor<float>(*data, std::format("layer{}.out", layer), DType::F32);
        ASSERT_EQ(expected.size(), out.size());
        const float err = test::max_row_error(out, expected, width);
        std::cout << "real layer " << layer << " max error: " << err << "\n";
        test::expect_close_rows(out, expected, width, 5e-5f, std::format("real layer {}", layer));
    }
}

} // namespace
} // namespace macinfer::glm5_next
