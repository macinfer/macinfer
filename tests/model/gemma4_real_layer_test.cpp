// Real-weight one-layer CPU reference gate for google/gemma-4-26B-A4B-it (ADR-099):
// runs layers 0 (sliding_attention), 5, 17, and 29 (full_attention with attention_k_eq_v and
// proportional RoPE) on 1,056 prompt tokens + 4 decode steps of docs/design.md, checking
// every component against Gemma4TextDecoderLayer of transformers v5.24.1.
//
// Skipped in debug builds and when models/gemma-4-26b-a4b-it or
// tests/data/gemma4/layers.safetensors is absent.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <string>
#include <vector>

#include "core/safetensors.hpp"
#include "model/gemma4/config.hpp"
#include "model/gemma4/layer.hpp"
#include "model/gemma4/linear.hpp"
#include "model/gemma4/weights.hpp"
#include "model/gemma4_fixture.hpp"
#include "model/tensor_store.hpp"
#include "test_support.hpp"

namespace macinfer::gemma4 {
namespace {

constexpr std::size_t kDecodeSteps = 4;
constexpr double kMinCosine = 1.0 - 1e-9;
constexpr float kMaxRowError = 5e-5f;

double lowest_cosine(std::span<const float> a, std::span<const float> b, std::size_t row) {
    double lowest = 1.0;
    for (std::size_t begin = 0; begin + row <= a.size(); begin += row) {
        double dot = 0.0;
        double na = 0.0;
        double nb = 0.0;
        for (std::size_t i = begin; i < begin + row; ++i) {
            dot += static_cast<double>(a[i]) * b[i];
            na += static_cast<double>(a[i]) * a[i];
            nb += static_cast<double>(b[i]) * b[i];
        }
        lowest = std::min(lowest, dot / std::sqrt(na * nb));
    }
    return lowest;
}

std::vector<float> read_f32(const SafetensorsFile& file, const std::string& name) {
    const TensorInfo* info = file.find(name);
    if (info == nullptr) {
        throw std::runtime_error("missing tensor " + name);
    }
    auto bytes = file.read_all(*info);
    if (!bytes) {
        throw std::runtime_error(bytes.error().describe());
    }
    std::vector<float> out(bytes->size() / sizeof(float));
    std::memcpy(out.data(), bytes->data(), bytes->size());
    return out;
}

std::vector<std::int32_t> read_i32(const SafetensorsFile& file, const std::string& name) {
    const TensorInfo* info = file.find(name);
    if (info == nullptr) {
        throw std::runtime_error("missing tensor " + name);
    }
    auto bytes = file.read_all(*info);
    if (!bytes) {
        throw std::runtime_error(bytes.error().describe());
    }
    std::vector<std::int32_t> out(bytes->size() / sizeof(std::int32_t));
    std::memcpy(out.data(), bytes->data(), bytes->size());
    return out;
}

std::vector<float> gather_rows(std::span<const float> full, std::span<const std::int32_t> pos,
                               std::size_t row) {
    std::vector<float> out;
    out.reserve(pos.size() * row);
    for (const std::int32_t p : pos) {
        const auto start = static_cast<std::size_t>(p) * row;
        out.insert(out.end(), full.begin() + static_cast<std::ptrdiff_t>(start),
                   full.begin() + static_cast<std::ptrdiff_t>(start + row));
    }
    return out;
}

std::vector<std::int32_t> gather_i32_rows(std::span<const std::int32_t> full,
                                          std::span<const std::int32_t> pos, std::size_t row) {
    std::vector<std::int32_t> out;
    out.reserve(pos.size() * row);
    for (const std::int32_t p : pos) {
        const auto start = static_cast<std::size_t>(p) * row;
        out.insert(out.end(), full.begin() + static_cast<std::ptrdiff_t>(start),
                   full.begin() + static_cast<std::ptrdiff_t>(start + row));
    }
    return out;
}

class Gemma4RealLayer : public ::testing::TestWithParam<int> {};

TEST_P(Gemma4RealLayer, MatchesTransformers) {
#ifndef NDEBUG
    GTEST_SKIP() << "debug build skips the real-weight gate";
#endif
    const int layer = GetParam();
    const auto model_dir = test::model_dir("gemma-4-26b-a4b-it");
    const auto ref_path = test::test_data("gemma4/layers.safetensors");
    if (!std::filesystem::exists(model_dir / "config.json") || !std::filesystem::exists(ref_path) ||
        test::is_lfs_pointer(ref_path)) {
        GTEST_SKIP() << "needs " << model_dir << " and " << ref_path;
    }

    auto config = Gemma4Config::load(model_dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto checkpoint = Checkpoint::open(model_dir);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    auto ref_file = SafetensorsFile::open(ref_path);
    ASSERT_TRUE(ref_file) << ref_file.error().describe();

    FileMaps maps;
    const TensorLookup lookup = lookup_in(*checkpoint);
    auto model_store = ModelWeightStore::load(lookup, *config, &maps);
    ASSERT_TRUE(model_store) << model_store.error().describe();
    auto layer_store = LayerWeightStore::load(lookup, *config, layer, &maps);
    ASSERT_TRUE(layer_store) << layer_store.error().describe();

    const auto tokens = read_i32(*ref_file, "tokens");
    const auto positions = read_i32(*ref_file, "positions");
    const auto hidden = static_cast<std::size_t>(config->hidden_size);
    const auto top_k = static_cast<std::size_t>(config->top_k_experts);
    const std::size_t total = tokens.size();
    ASSERT_GT(total, kDecodeSteps);

    // Embed all tokens in float32, scaled by sqrt(hidden_size).
    std::vector<float> input(total * hidden);
    const float embed_scale = std::sqrt(static_cast<float>(config->hidden_size));
    for (std::size_t t = 0; t < total; ++t) {
        auto row = std::span(input).subspan(t * hidden, hidden);
        decode_rows(model_store->weights().embed, static_cast<std::size_t>(tokens[t]), 1, row);
        for (float& v : row) {
            v *= embed_scale;
        }
    }

    // Run a prompt pass followed by 4 single-token decode steps so the KV cache is exercised.
    LayerState state;
    std::vector<float> all_attn(total * hidden);
    std::vector<float> all_mlp(total * hidden);
    std::vector<float> all_moe(total * hidden);
    std::vector<float> all_out(total * hidden);
    std::vector<std::int32_t> all_idx(total * top_k);
    std::vector<float> all_weights(total * top_k);

    const std::size_t prompt = total - kDecodeSteps;
    std::size_t offset = 0;
    for (std::size_t step = 0; step <= kDecodeSteps; ++step) {
        const std::size_t count = step == 0 ? prompt : 1;
        std::vector<float> attn_out;
        std::vector<float> mlp_out;
        std::vector<float> moe_out;
        Routing routing;
        const LayerTrace trace{
            .attn_out = &attn_out,
            .mlp_out = &mlp_out,
            .routing = &routing,
            .moe_out = &moe_out,
        };
        run_layer(*config, layer_store->weights(), state,
                  std::span(input).subspan(offset * hidden, count * hidden),
                  std::span(all_out).subspan(offset * hidden, count * hidden), trace);
        std::ranges::copy(attn_out,
                          all_attn.begin() + static_cast<std::ptrdiff_t>(offset * hidden));
        std::ranges::copy(mlp_out, all_mlp.begin() + static_cast<std::ptrdiff_t>(offset * hidden));
        std::ranges::copy(moe_out, all_moe.begin() + static_cast<std::ptrdiff_t>(offset * hidden));
        std::ranges::copy(routing.experts,
                          all_idx.begin() + static_cast<std::ptrdiff_t>(offset * top_k));
        std::ranges::copy(routing.weights,
                          all_weights.begin() + static_cast<std::ptrdiff_t>(offset * top_k));
        offset += count;
    }

    const std::string tag = std::format("l{}", layer);
    const auto check_part = [&](const std::string& part, std::span<const float> full,
                                std::size_t row) {
        const auto got = gather_rows(full, positions, row);
        const auto ref = read_f32(*ref_file, tag + "." + part);
        const float err = test::max_row_error(got, ref, row);
        const double cos = lowest_cosine(got, ref, row);
        std::cout << tag << "." << part << ": max_row_err=" << err << " min_cos=" << cos << "\n";
        EXPECT_LE(err, kMaxRowError) << tag << "." << part;
        EXPECT_GE(cos, kMinCosine) << tag << "." << part;
    };

    check_part("attn_out", all_attn, hidden);
    check_part("mlp_out", all_mlp, hidden);
    check_part("router_weights", all_weights, top_k);
    check_part("moe_out", all_moe, hidden);
    check_part("out", all_out, hidden);
    EXPECT_EQ(gather_i32_rows(all_idx, positions, top_k), read_i32(*ref_file, tag + ".router_idx"))
        << tag << ".router_idx";
}

INSTANTIATE_TEST_SUITE_P(RealLayers, Gemma4RealLayer, ::testing::Values(0, 5, 17, 29),
                         [](const ::testing::TestParamInfo<int>& info) {
                             return std::format("Layer{}", info.param);
                         });

} // namespace
} // namespace macinfer::gemma4
