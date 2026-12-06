// Tests for real Qwen4-35B-A3B layers on the CPU against transformers: layers 0 and 1
// (Gated DeltaNet, and the n-gram layer at 1), 3 (the first sparse attention) and 39 (the
// last). tools/fixtures/make_qwen4_fixtures.py --real runs them on the embeddings of 2,400
// tokens of docs/design.md, copied into the 4 streams, and keeps 24 positions. 2,400 tokens
// are more than the indexer's budget of 2,048, so the sparse attention drops tokens.
//
// It needs the repack in models/qwen4-35b-a3b-fp8/macinfer and
// tests/data/qwen4-35b-a3b-fp8/layers.safetensors, and it runs in the release build only.
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <string>
#include <vector>

#include "core/safetensors.hpp"
#include "model/deepseek_v4_fixture.hpp"
#include "model/qwen4/layer.hpp"
#include "model/qwen4/weights.hpp"
#include "test_support.hpp"

namespace macinfer::qwen4 {
namespace {

// A tensor of the reference file as T values.
template <class T>
std::vector<T> read(const SafetensorsFile& file, const std::string& name, DType dtype) {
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

// The rows of `values` [tokens][row] at the given positions.
std::vector<float> rows_at(const std::vector<float>& values, std::size_t row,
                           const std::vector<std::int32_t>& positions) {
    std::vector<float> out;
    for (const std::int32_t p : positions) {
        const auto begin =
            values.begin() + static_cast<std::ptrdiff_t>(p) * static_cast<std::ptrdiff_t>(row);
        out.insert(out.end(), begin, begin + static_cast<std::ptrdiff_t>(row));
    }
    return out;
}

TEST(Qwen4RealLayer, MatchesTheReference) {
#ifndef NDEBUG
    GTEST_SKIP() << "real layers take too long in a debug build; run the release build: "
                    "ctest --preset release -R Qwen4RealLayer";
#endif
    const auto dir = test::model_dir("qwen4-35b-a3b-fp8");
    const auto repack = dir / "macinfer";
    const auto data_path = test::test_data("qwen4-35b-a3b-fp8/layers.safetensors");
    if (!experts::is_repacked(repack) || !std::filesystem::exists(repack / kNgramFile) ||
        !std::filesystem::exists(data_path)) {
        GTEST_SKIP() << "needs the repack in " << repack << " and " << data_path
                     << "; run uv run --group fixtures-qwen4 "
                        "tools/fixtures/make_qwen4_fixtures.py --real";
    }
    if (test::is_lfs_pointer(data_path)) {
        GTEST_SKIP() << data_path << " is a Git LFS pointer. Run git lfs pull";
    }
    auto config = Qwen4Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    // The reference ran in float32 with float32 caches.
    config->bf16_kv_cache = false;
    auto fixed = SafetensorsFile::open(repack / "fixed.safetensors");
    ASSERT_TRUE(fixed) << fixed.error().describe();
    auto ngram = SafetensorsFile::open(repack / kNgramFile);
    ASSERT_TRUE(ngram) << ngram.error().describe();
    auto experts = RepackedExperts::open(repack, *config);
    ASSERT_TRUE(experts) << experts.error().describe();
    auto data = SafetensorsFile::open(data_path);
    ASSERT_TRUE(data) << data.error().describe();

    FileMaps maps;
    const auto lookup = repack_lookup(*fixed, *ngram);
    auto model = ModelWeightStore::load(lookup, *config, &maps);
    ASSERT_TRUE(model) << model.error().describe();
    const auto tokens = read<std::int32_t>(*data, "tokens", DType::I32);
    const auto positions = read<std::int32_t>(*data, "positions", DType::I32);
    const auto hidden = static_cast<std::size_t>(config->hidden_size);
    const auto hc = static_cast<std::size_t>(config->hc_count);
    std::vector<float> streams(tokens.size() * hc * hidden);
    std::vector<float> row(hidden);
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        decode_rows(model->weights().embed, static_cast<std::size_t>(tokens[t]), 1, row);
        for (std::size_t s = 0; s < hc; ++s) {
            std::copy(row.begin(), row.end(),
                      streams.begin() + static_cast<std::ptrdiff_t>((t * hc + s) * hidden));
        }
    }

    const Rope rope(config->rotary_dim, config->rope_theta);
    for (const int layer : {0, 1, 3, 39}) {
        auto store = LayerWeightStore::load(lookup, *config, layer, &maps, &*experts);
        ASSERT_TRUE(store) << store.error().describe();
        LayerState state(*config, layer);
        auto out = streams;
        LayerTrace trace;
        run_layer(store->weights(), *config, rope, layer, state, out, tokens, &trace);
        const std::string at = std::format("layer{}.", layer);
        const struct {
            const std::vector<float>& values;
            const char* name;
            std::size_t row;
            float tolerance;
        } checks[] = {
            {trace.attn_mix, "attn_mix", hidden, 1e-4f},
            {trace.attn_out, "attn", hidden, 1e-4f},
            {trace.mlp_out, "mlp", hidden, 1e-4f},
            {trace.out, "out", hc * hidden, 1e-4f},
        };
        for (const auto& check : checks) {
            const auto actual = rows_at(check.values, check.row, positions);
            const auto expected = read<float>(*data, at + check.name, DType::F32);
            const float error = test::max_row_error(actual, expected, check.row);
            std::cout << at << check.name << ": max row error " << error << "\n";
            EXPECT_LE(error, check.tolerance) << at << check.name;
        }
    }
}

} // namespace
} // namespace macinfer::qwen4
