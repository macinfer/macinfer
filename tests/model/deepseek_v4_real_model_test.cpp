// The whole DeepSeek-V4-Flash model on the real weights, against Transformer.forward of
// DeepSeek's reference code (ADR-045): all 43 layers and the output head, on a prompt of
// 301 tokens of real text, then 3 decode steps. The reference values are the logits of the
// last token of each pass, and that token's streams after each layer.
//
// Over 43 layers the FP8 roundings amplify float32 noise far more than in one layer. With
// its input moved by one float32 step, the reference moves its streams by up to 1 - 6.7e-2
// in cosine similarity and its logits by up to 1 - 4.6e-3 (make_deepseek_v4_fixtures.py
// --model --noise). So this test checks the wiring of the whole model: the logits within
// about 10 times that noise, and the same top token, unless the reference itself rates the
// port's top token within 1.0 of its own. The exact checks of each layer kind are in
// deepseek_v4_real_layer_test.cpp.
//
// The model maps the checkpoint (FileMaps): the FP8 and FP4 weights stay in the OS file
// cache, which reads them from the SSD, and each prompt pass reads all of them once. The
// test needs the checkpoint in models/deepseek-v4-flash-0731 and the values from
// tools/fixtures/make_deepseek_v4_fixtures.py --model; without them it is skipped. A debug
// build skips it too.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/safetensors.hpp"
#include "model/deepseek_v4/model.hpp"
#include "model/deepseek_v4_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::deepseek_v4 {
namespace {

constexpr std::size_t kPrompt = 301;
constexpr double kLogitsCosine = 1.0 - 5e-2;
// The logit gap below which two tokens are a near tie: the noise above moves single logits
// of the reference by more than 1.
constexpr float kNearTie = 1.0f;

template <class T> std::vector<T> read(const SafetensorsFile& file, const std::string& name) {
    const TensorInfo* info = file.find(name);
    if (info == nullptr) {
        throw std::runtime_error("the fixture has no tensor " + name);
    }
    auto bytes = file.read_all(*info);
    if (!bytes) {
        throw std::runtime_error(bytes.error().describe());
    }
    std::vector<T> values(bytes->size() / sizeof(T));
    std::memcpy(values.data(), bytes->data(), bytes->size());
    return values;
}

double cosine(std::span<const float> a, std::span<const float> b) {
    double dot = 0;
    double aa = 0;
    double bb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
    }
    return dot / std::sqrt(aa * bb);
}

std::size_t argmax(std::span<const float> values) {
    return static_cast<std::size_t>(std::max_element(values.begin(), values.end()) -
                                    values.begin());
}

TEST(DeepseekV4RealModel, MatchesTheReference) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build: "
                    "ctest --preset release -R DeepseekV4RealModel";
#endif
    const auto dir = test::model_dir("deepseek-v4-flash-0731");
    const auto fixture_path = test::test_data("deepseek-v4-flash/model.safetensors");
    if (!std::filesystem::exists(dir / "config.json") || !std::filesystem::exists(fixture_path)) {
        GTEST_SKIP() << "needs the checkpoint in " << dir << " and " << fixture_path
                     << "; run uv run --group fixtures "
                        "tools/fixtures/make_deepseek_v4_fixtures.py --model";
    }
    if (test::is_lfs_pointer(fixture_path)) {
        GTEST_SKIP() << fixture_path << " is a Git LFS pointer. Run git lfs pull";
    }
    auto config = DeepseekV4Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    // The reference values come from the reference run in float32, whose caches kept float32.
    // The CPU model does the same here (ADR-082).
    config->bf16_kv_cache = false;
    auto checkpoint = Checkpoint::open(dir);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    auto fixture = SafetensorsFile::open(fixture_path);
    ASSERT_TRUE(fixture) << fixture.error().describe();

    const auto load_start = std::chrono::steady_clock::now();
    FileMaps maps;
    auto model = Model::load(lookup_in(*checkpoint), *config, &maps);
    ASSERT_TRUE(model) << model.error().describe();
    const auto run_start = std::chrono::steady_clock::now();

    const auto ids = read<std::int32_t>(*fixture, "ids");
    const auto expected_logits = read<float>(*fixture, "logits");
    const auto expected_streams = read<float>(*fixture, "streams");
    const auto vocab = static_cast<std::size_t>(config->vocab_size);
    const auto layers = static_cast<std::size_t>(config->num_layers);
    const std::size_t stream = static_cast<std::size_t>(config->hc_mult * config->hidden_size);

    std::vector<float> logits(vocab);
    std::size_t pass = 0;
    for (std::size_t first = 0; first < ids.size(); ++pass) {
        const std::size_t count = first == 0 ? kPrompt : 1;
        const auto pass_start = std::chrono::steady_clock::now();
        const auto status = model->forward(std::span(ids).subspan(first, count),
                                           static_cast<std::int64_t>(first), logits);
        ASSERT_TRUE(status) << status.error().describe();
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - pass_start).count();

        // The streams after each layer: how the noise grows with depth.
        std::string depth;
        for (std::size_t layer = 0; layer < layers; ++layer) {
            const double c = cosine(
                model->last_token_streams().subspan(layer * stream, stream),
                std::span(expected_streams).subspan((pass * layers + layer) * stream, stream));
            if (layer % 6 == 0 || layer + 1 == layers) {
                depth += std::format(" {}:{:.1e}", layer, 1.0 - c);
            }
        }
        const auto expected = std::span(expected_logits).subspan(pass * vocab, vocab);
        const double c = cosine(logits, expected);
        const float error = test::max_row_error(logits, expected, vocab);
        std::cout << std::format("  pass {} at {} ({} tokens, {:.1f} s): logits cosine 1 - {:.1e}, "
                                 "row error {:.1e}, top {} / {} (reference gap {:.3f})\n"
                                 "    streams 1 - cosine after layer:{}\n",
                                 pass, first, count, seconds, 1.0 - c, error, argmax(logits),
                                 argmax(expected),
                                 expected[argmax(expected)] - expected[argmax(logits)], depth);
        const std::size_t top = argmax(expected);
        const float gap = expected[top] - expected[argmax(logits)];
        EXPECT_LE(gap, kNearTie) << "pass " << pass << ": the port's top token is "
                                 << argmax(logits) << ", the reference's is " << top;
        EXPECT_GE(c, kLogitsCosine) << "pass " << pass;
        first += count;
    }
    std::cout << std::format(
        "  load {:.1f} s, run {:.1f} s, {:.2f} GB held, {} files mapped\n",
        std::chrono::duration<double>(run_start - load_start).count(),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count(),
        static_cast<double>(model->size_bytes()) / 1e9, maps.file_count());
}

} // namespace
} // namespace macinfer::deepseek_v4
