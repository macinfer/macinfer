// The design doc's correctness gates for gpt-oss-20b: the CPU runner against transformers
// on the real weights, over 160 tokens of real text.
//
//   One layer    layers 0 (sliding window) and 1 (full attention) on transformers' input:
//                cosine similarity of at least 0.9999 for every token, and the same experts.
//   Full model   every layer on transformers' input, with the one-layer gate; the output
//                head on transformers' last hidden state; and the whole model run token by
//                token on its own, whose logits must reach a cosine similarity of at least
//                0.999 with the same top token at every step (ADR-014). The same tokens
//                read as one prompt, in passes of several tokens, must then give the
//                last token's logits bit for bit (ADR-016).
//
// They need the repacked weights (models/gpt-oss-20b/macinfer) and the references from
// tools/fixtures/make_gpt_oss_layer_fixtures.py (with --all for the full model); without
// them they are skipped. A debug build (sanitizers, no optimization) checks the first 16
// tokens of the full model; the release build checks all 160.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <iomanip>
#include <iostream>

#include "core/safetensors.hpp"
#include "metal/foundation.hpp"
#include "model/gpt_oss/cpu_runner.hpp"
#include "model/gpt_oss/gpu_runner.hpp"
#include "test_support.hpp"

namespace macinfer::gpt_oss {
namespace {

template <class T>
std::vector<T> read_tensor(const SafetensorsFile& file, const std::string& name) {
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

TEST(GptOssLayer, MatchesTransformersOnRealWeights) {
    const auto model = test::model_dir("gpt-oss-20b");
    const auto fixture_path = test::test_data("gpt-oss-20b/layers.safetensors");
    if (!std::filesystem::exists(model / "macinfer" / "experts.json") ||
        !std::filesystem::exists(fixture_path)) {
        GTEST_SKIP() << "needs the repacked weights in " << model / "macinfer" << " and "
                     << fixture_path
                     << "; run macinfer-repack, then uv run --group fixtures "
                        "tools/fixtures/make_gpt_oss_layer_fixtures.py";
    }
    if (test::is_lfs_pointer(fixture_path)) {
        GTEST_SKIP() << fixture_path << " is a Git LFS pointer. Run git lfs pull";
    }
    const metal::ScopedPool pool;
    auto fixture = SafetensorsFile::open(fixture_path);
    ASSERT_TRUE(fixture) << fixture.error().describe();
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device);
    // Two layers touch at most 64 experts: a 1 GB cache holds them all.
    auto runner =
        CpuRunner::open(*device, model, {.max_context = 256, .expert_cache_bytes = 1ULL << 30});
    ASSERT_TRUE(runner) << runner.error().describe();
    const auto hidden_size = static_cast<std::size_t>((*runner)->config().hidden_size);

    for (const int layer : {0, 1}) {
        const auto input = read_tensor<float>(*fixture, std::format("layer{}.input", layer));
        const auto output = read_tensor<float>(*fixture, std::format("layer{}.output", layer));
        const auto experts =
            read_tensor<std::int32_t>(*fixture, std::format("layer{}.experts", layer));
        const std::size_t tokens = input.size() / hidden_size;
        ASSERT_EQ(tokens, 160u);
        (*runner)->reset();
        double worst = 1.0;
        double max_difference = 0;
        double max_value = 0;
        std::size_t expert_mismatches = 0;
        for (std::size_t t = 0; t < tokens; ++t) {
            std::vector<float> hidden(input.begin() + static_cast<std::ptrdiff_t>(t * hidden_size),
                                      input.begin() +
                                          static_cast<std::ptrdiff_t>((t + 1) * hidden_size));
            ASSERT_TRUE((*runner)->run_layer(layer, hidden, static_cast<std::int64_t>(t)));
            const double similarity =
                cosine(hidden, {output.data() + t * hidden_size, hidden_size});
            worst = std::min(worst, similarity);
            for (std::size_t i = 0; i < hidden_size; ++i) {
                const double want = output[t * hidden_size + i];
                max_difference = std::max(max_difference, std::abs(hidden[i] - want));
                max_value = std::max(max_value, std::abs(want));
            }
            EXPECT_GE(similarity, 0.9999) << "layer " << layer << " token " << t;

            std::vector<int> want(experts.begin() + static_cast<std::ptrdiff_t>(t * 4),
                                  experts.begin() + static_cast<std::ptrdiff_t>(t * 4 + 4));
            std::vector<int> got = (*runner)->last_experts();
            std::ranges::sort(want);
            std::ranges::sort(got);
            expert_mismatches += want == got ? 0 : 1;
        }
        EXPECT_EQ(expert_mismatches, 0u) << "layer " << layer << ": tokens with other experts";
        std::cout << "layer " << layer << ": worst cosine similarity " << std::setprecision(12)
                  << worst << ", largest difference " << std::setprecision(3) << max_difference
                  << " (largest value " << max_value << ") over " << tokens << " tokens\n";
    }
}

struct Agreement {
    double worst_cosine = 1.0;
    double max_difference = 0;
    double max_value = 0;
    void add(std::span<const float> got, std::span<const float> want) {
        worst_cosine = std::min(worst_cosine, cosine(got, want));
        for (std::size_t i = 0; i < got.size(); ++i) {
            max_difference =
                std::max(max_difference, std::abs(static_cast<double>(got[i]) - want[i]));
            max_value = std::max(max_value, std::abs(static_cast<double>(want[i])));
        }
    }
};

std::size_t argmax(std::span<const float> values) {
    return static_cast<std::size_t>(std::ranges::max_element(values) - values.begin());
}

TEST(GptOssModel, MatchesTransformersOnTheWholeModel) {
    const auto model = test::model_dir("gpt-oss-20b");
    const auto fixture_path = test::test_data("gpt-oss-20b/model.safetensors");
    if (!std::filesystem::exists(model / "macinfer" / "experts.json") ||
        !std::filesystem::exists(fixture_path)) {
        GTEST_SKIP() << "needs the repacked weights in " << model / "macinfer" << " and "
                     << fixture_path
                     << "; run macinfer-repack, then uv run --group fixtures "
                        "tools/fixtures/make_gpt_oss_layer_fixtures.py --all";
    }
    if (test::is_lfs_pointer(fixture_path)) {
        GTEST_SKIP() << fixture_path << " is a Git LFS pointer. Run git lfs pull";
    }
#ifdef NDEBUG
    constexpr std::size_t kTokens = 160;
#else
    constexpr std::size_t kTokens = 16;
#endif
    const metal::ScopedPool pool;
    auto fixture = SafetensorsFile::open(fixture_path);
    ASSERT_TRUE(fixture) << fixture.error().describe();
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device);
    // A 2 GB cache holds every layer's experts for the per-layer part; the whole-model part
    // streams the rest from the SSD, as a real run does.
    // Passes of 100 tokens split the prompt of the chunked check at the end into two.
    auto runner = CpuRunner::open(
        *device, model,
        {.max_context = 256, .expert_cache_bytes = 2ULL << 30, .prefill_chunk = 100});
    ASSERT_TRUE(runner) << runner.error().describe();
    const auto& config = (*runner)->config();
    const auto hidden_size = static_cast<std::size_t>(config.hidden_size);
    const auto vocab = static_cast<std::size_t>(config.vocab_size);
    const auto tokens = read_tensor<std::int32_t>(*fixture, "tokens");
    ASSERT_GE(tokens.size(), kTokens);
    const auto row = [](const std::vector<float>& values, std::size_t t, std::size_t width) {
        return std::span<const float>(values.data() + t * width, width);
    };

    // Every layer on transformers' input: an error here belongs to that layer alone.
    std::vector<float> input = read_tensor<float>(*fixture, "hidden0");
    for (int layer = 0; layer < config.num_layers; ++layer) {
        const auto output = read_tensor<float>(*fixture, std::format("hidden{}", layer + 1));
        const auto experts =
            read_tensor<std::int32_t>(*fixture, std::format("layer{}.experts", layer));
        (*runner)->reset();
        Agreement agreement;
        std::size_t expert_mismatches = 0;
        for (std::size_t t = 0; t < kTokens; ++t) {
            std::vector<float> hidden(row(input, t, hidden_size).begin(),
                                      row(input, t, hidden_size).end());
            ASSERT_TRUE((*runner)->run_layer(layer, hidden, static_cast<std::int64_t>(t)));
            EXPECT_GE(cosine(hidden, row(output, t, hidden_size)), 0.9999)
                << "layer " << layer << " token " << t;
            agreement.add(hidden, row(output, t, hidden_size));
            std::vector<int> want(experts.begin() + static_cast<std::ptrdiff_t>(t * 4),
                                  experts.begin() + static_cast<std::ptrdiff_t>(t * 4 + 4));
            std::vector<int> got = (*runner)->last_experts();
            std::ranges::sort(want);
            std::ranges::sort(got);
            expert_mismatches += want == got ? 0 : 1;
        }
        EXPECT_EQ(expert_mismatches, 0u) << "layer " << layer << ": tokens with other experts";
        std::cout << "layer " << std::setw(2) << layer << ": worst cosine " << std::setprecision(12)
                  << agreement.worst_cosine << ", largest difference " << std::setprecision(3)
                  << agreement.max_difference << " of " << agreement.max_value << ", "
                  << expert_mismatches << " tokens with other experts\n";
        input = output;
    }

    // The output head on transformers' last hidden state.
    const auto logits = read_tensor<float>(*fixture, "logits");
    ASSERT_EQ(logits.size(), tokens.size() * vocab);
    {
        Agreement head;
        std::vector<float> got(vocab);
        for (std::size_t t = 0; t < kTokens; ++t) {
            ASSERT_TRUE((*runner)->run_head(row(input, t, hidden_size), got));
            EXPECT_GE(cosine(got, row(logits, t, vocab)), 0.9999) << "head, token " << t;
            head.add(got, row(logits, t, vocab));
        }
        std::cout << "output head: worst cosine " << std::setprecision(12) << head.worst_cosine
                  << ", largest difference " << std::setprecision(3) << head.max_difference
                  << " of " << head.max_value << "\n";
    }

    // The whole model on its own, token by token: its errors add up over the 24 layers.
    (*runner)->reset();
    Agreement whole;
    std::size_t other_top = 0;
    std::vector<float> last_logits;
    for (std::size_t t = 0; t < kTokens; ++t) {
        auto got = (*runner)->step(std::vector<std::int32_t>{tokens[t]});
        ASSERT_TRUE(got) << got.error().describe();
        last_logits.assign(got->begin(), got->end());
        const auto want = row(logits, t, vocab);
        EXPECT_GE(cosine(*got, want), 0.999) << "token " << t;
        whole.add(*got, want);
        if (argmax(*got) != argmax(want)) {
            ++other_top;
            ADD_FAILURE() << "token " << t << ": top token " << argmax(*got) << ", transformers "
                          << argmax(want);
        }
    }
    std::cout << "whole model, " << kTokens << " tokens: worst cosine " << std::setprecision(12)
              << whole.worst_cosine << ", largest difference " << std::setprecision(3)
              << whole.max_difference << " of " << whole.max_value << ", " << other_top
              << " tokens with another top token\n";

    // The same tokens as one prompt, in passes of up to 100 tokens (ADR-016): the last
    // token's logits must be the same bits as with one token per pass.
    (*runner)->reset();
    auto chunked = (*runner)->step(std::span(tokens).first(kTokens));
    ASSERT_TRUE(chunked) << chunked.error().describe();
    EXPECT_TRUE(std::ranges::equal(*chunked, last_logits))
        << "the prompt in passes of " << (*runner)->prefill_chunk() << " tokens";
}

// The milestone 3 gate of the GPU runner: the whole model on its own, token by token,
// against transformers' logits, with the pass condition of the CPU runner above. The
// kernels add in other orders than the CPU, so the logits differ from the CPU runner's in
// the last digits, but they must stay as close to transformers.
TEST(GptOssModel, GpuRunnerMatchesTransformersOnTheWholeModel) {
    const auto model = test::model_dir("gpt-oss-20b");
    const auto fixture_path = test::test_data("gpt-oss-20b/model.safetensors");
    if (!std::filesystem::exists(MACINFER_METALLIB_PATH)) {
        GTEST_SKIP() << "no " << MACINFER_METALLIB_PATH << ": the build found no Metal compiler";
    }
    if (!std::filesystem::exists(model / "macinfer" / "experts.json") ||
        !std::filesystem::exists(fixture_path) || test::is_lfs_pointer(fixture_path)) {
        GTEST_SKIP() << "needs the repacked weights in " << model / "macinfer" << " and "
                     << fixture_path;
    }
#ifdef NDEBUG
    constexpr std::size_t kTokens = 160;
#else
    constexpr std::size_t kTokens = 16;
#endif
    const metal::ScopedPool pool;
    auto fixture = SafetensorsFile::open(fixture_path);
    ASSERT_TRUE(fixture) << fixture.error().describe();
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device);
    // A 2 GB cache streams most experts from the SSD, as a real run on a small Mac does.
    auto runner =
        GpuRunner::open(*device, model, {.max_context = 256, .expert_cache_bytes = 2ULL << 30});
    ASSERT_TRUE(runner) << runner.error().describe();
    const auto vocab = static_cast<std::size_t>((*runner)->config().vocab_size);
    const auto tokens = read_tensor<std::int32_t>(*fixture, "tokens");
    const auto logits = read_tensor<float>(*fixture, "logits");
    ASSERT_GE(tokens.size(), kTokens);
    ASSERT_EQ(logits.size(), tokens.size() * vocab);

    Agreement whole;
    std::size_t other_top = 0;
    for (std::size_t t = 0; t < kTokens; ++t) {
        auto got = (*runner)->step(std::vector<std::int32_t>{tokens[t]});
        ASSERT_TRUE(got) << got.error().describe();
        const std::span<const float> want(logits.data() + t * vocab, vocab);
        EXPECT_GE(cosine(*got, want), 0.999) << "token " << t;
        whole.add(*got, want);
        if (argmax(*got) != argmax(want)) {
            ++other_top;
            ADD_FAILURE() << "token " << t << ": top token " << argmax(*got) << ", transformers "
                          << argmax(want);
        }
    }
    std::cout << "GPU runner, whole model, " << kTokens << " tokens: worst cosine "
              << std::setprecision(12) << whole.worst_cosine << ", largest difference "
              << std::setprecision(3) << whole.max_difference << " of " << whole.max_value << ", "
              << other_top << " tokens with another top token\n";
}

// The prompt pass of the GPU runner (ADR-031) on the whole model. It reads the first tokens
// in passes of 64 on TensorOps, with half inputs. The logits of the last prompt token must
// stay close to transformers. Then the rest goes in token by token, teacher forced, so the
// check also covers the KV cache that the prompt passes wrote.
//
// The half inputs tip some near ties of the routers: a few tokens then use another expert in
// a few layers, and their logits move more than rounding alone moves them. In a release run
// on 2026-11-21, token 115 used other experts in four layers and reached a cosine similarity
// of 0.99903. So each token needs 0.998 and the same top token. At most one token in ten,
// or one token in a short run, can stay below 0.99999. A wrong kernel moves every token, and
// fails both.
TEST(GptOssModel, GpuPromptPassMatchesTransformers) {
    const auto model = test::model_dir("gpt-oss-20b");
    const auto fixture_path = test::test_data("gpt-oss-20b/model.safetensors");
    if (!std::filesystem::exists(MACINFER_METALLIB_PATH)) {
        GTEST_SKIP() << "no " << MACINFER_METALLIB_PATH << ": the build found no Metal compiler";
    }
    if (!std::filesystem::exists(model / "macinfer" / "experts.json") ||
        !std::filesystem::exists(fixture_path) || test::is_lfs_pointer(fixture_path)) {
        GTEST_SKIP() << "needs the repacked weights in " << model / "macinfer" << " and "
                     << fixture_path;
    }
#ifdef NDEBUG
    constexpr std::size_t kPrompt = 100, kTokens = 160;
#else
    constexpr std::size_t kPrompt = 10, kTokens = 16;
#endif
    const metal::ScopedPool pool;
    auto fixture = SafetensorsFile::open(fixture_path);
    ASSERT_TRUE(fixture) << fixture.error().describe();
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device);
    auto runner = GpuRunner::open(
        *device, model,
        {.max_context = 256, .expert_cache_bytes = 2ULL << 30, .prefill_chunk = 64});
    ASSERT_TRUE(runner) << runner.error().describe();
    if ((*runner)->prefill_chunk() <= 1) {
        GTEST_SKIP() << "this GPU or cache reads a prompt token by token";
    }
    const auto vocab = static_cast<std::size_t>((*runner)->config().vocab_size);
    const auto tokens = read_tensor<std::int32_t>(*fixture, "tokens");
    const auto logits = read_tensor<float>(*fixture, "logits");
    ASSERT_GE(tokens.size(), kTokens);

    Agreement agreement;
    std::size_t checked = 0;
    std::size_t close = 0;
    const auto check = [&](std::span<const float> got, std::size_t t) {
        const std::span<const float> want(logits.data() + t * vocab, vocab);
        const double similarity = cosine(got, want);
        EXPECT_GE(similarity, 0.998) << "token " << t;
        EXPECT_EQ(argmax(got), argmax(want)) << "token " << t;
        agreement.add(got, want);
        ++checked;
        close += similarity >= 0.99999 ? 1 : 0;
    };
    auto prompt = (*runner)->step(std::span(tokens).first(kPrompt));
    ASSERT_TRUE(prompt) << prompt.error().describe();
    check(*prompt, kPrompt - 1);
    for (std::size_t t = kPrompt; t < kTokens; ++t) {
        auto got = (*runner)->step(std::vector<std::int32_t>{tokens[t]});
        ASSERT_TRUE(got) << got.error().describe();
        check(*got, t);
    }
    const std::size_t allowed = std::max<std::size_t>(1, checked / 10);
    EXPECT_LE(checked - close, allowed) << close << " of " << checked << " tokens reach 0.99999";
    std::cout << "GPU prompt passes of 64 over " << kPrompt << " tokens, then " << kTokens - kPrompt
              << " tokens one by one: worst cosine " << std::setprecision(12)
              << agreement.worst_cosine << ", " << close << " of " << checked
              << " tokens at 0.99999 or more, largest difference " << std::setprecision(3)
              << agreement.max_difference << " of " << agreement.max_value << "\n";
}

} // namespace
} // namespace macinfer::gpt_oss
