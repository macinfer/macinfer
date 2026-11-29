// The real-weight gate of the Inkling-2-Mini GPU runner (milestone 10): the whole model on
// the GPU, one token per pass, against the CPU reference (model.hpp) on the same tokens. Both
// read the repack in models/inkling-2-mini/macinfer, and the tokens are the first ones of
// the real-layer gate's text (tests/data/inkling-2-mini/layers.safetensors).
//
// The CPU reference runs first and gives its memory back before the GPU runner loads, so
// the test never holds both. A debug build skips the test: the small model in
// inkling2_gpu_test.cpp runs the same code paths under the sanitizers.
//
// A second test shrinks the expert cache while it decodes. It must get the same tokens as a
// fixed cache. Another test brings the runner back to a position with copies of its state.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "core/safetensors.hpp"
#include "model/inkling2/gpu_runner.hpp"
#include "model/inkling2/model.hpp"
#include "model/inkling2/weights.hpp"
#include "model/inkling2_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::inkling2 {
namespace {

constexpr std::size_t kTokens = 8;

double cosine(std::span<const float> a, std::span<const float> b) {
    double dot = 0;
    double na = 0;
    double nb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / std::sqrt(na * nb);
}

// The CPU reference's logits of the tokens in one pass: [tokens][unpadded vocab].
std::vector<float> cpu_logits(const Inkling2Config& config, const std::filesystem::path& repack,
                              std::span<const std::int32_t> tokens) {
    auto experts = RepackedExperts::open(repack, config);
    auto fixed = SafetensorsFile::open(repack / "fixed.safetensors");
    if (!experts || !fixed) {
        ADD_FAILURE() << "cannot open the repack in " << repack;
        return {};
    }
    FileMaps maps;
    const auto lookup = lookup_in(*fixed);
    auto weights = ModelWeightStore::load(lookup, config, &maps);
    if (!weights) {
        ADD_FAILURE() << weights.error().describe();
        return {};
    }
    std::vector<LayerWeightStore> stores;
    std::vector<const LayerWeights*> layers;
    for (int l = 0; l < config.num_layers; ++l) {
        auto store = LayerWeightStore::load(lookup, config, l, &maps, &*experts);
        if (!store) {
            ADD_FAILURE() << "layer " << l << ": " << store.error().describe();
            return {};
        }
        stores.push_back(std::move(*store));
    }
    for (const auto& store : stores) {
        layers.push_back(&store.weights());
    }
    Model model(config, weights->weights(), layers);
    return model.forward(tokens);
}

TEST(Inkling2RealGpu, MatchesTheCpuReference) {
#ifndef NDEBUG
    GTEST_SKIP() << "a debug build skips the real-weight gate";
#endif
    const auto dir = test::model_dir("inkling-2-mini");
    const auto repack = dir / "macinfer";
    const auto data = test::test_data("inkling-2-mini/layers.safetensors");
    if (!std::filesystem::exists(repack / "experts.json") || !std::filesystem::exists(data) ||
        test::is_lfs_pointer(data)) {
        GTEST_SKIP() << "needs the repack in " << repack << " and " << data;
    }
    auto config = Inkling2Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto text = SafetensorsFile::open(data);
    ASSERT_TRUE(text) << text.error().describe();
    auto bytes = text->read_all(*text->find("ids"));
    ASSERT_TRUE(bytes);
    std::vector<std::int32_t> tokens(kTokens);
    std::memcpy(tokens.data(), bytes->data(), kTokens * sizeof(std::int32_t));

    // The checkpoint is bfloat16, so the CPU reference keeps a bfloat16 cache, as the GPU does
    // (ADR-080). The same reference with a float32 cache shows how far the format alone moves
    // the logits.
    ASSERT_TRUE(config->bf16_kv_cache);
    auto started = std::chrono::steady_clock::now();
    const auto cpu = cpu_logits(*config, repack, tokens);
    ASSERT_FALSE(cpu.empty());
    Inkling2Config f32_config = *config;
    f32_config.bf16_kv_cache = false;
    const auto f32 = cpu_logits(f32_config, repack, tokens);
    ASSERT_FALSE(f32.empty());
    std::cout << std::format(
        "CPU reference: {} tokens in {:.1f} s\n", kTokens,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());

    GpuRunnerOptions options;
    options.max_context = 64;
    options.expert_cache_bytes = std::uint64_t{4} << 30;
    auto runner = GpuRunner::create(*config, repack, options);
    ASSERT_TRUE(runner) << runner.error().describe();
    const auto vocab = static_cast<std::size_t>(config->unpadded_vocab_size);
    std::vector<float> gpu(kTokens * vocab);
    started = std::chrono::steady_clock::now();
    for (std::size_t t = 0; t < kTokens; ++t) {
        auto done = (*runner)->forward(tokens[t], std::span(gpu).subspan(t * vocab, vocab));
        ASSERT_TRUE(done) << "token " << t << ": " << done.error().describe();
    }
    std::cout << std::format(
        "GPU: {} tokens in {:.2f} s\n", kTokens,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());

    double lowest = 1.0;
    std::size_t same_top = 0;
    for (std::size_t t = 0; t < kTokens; ++t) {
        const auto g = std::span(gpu).subspan(t * vocab, vocab);
        const auto c = std::span(cpu).subspan(t * vocab, vocab);
        lowest = std::min(lowest, cosine(g, c));
        same_top +=
            std::ranges::max_element(g) - g.begin() == std::ranges::max_element(c) - c.begin() ? 1
                                                                                               : 0;
    }
    const float error = test::max_row_error(gpu, cpu, vocab);
    std::cout << std::format("GPU against the CPU reference: lowest cosine 1 - {:.2e}, largest "
                             "row error {:.2e}, same top token at {} of {} positions\n",
                             1.0 - lowest, error, same_top, kTokens);
    double format_lowest = 1.0;
    for (std::size_t t = 0; t < kTokens; ++t) {
        format_lowest = std::min(format_lowest, cosine(std::span(cpu).subspan(t * vocab, vocab),
                                                       std::span(f32).subspan(t * vocab, vocab)));
    }
    const float format_error = test::max_row_error(cpu, f32, vocab);
    std::cout << std::format("bfloat16 against float32 cache on the CPU: lowest cosine 1 - "
                             "{:.2e}, largest row error {:.2e}\n",
                             1.0 - format_lowest, format_error);
    // Measured on 2026-11-29 on the M5 Pro: lowest cosine 1 - 1.4e-7, largest row error
    // 3.1e-4. With float32 caches on both sides it was 1 - 2.1e-12 and 1.6e-6 (2026-11-27).
    // A key that the GPU and the CPU compute 1e-7 apart can round to two neighboring
    // bfloat16 values, so a few keys differ by one bfloat16 step. The limits sit about 10
    // times above, and the GPU must be closer to this reference than the format moves it.
    EXPECT_EQ(same_top, kTokens);
    EXPECT_GE(lowest, 1.0 - 2e-6);
    EXPECT_LE(error, 3e-3f);
    EXPECT_LE(error, format_error);
}

// Every 4 tokens, or 4 layer runs of a prompt pass, count as short of RAM, so the cache gives
// a block back to macOS. A cache of 3 GB in blocks of 256 MB shrinks in the middle of the
// prompt passes (ADR-078) and while it decodes, greedily. Each of its two stores (ADR-076)
// keeps at least 2 blocks. The tokens are the same as with a fixed cache.
TEST(Inkling2RealGpu, ShrinkingTheCacheKeepsEveryToken) {
#ifndef NDEBUG
    GTEST_SKIP() << "a debug build skips the real-weight gate";
#endif
    const auto dir = test::model_dir("inkling-2-mini");
    const auto repack = dir / "macinfer";
    const auto data = test::test_data("inkling-2-mini/layers.safetensors");
    if (!std::filesystem::exists(repack / "experts.json") || !std::filesystem::exists(data) ||
        test::is_lfs_pointer(data)) {
        GTEST_SKIP() << "needs the repack in " << repack << " and " << data;
    }
    auto config = Inkling2Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto text = SafetensorsFile::open(data);
    ASSERT_TRUE(text) << text.error().describe();
    auto bytes = text->read_all(*text->find("ids"));
    ASSERT_TRUE(bytes);
    std::vector<std::int32_t> ids(48);
    ASSERT_GE(bytes->size(), ids.size() * sizeof(std::int32_t));
    std::memcpy(ids.data(), bytes->data(), ids.size() * sizeof(std::int32_t));

    struct Run {
        std::vector<std::int32_t> tokens;
        std::vector<CacheShrink> shrinks;
        std::uint64_t start_bytes = 0;
        std::uint64_t end_bytes = 0;
        std::uint64_t floor_bytes = 0; // two blocks of each store, or all of a smaller one
    };
    const auto run = [&](bool shrink) -> Run {
        GpuRunnerOptions options;
        options.max_context = 128;
        options.expert_cache_bytes = std::uint64_t{3} << 30;
        options.cache_block_bytes = std::uint64_t{256} << 20;
        // A prompt pass of up to 32 tokens: its buffers fit into a block of 256 MB.
        options.prompt_pass_tokens = 32;
        options.shrink_cache = shrink;
        options.memory_watch = {
            .window = 4, .launch_share = -1.0, .min_swapin_bytes = 0, .settle = 0};
        auto runner = GpuRunner::create(*config, repack, options);
        if (!runner) {
            ADD_FAILURE() << runner.error().describe();
            return {};
        }
        Run result;
        result.start_bytes = (*runner)->expert_cache_bytes();
        for (std::size_t i = 0; i < (*runner)->store_count(); ++i) {
            const auto& pool = (*runner)->store(i).pool();
            result.floor_bytes +=
                std::min(pool.total_bytes(), 2 * pool.slots_per_buffer() * pool.slot_size());
        }
        std::vector<float> logits(static_cast<std::size_t>(config->unpadded_vocab_size));
        const auto decode = [&](int steps) {
            for (int i = 0; i < steps; ++i) {
                const auto token =
                    static_cast<std::int32_t>(std::ranges::max_element(logits) - logits.begin());
                result.tokens.push_back(token);
                if (auto done = (*runner)->forward(token, logits); !done) {
                    ADD_FAILURE() << done.error().describe();
                    return;
                }
            }
        };
        if (auto done = (*runner)->prompt(std::span(ids).first(32), logits); !done) {
            ADD_FAILURE() << done.error().describe();
            return result;
        }
        decode(24);
        // More prompt tokens on the smaller cache, then a few more steps.
        if (auto done = (*runner)->prompt(std::span(ids).subspan(32, 16), logits); !done) {
            ADD_FAILURE() << done.error().describe();
            return result;
        }
        decode(8);
        result.shrinks = (*runner)->take_cache_shrinks();
        result.end_bytes = (*runner)->expert_cache_bytes();
        return result;
    };

    const Run fixed = run(false);
    const Run shrinking = run(true);
    const auto in_passes = std::ranges::count_if(shrinking.shrinks, &CacheShrink::prompt);
    std::cout << std::format(
        "  cache {:.2f} GB, after {} shrinks ({} in prompt passes) {:.2f} GB\n",
        static_cast<double>(shrinking.start_bytes) / 1e9, shrinking.shrinks.size(), in_passes,
        static_cast<double>(shrinking.end_bytes) / 1e9);
    EXPECT_TRUE(fixed.shrinks.empty());
    EXPECT_EQ(fixed.end_bytes, fixed.start_bytes);
    EXPECT_GE(shrinking.shrinks.size(), 4U);
    EXPECT_GE(in_passes, 1) << "the cache shrinks in the middle of a prompt pass";
    EXPECT_GE(shrinking.end_bytes, shrinking.floor_bytes) << "two blocks of each store stay";
    std::uint64_t freed = 0;
    for (const CacheShrink& shrink : shrinking.shrinks) {
        freed += shrink.bytes;
    }
    EXPECT_EQ(shrinking.end_bytes + freed, shrinking.start_bytes);
    ASSERT_EQ(fixed.tokens.size(), 32U);
    EXPECT_EQ(shrinking.tokens, fixed.tokens);
}

// A prompt of 64 tokens in one pass against the same tokens one by one, then 4 greedy steps.
// Decode matches the CPU reference above. With float inputs, the pass computes the values of
// decode in another order. The bfloat16 cache (ADR-080) rounds both, and a key 1e-7 apart can
// round to two neighboring bfloat16 values. So the pass must keep the top token and the greedy
// tokens, with a cosine close to 1. The default pass takes half inputs for the large
// products, so it can tip a router at a near tie too.
TEST(Inkling2RealGpu, PromptPassMatchesDecode) {
#ifndef NDEBUG
    GTEST_SKIP() << "a debug build skips the real-weight gate";
#endif
    const auto dir = test::model_dir("inkling-2-mini");
    const auto repack = dir / "macinfer";
    const auto data = test::test_data("inkling-2-mini/layers.safetensors");
    if (!std::filesystem::exists(repack / "experts.json") || !std::filesystem::exists(data) ||
        test::is_lfs_pointer(data)) {
        GTEST_SKIP() << "needs the repack in " << repack << " and " << data;
    }
    auto config = Inkling2Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto text = SafetensorsFile::open(data);
    ASSERT_TRUE(text) << text.error().describe();
    auto bytes = text->read_all(*text->find("ids"));
    ASSERT_TRUE(bytes);
    std::vector<std::int32_t> ids(64);
    ASSERT_GE(bytes->size(), ids.size() * sizeof(std::int32_t));
    std::memcpy(ids.data(), bytes->data(), ids.size() * sizeof(std::int32_t));
    const auto vocab = static_cast<std::size_t>(config->unpadded_vocab_size);

    struct Run {
        std::vector<float> logits; // the prompt's last logits
        std::vector<std::int32_t> tokens;
        double seconds = 0;
        std::uint64_t passes = 0;
    };
    const auto run = [&](int pass_tokens, bool floats) -> Run {
        GpuRunnerOptions options;
        options.max_context = 128;
        options.expert_cache_bytes = std::uint64_t{6} << 30;
        options.shrink_cache = false;
        options.prompt_pass_tokens = pass_tokens;
        options.prompt_float_inputs = floats;
        auto runner = GpuRunner::create(*config, repack, options);
        if (!runner) {
            ADD_FAILURE() << runner.error().describe();
            return {};
        }
        Run result;
        result.logits.resize(vocab);
        const auto started = std::chrono::steady_clock::now();
        if (auto done = (*runner)->prompt(ids, result.logits); !done) {
            ADD_FAILURE() << done.error().describe();
            return {};
        }
        result.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        result.passes = (*runner)->prompt_profile().passes;
        std::vector<float> logits = result.logits;
        for (int i = 0; i < 4; ++i) {
            const auto token =
                static_cast<std::int32_t>(std::ranges::max_element(logits) - logits.begin());
            result.tokens.push_back(token);
            if (auto done = (*runner)->forward(token, logits); !done) {
                ADD_FAILURE() << done.error().describe();
                return result;
            }
        }
        return result;
    };

    const Run decode = run(1, false);
    const Run exact = run(2048, true);
    const Run half = run(2048, false);
    ASSERT_EQ(decode.passes, 0U);
    ASSERT_EQ(exact.passes, 1U);
    ASSERT_EQ(half.passes, 1U);
    const auto top = [](const std::vector<float>& v) {
        return std::ranges::max_element(v) - v.begin();
    };
    for (const auto& [name, r] :
         {std::pair<const char*, const Run*>{"float inputs", &exact}, {"half inputs", &half}}) {
        std::cout << std::format(
            "{}: {:.2f} s against {:.2f} s token by token; cosine 1 - {:.2e}, "
            "largest row error {:.2e}, top token {} against {}; greedy "
            "tokens {} {} {} {} against {} {} {} {}\n",
            name, r->seconds, decode.seconds, 1.0 - cosine(r->logits, decode.logits),
            test::max_row_error(r->logits, decode.logits, vocab), top(r->logits),
            top(decode.logits), r->tokens[0], r->tokens[1], r->tokens[2], r->tokens[3],
            decode.tokens[0], decode.tokens[1], decode.tokens[2], decode.tokens[3]);
    }
    // Measured on 2026-11-29 on the M5 Pro: cosine 1 - 2.0e-3 with float inputs and
    // 1 - 1.7e-4 with half inputs, the same top token and the same 4 greedy tokens. With a
    // float32 cache it was 1 - 1e-9 or closer with float inputs, and 1 - 1.2e-3 with half
    // inputs (2026-11-28).
    EXPECT_GE(cosine(exact.logits, decode.logits), 1.0 - 1e-2);
    EXPECT_EQ(top(exact.logits), top(decode.logits));
    EXPECT_EQ(exact.tokens, decode.tokens);
    EXPECT_GE(cosine(half.logits, decode.logits), 1.0 - 1e-2);
    EXPECT_EQ(top(half.logits), top(decode.logits));
}

// The state copies on the real model (gpu_runner.hpp). One runner reads T[0:c], then
// T[c:c + tail], then decodes 4 tokens. Then it starts again with a detour. It reads T[0:c]
// and saves its rolling state. It reads 40 other tokens and restores the state. It fills
// every global row from c on with finite noise. Then it reads T[c:c + tail] and decodes the
// same 4 tokens. The second run must give the first run's bits: every logit and the global
// rows. The tails of 27 and 20
// tokens go in prompt passes, whose tiled attention reads rows after the position with a
// weight of 0 (ADR-075). The tail of 3 tokens goes token by token. T is the first 64 tokens
// of the real-layer gate's text.
TEST(Inkling2RealGpu, RestoredStateGivesTheSameBits) {
#ifndef NDEBUG
    GTEST_SKIP() << "a debug build skips the real-weight gate";
#endif
    const auto dir = test::model_dir("inkling-2-mini");
    const auto repack = dir / "macinfer";
    const auto data = test::test_data("inkling-2-mini/layers.safetensors");
    if (!std::filesystem::exists(repack / "experts.json") || !std::filesystem::exists(data) ||
        test::is_lfs_pointer(data)) {
        GTEST_SKIP() << "needs the repack in " << repack << " and " << data;
    }
    auto config = Inkling2Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto text = SafetensorsFile::open(data);
    ASSERT_TRUE(text) << text.error().describe();
    auto bytes = text->read_all(*text->find("ids"));
    ASSERT_TRUE(bytes);
    std::vector<std::int32_t> t(64);
    ASSERT_GE(bytes->size(), t.size() * sizeof(std::int32_t));
    std::memcpy(t.data(), bytes->data(), t.size() * sizeof(std::int32_t));
    const auto vocab = static_cast<std::size_t>(config->unpadded_vocab_size);
    std::mt19937 random(5);
    std::uniform_int_distribution<std::int32_t> id(0, static_cast<std::int32_t>(vocab) - 1);
    std::vector<std::int32_t> other(40);
    for (auto& value : other) {
        value = id(random);
    }

    GpuRunnerOptions options;
    options.max_context = 128;
    options.expert_cache_bytes = std::uint64_t{4} << 30;
    options.shrink_cache = false;
    auto runner = GpuRunner::create(*config, repack, options);
    ASSERT_TRUE(runner) << runner.error().describe();
    auto& r = **runner;
    // Finite bfloat16 values, the format of the caches (ADR-080).
    std::vector<std::uint16_t> noise(r.entry_bytes(0, 128) / 2);
    std::normal_distribution<float> normal(0.0f, 4.0f);
    for (std::uint16_t& value : noise) {
        value = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(normal(random)) >> 16);
    }
    const auto noise_bytes = std::as_bytes(std::span(noise));
    std::vector<float> logits(vocab);
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::time_point since) {
        return std::chrono::duration<double>(Clock::now() - since).count();
    };
    double save_seconds = 0;
    double restore_seconds = 0;
    int cases = 0;
    for (const auto& [c, tail] : {std::pair<std::size_t, std::size_t>{5, 27}, {37, 20}, {50, 3}}) {
        SCOPED_TRACE(std::format("c {}, tail {}", c, tail));
        const auto head = std::span(t).first(c);
        const auto rest = std::span(t).subspan(c, tail);
        // The rest and 4 decode steps: the logits of each, one after the other.
        const auto finish = [&](std::vector<float>& out) {
            ASSERT_TRUE(r.prompt(rest, logits));
            out.assign(logits.begin(), logits.end());
            for (std::size_t i = 0; i < 4; ++i) {
                ASSERT_TRUE(r.forward(other[i], logits));
                out.insert(out.end(), logits.begin(), logits.end());
            }
        };
        const auto end = static_cast<std::int64_t>(c + tail + 4);
        r.reset();
        ASSERT_TRUE(r.prompt(head, logits));
        std::vector<float> straight;
        finish(straight);
        std::vector<std::byte> rows_straight(r.entry_bytes(0, end));
        ASSERT_TRUE(r.save_entries(0, end, rows_straight));

        r.reset();
        ASSERT_TRUE(r.prompt(head, logits));
        auto started = Clock::now();
        const auto saved = r.save_rolling();
        save_seconds += seconds(started);
        ASSERT_TRUE(r.prompt(other, logits));
        started = Clock::now();
        ASSERT_TRUE(r.restore_rolling(saved, static_cast<std::int64_t>(c)));
        restore_seconds += seconds(started);
        const auto from = static_cast<std::int64_t>(c);
        ASSERT_TRUE(r.restore_entries(from, 128, noise_bytes.first(r.entry_bytes(from, 128))));
        std::vector<float> restored;
        finish(restored);
        EXPECT_EQ(r.position(), end);
        EXPECT_TRUE(std::ranges::equal(std::as_bytes(std::span(straight)),
                                       std::as_bytes(std::span(restored))))
            << "logits";
        std::vector<std::byte> rows_restored(rows_straight.size());
        ASSERT_TRUE(r.save_entries(0, end, rows_restored));
        EXPECT_EQ(rows_straight, rows_restored) << "global rows";
        ++cases;
    }
    EXPECT_EQ(cases, 3);
    std::cout << std::format(
        "rolling state {:.1f} MB: save {:.0f} ms, restore {:.0f} ms; global rows {:.1f} KiB per "
        "position\n",
        static_cast<double>(r.rolling_bytes()) / 1e6, 1e3 * save_seconds / cases,
        1e3 * restore_seconds / cases, static_cast<double>(r.entry_bytes(0, 1)) / 1024);
}

} // namespace
} // namespace macinfer::inkling2
