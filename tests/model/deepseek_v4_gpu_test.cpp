// Tests for the DeepSeek-V4 GPU runner (model/deepseek_v4/gpu_runner.hpp) on the small
// 4-layer model with random weights. Its layers have the 4 layer kinds of V4-Flash. The GPU
// decodes the 36 tokens of the fixture's run one by one, and the CPU model decodes the same
// tokens. Every token's logits and every layer's output streams must agree within float32
// noise. The GPU keeps its window rings and entries in bfloat16 (ADR-082), so the CPU model
// that it must match rounds its cache in the same way. With an expert cache of 4 slots, so that the
// layers keep streaming their experts, the GPU must give the same bits as with every expert in RAM.
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <vector>

#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "generate/prefix_state.hpp"
#include "generate/state_slots.hpp"
#include "model/deepseek_v4/gpu_runner.hpp"
#include "model/deepseek_v4/model.hpp"
#include "model/deepseek_v4/weights.hpp"
#include "model/deepseek_v4_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::deepseek_v4 {
namespace {

// The CPU model with the GPU's cache format (ADR-082). The small model's fixtures ran in
// float32, so its own configuration keeps a float32 cache.
DeepseekV4Config bf16_cache(DeepseekV4Config config) {
    config.bf16_kv_cache = true;
    return config;
}

// A row value that the GPU and the CPU compute 1e-7 apart can round to two neighboring
// bfloat16 values. The small model has random weights, and its routers sit near ties, so such
// a step can change an expert. Measured on 2026-11-29 on the M5 Pro: the first 12 decoded
// tokens within 3e-7 of the bfloat16 CPU model, all 36 within 2.5e-2 (logits) and 3.5e-2
// (layer streams), and a pass within 1.5e-2. The format alone moves the CPU model by up to
// 0.68 in the logits.
constexpr float kBf16CacheTolerance = 5e-2f;

class DeepseekV4Gpu : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(MACINFER_METALLIB_PATH)) {
            GTEST_SKIP() << "no " << MACINFER_METALLIB_PATH
                         << ": the build found no Metal compiler";
        }
        std::filesystem::copy_file(test::fixture("deepseek_v4/small_model.safetensors"),
                                   model_ / "model.safetensors");
        auto checkpoint = Checkpoint::open(model_.path());
        ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
        checkpoint_.emplace(std::move(*checkpoint));
        ASSERT_TRUE(experts::repack(*checkpoint_, repack_spec(config_), repack_.path()));
    }

    // Decodes the fixture's 36 tokens on the GPU: the logits of each, and its layer streams.
    // `configure` changes the options before the runner starts.
    void run_gpu(std::uint64_t cache_bytes, std::vector<float>& logits, std::vector<float>& streams,
                 std::uint64_t* misses = nullptr,
                 const std::function<void(GpuRunnerOptions&)>& configure = {}) {
        GpuRunnerOptions options;
        options.max_context = 64;
        options.expert_cache_bytes = cache_bytes;
        options.keep_layer_streams = true;
        if (configure) {
            configure(options);
        }
        auto runner = GpuRunner::create(config_, repack_.path(), options);
        ASSERT_TRUE(runner) << runner.error().describe();
        std::vector<float> pass(static_cast<std::size_t>(config_.vocab_size));
        for (const std::int32_t id : ids_) {
            const auto status = (*runner)->forward(id, pass);
            ASSERT_TRUE(status) << status.error().describe();
            logits.insert(logits.end(), pass.begin(), pass.end());
            const auto layers = (*runner)->layer_streams();
            streams.insert(streams.end(), layers.begin(), layers.end());
        }
        if (misses != nullptr) {
            *misses = (*runner)->store().stats().misses;
        }
    }

    test::TempDir model_;
    test::TempDir repack_;
    DeepseekV4Config config_ = test::small_v4_config();
    std::optional<Checkpoint> checkpoint_;
    std::vector<std::int32_t> ids_ = test::V4Fixture("small_run").ints("ids");
};

TEST_F(DeepseekV4Gpu, DecodeMatchesTheCpuModel) {
    std::vector<float> logits;
    std::vector<float> streams;
    run_gpu(std::uint64_t{64} << 20, logits, streams); // every expert in RAM
    ASSERT_EQ(logits.size(), ids_.size() * 512);

    // The CPU model, token by token.
    const DeepseekV4Config cpu_config = bf16_cache(config_);
    auto model = Model::load(lookup_in(*checkpoint_), cpu_config);
    ASSERT_TRUE(model) << model.error().describe();
    const std::size_t stream = 4 * 256;
    float worst_logits = 0.0f;
    float worst_streams = 0.0f;
    std::vector<float> pass(512);
    for (std::size_t t = 0; t < ids_.size(); ++t) {
        ASSERT_TRUE(
            model->forward(std::span(ids_).subspan(t, 1), static_cast<std::int64_t>(t), pass));
        worst_logits = std::max(
            worst_logits, test::max_row_error(std::span(logits).subspan(t * 512, 512), pass, 512));
        const auto expected = model->last_token_streams();
        worst_streams =
            std::max(worst_streams,
                     test::max_row_error(std::span(streams).subspan(t * 4 * stream, 4 * stream),
                                         expected, stream));
    }
    std::cout << std::format("  GPU against the CPU model: logits {:.1e}, layer streams {:.1e}\n",
                             worst_logits, worst_streams);
    // The same CPU model with a float32 cache shows how far the format alone moves it. The
    // GPU must be much closer to the bfloat16 model.
    auto f32_model = Model::load(lookup_in(*checkpoint_), config_);
    ASSERT_TRUE(f32_model) << f32_model.error().describe();
    float format_logits = 0.0f;
    std::vector<float> f32_pass(512);
    model = Model::load(lookup_in(*checkpoint_), cpu_config);
    ASSERT_TRUE(model) << model.error().describe();
    for (std::size_t t = 0; t < ids_.size(); ++t) {
        ASSERT_TRUE(
            model->forward(std::span(ids_).subspan(t, 1), static_cast<std::int64_t>(t), pass));
        ASSERT_TRUE(f32_model->forward(std::span(ids_).subspan(t, 1), static_cast<std::int64_t>(t),
                                       f32_pass));
        format_logits = std::max(format_logits, test::max_row_error(pass, f32_pass, 512));
    }
    std::cout << std::format("  bfloat16 against float32 cache on the CPU: logits {:.1e}\n",
                             format_logits);
    EXPECT_LE(worst_logits, kBf16CacheTolerance);
    EXPECT_LE(worst_streams, kBf16CacheTolerance);
    EXPECT_LE(10.0f * worst_logits, format_logits);
}

// 4 slots, the store's least (one per layer), for the 32 experts: the layers keep evicting
// each other's experts, and the store reads them again from experts.bin.
TEST_F(DeepseekV4Gpu, StreamingGivesTheSameBits) {
    std::vector<float> resident_logits;
    std::vector<float> resident_streams;
    run_gpu(std::uint64_t{64} << 20, resident_logits, resident_streams);
    std::vector<float> streamed_logits;
    std::vector<float> streamed_streams;
    std::uint64_t misses = 0;
    run_gpu(4 * 64 * 1024, streamed_logits, streamed_streams, &misses);
    // 36 tokens x 4 layers x 2 experts: far more reads than the 32 experts of the model.
    EXPECT_GT(misses, 100U);
    EXPECT_EQ(streamed_logits, resident_logits);
    EXPECT_EQ(streamed_streams, resident_streams);
}

// Encode ahead only moves the encoding earlier: each command buffer holds the same work,
// and the gate starts it only after the hand-off before it. The empty kernels that keep the
// GPU awake run only with encode ahead, and they write nothing. So the logits and the streams
// must be the same bits with and without both. 4 slots make every hand-off read experts.
TEST_F(DeepseekV4Gpu, EncodeAheadGivesTheSameBits) {
    std::vector<float> after_logits;
    std::vector<float> after_streams;
    run_gpu(4 * 64 * 1024, after_logits, after_streams, nullptr,
            [](GpuRunnerOptions& options) { options.encode_ahead = false; });
    std::vector<float> ahead_logits;
    std::vector<float> ahead_streams;
    run_gpu(4 * 64 * 1024, ahead_logits, ahead_streams);
    EXPECT_EQ(ahead_logits, after_logits);
    EXPECT_EQ(ahead_streams, after_streams);
}

// The cache policy decides which experts stay in RAM, never what the GPU computes. So one pool
// for all layers (the default) and a quota per layer must give the same bits. With 6 slots
// for the 4 layers, the two policies evict different experts, and the miss counts show it.
// Both runs have no prefetch. A wrong guess leaves its slot only if its read has not started
// yet, so with prefetch the cache depends on the reader threads. On 2026-12-05 on the M5 Pro,
// 20 runs with prefetch gave 49 to 61 misses for the pool and 63 for the quota. One earlier
// run of the pool also gave 63, and the test failed. Without prefetch, each of 20 runs gave
// 243 misses for the pool and 225 for the quota. PrefetchGivesTheSameBits tests prefetch.
TEST_F(DeepseekV4Gpu, OnePoolGivesTheSameBits) {
    std::vector<float> quota_logits;
    std::vector<float> quota_streams;
    std::uint64_t quota_misses = 0;
    run_gpu(6 * 64 * 1024, quota_logits, quota_streams, &quota_misses,
            [](GpuRunnerOptions& options) {
                options.cache_policy.shared_pool = false;
                options.prefetch = false;
            });
    std::vector<float> pool_logits;
    std::vector<float> pool_streams;
    std::uint64_t pool_misses = 0;
    run_gpu(6 * 64 * 1024, pool_logits, pool_streams, &pool_misses,
            [](GpuRunnerOptions& options) { options.prefetch = false; });
    EXPECT_GT(pool_misses, 0U);
    EXPECT_NE(pool_misses, quota_misses);
    EXPECT_EQ(pool_logits, quota_logits);
    EXPECT_EQ(pool_streams, quota_streams);
}

// Prefetch only moves reads earlier: the logits must be the same bits with and without it.
// With 8 slots for the 32 experts, the store streams, so the reads of the hash layers'
// experts and of the guesses get used. Layers 2 and 3 of the small model are scored, and
// the command buffer before each one guesses its experts, so every real choice of those
// layers counts for the recall.
TEST_F(DeepseekV4Gpu, PrefetchGivesTheSameBits) {
    std::vector<float> without_logits;
    std::vector<float> with_logits;
    for (const bool prefetch : {false, true}) {
        GpuRunnerOptions options;
        options.max_context = 64;
        options.expert_cache_bytes = 8 * 64 * 1024;
        options.prefetch = prefetch;
        auto runner = GpuRunner::create(config_, repack_.path(), options);
        ASSERT_TRUE(runner) << runner.error().describe();
        std::vector<float> pass(static_cast<std::size_t>(config_.vocab_size));
        auto& logits = prefetch ? with_logits : without_logits;
        for (const std::int32_t id : ids_) {
            const auto status = (*runner)->forward(id, pass);
            ASSERT_TRUE(status) << status.error().describe();
            logits.insert(logits.end(), pass.begin(), pass.end());
        }
        const auto stats = (*runner)->store().stats();
        const auto* guesses = (*runner)->prefetch_stats();
        if (!prefetch) {
            EXPECT_EQ(stats.prefetches, 0U);
            EXPECT_EQ(guesses, nullptr);
            continue;
        }
        EXPECT_GT(stats.prefetches, 0U);
        EXPECT_GT(stats.prefetch_hits, 0U);
        ASSERT_NE(guesses, nullptr);
        const auto scored =
            static_cast<std::uint64_t>(config_.num_layers - config_.num_hash_layers);
        EXPECT_EQ(guesses->picked,
                  ids_.size() * scored * static_cast<std::uint64_t>(config_.experts_per_token));
        // The small model picks 2 experts per token, fewer than the default guesses, so
        // the runner guesses as many experts as a step picks.
        EXPECT_EQ(guesses->guesses, guesses->picked);
    }
    EXPECT_EQ(with_logits, without_logits);
}

// The guess predictor (ADR-064) changes which experts the prefetch reads, never the result.
// A predictor with each router's rows in reverse order guesses other experts. With the exact
// router, the logits must stay the same bits, and the recall of the guesses must change.
TEST_F(DeepseekV4Gpu, GuessPredictorChangesOnlyTheGuesses) {
    struct Run {
        std::vector<float> logits;
        std::uint64_t correct = 0;
        bool predictor = false;
    };
    const auto run = [&](bool use_predictor) {
        Run result;
        GpuRunnerOptions options;
        options.max_context = 64;
        options.expert_cache_bytes = 8 * 64 * 1024;
        options.guess_predictor = use_predictor;
        auto runner = GpuRunner::create(config_, repack_.path(), options);
        EXPECT_TRUE(runner) << runner.error().describe();
        if (!runner) {
            return result;
        }
        std::vector<float> pass(static_cast<std::size_t>(config_.vocab_size));
        for (const std::int32_t id : ids_) {
            EXPECT_TRUE((*runner)->forward(id, pass));
            result.logits.insert(result.logits.end(), pass.begin(), pass.end());
        }
        result.correct = (*runner)->prefetch_stats()->correct;
        result.predictor = (*runner)->has_guess_predictor();
        return result;
    };
    const Run plain = run(true); // no predictor file yet

    // The predictor: each scored layer's router with its rows in reverse order.
    const auto experts = static_cast<std::size_t>(config_.num_experts);
    const auto row = static_cast<std::size_t>(config_.hidden_size) * 2; // BF16 bytes
    std::vector<std::vector<std::uint8_t>> matrices;
    std::vector<TensorSource> sources;
    for (int l = config_.num_hash_layers; l < config_.num_layers; ++l) {
        const auto gate =
            test::V4Fixture("small_model").raw(std::format("layers.{}.ffn.gate.weight", l));
        auto& reversed = matrices.emplace_back(gate.size());
        for (std::size_t e = 0; e < experts; ++e) {
            std::copy_n(gate.begin() + static_cast<std::ptrdiff_t>((experts - 1 - e) * row), row,
                        reversed.begin() + static_cast<std::ptrdiff_t>(e * row));
        }
        sources.push_back(tensor_from_bytes(std::format("layers.{}.guess.weight", l), DType::BF16,
                                            {config_.num_experts, config_.hidden_size},
                                            std::as_bytes(std::span(reversed))));
    }
    const auto path = repack_.path() / "predictor.safetensors";
    ASSERT_TRUE(write_safetensors(path, sources));
    const Run guessed = run(true);
    const Run ignored = run(false);

    EXPECT_FALSE(plain.predictor);
    EXPECT_TRUE(guessed.predictor);
    EXPECT_FALSE(ignored.predictor);
    EXPECT_EQ(guessed.logits, plain.logits);
    EXPECT_NE(guessed.correct, plain.correct);
    EXPECT_EQ(ignored.correct, plain.correct);

    // A matrix of another shape is an error, not a silent fallback.
    const std::vector<std::uint8_t> small(experts * row / 2);
    const std::vector bad{tensor_from_bytes(std::format("layers.{}.guess.weight", 3), DType::BF16,
                                            {config_.num_experts, config_.hidden_size / 2},
                                            std::as_bytes(std::span(small)))};
    ASSERT_TRUE(write_safetensors(path, bad));
    auto broken = GpuRunner::create(config_, repack_.path(), {});
    ASSERT_FALSE(broken);
    EXPECT_EQ(broken.error().code, ErrorCode::Format);
}

// Runs the fixture's tokens in pieces of the given sizes, on the GPU through prompt() and on
// the CPU model as one pass each, and returns the worst row error of the logits at the end
// of each piece. With keep_layer_streams, the GPU's layer streams of the last token of the
// first piece are compared too.
struct PieceErrors {
    float logits = 0.0f;
    float streams = 0.0f;
    std::uint64_t passes = 0; // how many pieces ran as prompt passes
};

PieceErrors run_pieces(const DeepseekV4Config& config, const std::filesystem::path& repack,
                       const Checkpoint& checkpoint, std::span<const std::int32_t> ids,
                       std::span<const std::size_t> pieces, std::uint64_t cache_bytes,
                       int pass_tokens,
                       const std::function<void(GpuRunnerOptions&)>& configure = {}) {
    GpuRunnerOptions options;
    options.max_context = 64;
    options.expert_cache_bytes = cache_bytes;
    options.keep_layer_streams = true;
    options.prompt_pass_tokens = pass_tokens;
    if (configure) {
        configure(options);
    }
    auto runner = GpuRunner::create(config, repack, options);
    EXPECT_TRUE(runner) << runner.error().describe();
    if (!runner) {
        return {1.0f, 1.0f};
    }
    const DeepseekV4Config cpu_config = bf16_cache(config);
    auto model = Model::load(lookup_in(checkpoint), cpu_config);
    EXPECT_TRUE(model) << model.error().describe();
    PieceErrors worst;
    std::vector<float> gpu(static_cast<std::size_t>(config.vocab_size));
    std::vector<float> cpu(gpu.size());
    std::size_t start = 0;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        const auto piece = ids.subspan(start, pieces[i]);
        const auto ran = (*runner)->prompt(piece, gpu);
        EXPECT_TRUE(ran) << ran.error().describe();
        EXPECT_TRUE(model->forward(piece, static_cast<std::int64_t>(start), cpu));
        worst.logits = std::max(worst.logits, test::max_row_error(gpu, cpu, gpu.size()));
        if (i == 0) {
            const std::size_t stream =
                static_cast<std::size_t>(config.hc_mult * config.hidden_size);
            worst.streams = test::max_row_error((*runner)->layer_streams(),
                                                model->last_token_streams(), stream);
        }
        start += pieces[i];
        EXPECT_EQ((*runner)->store().lent_count(), 0U) << "a pass gave its slots back";
    }
    EXPECT_EQ((*runner)->position(), static_cast<std::int64_t>(start));
    worst.passes = (*runner)->pass_profile().passes;
    return worst;
}

// Expert caches for the small model's passes. A 30-token pass borrows about 20 slots of
// 64 KiB from the cache for its buffers (ADR-054), and lends at most half of the cache. With
// 40 slots, the 20 left keep evicting the 32 experts while the pass runs.
constexpr std::uint64_t kStreamingPassCache = std::uint64_t{40} * 64 * 1024;

// A prompt pass against the CPU model, which runs the same pass: 30 tokens in one pass, then
// 6 tokens one by one. The decode after the pass reads the window ring, the compressors'
// entries and states, and the chosen entries that the pass left. With every expert in RAM;
// with 40 slots, where the pass streams each layer's experts in chunks; and with 40 slots,
// attention sub-batches of 8 tokens and an experts' scratch of 32 rows, so the attention runs
// in 4 sub-batches and the 60 rows of a layer's choices need at least 2 chunks.
TEST_F(DeepseekV4Gpu, PromptPassMatchesTheCpuModel) {
    const std::vector<std::size_t> pieces = {30, 1, 1, 1, 1, 1, 1};
    struct Case {
        std::uint64_t cache;
        int pass_tokens;
        int sub_tokens;
        int expert_rows;
    };
    for (const Case& c :
         {Case{std::uint64_t{64} << 20, 64, 0, 0}, Case{kStreamingPassCache, 64, 0, 0},
          Case{kStreamingPassCache, 32, 8, 1}}) {
        SCOPED_TRACE(std::format("{} bytes, sub-batches {}", c.cache, c.sub_tokens));
        const auto worst = run_pieces(config_, repack_.path(), *checkpoint_, ids_, pieces, c.cache,
                                      c.pass_tokens, [&](GpuRunnerOptions& options) {
                                          options.pass_sub_tokens = c.sub_tokens;
                                          options.pass_expert_rows = c.expert_rows;
                                      });
        std::cout << std::format(
            "  pass against the CPU model: logits {:.1e}, layer streams {:.1e}\n", worst.logits,
            worst.streams);
        EXPECT_EQ(worst.passes, 1U);
        EXPECT_LE(worst.logits, kBf16CacheTolerance);
        EXPECT_LE(worst.streams, kBf16CacheTolerance);
    }
}

// Two passes with a decoded token between them: 17 tokens, 1, then 18. The second pass
// starts at position 18, inside a chunk of both compressor ratios (4 and 8) and inside the
// window of 8, and the CPU model runs the same pieces. Passes have at least kMinPassTokens.
TEST_F(DeepseekV4Gpu, PassesOfMixedSizesMatchTheCpuModel) {
    const std::vector<std::size_t> pieces = {17, 1, 18};
    const auto worst =
        run_pieces(config_, repack_.path(), *checkpoint_, ids_, pieces, kStreamingPassCache, 32);
    std::cout << std::format("  passes against the CPU model: logits {:.1e}\n", worst.logits);
    EXPECT_EQ(worst.passes, 2U);
    EXPECT_LE(worst.logits, kBf16CacheTolerance);
}

// prompt() reads a piece of fewer than kMinPassTokens tokens one by one, and longer pieces in
// passes of up to prompt_pass_tokens. With prompt_pass_tokens 1 the runner reads every prompt
// one by one. So does a cache of 8 slots: half of it cannot hold a pass's buffers.
TEST_F(DeepseekV4Gpu, ShortPromptsGoTokenByToken) {
    struct Case {
        int pass_tokens;
        std::uint64_t cache;
        bool passes;
    };
    for (const Case& c : {Case{64, kStreamingPassCache, true}, Case{1, kStreamingPassCache, false},
                          Case{64, std::uint64_t{8} * 64 * 1024, false}}) {
        SCOPED_TRACE(std::format("{} tokens per pass, {} bytes", c.pass_tokens, c.cache));
        GpuRunnerOptions options;
        options.max_context = 64;
        options.expert_cache_bytes = c.cache;
        options.prompt_pass_tokens = c.pass_tokens;
        auto runner = GpuRunner::create(config_, repack_.path(), options);
        ASSERT_TRUE(runner) << runner.error().describe();
        std::vector<float> logits(static_cast<std::size_t>(config_.vocab_size));
        ASSERT_TRUE((*runner)->prompt(std::span(ids_).first(10), logits));
        EXPECT_EQ((*runner)->pass_profile().passes, 0U);
        EXPECT_EQ((*runner)->position(), 10);
        ASSERT_TRUE((*runner)->prompt(std::span(ids_).subspan(10, 20), logits));
        EXPECT_EQ((*runner)->pass_profile().passes, c.passes ? 1U : 0U);
        EXPECT_EQ((*runner)->pass_profile().tokens, c.passes ? 20U : 0U);
        EXPECT_EQ((*runner)->store().lent_count(), 0U);
        EXPECT_EQ((*runner)->position(), 30);
    }
}

// Cache-aware routing (ADR-057) is for decode only. A prompt of fewer than kMinPassTokens
// tokens goes one by one, and it must still use the exact router: its logits are the same
// bits with and without a bonus. The decode tokens after it do change with the bonus. A
// bonus of 100 makes every scored layer pick the experts in its cache of 4 slots.
TEST_F(DeepseekV4Gpu, ShortPromptsKeepTheExactRouter) {
    struct Run {
        std::vector<float> prompt;
        std::vector<float> decode;
    };
    const auto run = [&](float bonus) {
        Run result;
        GpuRunnerOptions options;
        options.max_context = 64;
        options.expert_cache_bytes = 4 * 64 * 1024;
        options.cache_bonus = bonus;
        auto runner = GpuRunner::create(config_, repack_.path(), options);
        if (!runner) {
            ADD_FAILURE() << runner.error().describe();
            return result;
        }
        result.prompt.resize(static_cast<std::size_t>(config_.vocab_size));
        if (auto status = (*runner)->prompt(std::span(ids_).first(10), result.prompt); !status) {
            ADD_FAILURE() << status.error().describe();
            return result;
        }
        EXPECT_EQ((*runner)->pass_profile().passes, 0U) << "10 tokens go one by one";
        std::vector<float> logits(static_cast<std::size_t>(config_.vocab_size));
        for (std::size_t i = 10; i < 20; ++i) {
            if (auto status = (*runner)->forward(ids_[i], logits); !status) {
                ADD_FAILURE() << status.error().describe();
                return result;
            }
            result.decode.insert(result.decode.end(), logits.begin(), logits.end());
        }
        return result;
    };
    const Run exact = run(0.0f);
    const Run bonus = run(100.0f);
    ASSERT_FALSE(exact.prompt.empty());
    EXPECT_EQ(bonus.prompt, exact.prompt) << "the prompt read the exact router";
    EXPECT_NE(bonus.decode, exact.decode) << "decode used the bonus";
}

// Random token ids of the small model's vocabulary, from a fixed seed.
std::vector<std::int32_t> random_ids(std::size_t count, unsigned seed, std::int32_t vocab) {
    std::mt19937 random(seed);
    std::uniform_int_distribution<std::int32_t> id(0, vocab - 1);
    std::vector<std::int32_t> ids(count);
    for (auto& value : ids) {
        value = id(random);
    }
    return ids;
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
    return std::ranges::equal(std::as_bytes(a), std::as_bytes(b));
}

// The rolling state brings a runner back to a position (gpu_runner.hpp). Runner A reads
// T[0:c], then T[c:c + tail], then decodes 4 tokens. Runner B reads T[0:c], saves its rolling
// state, reads 24 other tokens, restores the state, fills every entry from c on with NaN,
// then reads T[c:c + tail] and decodes the same 4 tokens. The 24 tokens wrap the window ring
// of 8 and end blocks of both compressor ratios (4 and 8), so a missed part of the state
// would show. B must give A's bits: every logit and the entries. The positions c cover the
// start, the middle and the end of blocks and of the window, and the tails cover a piece read
// one by one and a pass. The test compares what the model computes, not the bytes of the
// rolling state: an open block's row that no token wrote yet can hold any old value, and no
// step reads it (compressor_pass_state in v4_prompt.h).
TEST_F(DeepseekV4Gpu, RestoredStateGivesTheSameBits) {
    GpuRunnerOptions options;
    options.max_context = 64;
    options.expert_cache_bytes = std::uint64_t{64} << 20;
    auto a = GpuRunner::create(config_, repack_.path(), options);
    auto b = GpuRunner::create(config_, repack_.path(), options);
    ASSERT_TRUE(a && b);
    const auto vocab = static_cast<std::int32_t>(config_.vocab_size);
    const auto t = random_ids(48, 7, vocab);
    const auto other = random_ids(24, 8, vocab);
    std::vector<float> logits_a(static_cast<std::size_t>(vocab));
    std::vector<float> logits_b(logits_a.size());
    const std::vector<float> nan_floats((*b)->entry_bytes(0, 64) / 4,
                                        std::numeric_limits<float>::quiet_NaN());
    const auto nan = std::as_bytes(std::span(nan_floats));
    int cases = 0;
    for (const std::int64_t c : {1, 5, 7, 8, 9, 15, 16, 17, 31}) {
        for (const std::int64_t tail : {1, 7, 17}) {
            SCOPED_TRACE(std::format("c {}, tail {}", c, tail));
            const auto head = std::span(t).first(static_cast<std::size_t>(c));
            const auto rest =
                std::span(t).subspan(static_cast<std::size_t>(c), static_cast<std::size_t>(tail));
            // The rest and 4 decode steps: the logits of each, one after the other.
            const auto finish = [&](GpuRunner& runner, std::vector<float>& out) {
                ASSERT_TRUE(runner.prompt(rest, logits_a));
                out.assign(logits_a.begin(), logits_a.end());
                for (std::size_t i = 0; i < 4; ++i) {
                    ASSERT_TRUE(runner.forward(other[i], logits_a));
                    out.insert(out.end(), logits_a.begin(), logits_a.end());
                }
            };
            (*a)->reset();
            (*b)->reset();
            std::vector<float> computed_a;
            ASSERT_TRUE((*a)->prompt(head, logits_a));
            finish(**a, computed_a);

            std::vector<float> computed_b;
            ASSERT_TRUE((*b)->prompt(head, logits_b));
            const auto saved = (*b)->save_rolling();
            EXPECT_EQ(saved.size(), (*b)->rolling_bytes());
            ASSERT_TRUE((*b)->prompt(other, logits_b));
            ASSERT_TRUE((*b)->restore_rolling(saved, c));
            ASSERT_TRUE((*b)->restore_entries(c, 64, nan.first((*b)->entry_bytes(c, 64))));
            finish(**b, computed_b);

            const auto end = c + tail + 4;
            EXPECT_EQ((*b)->position(), end);
            EXPECT_TRUE(same_bits(computed_a, computed_b)) << "logits";
            std::vector<std::byte> entries_a((*a)->entry_bytes(0, end));
            std::vector<std::byte> entries_b(entries_a.size());
            ASSERT_TRUE((*a)->save_entries(0, end, entries_a));
            ASSERT_TRUE((*b)->save_entries(0, end, entries_b));
            EXPECT_EQ(entries_a, entries_b) << "entries";
            ++cases;
        }
    }
    EXPECT_EQ(cases, 27);
}

// Saved entries go back in place: a copy of [from, to), overwritten, then restored, gives the
// same bytes. A range outside the context or of the wrong size is an error.
TEST_F(DeepseekV4Gpu, EntriesGoBackInPlace) {
    GpuRunnerOptions options;
    options.max_context = 64;
    options.expert_cache_bytes = std::uint64_t{64} << 20;
    auto runner = GpuRunner::create(config_, repack_.path(), options);
    ASSERT_TRUE(runner);
    std::vector<float> logits(static_cast<std::size_t>(config_.vocab_size));
    ASSERT_TRUE((*runner)->prompt(ids_, logits));
    std::vector<std::byte> saved((*runner)->entry_bytes(9, 36));
    ASSERT_GT(saved.size(), 0U);
    ASSERT_TRUE((*runner)->save_entries(9, 36, saved));
    const std::vector<std::byte> zeros(saved.size());
    ASSERT_TRUE((*runner)->restore_entries(9, 36, zeros));
    ASSERT_TRUE((*runner)->restore_entries(9, 36, saved));
    std::vector<std::byte> again(saved.size());
    ASSERT_TRUE((*runner)->save_entries(9, 36, again));
    EXPECT_EQ(again, saved);
    EXPECT_FALSE((*runner)->save_entries(9, 65, again)) << "past the context";
    EXPECT_FALSE((*runner)->restore_entries(9, 36, std::span(zeros).first(4))) << "the wrong size";
    EXPECT_FALSE((*runner)->restore_rolling(std::span(zeros).first(4), 3)) << "the wrong size";
}

// generate::PrefixState sets a conversation aside while another one runs, and brings it back
// (generate/prefix_state.hpp): from RAM, or from a slot on the SSD. That relies on two facts
// about the runner: a read writes only the entries of the blocks that it ends, and a restore
// of the rolling state writes none. Runner B serves a main conversation, then another one
// that writes over its start (one that ends inside a block and one that goes past the main
// one's end), then the main one's next turn, then the other one's next turn, through one
// PrefixState. Runner A serves each conversation alone, in the same calls. Every logit must
// have A's bits, for chunks of 1, 8 or 2048 positions. In the slot mode, each conversation
// goes to the SSD when it leaves the model, and the server restarts after the first two
// requests: a new PrefixState, and NaN in all of runner B's entries.
TEST_F(DeepseekV4Gpu, ConversationsThatComeBackGiveTheSameBits) {
    GpuRunnerOptions options;
    options.max_context = 64;
    options.expert_cache_bytes = std::uint64_t{64} << 20;
    auto a = GpuRunner::create(config_, repack_.path(), options);
    auto b = GpuRunner::create(config_, repack_.path(), options);
    ASSERT_TRUE(a && b);
    const auto vocab = static_cast<std::int32_t>(config_.vocab_size);
    std::vector<float> logits_a(static_cast<std::size_t>(vocab));
    std::vector<float> logits_b(logits_a.size());

    struct Conversation {
        std::vector<std::int32_t> prompt, answer, next, next_answer;
    };
    // Runner A: the prompt, the answer token by token, the next message, its answer.
    const auto alone = [&](const Conversation& c, std::vector<float>& out) {
        (*a)->reset();
        ASSERT_TRUE((*a)->prompt(c.prompt, logits_a));
        out.assign(logits_a.begin(), logits_a.end());
        for (const std::int32_t id : c.answer) {
            ASSERT_TRUE((*a)->forward(id, logits_a));
            out.insert(out.end(), logits_a.begin(), logits_a.end());
        }
        ASSERT_TRUE((*a)->prompt(c.next, logits_a));
        out.insert(out.end(), logits_a.begin(), logits_a.end());
        for (const std::int32_t id : c.next_answer) {
            ASSERT_TRUE((*a)->forward(id, logits_a));
            out.insert(out.end(), logits_a.begin(), logits_a.end());
        }
    };

    generate::ModelState state{
        .read = [&](std::span<const std::int32_t> tokens) -> Result<std::span<const float>> {
            if (auto status = (*b)->prompt(tokens, logits_b); !status) {
                return forward_error(status);
            }
            return std::span<const float>(logits_b);
        },
        .position = [&] { return (*b)->position(); },
        .save_rolling = [&] { return (*b)->save_rolling(); },
        .restore_rolling =
            [&](std::span<const std::byte> bytes, std::int64_t position) {
                return (*b)->restore_rolling(bytes, position);
            },
        .entry_bytes = [&](std::int64_t from,
                           std::int64_t to) { return (*b)->entry_bytes(from, to); },
        .save_entries = [&](std::int64_t from, std::int64_t to,
                            std::span<std::byte> out) { return (*b)->save_entries(from, to, out); },
        .restore_entries =
            [&](std::int64_t from, std::int64_t to, std::span<const std::byte> in) {
                return (*b)->restore_entries(from, to, in);
            },
    };
    const generate::ModelStep decode =
        [&](std::span<const std::int32_t> tokens) -> Result<std::span<const float>> {
        if (auto status = (*b)->forward(tokens[0], logits_b); !status) {
            return forward_error(status);
        }
        return std::span<const float>(logits_b);
    };

    const Conversation main{random_ids(21, 11, vocab), random_ids(3, 12, vocab),
                            random_ids(6, 13, vocab), random_ids(3, 14, vocab)};
    std::vector<float> main_alone;
    alone(main, main_alone);
    const std::vector<float> nan_floats((*b)->entry_bytes(0, 64) / 4,
                                        std::numeric_limits<float>::quiet_NaN());
    int cases = 0;
    for (const bool ssd : {false, true}) {
        for (const std::size_t other_size : {5U, 13U, 30U}) {
            const Conversation other{random_ids(other_size, 15, vocab), random_ids(2, 16, vocab),
                                     random_ids(4, 17, vocab), random_ids(3, 18, vocab)};
            std::vector<float> other_alone;
            alone(other, other_alone);
            for (const std::size_t chunk : {1U, 8U, 2048U}) {
                SCOPED_TRACE(std::format("{}, other {} tokens, chunks of {}", ssd ? "SSD" : "RAM",
                                         other_size, chunk));
                (*b)->reset();
                test::TempDir folder;
                std::optional<generate::StateSlots> slots;
                const auto open_prefix = [&] {
                    if (ssd) {
                        slots.emplace(*generate::StateSlots::open(
                            {.folder = folder.path(), .max_bytes = std::uint64_t{1} << 30}));
                    }
                    // In the slot mode, no RAM: a conversation that leaves the model goes to the
                    // SSD.
                    return std::make_unique<generate::PrefixState>(
                        decode, state, [&] { (*b)->reset(); },
                        generate::PrefixState::Options{.max_checkpoints = 4,
                                                       .read_chunk = 2048,
                                                       .max_park_bytes =
                                                           ssd ? 0 : std::uint64_t{1} << 30,
                                                       .chunk = chunk,
                                                       .slots = ssd ? &*slots : nullptr});
                };
                auto prefix = open_prefix();
                // One request of a conversation: start, the rest of the prompt, the answer.
                const auto request = [&](std::span<const std::int32_t> prompt,
                                         std::span<const std::int32_t> answer,
                                         std::vector<float>& out) {
                    auto start = prefix->start(prompt);
                    EXPECT_TRUE(start);
                    auto read = prefix->read_prompt(prompt, 0, {});
                    EXPECT_TRUE(read && !read->empty());
                    out.insert(out.end(), read->begin(), read->end());
                    for (const std::int32_t id : answer) {
                        auto logits = prefix->decode(id);
                        EXPECT_TRUE(logits);
                        out.insert(out.end(), logits->begin(), logits->end());
                    }
                    return *start;
                };
                const auto next = [](const Conversation& c) {
                    std::vector<std::int32_t> out = c.prompt;
                    out.insert(out.end(), c.answer.begin(), c.answer.end());
                    out.insert(out.end(), c.next.begin(), c.next.end());
                    return out;
                };
                std::vector<float> main_b;
                std::vector<float> other_b;
                (void)request(main.prompt, main.answer, main_b);
                EXPECT_EQ(request(other.prompt, other.answer, other_b).parked, !ssd);
                if (ssd) {
                    prefix->save_all();
                    prefix.reset();
                    (*b)->reset();
                    ASSERT_TRUE((*b)->restore_entries(0, 64, std::as_bytes(std::span(nan_floats))));
                    prefix = open_prefix();
                }
                const auto back = request(next(main), main.next_answer, main_b);
                EXPECT_EQ(ssd ? back.loaded : back.swapped, true);
                EXPECT_EQ(back.reused, main.prompt.size() + main.answer.size());
                const auto other_back = request(next(other), other.next_answer, other_b);
                EXPECT_EQ(ssd ? other_back.loaded : other_back.swapped, true);
                EXPECT_TRUE(prefix->take_slot_error().empty());
                EXPECT_TRUE(same_bits(main_b, main_alone)) << "the main conversation";
                EXPECT_TRUE(same_bits(other_b, other_alone)) << "the other conversation";
                ++cases;
            }
        }
    }
    EXPECT_EQ(cases, 18);
}

// The profile that bench_v4_decode prints. Each token runs one command buffer per layer and
// one for the head, and the expert waits are part of the hand-offs. With kernel_times, each
// kernel label counts its dispatches: hc_mixes and hc_pre run twice per layer and once for
// the head, v4_route once per layer. reset_profile() starts the counts over.
TEST_F(DeepseekV4Gpu, ProfileCountsTheTokensAndKernels) {
    GpuRunnerOptions options;
    options.max_context = 64;
    options.expert_cache_bytes = 4 * 64 * 1024; // 4 slots: the hand-offs read experts
    options.kernel_times = true;
    auto runner = GpuRunner::create(config_, repack_.path(), options);
    ASSERT_TRUE(runner) << runner.error().describe();
    std::vector<float> logits(static_cast<std::size_t>(config_.vocab_size));
    const std::uint64_t tokens = 8;
    for (std::uint64_t i = 0; i < tokens; ++i) {
        const auto status = (*runner)->forward(ids_[i], logits);
        ASSERT_TRUE(status) << status.error().describe();
    }
    const auto layers = static_cast<std::uint64_t>(config_.num_layers);
    const DecodeProfile& profile = (*runner)->profile();
    EXPECT_EQ(profile.tokens, tokens);
    EXPECT_EQ(profile.command_buffers, tokens * (layers + 1));
    EXPECT_GT(profile.gpu_busy_seconds, 0.0);
    EXPECT_LE(profile.gpu_busy_seconds, profile.wall_seconds);
    EXPECT_GT(profile.expert_wait_seconds, 0.0);
    EXPECT_LE(profile.expert_wait_seconds, profile.handoff_seconds);
    // The parts of the gaps: every command buffer is encoded and launched, and the expert
    // waits keep the GPU awake.
    EXPECT_GT(profile.encode_seconds, 0.0);
    EXPECT_GT(profile.launch_seconds, 0.0);
    EXPECT_GT(profile.awake_pings, 0U);

    const auto& kernels = (*runner)->kernel_times();
    for (const auto& [label, count] :
         {std::pair{"hc_mixes", tokens * (2 * layers + 1)},
          std::pair{"hc_pre", tokens * (2 * layers + 1)}, std::pair{"v4_route", tokens * layers}}) {
        ASSERT_TRUE(kernels.contains(label)) << label;
        EXPECT_EQ(kernels.at(label).dispatches, count) << label;
        EXPECT_GT(kernels.at(label).seconds, 0.0) << label;
    }

    (*runner)->reset_profile();
    EXPECT_EQ((*runner)->profile().tokens, 0U);
    EXPECT_TRUE((*runner)->kernel_times().empty());
}

// The router has one thread per expert in a threadgroup of 256, hc_pre is compiled for 4
// streams, and hc_mixes reads the streams 4 values at a time. A config past those limits
// must fail at load, not give wrong routes or skip values.
TEST_F(DeepseekV4Gpu, RejectsAConfigPastTheKernelLimits) {
    DeepseekV4Config many_experts = config_;
    many_experts.num_experts = 512;
    DeepseekV4Config two_streams = config_;
    two_streams.hc_mult = 2;
    DeepseekV4Config odd_width = config_;
    odd_width.hidden_size = 66;
    for (const DeepseekV4Config& config : {many_experts, two_streams, odd_width}) {
        auto runner = GpuRunner::create(config, repack_.path(), {});
        ASSERT_FALSE(runner);
        EXPECT_EQ(runner.error().code, ErrorCode::Unsupported) << runner.error().describe();
    }
}

} // namespace
} // namespace macinfer::deepseek_v4
