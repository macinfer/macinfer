// Metal 4 GPU runner tests for Gemma 4 (model/gemma4/gpu_runner.hpp; ADR-099).
// Repacks the synthetic small_model.safetensors, runs the 12-token prompt and 5 decode
// steps on the GPU, checks logits and argmax tokens against the CPU reference and
// transformers v5.24.1, verifies streaming with a tiny expert cache, and verifies reset().
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <span>
#include <vector>

#include "core/metallib_path.hpp"
#include "core/quant.hpp"
#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "kernels/gemma4_params.h"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/dispatch.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"
#include "model/gemma4/gpu_runner.hpp"
#include "model/gemma4/model.hpp"
#include "model/gemma4/weights.hpp"
#include "model/gemma4_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::gemma4 {
namespace {

constexpr std::size_t kPrompt = 12;
constexpr int kSteps = 5;
// The GPU keeps KV caches in bfloat16 and accumulates norms in float32, while the CPU
// reference uses double norm sums. Measured max row error on M5 Pro is 1.21e-3.
constexpr float kTolerance = 5e-3f;

std::size_t argmax_row(std::span<const float> row) {
    return static_cast<std::size_t>(std::distance(row.begin(), std::ranges::max_element(row)));
}

class Gemma4Gpu : public ::testing::Test {
protected:
    void SetUp() override {
        std::filesystem::copy_file(test::fixture("gemma4/small_config.json"),
                                   model_ / "config.json");
        std::filesystem::copy_file(test::fixture("gemma4/small_model.safetensors"),
                                   model_ / "model.safetensors");
        auto cfg = Gemma4Config::load(model_ / "config.json");
        ASSERT_TRUE(cfg) << cfg.error().describe();
        config_ = *cfg;

        auto ckpt = Checkpoint::open(model_.path());
        ASSERT_TRUE(ckpt) << ckpt.error().describe();
        auto stats = experts::repack(*ckpt, repack_spec(config_), model_ / "macinfer");
        ASSERT_TRUE(stats) << stats.error().describe();

        tokens_ = test::Gemma4Fixture("small_run").ints("tokens");
    }

    static GpuRunnerOptions small_options(std::uint64_t cache_bytes = std::uint64_t{4} << 20) {
        GpuRunnerOptions options;
        options.max_context = 64;
        options.prefill_chunk = 16;
        options.expert_cache_bytes = cache_bytes;
        return options;
    }

    // Runs the 12-token prompt in one batched step, then 5 single-token decode steps.
    std::vector<std::vector<float>> run_sequence(GpuRunner& runner) {
        std::vector<std::vector<float>> out;
        out.reserve(kSteps + 1);
        std::size_t first = 0;
        for (int step = 0; step <= kSteps; ++step) {
            const std::size_t count = step == 0 ? kPrompt : 1;
            auto logits = runner.step(std::span(tokens_).subspan(first, count));
            if (!logits) {
                ADD_FAILURE() << "step " << step << ": " << logits.error().describe();
                return {};
            }
            out.emplace_back(logits->begin(), logits->end());
            first += count;
        }
        EXPECT_EQ(runner.position(), static_cast<std::int64_t>(kPrompt + kSteps));
        return out;
    }

    test::TempDir model_;
    Gemma4Config config_;
    std::vector<std::int32_t> tokens_;
};

TEST_F(Gemma4Gpu, MatchesCpuReferenceAndTransformers) {
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device) << device.error().describe();

    auto runner = GpuRunner::open(*device, model_.path(), small_options());
    ASSERT_TRUE(runner) << runner.error().describe();

    const auto gpu_steps = run_sequence(**runner);
    ASSERT_EQ(gpu_steps.size(), static_cast<std::size_t>(kSteps + 1));

    // Run CPU reference with the GPU's bfloat16 KV cache format (ADR-080), plus float32 CPU.
    const test::SmallGemma4 small;
    std::vector<const LayerWeights*> layers;
    for (const auto& store : small.layers) {
        layers.push_back(&store.weights());
    }
    Gemma4Config bf16_cfg = small.config;
    bf16_cfg.bf16_kv_cache = true;
    Model bf16_cpu_model(bf16_cfg, small.model->weights(), layers);
    Model f32_cpu_model(small.config, small.model->weights(), layers);
    const test::Gemma4Fixture run("small_run");
    const auto vocab = static_cast<std::size_t>(config_.vocab_size);

    std::size_t first = 0;
    for (std::size_t step = 0; step <= static_cast<std::size_t>(kSteps); ++step) {
        const std::size_t count = step == 0 ? kPrompt : 1;
        const auto bf16_all = bf16_cpu_model.forward(std::span(tokens_).subspan(first, count));
        const auto bf16_last = std::span(bf16_all).subspan((count - 1) * vocab, vocab);
        const auto f32_all = f32_cpu_model.forward(std::span(tokens_).subspan(first, count));
        const auto f32_last = std::span(f32_all).subspan((count - 1) * vocab, vocab);
        const auto ref_all = run.floats(std::format("s{}.logits", step));
        const auto ref_last = std::span(ref_all).subspan((count - 1) * vocab, vocab);

        const float bf16_err = test::max_row_error(gpu_steps[step], bf16_last, vocab);
        const float format_err = test::max_row_error(bf16_last, f32_last, vocab);
        const float ref_err = test::max_row_error(f32_last, ref_last, vocab);
        std::cout << std::format("step {}: GPU vs bf16-CPU {:.2e}, bf16 vs f32 cache {:.2e}, f32 "
                                 "vs transformers {:.2e}\n",
                                 step, bf16_err, format_err, ref_err);

        EXPECT_LE(bf16_err, kTolerance) << "step " << step;
        EXPECT_LE(ref_err, 1e-4f) << "step " << step;
        EXPECT_EQ(argmax_row(gpu_steps[step]), argmax_row(bf16_last)) << "step " << step;
        first += count;
    }

    // Verify single-token-at-a-time prompt matches batched prompt closely.
    (*runner)->reset();
    std::vector<float> seq_prompt_logits;
    for (std::size_t t = 0; t < kPrompt; ++t) {
        auto logits = (*runner)->step(std::span(tokens_).subspan(t, 1));
        ASSERT_TRUE(logits) << logits.error().describe();
        if (t + 1 == kPrompt) {
            seq_prompt_logits.assign(logits->begin(), logits->end());
        }
    }
    const float batch_vs_seq = test::max_row_error(gpu_steps[0], seq_prompt_logits, vocab);
    std::cout << std::format("batched vs single-token prompt: {:.2e}\n", batch_vs_seq);
    EXPECT_LE(batch_vs_seq, 5e-4f);
    EXPECT_EQ(argmax_row(gpu_steps[0]), argmax_row(seq_prompt_logits));
}

TEST_F(Gemma4Gpu, TinyStreamingCacheMatchesResidentCache) {
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device) << device.error().describe();

    auto full_runner = GpuRunner::open(*device, model_.path(), small_options());
    ASSERT_TRUE(full_runner) << full_runner.error().describe();
    const auto full_out = run_sequence(**full_runner);
    ASSERT_EQ(full_out.size(), static_cast<std::size_t>(kSteps + 1));

    // Small cache holding 12 slots across 6 layers (vs 48 total experts) forces constant eviction.
    const std::uint64_t tiny_bytes = std::uint64_t{12} * 32768;
    auto tiny_runner = GpuRunner::open(*device, model_.path(), small_options(tiny_bytes));
    ASSERT_TRUE(tiny_runner) << tiny_runner.error().describe();
    EXPECT_LT((*tiny_runner)->expert_cache_slots(),
              static_cast<std::size_t>(config_.num_layers * config_.num_experts));

    const auto tiny_out = run_sequence(**tiny_runner);
    ASSERT_EQ(tiny_out.size(), full_out.size());
    for (std::size_t step = 0; step < full_out.size(); ++step) {
        EXPECT_EQ(tiny_out[step], full_out[step]) << "step " << step;
    }
}

TEST_F(Gemma4Gpu, ResetReproducesFirstRunExactly) {
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device) << device.error().describe();

    auto runner = GpuRunner::open(*device, model_.path(), small_options());
    ASSERT_TRUE(runner) << runner.error().describe();

    const auto first = run_sequence(**runner);
    ASSERT_EQ(first.size(), static_cast<std::size_t>(kSteps + 1));

    (*runner)->reset();
    EXPECT_EQ((*runner)->position(), 0);
    const auto second = run_sequence(**runner);
    ASSERT_EQ(second.size(), first.size());
    for (std::size_t step = 0; step < first.size(); ++step) {
        EXPECT_EQ(second[step], first[step]) << "step " << step;
    }
}

TEST_F(Gemma4Gpu, ModelStateCheckpointRestoresIdenticalLogits) {
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device) << device.error().describe();

    auto runner = GpuRunner::open(*device, model_.path(), small_options());
    ASSERT_TRUE(runner) << runner.error().describe();

    // Feed prompt, save rolling state and global KV entries, then continue 5 decode steps.
    auto prompt_logits = (*runner)->step(std::span(tokens_).subspan(0, kPrompt));
    ASSERT_TRUE(prompt_logits) << prompt_logits.error().describe();

    const std::vector<std::byte> rolling = (*runner)->save_rolling();
    const std::uint64_t entries_sz = (*runner)->entry_bytes(0, static_cast<std::int64_t>(kPrompt));
    ASSERT_GT(entries_sz, 0u);
    std::vector<std::byte> entries(entries_sz);
    ASSERT_TRUE((*runner)->save_entries(0, static_cast<std::int64_t>(kPrompt), entries));

    std::vector<std::vector<float>> straight;
    for (std::size_t step = 0; step < static_cast<std::size_t>(kSteps); ++step) {
        auto out = (*runner)->step(std::span(tokens_).subspan(kPrompt + step, 1));
        ASSERT_TRUE(out) << out.error().describe();
        straight.emplace_back(out->begin(), out->end());
    }

    // Overwrite the KV caches with different tokens from position 0, then restore checkpoint.
    (*runner)->reset();
    std::vector<std::int32_t> noise(kPrompt + 3, 1);
    ASSERT_TRUE((*runner)->step(noise));

    ASSERT_TRUE((*runner)->restore_entries(0, static_cast<std::int64_t>(kPrompt), entries));
    ASSERT_TRUE((*runner)->restore_rolling(rolling, static_cast<std::int64_t>(kPrompt)));
    EXPECT_EQ((*runner)->position(), static_cast<std::int64_t>(kPrompt));

    for (std::size_t step = 0; step < static_cast<std::size_t>(kSteps); ++step) {
        auto out = (*runner)->step(std::span(tokens_).subspan(kPrompt + step, 1));
        ASSERT_TRUE(out) << out.error().describe();
        const std::vector<float> restored(out->begin(), out->end());
        EXPECT_EQ(restored, straight[step]) << "step " << step;
    }
}

TEST_F(Gemma4Gpu, RollingStateSizeIsConstantBelowAndAboveSlidingWindow) {
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device) << device.error().describe();

    auto runner = GpuRunner::open(*device, model_.path(), small_options());
    ASSERT_TRUE(runner) << runner.error().describe();

    // Small fixture has sliding_window = 6. Check position 3 (below) and position 12 (above).
    ASSERT_TRUE((*runner)->step(std::span(tokens_).subspan(0, 3)));
    const std::vector<std::byte> short_rolling = (*runner)->save_rolling();
    ASSERT_TRUE((*runner)->step(std::span(tokens_).subspan(3, kPrompt - 3)));
    const std::vector<std::byte> long_rolling = (*runner)->save_rolling();
    EXPECT_EQ(short_rolling.size(), long_rolling.size());

    // Restoring the shorter checkpoint still succeeds and sets position back to 3.
    ASSERT_TRUE((*runner)->restore_rolling(short_rolling, 3));
    EXPECT_EQ((*runner)->position(), 3);
}

TEST(Gemma4AttentionKernel, SplitMatchesReferenceOnDim256And512) {
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device) << device.error().describe();
    auto pipelines = metal::PipelineCache::load_metallib(*device, find_metallib());
    ASSERT_TRUE(pipelines) << pipelines.error().describe();
    auto p_ref = pipelines->get("gemma4_attention");
    auto p_split = pipelines->get("gemma4_attention_split");
    auto p_merge = pipelines->get("gemma4_attention_merge");
    ASSERT_TRUE(p_ref && p_split && p_merge);
    auto queue = metal::CommandQueue::create(*device, "g4_attn_test", 2);
    auto table = metal::new_argument_table(*device);
    auto params = metal::ParamArena::create(*device, 65536, "g4_attn_params");
    auto res = metal::ResidencySet::create(*device, "g4_attn_res");
    ASSERT_TRUE(queue && table && params && res);
    res->add(params->buffer());

    struct Case {
        std::uint32_t heads;
        std::uint32_t kv_heads;
        std::uint32_t head_dim;
        std::uint32_t start_pos;
        std::uint32_t window;
        std::uint32_t ring;
    };
    const std::vector<Case> cases = {
        {16, 8, 256, 128, 1024, 1087},  // sliding below window
        {16, 8, 256, 1023, 1024, 1087}, // sliding exact window
        {16, 8, 256, 1500, 1024, 1087}, // sliding wrapped ring
        {16, 2, 512, 128, 0, 0},        // global short
        {16, 2, 512, 2300, 0, 0},       // global long (past 2,000)
    };

    for (const Case& c : cases) {
        const std::uint32_t rows = c.ring > 0 ? c.ring : (c.start_pos + 1);
        const std::size_t q_elems = static_cast<std::size_t>(c.heads) * c.head_dim;
        const std::size_t kv_elems = static_cast<std::size_t>(rows) * c.kv_heads * c.head_dim;
        const std::size_t part_elems = static_cast<std::size_t>(c.heads) *
                                       MACINFER_GEMMA4_SPLIT_MAX_CHUNKS *
                                       MACINFER_GEMMA4_SPLIT_STRIDE;

        auto q_buf = device->new_shared_buffer(q_elems * sizeof(float), "q");
        auto k_buf = device->new_shared_buffer(kv_elems * sizeof(std::uint16_t), "k");
        auto v_buf = device->new_shared_buffer(kv_elems * sizeof(std::uint16_t), "v");
        auto ref_buf = device->new_shared_buffer(q_elems * sizeof(float), "ref");
        auto split_buf = device->new_shared_buffer(q_elems * sizeof(float), "split");
        auto part_buf = device->new_shared_buffer(part_elems * sizeof(float), "part");
        ASSERT_TRUE(q_buf && k_buf && v_buf && ref_buf && split_buf && part_buf);

        auto* q_ptr = static_cast<float*>((*q_buf)->contents());
        auto* k_ptr = static_cast<std::uint16_t*>((*k_buf)->contents());
        auto* v_ptr = static_cast<std::uint16_t*>((*v_buf)->contents());
        std::uint32_t state = 0x12345678u ^ c.head_dim ^ c.start_pos;
        const auto next_val = [&]() -> float {
            state = state * 1664525u + 1013904223u;
            return (static_cast<float>(state >> 8) / static_cast<float>(1u << 24) - 0.5f) * 2.0f;
        };
        for (std::size_t i = 0; i < q_elems; ++i) {
            q_ptr[i] = next_val();
        }
        for (std::size_t i = 0; i < kv_elems; ++i) {
            k_ptr[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(next_val()) >> 16);
            v_ptr[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(next_val()) >> 16);
        }
        // Plant distinct high-score spikes at specific positions so softmax max/rescaling and
        // partial alignment are tested under sharp attention weights, not just uniform noise.
        for (std::uint32_t h = 0; h < c.heads; ++h) {
            const std::uint32_t kv_h = h / (c.heads / c.kv_heads);
            const std::uint32_t spike_pos = (c.start_pos / 3 + h * 7) % (c.start_pos + 1);
            const std::uint32_t row = c.ring > 0 ? (spike_pos % c.ring) : spike_pos;
            for (std::uint32_t d = 0; d < c.head_dim; ++d) {
                const float qv = q_ptr[h * c.head_dim + d];
                k_ptr[(row * c.kv_heads + kv_h) * c.head_dim + d] =
                    static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(qv * 0.5f) >> 16);
            }
        }

        auto case_res = metal::ResidencySet::create(*device, "case_res");
        ASSERT_TRUE(case_res);
        case_res->add(params->buffer());
        case_res->add(q_buf->get());
        case_res->add(k_buf->get());
        case_res->add(v_buf->get());
        case_res->add(ref_buf->get());
        case_res->add(split_buf->get());
        case_res->add(part_buf->get());
        case_res->commit();
        queue->add_residency_set(*case_res);

        params->reset();
        auto list = queue->begin("g4_attn_cmp");
        ASSERT_TRUE(list);
        auto* enc = list->compute();

        const Gemma4AttentionParams pa{1,           c.heads,  c.kv_heads, c.head_dim,
                                       c.start_pos, c.window, c.ring,     0};
        metal::dispatch(enc, table->get(), *p_ref,
                        {(*q_buf)->gpuAddress(), (*k_buf)->gpuAddress(), (*v_buf)->gpuAddress(),
                         (*ref_buf)->gpuAddress(), *params->push(pa)},
                        MTL::Size(c.heads, 1, 1), MACINFER_GEMMA4_THREADS);

        const std::uint32_t first =
            (c.window > 0 && c.start_pos + 1 > c.window) ? (c.start_pos + 1 - c.window) : 0u;
        const std::uint32_t count = c.start_pos + 1 - first;
        const std::uint32_t max_chunks = static_cast<std::uint32_t>(std::clamp<std::size_t>(
            (32 + c.kv_heads - 1) / c.kv_heads, 1, MACINFER_GEMMA4_SPLIT_MAX_CHUNKS));
        const std::uint32_t chunks =
            static_cast<std::uint32_t>(std::min<std::size_t>(max_chunks, (count + 63) / 64));
        const std::uint32_t chunk_size = (count + chunks - 1) / chunks;
        const Gemma4SplitAttentionParams ps{c.heads,  c.kv_heads, c.head_dim, c.start_pos,
                                            c.window, c.ring,     chunks,     chunk_size};
        const auto ps_addr = *params->push(ps);
        metal::dispatch(enc, table->get(), *p_split,
                        {(*q_buf)->gpuAddress(), (*k_buf)->gpuAddress(), (*v_buf)->gpuAddress(),
                         (*part_buf)->gpuAddress(), ps_addr},
                        MTL::Size(c.kv_heads, chunks, 1), MACINFER_GEMMA4_THREADS);
        metal::barrier(enc);
        metal::dispatch(enc, table->get(), *p_merge,
                        {(*part_buf)->gpuAddress(), (*split_buf)->gpuAddress(), ps_addr}, c.heads,
                        MACINFER_GEMMA4_THREADS);

        const std::uint64_t val = queue->submit(*list);
        ASSERT_TRUE(queue->wait(val, std::chrono::seconds(30)));

        const auto* ref_out = static_cast<const float*>((*ref_buf)->contents());
        const auto* split_out = static_cast<const float*>((*split_buf)->contents());
        float max_err = 0.0f;
        for (std::size_t i = 0; i < q_elems; ++i) {
            max_err = std::max(max_err, std::abs(ref_out[i] - split_out[i]));
        }
        EXPECT_LE(max_err, 1e-4f) << "dim=" << c.head_dim << " pos=" << c.start_pos
                                  << " err=" << max_err;
    }
}

TEST(Gemma4AttentionKernel, DownRankedMatchesDownAccum) {
    auto device = metal::Device::create_default();
    ASSERT_TRUE(device);
    auto pipelines = metal::PipelineCache::load_metallib(*device, find_metallib());
    ASSERT_TRUE(pipelines);
    auto p_accum = pipelines->get("gemma4_experts_down_accum");
    auto p_ranked = pipelines->get("gemma4_experts_down_ranked");
    auto p_reduce = pipelines->get("gemma4_experts_reduce");
    ASSERT_TRUE(p_accum && p_ranked && p_reduce);
    auto queue = metal::CommandQueue::create(*device, "g4_dn_test", 2);
    auto table = metal::new_argument_table(*device);
    auto params = metal::ParamArena::create(*device, 4096, "g4_dn_params");
    ASSERT_TRUE(queue && table && params);

    const std::uint32_t h = 80, inter = 32, top_k = 2;
    auto act_buf = device->new_shared_buffer(top_k * inter * sizeof(float), "act");
    auto w0_buf = device->new_shared_buffer(h * inter * sizeof(std::uint16_t), "w0");
    auto w1_buf = device->new_shared_buffer(h * inter * sizeof(std::uint16_t), "w1");
    auto slots_buf = device->new_shared_buffer(top_k * sizeof(Gemma4ExpertSlot), "slots");
    auto weights_buf = device->new_shared_buffer(top_k * sizeof(float), "weights");
    auto out_accum = device->new_shared_buffer(h * sizeof(float), "out_a");
    auto out_ranked = device->new_shared_buffer(top_k * h * sizeof(float), "out_r");
    auto out_reduce = device->new_shared_buffer(h * sizeof(float), "out_red");
    ASSERT_TRUE(act_buf && w0_buf && w1_buf && slots_buf && weights_buf && out_accum &&
                out_ranked && out_reduce);

    auto* act = static_cast<float*>((*act_buf)->contents());
    auto* w0 = static_cast<std::uint16_t*>((*w0_buf)->contents());
    auto* w1 = static_cast<std::uint16_t*>((*w1_buf)->contents());
    for (std::size_t i = 0; i < top_k * inter; ++i) {
        act[i] = 0.05f * static_cast<float>(static_cast<int>(i % 7) - 3);
    }
    for (std::size_t i = 0; i < h * inter; ++i) {
        w0[i] = static_cast<std::uint16_t>(
            std::bit_cast<std::uint32_t>(0.1f * static_cast<float>(static_cast<int>(i % 5) - 2)) >>
            16);
        w1[i] = static_cast<std::uint16_t>(
            std::bit_cast<std::uint32_t>(0.1f * static_cast<float>(static_cast<int>(i % 9) - 4)) >>
            16);
    }
    auto* slots = static_cast<Gemma4ExpertSlot*>((*slots_buf)->contents());
    slots[0] = {0, (*w0_buf)->gpuAddress(), 0.6f, 0};
    slots[1] = {0, (*w1_buf)->gpuAddress(), 0.4f, 1};
    auto* weights = static_cast<float*>((*weights_buf)->contents());
    weights[0] = 0.6f;
    weights[1] = 0.4f;

    auto res = metal::ResidencySet::create(*device, "dn_res");
    ASSERT_TRUE(res);
    for (MTL::Buffer* b :
         {params->buffer(), act_buf->get(), w0_buf->get(), w1_buf->get(), slots_buf->get(),
          weights_buf->get(), out_accum->get(), out_ranked->get(), out_reduce->get()}) {
        res->add(b);
    }
    res->commit();
    queue->add_residency_set(*res);

    auto list = queue->begin("dn_cmp");
    ASSERT_TRUE(list);
    auto* enc = list->compute();
    const std::uint32_t dn_groups = (h + 7) / 8;
    const Gemma4ExpertDecodeParams pe{h, inter, top_k, dn_groups};
    const auto pe_addr = *params->push(pe);
    metal::dispatch(
        enc, table->get(), *p_accum,
        {(*act_buf)->gpuAddress(), (*slots_buf)->gpuAddress(), (*out_accum)->gpuAddress(), pe_addr},
        dn_groups, 256);
    metal::dispatch(enc, table->get(), *p_ranked,
                    {(*act_buf)->gpuAddress(), (*slots_buf)->gpuAddress(),
                     (*out_ranked)->gpuAddress(), pe_addr},
                    top_k * dn_groups, 256);
    metal::barrier(enc);
    metal::dispatch(enc, table->get(), *p_reduce,
                    {(*out_ranked)->gpuAddress(), (*weights_buf)->gpuAddress(),
                     (*out_reduce)->gpuAddress(), pe_addr},
                    (h + 255) / 256, 256);
    const std::uint64_t val = queue->submit(*list);
    ASSERT_TRUE(queue->wait(val, std::chrono::seconds(10)));

    const auto* a = static_cast<const float*>((*out_accum)->contents());
    const auto* r = static_cast<const float*>((*out_reduce)->contents());
    for (std::uint32_t i = 0; i < h; ++i) {
        EXPECT_FLOAT_EQ(a[i], r[i]) << "row " << i;
    }
}

} // namespace
} // namespace macinfer::gemma4
