// Tests for the Qwen 4 decode kernels (kernels/qwen4_*.h) on the layers of the fixture
// script's small model. Each layer runs token by token on the GPU, one dispatch after the
// other, as a decode step runs it, and on the CPU reference with the same inputs: the
// reference's own layer inputs for the prompt and the 5 decode steps.
//
// The GPU keeps the attention's keys and values in bfloat16, and the indexer's keys rounded
// to bfloat16. The CPU reference does the same with bf16_kv_cache. The tests compare the
// attention output, the expert output and the streams after the layer of every token, the
// positions that the indexer picks, and the experts that the router picks.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <iostream>
#include <string>
#include <vector>

#include "kernels/gpu_fixture.hpp"
#include "kernels/qwen4_params.h"
#include "model/deepseek_v4_fixture.hpp"
#include "model/qwen4/layer.hpp"
#include "model/qwen4_fixture.hpp"

namespace macinfer {
namespace {

using namespace kernels;
using qwen4::LayerKind;

constexpr std::size_t kThreads = MACINFER_QWEN4_THREADS;
constexpr std::size_t kRowsPerGroup = MACINFER_QWEN4_ROWS_PER_GROUP;
constexpr int kSteps = 6;
constexpr std::size_t kMaxTokens = 64;

std::uint32_t u32(std::size_t value) {
    return static_cast<std::uint32_t>(value);
}

std::uint32_t u32(int value) {
    return static_cast<std::uint32_t>(value);
}

std::size_t groups_of(std::size_t count, std::size_t size) {
    return (count + size - 1) / size;
}

std::vector<std::vector<std::int32_t>> position_sets(std::span<const std::int32_t> picks,
                                                     std::size_t width) {
    std::vector<std::vector<std::int32_t>> sets;
    for (std::size_t begin = 0; begin < picks.size(); begin += width) {
        std::vector<std::int32_t> set;
        for (std::size_t i = begin; i < begin + width; ++i) {
            if (picks[i] >= 0) {
                set.push_back(picks[i]);
            }
        }
        std::sort(set.begin(), set.end());
        sets.push_back(std::move(set));
    }
    return sets;
}

class Qwen4LayerGpu : public test::GpuFixture {
protected:
    using Encoder = MTL4::ComputeCommandEncoder;
    using Table = MTL4::ArgumentTable;

    struct Fp8Buffers {
        MTL::Buffer* codes = nullptr;
        MTL::Buffer* scales = nullptr;
        Qwen4Fp8MatvecParams params{};
    };

    MTL::Buffer* floats(std::span<const float> values) {
        return upload(std::vector<float>(values.begin(), values.end()));
    }
    MTL::Buffer* bf16(const qwen4::Bf16Matrix& m) {
        return upload(std::vector<std::uint8_t>(m.bytes.begin(), m.bytes.end()));
    }
    Fp8Buffers fp8(const qwen4::Fp8Matrix& m) {
        return {.codes = upload(std::vector<std::uint8_t>(m.codes.begin(), m.codes.end())),
                .scales = floats(m.scales),
                .params = {.rows = u32(m.rows),
                           .cols = u32(m.cols),
                           .block_rows = u32(m.rows / m.scale_rows),
                           .block_cols = u32(m.cols / m.scale_cols),
                           .scale_cols = u32(m.scale_cols),
                           .pad = 0}};
    }
    MTL::Buffer* zeros(std::size_t count) { return upload(std::vector<float>(count, 0.0f)); }

    void step(Encoder* e, Table* t, const char* name, std::initializer_list<MTL::GPUAddress> args,
              std::size_t groups, std::size_t threads) {
        metal::dispatch(e, t, pipeline(name), args, groups, threads);
        metal::barrier(e);
    }
    void matvec(Encoder* e, Table* t, MTL::Buffer* w, const qwen4::Bf16Matrix& m, MTL::Buffer* x,
                MTL::Buffer* y, std::size_t x_offset = 0, std::size_t y_offset = 0) {
        const Qwen4MatvecParams p{.rows = u32(m.rows), .cols = u32(m.cols)};
        step(e, t, "qwen4_matvec_bf16",
             {w->gpuAddress(), x->gpuAddress() + x_offset * 4, y->gpuAddress() + y_offset * 4,
              param(p)},
             groups_of(m.rows, kRowsPerGroup), kThreads);
    }
    void matvec8(Encoder* e, Table* t, const Fp8Buffers& w, MTL::Buffer* x, MTL::Buffer* y) {
        step(e, t, "qwen4_matvec_fp8",
             {w.codes->gpuAddress(), w.scales->gpuAddress(), x->gpuAddress(), y->gpuAddress(),
              param(w.params)},
             groups_of(w.params.rows, kRowsPerGroup), kThreads);
    }
    void norm(Encoder* e, Table* t, MTL::Buffer* x, MTL::Buffer* w, MTL::Buffer* out,
              std::size_t group, std::size_t rows, std::size_t weight_size,
              std::size_t x_offset = 0) {
        const Qwen4RmsNormParams p{.group = u32(group),
                                   .rows = u32(rows),
                                   .weight_size = u32(weight_size),
                                   .eps = config_.rms_norm_eps};
        step(e, t, "qwen4_rms_norm",
             {x->gpuAddress() + x_offset * 4, w->gpuAddress(), out->gpuAddress() + x_offset * 4,
              param(p)},
             rows, kThreads);
    }
    void rope(Encoder* e, Table* t, MTL::Buffer* x, std::size_t heads, std::size_t head_dim,
              std::uint32_t position) {
        const Qwen4RopeParams p{.heads = u32(heads),
                                .head_dim = u32(head_dim),
                                .rotary_dim = u32(config_.rotary_dim),
                                .position = position};
        step(e, t, "qwen4_rope", {x->gpuAddress(), inv_freq_->gpuAddress(), param(p)},
             groups_of(heads * static_cast<std::size_t>(config_.rotary_dim) / 2, kThreads),
             kThreads);
    }
    void elementwise(Encoder* e, Table* t, const char* name,
                     std::initializer_list<MTL::GPUAddress> args, std::size_t count) {
        step(e, t, name, args, groups_of(count, kThreads), kThreads);
    }

    // The gated residual: the block input into mixed_, the injection logits into inject_.
    struct Residual {
        MTL::Buffer* norm;
        MTL::Buffer* down;
        MTL::Buffer* up;
        MTL::Buffer* inject;
        const qwen4::GatedResidualWeights* w;
    };
    Residual residual(const qwen4::GatedResidualWeights& w) {
        return {floats(w.norm), bf16(w.down), bf16(w.up), bf16(w.inject), &w};
    }
    void mix(Encoder* e, Table* t, const Residual& r) {
        const std::size_t streams = static_cast<std::size_t>(config_.stream_size());
        norm(e, t, streams_, r.norm, normed_, hidden_, hc_, streams);
        // The down product with its silu and the inject product in one dispatch, then the up
        // product with the stream mix, as the runner does.
        const Qwen4MixDownParams d{.rank = u32(r.w->down.rows),
                                   .inject_rows = u32(r.w->inject.rows),
                                   .cols = u32(r.w->down.cols),
                                   .scale = 1.0f / static_cast<float>(hc_)};
        step(e, t, "qwen4_mix_down",
             {r.down->gpuAddress(), r.inject->gpuAddress(), normed_->gpuAddress(),
              low_->gpuAddress(), inject_->gpuAddress(), param(d)},
             r.w->down.rows + r.w->inject.rows, kThreads);
        const Qwen4MixUpParams u{
            .hidden = u32(hidden_), .streams = u32(hc_), .rank = u32(r.w->down.rows), .pad = 0};
        step(e, t, "qwen4_mix_up",
             {r.up->gpuAddress(), low_->gpuAddress(), normed_->gpuAddress(), mixed_->gpuAddress(),
              param(u)},
             groups_of(hidden_, kRowsPerGroup), kThreads);
    }

    void add_block(Encoder* e, Table* t, MTL::Buffer* out) {
        const Qwen4InjectParams p{.hidden = u32(hidden_), .streams = u32(hc_)};
        elementwise(e, t, "qwen4_inject",
                    {streams_->gpuAddress(), out->gpuAddress(), inject_->gpuAddress(), param(p)},
                    hidden_ * hc_);
    }

    void SetUp() override {
        GpuFixture::SetUp();
        if (IsSkipped() || HasFatalFailure()) {
            return;
        }
        config_ = small_.config;
        config_.bf16_kv_cache = true; // the GPU keeps bfloat16 caches
        hidden_ = static_cast<std::size_t>(config_.hidden_size);
        hc_ = static_cast<std::size_t>(config_.hc_count);
        const std::size_t wide =
            4 * std::max<std::size_t>(
                    {static_cast<std::size_t>(config_.stream_size()),
                     static_cast<std::size_t>(config_.linear_conv_channels()),
                     static_cast<std::size_t>(config_.num_heads * 2 * config_.head_dim)});
        streams_ = zeros(wide);
        normed_ = zeros(wide);
        low_ = zeros(wide);
        mixed_ = zeros(wide);
        inject_ = zeros(wide);
        out_ = zeros(wide);
        for (auto*& b : scratch_) {
            b = zeros(wide);
        }
        const qwen4::Rope rope(config_.rotary_dim, config_.rope_theta);
        inv_freq_ = floats(rope.inv_freq());
    }

    // Runs one layer on both sides for the whole fixture run and compares.
    void check_layer(int layer) {
        const qwen4::LayerWeights& w = small_.layers[static_cast<std::size_t>(layer)].weights();
        const test::Qwen4Fixture run("small_run");
        const auto tokens = run.ints("tokens");
        const qwen4::Rope rope(config_.rotary_dim, config_.rope_theta);
        qwen4::LayerState cpu_state(config_, layer);
        const Residual attn_r = residual(w.attn_residual);
        const Residual mlp_r = residual(w.mlp_residual);
        LayerBuffers lb = layer_buffers(w, layer);

        std::size_t position = 0;
        for (int s = 0; s < kSteps; ++s) {
            const auto inputs = run.floats(std::format("s{}.layer{}.in", s, layer));
            const std::size_t count = inputs.size() / (hc_ * hidden_);
            for (std::size_t i = 0; i < count; ++i, ++position) {
                const std::string at = std::format("layer {} position {}: ", layer, position);
                std::vector<float> cpu(
                    inputs.begin() + static_cast<std::ptrdiff_t>(i * hc_ * hidden_),
                    inputs.begin() + static_cast<std::ptrdiff_t>((i + 1) * hc_ * hidden_));
                std::ranges::copy(cpu, view<float>(streams_).begin());
                qwen4::LayerTrace trace;
                qwen4::run_layer(w, config_, rope, layer, cpu_state, cpu,
                                 std::span(tokens).subspan(position, 1), &trace);
                gpu_token(w, layer, lb, attn_r, mlp_r, tokens, position);

                const auto gpu_attn = read(lb.attn_out, hidden_);
                const auto gpu_mlp = read(out_, hidden_);
                const auto gpu_streams = read(streams_, hc_ * hidden_);
                worst_[0] =
                    std::max(worst_[0], test::max_row_error(gpu_attn, trace.attn_out, hidden_));
                worst_[1] =
                    std::max(worst_[1], test::max_row_error(gpu_mlp, trace.mlp_out, hidden_));
                worst_[2] =
                    std::max(worst_[2], test::max_row_error(gpu_streams, trace.out, hc_ * hidden_));
                largest_ =
                    std::max(largest_, *std::max_element(gpu_streams.begin(), gpu_streams.end(),
                                                         [](float a, float b) {
                                                             return std::fabs(a) < std::fabs(b);
                                                         }));
                test::expect_close_rows(gpu_attn, trace.attn_out, hidden_, 1e-4f, at + "attn");
                test::expect_close_rows(gpu_mlp, trace.mlp_out, hidden_, 1e-4f, at + "mlp");
                test::expect_close_rows(gpu_streams, trace.out, hc_ * hidden_, 1e-4f,
                                        at + "streams");
                EXPECT_EQ(gpu_experts_, trace.experts) << at << "experts";
                if (config_.kind(layer) == LayerKind::SparseAttention) {
                    // qwen4_topk writes the positions with no gap and nothing after them.
                    const std::size_t width =
                        static_cast<std::size_t>(config_.index_budget + config_.compress_ratio - 1);
                    const std::size_t ratio = static_cast<std::size_t>(config_.compress_ratio);
                    const std::size_t written =
                        std::min((position + 1) / ratio,
                                 static_cast<std::size_t>(config_.index_groups())) *
                            ratio +
                        (position + 1) % ratio;
                    const auto picks = view<std::int32_t>(lb.positions).first(written);
                    EXPECT_EQ(position_sets(picks, written), position_sets(trace.picks, width))
                        << at << "picks";
                }
            }
        }
        std::cout << "layer " << layer << ": " << position << " tokens, largest row error attn "
                  << worst_[0] << ", experts " << worst_[1] << ", streams " << worst_[2]
                  << " (largest stream value " << largest_ << ")\n";
    }

private:
    struct ExpertBuffers {
        Fp8Buffers gate;
        Fp8Buffers up;
        Fp8Buffers down;
    };
    struct LayerBuffers {
        // DeltaNet
        MTL::Buffer *in_qkv = nullptr, *in_z = nullptr, *in_b = nullptr, *in_a = nullptr,
                    *out_proj = nullptr, *conv = nullptr, *conv_state = nullptr, *a_log = nullptr,
                    *dt_bias = nullptr, *gnorm = nullptr, *state = nullptr;
        // Sparse attention
        MTL::Buffer *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *q_norm = nullptr,
                    *k_norm = nullptr, *index_qk = nullptr, *iq_norm = nullptr, *ik_norm = nullptr,
                    *keys = nullptr, *values = nullptr, *open = nullptr, *group_keys = nullptr,
                    *scores = nullptr, *positions = nullptr;
        MTL::Buffer* attn_out = nullptr;
        // Experts
        MTL::Buffer *router = nullptr, *experts = nullptr, *weights = nullptr,
                    *shared_gate = nullptr, *shared_up = nullptr, *shared_down = nullptr,
                    *shared_expert_gate = nullptr;
        std::vector<ExpertBuffers> expert;
        // The n-gram layer
        MTL::Buffer *ple_key = nullptr, *ple_value = nullptr, *ple_norm_key = nullptr,
                    *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv = nullptr,
                    *ple_state = nullptr, *ngram = nullptr;
        std::vector<std::int32_t> context;
    };

    LayerBuffers layer_buffers(const qwen4::LayerWeights& w, int layer) {
        LayerBuffers b;
        const auto& c = config_;
        b.attn_out = zeros(hidden_);
        if (c.kind(layer) == LayerKind::DeltaNet) {
            const auto& d = w.deltanet;
            b.in_qkv = bf16(d.in_qkv);
            b.in_z = bf16(d.in_z);
            b.in_b = bf16(d.in_b);
            b.in_a = bf16(d.in_a);
            b.out_proj = bf16(d.out);
            b.conv = floats(d.conv);
            b.conv_state = zeros(
                static_cast<std::size_t>((c.linear_conv_kernel - 1) * c.linear_conv_channels()));
            b.a_log = floats(d.a_log);
            b.dt_bias = floats(d.dt_bias);
            b.gnorm = floats(d.norm);
            b.state = zeros(static_cast<std::size_t>(c.linear_value_heads * c.linear_key_dim *
                                                     c.linear_value_dim));
        } else {
            const auto& a = w.attention;
            b.q = bf16(a.q);
            b.k = bf16(a.k);
            b.v = bf16(a.v);
            b.o = bf16(a.o);
            b.q_norm = floats(a.q_norm);
            b.k_norm = floats(a.k_norm);
            b.index_qk = bf16(a.index_qk);
            b.iq_norm = floats(a.index_q_norm);
            b.ik_norm = floats(a.index_k_norm);
            const std::size_t kv = static_cast<std::size_t>(c.num_kv_heads * c.head_dim);
            b.keys = upload(std::vector<std::uint16_t>(kMaxTokens * kv, 0));
            b.values = upload(std::vector<std::uint16_t>(kMaxTokens * kv, 0));
            b.open = zeros(static_cast<std::size_t>(c.compress_ratio * c.index_head_dim));
            b.group_keys = zeros(kMaxTokens * static_cast<std::size_t>(c.index_head_dim));
            b.scores = zeros(kMaxTokens);
            b.positions = upload(std::vector<std::int32_t>(
                static_cast<std::size_t>(c.index_budget + c.compress_ratio), -1));
        }
        const auto& m = w.moe;
        b.router = bf16(m.router);
        b.experts = upload(std::vector<std::uint32_t>(MACINFER_QWEN4_MAX_TOP_K, 0));
        b.weights = zeros(MACINFER_QWEN4_MAX_TOP_K);
        b.shared_gate = bf16(m.shared_gate);
        b.shared_up = bf16(m.shared_up);
        b.shared_down = bf16(m.shared_down);
        b.shared_expert_gate = bf16(m.shared_expert_gate);
        for (const auto& e : m.experts) {
            b.expert.push_back({fp8(e.gate), fp8(e.up), fp8(e.down)});
        }
        if (w.ple) {
            const auto& p = *w.ple;
            b.ple_key = bf16(p.key);
            b.ple_value = bf16(p.value);
            b.ple_norm_key = floats(p.norm_key);
            b.ple_norm_query = floats(p.norm_query);
            b.ple_norm_conv = floats(p.norm_conv);
            b.ple_conv = floats(p.conv);
            b.ple_state = zeros(
                static_cast<std::size_t>((c.ple_conv_kernel - 1) * c.ngram_size * c.stream_size()));
            b.ngram = zeros(static_cast<std::size_t>(c.ple_embed_dim));
            b.context.assign(static_cast<std::size_t>(c.ngram_size - 1), c.eos_token_id);
        }
        return b;
    }

    std::vector<float> read(MTL::Buffer* b, std::size_t count) {
        const auto values = view<float>(b);
        return {values.begin(), values.begin() + static_cast<std::ptrdiff_t>(count)};
    }

    void ple(Encoder* e, Table* t, const qwen4::PleWeights& w, LayerBuffers& b,
             std::size_t position) {
        const std::size_t streams = static_cast<std::size_t>(config_.stream_size());
        matvec(e, t, b.ple_key, w.key, b.ngram, scratch_[0]);
        norm(e, t, scratch_[0], b.ple_norm_key, scratch_[0], hidden_, hc_, streams);
        matvec(e, t, b.ple_value, w.value, b.ngram, scratch_[1]);
        norm(e, t, streams_, b.ple_norm_query, scratch_[2], hidden_, hc_, streams);
        const Qwen4PleGateParams g{.hidden = u32(hidden_), .streams = u32(hc_)};
        step(e, t, "qwen4_ple_gate",
             {scratch_[0]->gpuAddress(), scratch_[2]->gpuAddress(), scratch_[1]->gpuAddress(),
              scratch_[3]->gpuAddress(), param(g)},
             hc_, kThreads);
        norm(e, t, scratch_[3], b.ple_norm_conv, scratch_[4], hidden_, hc_, streams);
        const std::size_t rows =
            static_cast<std::size_t>((config_.ple_conv_kernel - 1) * config_.ngram_size);
        const Qwen4ConvParams cp{.channels = u32(streams),
                                 .taps = u32(config_.ple_conv_kernel),
                                 .dilation = u32(config_.ngram_size),
                                 .state_rows = u32(rows),
                                 .head = u32(position % rows),
                                 .pad = 0};
        elementwise(e, t, "qwen4_conv_step",
                    {scratch_[4]->gpuAddress(), b.ple_state->gpuAddress(), b.ple_conv->gpuAddress(),
                     scratch_[5]->gpuAddress(), param(cp)},
                    streams);
        const Qwen4CountParams n{.count = u32(streams), .pad = 0};
        elementwise(e, t, "qwen4_add",
                    {scratch_[3]->gpuAddress(), scratch_[5]->gpuAddress(),
                     scratch_[3]->gpuAddress(), param(n)},
                    streams);
        elementwise(
            e, t, "qwen4_add",
            {streams_->gpuAddress(), scratch_[3]->gpuAddress(), streams_->gpuAddress(), param(n)},
            streams);
    }

    void deltanet(Encoder* e, Table* t, const qwen4::DeltaNetWeights& w, LayerBuffers& b,
                  std::size_t position) {
        const auto& c = config_;
        matvec(e, t, b.in_qkv, w.in_qkv, mixed_, scratch_[0]);
        matvec(e, t, b.in_z, w.in_z, mixed_, scratch_[1]);
        matvec(e, t, b.in_b, w.in_b, mixed_, scratch_[2]);
        matvec(e, t, b.in_a, w.in_a, mixed_, scratch_[3]);
        const std::size_t channels = static_cast<std::size_t>(c.linear_conv_channels());
        const std::size_t rows = static_cast<std::size_t>(c.linear_conv_kernel - 1);
        const Qwen4ConvParams cp{.channels = u32(channels),
                                 .taps = u32(c.linear_conv_kernel),
                                 .dilation = 1,
                                 .state_rows = u32(rows),
                                 .head = u32(position % rows),
                                 .pad = 0};
        elementwise(e, t, "qwen4_conv_step",
                    {scratch_[0]->gpuAddress(), b.conv_state->gpuAddress(), b.conv->gpuAddress(),
                     scratch_[4]->gpuAddress(), param(cp)},
                    channels);
        const Qwen4DeltaNetParams dp{.key_heads = u32(c.linear_key_heads),
                                     .value_heads = u32(c.linear_value_heads),
                                     .key_dim = u32(c.linear_key_dim),
                                     .value_dim = u32(c.linear_value_dim),
                                     .eps = c.rms_norm_eps,
                                     .pad = 0};
        step(e, t, "qwen4_deltanet_step",
             {scratch_[4]->gpuAddress(), scratch_[3]->gpuAddress(), scratch_[2]->gpuAddress(),
              scratch_[1]->gpuAddress(), b.a_log->gpuAddress(), b.dt_bias->gpuAddress(),
              b.gnorm->gpuAddress(), b.state->gpuAddress(), scratch_[5]->gpuAddress(), param(dp)},
             static_cast<std::size_t>(c.linear_value_heads),
             static_cast<std::size_t>(c.linear_value_dim) * MACINFER_QWEN4_DELTANET_PARTS);
        matvec(e, t, b.out_proj, w.out, scratch_[5], b.attn_out);
    }

    void attention(Encoder* e, Table* t, const qwen4::AttentionWeights& w, LayerBuffers& b,
                   std::size_t position) {
        const auto& c = config_;
        const auto heads = static_cast<std::size_t>(c.num_heads);
        const auto kv_heads = static_cast<std::size_t>(c.num_kv_heads);
        const auto hd = static_cast<std::size_t>(c.head_dim);
        const auto iheads = static_cast<std::size_t>(c.index_heads);
        const auto idim = static_cast<std::size_t>(c.index_head_dim);
        const auto ratio = static_cast<std::size_t>(c.compress_ratio);
        const auto pos = u32(position);
        matvec(e, t, b.q, w.q, mixed_, scratch_[0]);
        matvec(e, t, b.k, w.k, mixed_, scratch_[1]);
        matvec(e, t, b.v, w.v, mixed_, scratch_[2]);
        matvec(e, t, b.index_qk, w.index_qk, mixed_, scratch_[3]);
        const Qwen4SplitQueryParams sp{.heads = u32(heads), .head_dim = u32(hd)};
        elementwise(e, t, "qwen4_split_query",
                    {scratch_[0]->gpuAddress(), scratch_[4]->gpuAddress(),
                     scratch_[5]->gpuAddress(), param(sp)},
                    heads * hd);
        norm(e, t, scratch_[4], b.q_norm, scratch_[4], hd, heads, hd);
        rope(e, t, scratch_[4], heads, hd, pos);
        norm(e, t, scratch_[1], b.k_norm, scratch_[1], hd, kv_heads, hd);
        rope(e, t, scratch_[1], kv_heads, hd, pos);
        const Qwen4StoreKvParams kp{.size = u32(kv_heads * hd), .position = pos};
        elementwise(e, t, "qwen4_store_kv",
                    {scratch_[1]->gpuAddress(), scratch_[2]->gpuAddress(), b.keys->gpuAddress(),
                     b.values->gpuAddress(), param(kp)},
                    kv_heads * hd);
        // The indexer: its queries in place, then this token's raw key into the open group.
        norm(e, t, scratch_[3], b.iq_norm, scratch_[3], idim, iheads, idim);
        rope(e, t, scratch_[3], iheads, idim, pos);
        const Qwen4StoreRowParams rp{
            .size = u32(idim), .row = u32(position % ratio), .round_bf16 = 1, .pad = 0};
        elementwise(
            e, t, "qwen4_store_row",
            {scratch_[3]->gpuAddress() + iheads * idim * 4, b.open->gpuAddress(), param(rp)}, idim);
        const std::size_t finished = (position + 1) / ratio;
        if ((position + 1) % ratio == 0) {
            const Qwen4GroupKeyParams gp{.dim = u32(idim),
                                         .ratio = u32(ratio),
                                         .rotary_dim = u32(c.rotary_dim),
                                         .group = u32(finished - 1),
                                         .eps = c.rms_norm_eps,
                                         .round_bf16 = 1,
                                         .first_position = u32(position + 1 - ratio),
                                         .pad = 0};
            step(e, t, "qwen4_group_key",
                 {b.open->gpuAddress(), b.ik_norm->gpuAddress(), inv_freq_->gpuAddress(),
                  b.group_keys->gpuAddress(), param(gp)},
                 1, kThreads);
        }
        if (finished > 0) {
            const Qwen4IndexScoreParams ip{
                .groups = u32(finished), .heads = u32(iheads), .dim = u32(idim), .pad = 0};
            step(e, t, "qwen4_index_scores",
                 {scratch_[3]->gpuAddress(), b.group_keys->gpuAddress(), b.scores->gpuAddress(),
                  param(ip)},
                 groups_of(finished, kThreads / 32), kThreads);
        }
        const Qwen4TopkParams tp{.groups = u32(finished),
                                 .pick = u32(c.index_groups()),
                                 .ratio = u32(ratio),
                                 .position = pos};
        step(e, t, "qwen4_topk", {b.scores->gpuAddress(), b.positions->gpuAddress(), param(tp)}, 1,
             MACINFER_QWEN4_TOPK_THREADS);
        // The positions of the picked groups, then the unfinished group's (qwen4_topk).
        const std::size_t attended =
            std::min<std::size_t>(finished, static_cast<std::size_t>(c.index_groups())) * ratio +
            (static_cast<std::size_t>(pos) + 1) % ratio;
        const Qwen4AttentionParams ap{.heads = u32(heads),
                                      .kv_heads = u32(kv_heads),
                                      .head_dim = u32(hd),
                                      .count = u32(attended),
                                      .scale = 1.0f / std::sqrt(static_cast<float>(hd)),
                                      .pad = 0};
        step(e, t, "qwen4_sparse_attention",
             {scratch_[4]->gpuAddress(), b.keys->gpuAddress(), b.values->gpuAddress(),
              b.positions->gpuAddress(), scratch_[5]->gpuAddress(), scratch_[6]->gpuAddress(),
              param(ap)},
             heads, MACINFER_QWEN4_ATTENTION_SIMDGROUPS * 32);
        matvec(e, t, b.o, w.o, scratch_[6], b.attn_out);
    }

    void gpu_token(const qwen4::LayerWeights& w, int layer, LayerBuffers& b, const Residual& attn_r,
                   const Residual& mlp_r, std::span<const std::int32_t> tokens,
                   std::size_t position) {
        if (w.ple) {
            // The n-gram rows come from the CPU, as the runner reads them from the SSD.
            const std::int32_t token = tokens[position];
            const auto rows = qwen4::ngram_rows(*w.ple, config_, b.context, std::span(&token, 1));
            auto ngram = view<float>(b.ngram);
            const std::size_t head_dim = w.ple->table.head_dim;
            for (std::size_t h = 0; h < rows.size(); ++h) {
                w.ple->table.row(rows[h], ngram.subspan(h * head_dim, head_dim));
            }
            b.context.erase(b.context.begin());
            b.context.push_back(token);
        }
        run([&](Encoder* e, Table* t) {
            if (w.ple) {
                ple(e, t, *w.ple, b, position);
            }
            mix(e, t, attn_r);
            if (config_.kind(layer) == LayerKind::DeltaNet) {
                deltanet(e, t, w.deltanet, b, position);
            } else {
                attention(e, t, w.attention, b, position);
            }
            add_block(e, t, b.attn_out);
            mix(e, t, mlp_r);
            matvec(e, t, b.router, w.moe.router, mixed_, scratch_[0]);
            const Qwen4RouterParams rp{.experts = u32(config_.num_experts),
                                       .top_k = u32(config_.experts_per_token),
                                       .normalize = config_.norm_topk_prob ? 1u : 0u,
                                       .pad = 0};
            step(e, t, "qwen4_router",
                 {scratch_[0]->gpuAddress(), b.experts->gpuAddress(), b.weights->gpuAddress(),
                  param(rp)},
                 1, MACINFER_QWEN4_ROUTER_THREADS);
        });
        // The runner reads the router's picks back to fetch the experts.
        const auto picked = view<std::uint32_t>(b.experts);
        gpu_experts_.clear();
        for (int k = 0; k < config_.experts_per_token; ++k) {
            gpu_experts_.push_back(static_cast<std::int32_t>(picked[static_cast<std::size_t>(k)]));
        }
        const auto& m = w.moe;
        run([&](Encoder* e, Table* t) {
            const std::size_t shared = m.shared_gate.rows;
            matvec(e, t, b.shared_gate, m.shared_gate, mixed_, scratch_[1]);
            matvec(e, t, b.shared_up, m.shared_up, mixed_, scratch_[2]);
            const Qwen4SwigluParams sw{.count = u32(shared), .pad = 0};
            elementwise(e, t, "qwen4_swiglu",
                        {scratch_[1]->gpuAddress(), scratch_[2]->gpuAddress(),
                         scratch_[3]->gpuAddress(), param(sw)},
                        shared);
            matvec(e, t, b.shared_down, m.shared_down, scratch_[3], scratch_[4]);
            matvec(e, t, b.shared_expert_gate, m.shared_expert_gate, mixed_, scratch_[5]);
            const Qwen4AccumulateParams first{
                .count = u32(hidden_), .index = 0, .use_gate = 1, .pad = 0};
            elementwise(e, t, "qwen4_accumulate",
                        {scratch_[4]->gpuAddress(), scratch_[5]->gpuAddress(), out_->gpuAddress(),
                         param(first)},
                        hidden_);
            for (std::size_t k = 0; k < gpu_experts_.size(); ++k) {
                const ExpertBuffers& x = b.expert[static_cast<std::size_t>(gpu_experts_[k])];
                const std::size_t inter = x.gate.params.rows;
                matvec8(e, t, x.gate, mixed_, scratch_[1]);
                matvec8(e, t, x.up, mixed_, scratch_[2]);
                const Qwen4SwigluParams s{.count = u32(inter), .pad = 0};
                elementwise(e, t, "qwen4_swiglu",
                            {scratch_[1]->gpuAddress(), scratch_[2]->gpuAddress(),
                             scratch_[3]->gpuAddress(), param(s)},
                            inter);
                matvec8(e, t, x.down, scratch_[3], scratch_[4]);
                const Qwen4AccumulateParams a{
                    .count = u32(hidden_), .index = u32(k), .use_gate = 0, .pad = 0};
                elementwise(e, t, "qwen4_accumulate",
                            {scratch_[4]->gpuAddress(), b.weights->gpuAddress(), out_->gpuAddress(),
                             param(a)},
                            hidden_);
            }
            add_block(e, t, out_);
        });
    }

    test::SmallQwen4 small_;
    qwen4::Qwen4Config config_;
    std::size_t hidden_ = 0;
    std::size_t hc_ = 0;
    MTL::Buffer* streams_ = nullptr;
    MTL::Buffer* normed_ = nullptr;
    MTL::Buffer* low_ = nullptr;
    MTL::Buffer* mixed_ = nullptr;
    MTL::Buffer* inject_ = nullptr;
    MTL::Buffer* out_ = nullptr;
    MTL::Buffer* inv_freq_ = nullptr;
    std::array<MTL::Buffer*, 8> scratch_{};
    std::vector<std::int32_t> gpu_experts_;
    std::array<float, 3> worst_{};
    float largest_ = 0.0f;
};

// Layer 0: Gated DeltaNet. Layer 1: the n-gram layer and Gated DeltaNet. Layers 3 and 7:
// sparse attention, with fewer index groups than the prompt has.
TEST_F(Qwen4LayerGpu, DeltaNetLayer) {
    check_layer(0);
}

TEST_F(Qwen4LayerGpu, NgramLayer) {
    check_layer(1);
}

TEST_F(Qwen4LayerGpu, SparseAttentionLayers) {
    check_layer(3);
    check_layer(7);
}

} // namespace
} // namespace macinfer
