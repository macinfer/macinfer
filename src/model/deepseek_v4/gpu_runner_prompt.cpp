// The prompt passes of the DeepSeek-V4 GPU runner (design doc: Kernels; ADR-053).
//
// A pass of T tokens runs each layer in these command buffers:
//
//   attention  the end of the layer before (the shared expert joins the routed experts' sums,
//              hc_post), then for all T tokens the attention (kernels/v4_prompt.h), the
//              experts' input, the router and the shared expert. The products run on
//              TensorOps (kernels/v4_matmul.h). The attention's own steps run in sub-batches
//              of tokens, so their buffers do not grow with the pass.
//   experts    after the hand-off, one command buffer per chunk of experts: each chunk
//              gathers its tokens' rows into a fixed scratch, runs w1 and w3 per expert, the
//              SwiGLU with the routing weights, the FP8 rounding and w2 per expert, and adds
//              its outputs to each token's running sum (v4_expert_accumulate).
//
// The CPU waits for the attention command buffer, reads the router's choice of every token,
// and groups the tokens by expert (experts/token_groups.hpp). Then it loads the experts in
// chunks: it acquires a chunk, encodes and submits its command buffer behind a gate, starts
// the reads of the next chunk, waits for this chunk's reads and for the chunk before, and
// opens the gate (ADR-051). So the GPU runs one chunk while the SSD reads the next, and the
// empty kernels keep it awake during the reads. A chunk holds at most a third of the cache's
// free slots, so the chunk that runs, the chunk that loads and the guesses fit next to each
// other, and at most the scratch's rows. At the end of the hand-off, the reads of the next
// layer's likely experts start, so they load during the next attention. Before the next
// layer, the CPU waits for the last chunk, because the next attention reads every sum.
//
// The pass's work buffers live in slots that prompt() borrows from the expert cache for the
// pass and gives back after it (ADR-054). So they take no RAM from decode, and a smaller cache
// gets a shorter pass instead of a smaller cache all the time.
//
// The steps match the decode path of gpu_runner.cpp one for one, with one row per token. The
// products add in another order than decode's matvec kernels, so a pass matches token by
// token to float32 rounding, not bit for bit (DeepseekV4Gpu tests).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>

#include "core/quant.hpp"
#include "kernels/params.h"
#include "metal/foundation.hpp"
#include "model/deepseek_v4/gpu_runner.hpp"
#include "model/deepseek_v4/gpu_runner_internal.hpp"

namespace macinfer::deepseek_v4 {
namespace {

using namespace kernels;

constexpr std::size_t kMatmulThreads = std::size_t{32} * MACINFER_MATMUL_SIMDGROUPS;
constexpr std::size_t kTopKThreads = 1024;
// Each pass buffer starts at a multiple of this many bytes of the lent slots.
constexpr std::uint64_t kPassAlign = 256;
// v4_attention_pass takes up to this many heads of a token per threadgroup, two per SIMD
// group, in threadgroups of up to 32 SIMD groups.
constexpr std::uint32_t kPassHeadsPerGroup = 64;
// The tag of an expert chunk's command buffer in the timing log: kExpertTag + layer. The
// attention command buffers carry the layer.
constexpr std::int64_t kExpertTag = 1000;

// The grid of a TensorOps product: one threadgroup per tile of tokens by outputs.
MTL::Size tiles(std::size_t tokens, std::size_t outputs) {
    return {(outputs + MACINFER_MATMUL_TILE_OUTPUTS - 1) / MACINFER_MATMUL_TILE_OUTPUTS,
            (tokens + MACINFER_MATMUL_TILE_TOKENS - 1) / MACINFER_MATMUL_TILE_TOKENS, 1};
}

} // namespace

void GpuRunner::dispatch(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                         std::initializer_list<MTL::GPUAddress> args, MTL::Size groups,
                         std::size_t threads, std::string_view label) {
    auto pipeline = pipelines_->get(kernel);
    metal::dispatch(encoder, table_.get(), pipeline ? *pipeline : nullptr, args, groups, threads);
    stamp(encoder, label.empty() ? kernel : label);
}

void GpuRunner::dispatch_specialized(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                                     std::span<const metal::FunctionConstant> constants,
                                     std::initializer_list<MTL::GPUAddress> args, MTL::Size groups,
                                     std::size_t threads, std::string_view label) {
    auto pipeline = pipelines_->get(kernel, constants);
    metal::dispatch(encoder, table_.get(), pipeline ? *pipeline : nullptr, args, groups, threads);
    stamp(encoder, label.empty() ? kernel : label);
}

void GpuRunner::encode_round(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress x, std::uint32_t rows,
                             std::uint32_t stride, std::uint32_t count, std::uint32_t block,
                             std::uint32_t format) {
    const std::array fc = {metal::FunctionConstant::from_uint(MACINFER_V4_FC_ROUND_BLOCK, block),
                           metal::FunctionConstant::from_uint(MACINFER_V4_FC_ROUND_FORMAT, format)};
    dispatch_specialized(e, "round_trip", fc,
                         {x, param(RoundTripParams{.rows = rows,
                                                   .row_stride = stride,
                                                   .count = count,
                                                   .block = block,
                                                   .format = format,
                                                   .pad0 = 0,
                                                   .pad1 = 0,
                                                   .pad2 = 0})},
                         groups_of(std::size_t{rows} * (count / block), 8));
}

void GpuRunner::encode_half(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress x, MTL::GPUAddress out,
                            std::size_t count) {
    dispatch(e, "to_half",
             {x, out, param(CountParams{.count = u32(static_cast<std::int64_t>(count)), .pad = 0})},
             groups_of(count));
}

void GpuRunner::encode_matmul_fp8(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress codes,
                                  MTL::GPUAddress scales, std::uint32_t rows, std::uint32_t cols,
                                  MTL::GPUAddress x, MTL::GPUAddress low, MTL::GPUAddress y,
                                  std::uint32_t tokens, std::uint32_t x_stride,
                                  std::uint32_t y_stride) {
    const std::array fc = {
        metal::FunctionConstant::from_bool(MACINFER_V4_FC_MATMUL_HAS_LOW, low != 0)};
    dispatch_specialized(e, "matmul_fp8", fc,
                         {x, low != 0 ? low : x, codes, scales, y,
                          param(V4MatmulParams{.tokens = tokens,
                                               .rows = rows,
                                               .cols = cols,
                                               .x_stride = x_stride,
                                               .y_stride = y_stride,
                                               .has_low = low != 0 ? 1U : 0U,
                                               .pad0 = 0,
                                               .pad1 = 0})},
                         tiles(tokens, rows), kMatmulThreads,
                         std::format("matmul_fp8 {}x{}", rows, cols));
}

void GpuRunner::encode_matmul_bf16(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress w,
                                   std::uint32_t rows, MTL::GPUAddress x, MTL::GPUAddress y,
                                   std::uint32_t tokens, std::string_view label) {
    const auto hidden = u32(config_.hidden_size);
    dispatch(e, "matmul_bf16_f32",
             {x, w, y,
              param(V4MatmulParams{.tokens = tokens,
                                   .rows = rows,
                                   .cols = hidden,
                                   .x_stride = hidden,
                                   .y_stride = rows,
                                   .has_low = 0,
                                   .pad0 = 0,
                                   .pad1 = 0})},
             tiles(tokens, rows), kMatmulThreads, label);
}

// The work buffers of a pass of t tokens: one row per token for what lives through a layer,
// one row per token of an attention sub-batch for the attention's own steps, and the experts'
// scratch, which holds at most all the pass's choices. Inputs of the TensorOps products also
// get a half copy. Each buffer starts at a multiple of 256 bytes.
std::uint64_t GpuRunner::layout_pass(std::uint32_t tokens) {
    const DeepseekV4Config& c = config_;
    const std::size_t t = tokens;
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const std::size_t sub = std::min(tokens, pass_sub_tokens_);
    const std::size_t rows = t * k;
    pass_scratch_rows_ = std::min(pass_expert_rows_, u32(static_cast<std::int64_t>(rows)));
    const std::size_t scratch = pass_scratch_rows_;
    const std::int64_t hidden = c.hidden_size;
    const std::int64_t heads = c.num_heads;
    const std::int64_t head_dim = c.head_dim;
    const std::int64_t q_rank = c.q_lora_rank;
    const std::int64_t groups = c.o_groups;
    const std::int64_t o_rank = c.o_lora_rank;
    const std::int64_t hc = c.hc_mult;
    const std::int64_t mix = (2 + hc) * hc;
    const std::int64_t inter = c.moe_intermediate_size;
    const auto stream = static_cast<std::size_t>(hc * hidden);
    const auto max_index_entries = static_cast<std::size_t>(options_.max_context / 4 + 1);
    const auto comp_width =
        static_cast<std::size_t>(2 * std::max<std::int64_t>(head_dim, c.index_head_dim));
    const auto f32 = [](std::int64_t values) { return static_cast<std::size_t>(values) * 4; };
    const auto f16 = [](std::int64_t values) { return static_cast<std::size_t>(values) * 2; };
    const std::vector<std::pair<std::string, std::size_t>> sizes{
        {"pass_streams0", t * stream * 4},
        {"pass_streams1", t * stream * 4},
        {"pass_mid", t * stream * 4},
        {"pass_tokens", t * 4},
        {"pass_mixes", t * f32(mix)},
        {"pass_post_attn", t * f32(hc)},
        {"pass_comb_attn", t * f32(hc * hc)},
        {"pass_post_ffn", t * f32(hc)},
        {"pass_comb_ffn", t * f32(hc * hc)},
        {"pass_y", t * f32(hidden)},
        {"pass_xa", t * f32(hidden)},
        {"pass_xr", t * f32(hidden)},
        {"pass_xr_half", t * f16(hidden)},
        {"pass_qr", t * f32(q_rank)},
        {"pass_qr_half", t * f16(q_rank)},
        {"pass_q", sub * f32(heads * head_dim)}, // q, then the attention's output in place
        {"pass_o_hi", sub * f16(heads * head_dim)},
        {"pass_o_lo", sub * f16(heads * head_dim)},
        {"pass_kv", t * f32(head_dim)},
        // The float32 entries of the chunks that a pass completes, at most t / 4 + 1, before
        // v4_store_bf16 puts them into the bfloat16 entries (ADR-082).
        {"pass_entries", (t / 4 + 1) * f32(std::max<std::int64_t>(head_dim, c.index_head_dim))},
        {"pass_qi", sub * f32(c.index_heads * c.index_head_dim)},
        {"pass_wi", t * f32(c.index_heads)},
        {"pass_scores", sub * max_index_entries * 4},
        {"pass_chosen", sub * f32(c.index_topk)},
        {"pass_comp_kv", t * comp_width * 4},
        {"pass_comp_score", t * comp_width * 4},
        {"pass_low_rank", sub * f32(groups * o_rank)},
        {"pass_low_rank_half", sub * f16(groups * o_rank)},
        {"pass_attn_out", t * f32(hidden)},
        {"pass_xf", t * f32(hidden)},
        {"pass_xfr", t * f32(hidden)},
        {"pass_xfr_half", t * f16(hidden)},
        {"pass_router_logits", t * f32(c.num_experts)},
        {"pass_guess_logits", t * f32(c.num_experts)},
        {"pass_ids", rows * 4},
        {"pass_weights", rows * 4},
        {"pass_shared_gate_up", t * f32(2 * inter)},
        {"pass_shared_h", t * f32(inter)},
        {"pass_shared_h_half", t * f16(inter)},
        {"pass_shared_out", t * f32(hidden)},
        {"pass_expert_tokens", rows * 4},
        {"pass_expert_rows", rows * 4},
        {"pass_row_weights", rows * 4},
        {"pass_expert_x", scratch * f16(hidden)},
        {"pass_gate_up", scratch * f32(2 * inter)},
        {"pass_h", scratch * f32(inter)},
        {"pass_h_half", scratch * f16(inter)},
        {"pass_down", scratch * f32(hidden)},
        {"pass_ffn_out", t * f32(hidden)},
    };
    pass_offsets_.clear();
    std::uint64_t at = 0;
    for (const auto& [name, bytes] : sizes) {
        pass_offsets_[name] = at;
        at += (bytes + kPassAlign - 1) / kPassAlign * kPassAlign;
    }
    return at;
}

std::uint32_t GpuRunner::largest_pass(std::uint32_t tokens) {
    const std::uint64_t slot_size = store_->pool().slot_size();
    const std::uint64_t most = store_->pool().live_slots() / 2;
    const auto fits = [&](std::uint32_t n) {
        return (layout_pass(n) + slot_size - 1) / slot_size <= most;
    };
    // The buffers grow with the tokens, so a binary search finds the largest pass that fits.
    std::uint32_t best = 0;
    for (std::uint32_t lo = u32(kMinPassTokens), hi = tokens; lo <= hi;) {
        const std::uint32_t mid = lo + (hi - lo) / 2;
        if (fits(mid)) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

std::optional<experts::SlotLoan> GpuRunner::borrow_pass_slots(std::uint32_t tokens) {
    const std::uint64_t slot_size = store_->pool().slot_size();
    const std::uint64_t slots = (layout_pass(tokens) + slot_size - 1) / slot_size;
    if (slots > store_->pool().live_slots() / 2) {
        return std::nullopt;
    }
    return store_->lend(static_cast<std::size_t>(slots), queue_->completed_value());
}

MTL::GPUAddress GpuRunner::pass_address(std::string_view name) const {
    return pass_loan_.gpu_address + pass_offsets_.at(std::string(name));
}

template <class T> T* GpuRunner::pass_data(std::string_view name) const {
    return reinterpret_cast<T*>(pass_loan_.data + pass_offsets_.at(std::string(name)));
}

// A pass borrows its buffers from the expert cache (ADR-054): the largest pass whose buffers
// fit into half of the cache's slots, up to prompt_pass_tokens, and at least kMinPassTokens.
// When the store finds no run of free slots that long, the pass halves. Decode then has every
// slot. The slots go back when the GPU is done with the pass.
Status GpuRunner::prompt(std::span<const std::int32_t> tokens, std::span<float> logits) {
    if (tokens.empty()) {
        return fail(ErrorCode::InvalidArgument, "a prompt needs at least one token");
    }
    for (std::size_t first = 0; first < tokens.size();) {
        std::size_t count = std::min<std::size_t>(pass_capacity_, tokens.size() - first);
        count = count >= static_cast<std::size_t>(kMinPassTokens)
                    ? largest_pass(u32(static_cast<std::int64_t>(count)))
                    : 0;
        std::optional<experts::SlotLoan> loan;
        while (count >= static_cast<std::size_t>(kMinPassTokens) && !loan) {
            loan = borrow_pass_slots(u32(static_cast<std::int64_t>(count)));
            if (!loan) {
                count /= 2;
            }
        }
        if (!loan) {
            // Too few tokens left for a pass to pay off, no passes, or a cache too small to
            // lend their buffers: one by one.
            for (; first < tokens.size(); ++first) {
                // The exact router, as in a pass: the bonus is for decode only (ADR-057).
                if (auto ran = run_token(tokens[first], logits, 0.0f); !ran) {
                    return ran;
                }
            }
            break;
        }
        pass_loan_ = *loan;
        pass_profile_.lent_bytes = std::max<std::uint64_t>(
            pass_profile_.lent_bytes, loan->count * store_->pool().slot_size());
        auto ran = run_pass(tokens.subspan(first, count), logits);
        // After an error a command buffer can still run: wait before the slots go back.
        if (!ran) {
            (void)queue_->wait(queue_->last_submitted_value(), std::chrono::seconds(60));
        }
        store_->take_back(*loan);
        pass_loan_ = {};
        if (!ran) {
            return ran;
        }
        first += count;
    }
    return {};
}

Status GpuRunner::run_pass(std::span<const std::int32_t> tokens, std::span<float> logits) {
    const DeepseekV4Config& c = config_;
    const auto t = u32(static_cast<std::int64_t>(tokens.size()));
    if (position_ + t > options_.max_context) {
        return fail(ErrorCode::OutOfMemory, "positions {} to {} are past the context of {}",
                    position_, position_ + t - 1, options_.max_context);
    }
    if (logits.size() != static_cast<std::size_t>(c.vocab_size)) {
        return fail(ErrorCode::InvalidArgument, "{} logits for a vocabulary of {}", logits.size(),
                    c.vocab_size);
    }
    for (const std::int32_t token : tokens) {
        if (token < 0 || token >= c.vocab_size) {
            return fail(ErrorCode::InvalidArgument, "token {} is outside the vocabulary", token);
        }
    }
    const auto pass_start = std::chrono::steady_clock::now();
    // With kernel_times, a pass stamps its attention command buffers only: an expert chunk can
    // hold far more dispatches than a half of the heap.
    stamping_ = false;
    struct Restore {
        bool& flag;
        ~Restore() { flag = true; }
    } restore{stamping_};
    queue_->drain_timings();

    // Each token's embedding row, from the file, into each of its streams.
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    const auto hc = static_cast<std::size_t>(c.hc_mult);
    const std::size_t stream = hc * hidden;
    std::vector<std::uint16_t> row(hidden);
    auto* streams = pass_data<float>("pass_streams0");
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (auto read = fixed_->read(*embed_, static_cast<std::uint64_t>(tokens[i]) * hidden * 2,
                                     std::as_writable_bytes(std::span(row)));
            !read) {
            return forward_error(read);
        }
        for (std::size_t j = 0; j < hc; ++j) {
            for (std::size_t v = 0; v < hidden; ++v) {
                streams[(i * hc + j) * hidden + v] = bf16_to_float(row[v]);
            }
        }
    }
    std::ranges::copy(tokens, pass_data<std::int32_t>("pass_tokens"));
    chunk_opened_.clear();

    if (auto started = prefetch_pass_layer(0, t); !started) {
        return started;
    }
    const MTL::GPUAddress buffers[2] = {pass_address("pass_streams0"),
                                        pass_address("pass_streams1")};
    for (int l = 0; l <= c.num_layers; ++l) {
        // The CPU waited for every command buffer before this one, so nothing reads the
        // parameters any more.
        params_->reset();
        auto list = queue_->begin("deepseek-v4 pass", l);
        if (!list) {
            return forward_error(list);
        }
        MTL4::ComputeCommandEncoder* e = list->compute();
        stamping_ = true;
        stamp_half_ = 0;
        stamp(e, ""); // the start of the command buffer, for kernel_times()
        const MTL::GPUAddress in = buffers[l % 2];
        const double encode_start = metal::host_time_seconds();
        if (l > 0) {
            encode_pass_layer_end(e, in, t);
        }
        if (l < c.num_layers) {
            encode_pass_attention(e, l, in, t);
            encode_pass_ffn(e, l, t);
        } else {
            encode_head(e, in + std::uint64_t{t - 1} * stream * 4);
        }
        pass_profile_.encode_seconds += metal::host_time_seconds() - encode_start;
        stamping_ = false;
        const std::uint64_t value = queue_->submit(*list);
        if (!queue_->wait_polling(value, kSpin, std::chrono::seconds(60))) {
            return fail(ErrorCode::Timeout, "layer {} of a pass: the GPU did not finish in time",
                        l);
        }
        account_kernel_times(0);
        if (l > 0 && options_.keep_layer_streams) {
            const auto* out =
                pass_data<const float>(l % 2 == 0 ? "pass_streams0" : "pass_streams1");
            std::copy_n(out + std::size_t{t - 1} * stream, stream,
                        layer_streams_.begin() +
                            static_cast<std::ptrdiff_t>(static_cast<std::size_t>(l - 1) * stream));
        }
        if (l < c.num_layers) {
            if (auto handed = pass_hand_off(l, t); !handed) {
                return handed;
            }
        }
    }
    const auto* out = static_cast<const float*>(work_.at("logits")->contents());
    std::copy_n(out, logits.size(), logits.begin());
    // The cache policy counts a pass as one token, as the gpt-oss runners do (ADR-016).
    store_->end_token();
    position_ += t;
    // Each command buffer's GPU time, by its tag. The last one's timing can arrive after its
    // wait, so wait for it too.
    for (const metal::GpuTiming& timing :
         queue_->drain_timings_through(queue_->last_submitted_value())) {
        (timing.tag >= kExpertTag ? pass_profile_.experts_gpu_seconds
                                  : pass_profile_.attention_gpu_seconds) += timing.gpu_seconds();
        if (const auto it = std::ranges::find(chunk_opened_, timing.value, &TimedValue::first);
            it != chunk_opened_.end()) {
            pass_profile_.chunk_launch_seconds += timing.gpu_start_s - it->second;
        }
    }
    pass_profile_.passes += 1;
    pass_profile_.tokens += t;
    pass_profile_.wall_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - pass_start).count();
    return {};
}

// The attention of a layer for the pass's tokens at positions position_, position_ + 1, ...,
// from their input streams to pass_mid: the steps of encode_attention() with one row per
// token, in two phases.
//   - All tokens at once: hc_pre, the norms, wq_a and wkv, the window's kv rows, the indexer's
//     weights, and the compressors. The compressors make the entries of every chunk that the
//     pass completes (encode_pass_compressor), so later tokens see the chunks of earlier ones.
//     The pass's kv rows stay in pass_kv.
//   - Then sub-batches of up to kPassSubTokens tokens, whose buffers do not grow with the pass:
//     wq_b, the indexer's query, scores and top-k, the attention, wo_a and wo_b. The attention
//     reads the ring only for positions before the pass and pass_kv after it, so v4_ring_store
//     writes the pass's last rows into the ring only after the last sub-batch. wo_a takes the
//     attention's output as two halves, hi and lo (split_half), because matmul_fp8 needs half
//     inputs and the reference does not round this input to FP8.
void GpuRunner::encode_pass_attention(MTL4::ComputeCommandEncoder* e, int layer,
                                      MTL::GPUAddress streams, std::uint32_t t) {
    const DeepseekV4Config& c = config_;
    const LayerGpu& g = layers_[static_cast<std::size_t>(layer)];
    const auto start = u32(position_);
    const std::uint32_t hidden = u32(c.hidden_size);
    const std::uint32_t heads = u32(c.num_heads);
    const std::uint32_t dim = u32(c.head_dim);
    const std::uint32_t rope = u32(c.rope_head_dim);
    const std::uint32_t nope = dim - rope;
    const std::uint32_t q_rank = u32(c.q_lora_rank);
    const std::uint32_t index_heads = u32(c.index_heads);
    const std::uint32_t index_dim = u32(c.index_head_dim);
    const auto topk = u32(c.index_topk);
    const bool csa = g.kind == AttentionKind::Csa;
    const MTL::GPUAddress freq = g.kind == AttentionKind::Window ? window_freq_ : compressed_freq_;
    // y = x w^T for n tokens, from row `first` of x into row `first` of y.
    const auto fp8 = [&](const LayerGpu::Fp8& w, MTL::GPUAddress x, MTL::GPUAddress y,
                         std::uint32_t n) {
        encode_matmul_fp8(e, w.codes, w.scales, w.rows, w.cols, x, 0, y, n, w.cols, w.rows);
    };
    const auto norm = [&](MTL::GPUAddress x, MTL::GPUAddress weight, MTL::GPUAddress out,
                          std::uint32_t cols, std::uint32_t rows, bool no_weight) {
        dispatch(e, "rms_norm",
                 {x, weight, out,
                  param(RmsNormParams{.cols = cols,
                                      .tokens = rows,
                                      .eps = c.rms_norm_eps,
                                      .no_weight = no_weight ? 1U : 0U})},
                 rows);
    };
    // RoPE on n tokens of `per_token` rows each, the first token at `position`.
    const auto rotate = [&](MTL::GPUAddress x, std::uint32_t n, std::uint32_t per_token,
                            std::uint32_t stride, std::uint32_t offset, std::uint32_t position,
                            bool inverse) {
        dispatch(e, "rope_pairs",
                 {x, freq,
                  param(RopePairsParams{.rows = n * per_token,
                                        .row_stride = stride,
                                        .offset = offset,
                                        .pairs = rope / 2,
                                        .position = position,
                                        .inverse = inverse ? 1U : 0U,
                                        .rows_per_position = per_token,
                                        .position_step = 1})},
                 groups_of(std::size_t{n} * per_token * (rope / 2)));
    };

    // Phase 1: all tokens.
    encode_hc_pre(e, streams, g.hc_attn_fn, g.hc_attn_scale, g.hc_attn_base,
                  pass_address("pass_mixes"), pass_address("pass_y"),
                  pass_address("pass_post_attn"), pass_address("pass_comb_attn"),
                  HcPreParams{.tokens = t,
                              .hc = u32(c.hc_mult),
                              .dim = hidden,
                              .mixes = u32((2 + c.hc_mult) * c.hc_mult),
                              .sinkhorn_iters = u32(c.hc_sinkhorn_iters),
                              .head = 0,
                              .norm_eps = c.rms_norm_eps,
                              .hc_eps = c.hc_eps});
    norm(pass_address("pass_y"), g.attn_norm, pass_address("pass_xa"), hidden, t, false);
    norm(pass_address("pass_y"), g.attn_norm, pass_address("pass_xr"), hidden, t, false);
    metal::barrier(e);
    encode_round(e, pass_address("pass_xr"), t, hidden, hidden, 128, 0);
    metal::barrier(e);
    encode_half(e, pass_address("pass_xr"), pass_address("pass_xr_half"), std::size_t{t} * hidden);
    metal::barrier(e);
    fp8(g.wq_a, pass_address("pass_xr_half"), pass_address("pass_qr"), t);
    fp8(g.wkv, pass_address("pass_xr_half"), pass_address("pass_kv"), t);
    metal::barrier(e);
    norm(pass_address("pass_qr"), g.q_norm, pass_address("pass_qr"), q_rank, t, false);
    norm(pass_address("pass_kv"), g.kv_norm, pass_address("pass_kv"), dim, t, false);
    metal::barrier(e);
    // wq_b and the indexer's wq_b both round qr to FP8 first: once is enough.
    encode_round(e, pass_address("pass_qr"), t, q_rank, q_rank, 128, 0);
    rotate(pass_address("pass_kv"), t, 1, dim, nope, start, false);
    metal::barrier(e);
    encode_half(e, pass_address("pass_qr"), pass_address("pass_qr_half"), std::size_t{t} * q_rank);
    encode_round(e, pass_address("pass_kv"), t, dim, nope, kKvBlock, 0);
    metal::barrier(e);
    // The pass's kv rows take the ring's bfloat16 values (ADR-082): its attention reads them
    // before v4_ring_store copies them, and decode reads the ring.
    dispatch(e, "v4_round_bf16",
             {pass_address("pass_kv"), param(CountParams{.count = t * dim, .pad = 0})},
             groups_of(std::size_t{t} * dim));
    if (csa) {
        encode_matmul_bf16(e, g.weights_proj, index_heads, pass_address("pass_xa"),
                           pass_address("pass_wi"), t, "matmul_bf16_f32 indexer weights");
    }
    metal::barrier(e);
    if (g.kind != AttentionKind::Window) {
        encode_pass_compressor(e, g.compressor, t);
    }
    if (csa) {
        encode_pass_compressor(e, g.index_compressor, t);
    }

    // Phase 2: sub-batches.
    const std::uint32_t o_groups = u32(c.o_groups);
    const std::uint32_t o_rank = u32(c.o_lora_rank);
    const std::uint32_t group_cols = g.wo_a.cols;
    const std::uint32_t scores_stride = u32(options_.max_context / 4 + 1);
    for (std::uint32_t first = 0; first < t; first += pass_sub_tokens_) {
        const std::uint32_t n = std::min(pass_sub_tokens_, t - first);
        const std::uint32_t position = start + first;
        fp8(g.wq_b, pass_address("pass_qr_half") + std::uint64_t{first} * q_rank * 2,
            pass_address("pass_q"), n);
        if (csa) {
            fp8(g.index_wq_b, pass_address("pass_qr_half") + std::uint64_t{first} * q_rank * 2,
                pass_address("pass_qi"), n);
        }
        metal::barrier(e);
        norm(pass_address("pass_q"), pass_address("pass_q"), pass_address("pass_q"), dim, n * heads,
             true);
        metal::barrier(e);
        rotate(pass_address("pass_q"), n, heads, dim, nope, position, false);
        if (csa) {
            rotate(pass_address("pass_qi"), n, index_heads, index_dim, index_dim - rope, position,
                   false);
            metal::barrier(e);
            dispatch(e, "hadamard",
                     {pass_address("pass_qi"),
                      param(HadamardParams{.rows = n * index_heads,
                                           .row_stride = index_dim,
                                           .scale = static_cast<float>(
                                               1.0 / std::sqrt(static_cast<double>(index_dim))),
                                           .pad = 0})},
                     groups_of(std::size_t{n} * index_heads, 8));
            metal::barrier(e);
            encode_round(e, pass_address("pass_qi"), n * index_heads, index_dim, index_dim, 32, 1);
            metal::barrier(e);
            const std::uint32_t visible = (position + n) / 4; // the sub-batch's last token's
            if (visible > 0) {
                const IndexerPassParams p{.heads = index_heads,
                                          .dim = index_dim,
                                          .stride = scores_stride,
                                          .weight_scale = static_cast<float>(
                                              1.0 / std::sqrt(static_cast<double>(index_dim)) /
                                              std::sqrt(static_cast<double>(index_heads))),
                                          .start = position,
                                          .tokens = n,
                                          .ratio = 4,
                                          .k = topk};
                dispatch(e, "indexer_pass_scores",
                         {pass_address("pass_qi"), g.index_compressor.entries,
                          pass_address("pass_wi") + std::uint64_t{first} * index_heads * 4,
                          pass_address("pass_scores"), param(p)},
                         MTL::Size{(visible + 7) / 8, n, 1}, kThreads);
                metal::barrier(e);
                dispatch(e, "top_k_pass",
                         {pass_address("pass_scores"), pass_address("pass_chosen"), param(p)},
                         MTL::Size{n, 1, 1}, kTopKThreads);
            }
        }
        metal::barrier(e);
        // The attention writes each token's output over its q, which only its own
        // threadgroup reads.
        const std::uint32_t ratio = g.kind == AttentionKind::Window ? 0U : g.compressor.ratio;
        const std::array attn_fc = {
            metal::FunctionConstant::from_uint(MACINFER_V4_FC_ATTN_HEADS, heads),
            metal::FunctionConstant::from_uint(MACINFER_V4_FC_HEAD_DIM, dim),
            metal::FunctionConstant::from_uint(MACINFER_V4_FC_WINDOW, u32(c.sliding_window)),
            metal::FunctionConstant::from_uint(MACINFER_V4_FC_INDEX_TOPK, topk),
            metal::FunctionConstant::from_uint(MACINFER_V4_FC_COMPRESS_RATIO, ratio),
            metal::FunctionConstant::from_bool(MACINFER_V4_FC_USE_CHOSEN, csa)};
        dispatch_specialized(
            e, "v4_attention_pass", attn_fc,
            {pass_address("pass_q"), g.ring, pass_address("pass_kv"),
             g.compressor.entries != 0 ? g.compressor.entries : g.ring, pass_address("pass_chosen"),
             g.sink, pass_address("pass_q"),
             param(V4AttentionPassParams{.heads = heads,
                                         .dim = dim,
                                         .window = u32(c.sliding_window),
                                         .start = start,
                                         .tokens = n,
                                         .ratio = ratio,
                                         .use_chosen = csa ? 1U : 0U,
                                         .topk = topk,
                                         .softmax_scale = 1.0f / std::sqrt(static_cast<float>(dim)),
                                         .first = first,
                                         .pad0 = 0,
                                         .pad1 = 0})},
            MTL::Size{(heads + kPassHeadsPerGroup - 1) / kPassHeadsPerGroup, n, 1},
            std::size_t{32} * std::min(heads, kPassHeadsPerGroup / 2));
        metal::barrier(e);
        rotate(pass_address("pass_q"), n, heads, dim, nope, position, true);
        metal::barrier(e);
        const std::size_t o_values = std::size_t{n} * heads * dim;
        dispatch(e, "split_half",
                 {pass_address("pass_q"), pass_address("pass_o_hi"), pass_address("pass_o_lo"),
                  param(CountParams{.count = u32(static_cast<std::int64_t>(o_values)), .pad = 0})},
                 groups_of(o_values));
        metal::barrier(e);
        // The grouped wo_a: group gi reads its heads' columns of the output and writes its rows
        // of low_rank. Its rows of wo_a start at a scale tile, so its scales are a slice too.
        for (std::uint32_t gi = 0; gi < o_groups; ++gi) {
            encode_matmul_fp8(
                e, g.wo_a.codes + std::uint64_t{gi} * o_rank * group_cols,
                g.wo_a.scales + std::uint64_t{gi} * (o_rank / 128) * (group_cols / 128), o_rank,
                group_cols, pass_address("pass_o_hi") + std::uint64_t{gi} * group_cols * 2,
                pass_address("pass_o_lo") + std::uint64_t{gi} * group_cols * 2,
                pass_address("pass_low_rank") + std::uint64_t{gi} * o_rank * 4, n, heads * dim,
                g.wo_a.rows);
        }
        metal::barrier(e);
        encode_round(e, pass_address("pass_low_rank"), n, g.wo_a.rows, g.wo_a.rows, 128, 0);
        metal::barrier(e);
        encode_half(e, pass_address("pass_low_rank"), pass_address("pass_low_rank_half"),
                    std::size_t{n} * g.wo_a.rows);
        metal::barrier(e);
        fp8(g.wo_b, pass_address("pass_low_rank_half"),
            pass_address("pass_attn_out") + std::uint64_t{first} * hidden * 4, n);
        metal::barrier(e);
    }
    const std::uint32_t window = u32(c.sliding_window);
    const std::array ring_fc = {metal::FunctionConstant::from_uint(MACINFER_V4_FC_HEAD_DIM, dim),
                                metal::FunctionConstant::from_uint(MACINFER_V4_FC_WINDOW, window)};
    dispatch_specialized(
        e, "v4_ring_store", ring_fc,
        {pass_address("pass_kv"), g.ring,
         param(V4RingStoreParams{.dim = dim, .window = window, .start = start, .tokens = t})},
        groups_of(std::size_t{std::min(t, window)} * dim));
    dispatch(e, "hc_post",
             {pass_address("pass_attn_out"), streams, pass_address("pass_post_attn"),
              pass_address("pass_comb_attn"), pass_address("pass_mid"),
              param(HcPostParams{.tokens = t, .hc = u32(c.hc_mult), .dim = hidden, .pad = 0})},
             groups_of(std::size_t{t} * u32(c.hc_mult) * hidden));
    metal::barrier(e);
}

// A compressor in a pass: the candidates and scores of every token (BF16 products on float
// inputs, as in decode), the entries of the chunks that the pass completes, the state for
// the tokens after the pass, and the RMS norm, RoPE and round trips of the new entries.
void GpuRunner::encode_pass_compressor(MTL4::ComputeCommandEncoder* e, const CompressorGpu& comp,
                                       std::uint32_t t) {
    const DeepseekV4Config& c = config_;
    const auto start = u32(position_);
    const std::uint32_t first = start / comp.ratio;
    const std::uint32_t chunks = (start + t) / comp.ratio - first;
    const std::uint32_t rope = u32(c.rope_head_dim);
    const std::string label = std::format("matmul_bf16_f32 compressor {}", comp.width);
    encode_matmul_bf16(e, comp.wkv, comp.width, pass_address("pass_xa"),
                       pass_address("pass_comp_kv"), t, label);
    encode_matmul_bf16(e, comp.wgate, comp.width, pass_address("pass_xa"),
                       pass_address("pass_comp_score"), t, label);
    metal::barrier(e);
    const MTL::GPUAddress p = param(CompressorPassParams{.dim = comp.dim,
                                                         .width = comp.width,
                                                         .rows = comp.rows,
                                                         .ratio = comp.ratio,
                                                         .overlap = comp.ratio == 4 ? 1U : 0U,
                                                         .start = start,
                                                         .tokens = t,
                                                         .first_chunk = first,
                                                         .chunks = chunks,
                                                         .pad0 = 0,
                                                         .pad1 = 0,
                                                         .pad2 = 0});
    if (chunks > 0) {
        dispatch(e, "compressor_pass_emit",
                 {pass_address("pass_comp_kv"), pass_address("pass_comp_score"), comp.ape,
                  comp.state_kv, comp.state_score, pass_address("pass_entries"), p},
                 groups_of(std::size_t{chunks} * comp.dim));
        metal::barrier(e);
    }
    dispatch(e, "compressor_pass_state",
             {pass_address("pass_comp_kv"), pass_address("pass_comp_score"), comp.ape,
              comp.state_kv, comp.state_score, p},
             groups_of(std::size_t{comp.ratio} * comp.width));
    if (chunks > 0) {
        const MTL::GPUAddress entry = pass_address("pass_entries");
        dispatch(e, "rms_norm",
                 {entry, comp.norm, entry,
                  param(RmsNormParams{
                      .cols = comp.dim, .tokens = chunks, .eps = c.rms_norm_eps, .no_weight = 0})},
                 chunks);
        metal::barrier(e);
        dispatch(e, "rope_pairs",
                 {entry, compressed_freq_,
                  param(RopePairsParams{.rows = chunks,
                                        .row_stride = comp.dim,
                                        .offset = comp.dim - rope,
                                        .pairs = rope / 2,
                                        .position = first * comp.ratio,
                                        .inverse = 0,
                                        .rows_per_position = 1,
                                        .position_step = comp.ratio})},
                 groups_of(std::size_t{chunks} * (rope / 2)));
        metal::barrier(e);
        if (comp.rotate) {
            dispatch(
                e, "hadamard",
                {entry, param(HadamardParams{.rows = chunks,
                                             .row_stride = comp.dim,
                                             .scale = static_cast<float>(
                                                 1.0 / std::sqrt(static_cast<double>(comp.dim))),
                                             .pad = 0})},
                groups_of(chunks, 8));
            metal::barrier(e);
        }
        encode_round(e, entry, chunks, comp.dim, comp.rotate ? comp.dim : comp.dim - rope,
                     comp.rotate ? 32U : kKvBlock, comp.rotate ? 1U : 0U);
        metal::barrier(e);
        dispatch(e, "v4_store_bf16",
                 {entry, comp.entries + std::uint64_t{first} * comp.dim * kCacheValueBytes,
                  param(CountParams{.count = chunks * comp.dim, .pad = 0})},
                 groups_of(std::size_t{chunks} * comp.dim));
    }
    metal::barrier(e);
}

// The experts' input (hc_pre of the ffn mix, ffn_norm), the router and the shared expert for
// the pass's tokens, as encode_ffn_input() and encode_router_and_shared() for one token.
void GpuRunner::encode_pass_ffn(MTL4::ComputeCommandEncoder* e, int layer, std::uint32_t t) {
    const DeepseekV4Config& c = config_;
    const LayerGpu& g = layers_[static_cast<std::size_t>(layer)];
    const std::uint32_t hidden = u32(c.hidden_size);
    const std::uint32_t inter = u32(c.moe_intermediate_size);
    encode_hc_pre(e, pass_address("pass_mid"), g.hc_ffn_fn, g.hc_ffn_scale, g.hc_ffn_base,
                  pass_address("pass_mixes"), pass_address("pass_y"), pass_address("pass_post_ffn"),
                  pass_address("pass_comb_ffn"),
                  HcPreParams{.tokens = t,
                              .hc = u32(c.hc_mult),
                              .dim = hidden,
                              .mixes = u32((2 + c.hc_mult) * c.hc_mult),
                              .sinkhorn_iters = u32(c.hc_sinkhorn_iters),
                              .head = 0,
                              .norm_eps = c.rms_norm_eps,
                              .hc_eps = c.hc_eps});
    const MTL::GPUAddress norm =
        param(RmsNormParams{.cols = hidden, .tokens = t, .eps = c.rms_norm_eps, .no_weight = 0});
    dispatch(e, "rms_norm", {pass_address("pass_y"), g.ffn_norm, pass_address("pass_xf"), norm}, t);
    dispatch(e, "rms_norm", {pass_address("pass_y"), g.ffn_norm, pass_address("pass_xfr"), norm},
             t);
    metal::barrier(e);
    encode_round(e, pass_address("pass_xfr"), t, hidden, hidden, 128, 0);
    encode_matmul_bf16(e, g.gate, u32(c.num_experts), pass_address("pass_xf"),
                       pass_address("pass_router_logits"), t, "matmul_bf16_f32 router");
    // The guesses for the next scored layer: its router on this layer's input.
    if (prefetcher_ && layer + 1 < c.num_layers && !c.hash_routed(layer + 1)) {
        encode_matmul_bf16(e, layers_[static_cast<std::size_t>(layer) + 1].gate, u32(c.num_experts),
                           pass_address("pass_xf"), pass_address("pass_guess_logits"), t,
                           "matmul_bf16_f32 router guess");
    }
    metal::barrier(e);
    encode_half(e, pass_address("pass_xfr"), pass_address("pass_xfr_half"),
                std::size_t{t} * hidden);
    const auto score = c.score_function == ScoreFunction::Softmax   ? 0U
                       : c.score_function == ScoreFunction::Sigmoid ? 1U
                                                                    : 2U;
    const std::array route_fc = {
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_NUM_EXPERTS, u32(c.num_experts)),
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_EXPERTS_K, u32(c.experts_per_token)),
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_SCORE_FN, score),
        metal::FunctionConstant::from_bool(MACINFER_V4_FC_ROUTE_HASH, g.hash),
        metal::FunctionConstant::from_bool(MACINFER_V4_FC_ROUTE_HAS_BIAS, !g.hash),
        metal::FunctionConstant::from_bool(MACINFER_V4_FC_ROUTE_HAS_BONUS, false)};
    dispatch_specialized(e, "v4_route", route_fc,
                         {pass_address("pass_router_logits"),
                          g.hash ? pass_address("pass_router_logits") : g.gate_bias,
                          g.hash ? g.tid2eid : pass_address("pass_router_logits"),
                          pass_address("pass_tokens"), pass_address("pass_ids"),
                          pass_address("pass_weights"),
                          param(V4RouteParams{.tokens = t,
                                              .experts = u32(c.num_experts),
                                              .k = u32(c.experts_per_token),
                                              .score_function = score,
                                              .hash = g.hash ? 1U : 0U,
                                              .has_bias = g.hash ? 0U : 1U,
                                              .route_scale = c.routed_scaling_factor,
                                              .has_bonus = 0}),
                          pass_address("pass_router_logits")},
                         t, kThreads);
    metal::barrier(e);
    // The shared expert: w1 and w3 into [gate][up] rows, the SwiGLU, the FP8 rounding, w2.
    const auto fp8 = [&](const LayerGpu::Fp8& w, MTL::GPUAddress x, MTL::GPUAddress y,
                         std::uint32_t y_stride) {
        encode_matmul_fp8(e, w.codes, w.scales, w.rows, w.cols, x, 0, y, t, w.cols, y_stride);
    };
    fp8(g.shared_w1, pass_address("pass_xfr_half"), pass_address("pass_shared_gate_up"), 2 * inter);
    fp8(g.shared_w3, pass_address("pass_xfr_half"),
        pass_address("pass_shared_gate_up") + std::uint64_t{inter} * 4, 2 * inter);
    metal::barrier(e);
    const std::array shared_swiglu_fc = {
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_INTER, inter),
        metal::FunctionConstant::from_bool(MACINFER_V4_FC_SWIGLU_HAS_WEIGHTS, false)};
    dispatch_specialized(
        e, "v4_swiglu", shared_swiglu_fc,
        {pass_address("pass_shared_gate_up"), pass_address("pass_weights"),
         pass_address("pass_shared_h"),
         param(
             V4SwigluParams{.rows = t, .inter = inter, .has_weights = 0, .limit = c.swiglu_limit})},
        groups_of(std::size_t{t} * inter));
    metal::barrier(e);
    encode_round(e, pass_address("pass_shared_h"), t, inter, inter, 128, 0);
    metal::barrier(e);
    encode_half(e, pass_address("pass_shared_h"), pass_address("pass_shared_h_half"),
                std::size_t{t} * inter);
    metal::barrier(e);
    fp8(g.shared_w2, pass_address("pass_shared_h_half"), pass_address("pass_shared_out"), hidden);
}

// The end of a layer for the pass's tokens: the shared expert's output joins the routed
// experts' sums, which the chunks added up in pass_ffn_out (v4_expert_accumulate), then
// hc_post into `out`, the next layer's input.
void GpuRunner::encode_pass_layer_end(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress out,
                                      std::uint32_t t) {
    const DeepseekV4Config& c = config_;
    const std::uint32_t hidden = u32(c.hidden_size);
    const std::size_t values = std::size_t{t} * hidden;
    dispatch(e, "add",
             {pass_address("pass_ffn_out"), pass_address("pass_shared_out"),
              param(CountParams{.count = u32(static_cast<std::int64_t>(values)), .pad = 0})},
             groups_of(values));
    metal::barrier(e);
    dispatch(e, "hc_post",
             {pass_address("pass_ffn_out"), pass_address("pass_mid"), pass_address("pass_post_ffn"),
              pass_address("pass_comb_ffn"), out,
              param(HcPostParams{.tokens = t, .hc = u32(c.hc_mult), .dim = hidden, .pad = 0})},
             groups_of(std::size_t{t} * u32(c.hc_mult) * hidden));
    metal::barrier(e);
}

Status GpuRunner::pass_hand_off(int layer, std::uint32_t t) {
    const DeepseekV4Config& c = config_;
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const std::size_t choices = std::size_t{t} * k;
    const auto* ids = pass_data<const std::int32_t>("pass_ids");
    const auto* weights = pass_data<const float>("pass_weights");
    auto grouped = experts::group_tokens(std::span(ids, choices), k, c.num_experts);
    if (!grouped) {
        return forward_error(grouped, std::format("layer {} experts", layer));
    }
    pass_groups_ = std::move(*grouped);
    std::ranges::copy(pass_groups_.tokens, pass_data<std::uint32_t>("pass_expert_tokens"));
    std::ranges::copy(pass_groups_.rows, pass_data<std::uint32_t>("pass_expert_rows"));
    // The SwiGLU of grouped row j weighs it with the routing weight of the choice behind it.
    auto* row_weights = pass_data<float>("pass_row_weights");
    for (std::size_t choice = 0; choice < choices; ++choice) {
        row_weights[pass_groups_.rows[choice]] = weights[choice];
    }

    const auto& groups = pass_groups_.groups;
    const std::size_t free_slots = store_->pool().live_slots() - pass_loan_.count - k;
    const std::size_t per_chunk = std::max<std::size_t>(1, free_slots / 3);
    // A chunk ends after per_chunk groups, or before its rows outgrow the experts' scratch. One
    // group holds at most one row per token, and the scratch holds a pass's tokens.
    const auto chunk_end = [&](std::size_t first) {
        std::size_t end = first + 1;
        while (end < groups.size() && end - first < per_chunk &&
               groups[end].first + groups[end].count - groups[first].first <= pass_scratch_rows_) {
            ++end;
        }
        return end;
    };
    std::vector<int> wanted;
    std::vector<int> next;
    std::vector<MTL::GPUAddress> slots;
    std::uint64_t last = 0; // the command buffer of the last chunk
    for (std::size_t first = 0, end = 0; first < groups.size(); first = end) {
        end = chunk_end(first);
        wanted.clear();
        for (std::size_t g = first; g < end; ++g) {
            wanted.push_back(groups[g].expert);
        }
        // The chunk's command buffer reads the slots, and it gets the next timeline value.
        // The layer's other guesses are for the later chunks: keep them.
        auto acquisition = store_->begin_acquire(layer, wanted, queue_->last_submitted_value() + 1,
                                                 queue_->completed_value(), nullptr, false);
        if (!acquisition) {
            return forward_error(acquisition, std::format("layer {} experts", layer));
        }
        // begin_acquire() picked every slot, so the chunk can be encoded now and wait at a
        // gate until its reads end (ADR-051): the GPU then starts it without the delay of a
        // new commit, and the empty kernels can keep the GPU awake while the reads run.
        slots.clear();
        for (const int slot : acquisition->slots) {
            slots.push_back(store_->pool().gpu_address(slot));
        }
        const double encode_start = metal::host_time_seconds();
        auto list = queue_->begin("deepseek-v4 pass experts", kExpertTag + layer);
        if (!list) {
            return forward_error(list);
        }
        const std::uint64_t gate = ++gate_value_;
        auto encoded = encode_pass_experts(list->compute(), layer, first, end, slots);
        const std::uint64_t value = queue_->submit_gated(*list, gate_.get(), gate);
        pass_profile_.encode_seconds += metal::host_time_seconds() - encode_start;
        // From here on the gate must open on every path, or the queue never runs again. On an
        // error, the CPU also waits for the chunk, so that nothing runs when the next pass
        // resets the parameters.
        const auto fail_open = [&](std::unexpected<Error> error) -> Status {
            gate_->setSignaledValue(gate);
            (void)queue_->wait(value, std::chrono::seconds(60));
            return error;
        };
        if (!encoded) {
            return fail_open(forward_error(encoded));
        }
        // The next chunk's reads queue behind this chunk's.
        next.clear();
        for (std::size_t g = end; g < (end < groups.size() ? chunk_end(end) : end); ++g) {
            next.push_back(groups[g].expert);
        }
        if (!next.empty()) {
            store_->prefetch(layer, next, queue_->completed_value());
        }
        while (!acquisition->done()) {
            if (awake_queue_) {
                ping_gpu();
            }
            double waited = 0;
            if (auto ready = store_->wait_any(*acquisition, &waited); !ready) {
                return fail_open(forward_error(ready, std::format("layer {} experts", layer)));
            }
            pass_profile_.expert_wait_seconds += waited;
        }
        // The chunk before this one shares the scratch and adds into the same sums first.
        const double wait_start = metal::host_time_seconds();
        if (last != 0 && !queue_->wait_polling(last, kSpin, std::chrono::seconds(60))) {
            return fail_open(
                fail(ErrorCode::Timeout, "layer {}: an expert chunk did not finish", layer));
        }
        pass_profile_.chunk_wait_seconds += metal::host_time_seconds() - wait_start;
        gate_->setSignaledValue(gate);
        chunk_opened_.emplace_back(value, metal::host_time_seconds());
        last = value;
    }
    // The next layer's likely experts load while the GPU runs this layer's last chunk and the
    // next layer's attention.
    if (layer + 1 < c.num_layers) {
        const double guess_start = metal::host_time_seconds();
        if (auto started = prefetch_pass_layer(layer + 1, t); !started) {
            if (last != 0) {
                (void)queue_->wait(last, std::chrono::seconds(60));
            }
            return started;
        }
        pass_profile_.guess_seconds += metal::host_time_seconds() - guess_start;
    }
    const double wait_start = metal::host_time_seconds();
    if (last != 0 && !queue_->wait_polling(last, kSpin, std::chrono::seconds(60))) {
        return fail(ErrorCode::Timeout, "layer {}: the last expert chunk did not finish", layer);
    }
    pass_profile_.chunk_wait_seconds += metal::host_time_seconds() - wait_start;
    return {};
}

Status GpuRunner::prefetch_pass_layer(int layer, std::uint32_t t) {
    const DeepseekV4Config& c = config_;
    if (!prefetcher_) {
        return {};
    }
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    std::vector<bool> likely(static_cast<std::size_t>(c.num_experts), false);
    if (c.hash_routed(layer)) {
        // A hash layer's experts are rows of tid2eid, one per token id.
        const auto* tokens = pass_data<const std::int32_t>("pass_tokens");
        const TensorInfo& table = *tid2eid_[static_cast<std::size_t>(layer)];
        std::vector<std::int64_t> row(k);
        for (std::uint32_t i = 0; i < t; ++i) {
            if (auto read = fixed_->read(table, static_cast<std::uint64_t>(tokens[i]) * k * 8,
                                         std::as_writable_bytes(std::span(row)));
                !read) {
                return forward_error(read);
            }
            for (const std::int64_t e : row) {
                if (e >= 0 && e < c.num_experts) {
                    likely[static_cast<std::size_t>(e)] = true;
                }
            }
        }
    } else if (layer > 0) {
        // Each token's best guesses, ranked as the router ranks them.
        const auto* logits = pass_data<const float>("pass_guess_logits");
        const auto count = static_cast<std::size_t>(c.num_experts);
        for (std::uint32_t i = 0; i < t; ++i) {
            rank_scores(c.score_function, std::span(logits + std::size_t{i} * count, count),
                        gate_bias_[static_cast<std::size_t>(layer)], guess_scores_);
            for (const int e : experts::top_k(guess_scores_, static_cast<int>(k))) {
                likely[static_cast<std::size_t>(e)] = true;
            }
        }
    }
    // In order of expert id, the order of the hand-off's chunks.
    std::vector<int> ids;
    for (std::size_t e = 0; e < likely.size(); ++e) {
        if (likely[e]) {
            ids.push_back(static_cast<int>(e));
        }
    }
    if (!ids.empty()) {
        store_->prefetch(layer, ids, queue_->completed_value());
    }
    return {};
}

// The routed experts of groups [first, end) of the pass's hand-off. Their rows lie next to
// each other, because the groups are in order of expert id: gather them as half into the
// experts' scratch, run w1 and w3 per expert into [gate][up] rows, the SwiGLU with each row's
// routing weight, the FP8 rounding, and w2 per expert. Then each token adds this chunk's
// outputs to its running sum in pass_ffn_out (v4_expert_accumulate). The scratch holds the
// chunk's rows from its first row on, at most kPassExpertRows.
Status GpuRunner::encode_pass_experts(MTL4::ComputeCommandEncoder* e, int layer, std::size_t first,
                                      std::size_t end, std::span<const MTL::GPUAddress> slots) {
    const DeepseekV4Config& c = config_;
    const auto& groups = pass_groups_.groups;
    const std::uint32_t hidden = u32(c.hidden_size);
    const std::uint32_t inter = u32(c.moe_intermediate_size);
    const auto& index = store_->index().layers[static_cast<std::size_t>(layer)];
    const auto* w1 = index.find_part("w1.weight");
    const auto* w1s = index.find_part("w1.scale");
    const auto* w3 = index.find_part("w3.weight");
    const auto* w3s = index.find_part("w3.scale");
    const auto* w2 = index.find_part("w2.weight");
    const auto* w2s = index.find_part("w2.scale");
    if (!w1 || !w1s || !w3 || !w3s || !w2 || !w2s) {
        return fail(ErrorCode::NotFound, "layer {}: an expert part is missing", layer);
    }
    const std::uint64_t row0 = groups[first].first;
    const std::uint64_t rows = groups[end - 1].first + groups[end - 1].count - row0;
    const auto product = [&](MTL::GPUAddress x, MTL::GPUAddress blocks, MTL::GPUAddress scales,
                             MTL::GPUAddress y, std::uint32_t count, std::uint32_t out_rows,
                             std::uint32_t cols, std::uint32_t y_stride, std::string_view label) {
        dispatch(e, "v4_matmul_mxfp4",
                 {x, blocks, scales, y,
                  param(V4MatmulParams{.tokens = count,
                                       .rows = out_rows,
                                       .cols = cols,
                                       .x_stride = cols,
                                       .y_stride = y_stride,
                                       .has_low = 0,
                                       .pad0 = 0,
                                       .pad1 = 0})},
                 tiles(count, out_rows), kMatmulThreads, label);
    };
    dispatch(e, "gather_half",
             {pass_address("pass_xfr"), pass_address("pass_expert_tokens") + row0 * 4,
              pass_address("pass_expert_x"),
              param(GatherParams{.rows = u32(static_cast<std::int64_t>(rows)), .cols = hidden})},
             groups_of(rows * hidden));
    metal::barrier(e);
    // The groups write separate rows, so their dispatches need no barrier between them.
    for (std::size_t g = first; g < end; ++g) {
        const MTL::GPUAddress slot = slots[g - first];
        const std::uint64_t row = groups[g].first;
        const MTL::GPUAddress x = pass_address("pass_expert_x") + (row - row0) * hidden * 2;
        const MTL::GPUAddress y = pass_address("pass_gate_up") + (row - row0) * 2 * inter * 4;
        product(x, slot + w1->offset, slot + w1s->offset, y, groups[g].count, inter, hidden,
                2 * inter, "v4_matmul_mxfp4 experts w1 w3");
        product(x, slot + w3->offset, slot + w3s->offset, y + std::uint64_t{inter} * 4,
                groups[g].count, inter, hidden, 2 * inter, "v4_matmul_mxfp4 experts w1 w3");
    }
    metal::barrier(e);
    dispatch(e, "v4_swiglu",
             {pass_address("pass_gate_up"), pass_address("pass_row_weights") + row0 * 4,
              pass_address("pass_h"),
              param(V4SwigluParams{.rows = u32(static_cast<std::int64_t>(rows)),
                                   .inter = inter,
                                   .has_weights = 1,
                                   .limit = c.swiglu_limit})},
             groups_of(rows * inter));
    metal::barrier(e);
    encode_round(e, pass_address("pass_h"), u32(static_cast<std::int64_t>(rows)), inter, inter, 128,
                 0);
    metal::barrier(e);
    encode_half(e, pass_address("pass_h"), pass_address("pass_h_half"), rows * inter);
    metal::barrier(e);
    for (std::size_t g = first; g < end; ++g) {
        const MTL::GPUAddress slot = slots[g - first];
        const std::uint64_t row = groups[g].first;
        product(pass_address("pass_h_half") + (row - row0) * inter * 2, slot + w2->offset,
                slot + w2s->offset, pass_address("pass_down") + (row - row0) * hidden * 4,
                groups[g].count, hidden, inter, hidden, "v4_matmul_mxfp4 experts w2");
    }
    metal::barrier(e);
    // Each token's running sum of its routed experts: this chunk adds its rows.
    const auto k = u32(c.experts_per_token);
    const auto tokens = u32(static_cast<std::int64_t>(pass_groups_.rows.size() / k));
    dispatch(e, "v4_expert_accumulate",
             {pass_address("pass_ids"), pass_address("pass_expert_rows"), pass_address("pass_down"),
              pass_address("pass_ffn_out"),
              param(V4ExpertAccumulateParams{.k = k,
                                             .hidden = hidden,
                                             .tokens = tokens,
                                             .first = u32(static_cast<std::int64_t>(row0)),
                                             .rows = u32(static_cast<std::int64_t>(rows)),
                                             .pad0 = 0,
                                             .pad1 = 0,
                                             .pad2 = 0})},
             groups_of(std::size_t{tokens} * hidden));
    return {};
}

} // namespace macinfer::deepseek_v4
