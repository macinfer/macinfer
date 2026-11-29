// The prompt passes of the Inkling-2-Mini GPU runner (design doc: Kernels, milestone 10,
// ADR-074). A pass reads many tokens of a prompt at once. So the GPU reads each weight once
// for all of them, and each expert that any token picks comes from the SSD once.
//
// A pass of T tokens runs each of the 48 layer runs as these command buffers:
//
//   attention  First the end of the run before: the convolution of its experts' sum and
//              the new running sum. Then the first half of a run for all T tokens, as
//              encode_attention() of decode: the block mixes and message gates, the
//              projections, convolutions and length limits, the attention
//              (kernels/inkling2_prompt.h), and the output projection. Then the block
//              residuals, the experts' input, the router and the guess of the next run. The
//              products run on TensorOps (kernels/inkling2_matmul.h).
//   experts    After the hand-off, one command buffer per chunk of experts. Each chunk
//              gathers its tokens' rows as half, and runs w13, the softcapped SwiGLU and w2
//              per expert. It adds the outputs times their routing weights into each token's
//              sum (inkling2_expert_accumulate).
//
// The hand-off is that of the DeepSeek-V4 passes (ADR-053): the CPU groups the tokens by
// expert (experts/token_groups.hpp) and loads the experts in chunks of at most a third of the
// cache's free slots. Each chunk's command buffer waits at a gate while the SSD reads its
// experts, and runs while the SSD reads the next chunk. At the end of the hand-off, the reads
// of the next run's likely experts start: the best guesses of every token.
//
// Each buffer of decode gets a row per token here. The block sums keep all tokens of a block
// next to each other: block s of token t is the row (s * T + t). The pass's buffers live in
// slots that prompt() borrows from the expert cache for the pass, as in ADR-054 for
// DeepSeek-V4. So decode keeps its whole cache.
//
// The memory watch (ADR-072) sees each layer run of a pass as one token: its wall time and
// the launch waits of its command buffers. At the end of a run's hand-off no command buffer
// runs. So if RAM is short, a block of the cache can go back to macOS there, in the middle
// of a long prompt (ADR-078). The block of the pass's loan stays.
//
// The products and the attention add in another order than decode, and the large products
// take half inputs. So a pass matches token by token to rounding, not bit for bit
// (Inkling2Gpu tests).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>

#include "core/quant.hpp"
#include "metal/foundation.hpp"
#include "model/inkling2/gpu_runner.hpp"
#include "model/inkling2/gpu_runner_internal.hpp"
#include "model/inkling2/ops.hpp"

namespace macinfer::inkling2 {
namespace {

using namespace kernels;

constexpr std::size_t kMatmulThreads = std::size_t{32} * MACINFER_INKLING2_MATMUL_SIMDGROUPS;
// Each buffer of a pass starts at a multiple of this many bytes of the lent slots.
constexpr std::uint64_t kPromptAlign = 256;
// The tag of an expert chunk's command buffer in the timing log: kExpertTag + run. The
// attention command buffers carry the run.
constexpr std::int64_t kExpertTag = 1000;

// The grid of a TensorOps product: one threadgroup per tile of tokens by outputs.
MTL::Size tiles(std::size_t tokens, std::size_t outputs) {
    return {(outputs + MACINFER_INKLING2_MATMUL_TILE_OUTPUTS - 1) /
                MACINFER_INKLING2_MATMUL_TILE_OUTPUTS,
            (tokens + MACINFER_INKLING2_MATMUL_TILE_TOKENS - 1) /
                MACINFER_INKLING2_MATMUL_TILE_TOKENS,
            1};
}

} // namespace

void GpuRunner::count_prompt_sources() {
    const Inkling2Config& c = config_;
    int blocks = 0;
    int start = 0;
    most_blocks_ = 1;
    most_messages_ = 1;
    for (const RunGpu& r : runs_) {
        if (r.layer == c.loop.start) {
            if (r.pass == 0) {
                start = blocks;
            } else {
                most_messages_ = std::max(most_messages_, std::max(blocks - (start + 1), 0) + 1);
                blocks = start;
            }
        }
        if (c.block_boundary(r.layer)) {
            blocks += 1;
            most_blocks_ = std::max(most_blocks_, blocks);
        }
    }
}

// The work buffers of a pass of t tokens: a row per token of each buffer of decode, the
// half copies of the large products' inputs, and the experts' scratch. The scratch holds at
// most all the pass's choices, and at least its tokens.
std::uint64_t GpuRunner::layout_prompt(std::uint32_t tokens) {
    const Inkling2Config& c = config_;
    const std::size_t t = tokens;
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const std::size_t choices = t * k;
    const std::uint32_t most_rows =
        options_.prompt_expert_rows > 0 ? u32(options_.prompt_expert_rows) : kPromptExpertRows;
    // One group holds a row for each token that picked its expert, so the scratch holds at
    // least the pass's tokens: a chunk always takes its first group whole.
    prompt_scratch_rows_ =
        std::min(std::max(most_rows, tokens), u32(static_cast<std::int64_t>(choices)));
    const std::size_t scratch = prompt_scratch_rows_;
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    const auto q_size = static_cast<std::size_t>(c.num_heads * c.head_dim);
    const auto kv_size = static_cast<std::size_t>(c.num_kv_heads * c.head_dim);
    const auto inter = static_cast<std::size_t>(c.moe_intermediate_size);
    const auto experts = static_cast<std::size_t>(c.num_experts);
    const auto taps = static_cast<std::size_t>(c.conv_kernel_size);
    const auto f32 = [&](std::size_t values) { return t * values * 4; };
    const auto f16 = [&](std::size_t values) { return t * values * 2; };
    const std::vector<std::pair<std::string, std::size_t>> sizes{
        {"prompt_factors", t * 4},
        {"prompt_hidden0", f32(hidden)},
        {"prompt_hidden1", f32(hidden)},
        {"prompt_start_hidden", f32(hidden)},
        {"prompt_blocks", f32(static_cast<std::size_t>(most_blocks_) * hidden)},
        {"prompt_message_sources", f32(static_cast<std::size_t>(most_messages_) * hidden)},
        {"prompt_messages", f32(4 * hidden)},
        {"prompt_attn_in", f32(3 * hidden)},
        {"prompt_normed", f32(3 * hidden)},
        {"prompt_normed_half", f16(3 * hidden)},
        {"prompt_both", f32(2 * hidden)},
        {"prompt_low", f32(static_cast<std::size_t>(c.loop.gate_rank))},
        {"prompt_forget", f32(hidden)},
        {"prompt_gain", f32(hidden)},
        {"prompt_q", f32(q_size)},
        {"prompt_k", f32(kv_size)},
        {"prompt_v", f32(kv_size)},
        {"prompt_rel", f32(static_cast<std::size_t>(c.num_heads * c.rel_dim))},
        {"prompt_sinks", f32(static_cast<std::size_t>(c.num_heads))},
        {"prompt_gate", f32(q_size)},
        {"prompt_k_taps", f32(static_cast<std::size_t>(c.num_kv_heads) * taps)},
        {"prompt_v_taps", f32(static_cast<std::size_t>(c.num_kv_heads) * taps)},
        {"prompt_attn_mix", f32(q_size)},
        {"prompt_attn_mix_half", f16(q_size)},
        {"prompt_attn_out", f32(hidden)},
        {"prompt_residual", f32(hidden)},
        {"prompt_moe_mix", f32(hidden)},
        {"prompt_moe_x", f32(hidden)},
        {"prompt_router_logits", f32(experts)},
        {"prompt_guess_logits", f32(experts)},
        {"prompt_ids", choices * 4},
        {"prompt_weights", choices * 4},
        {"prompt_expert_tokens", choices * 4},
        {"prompt_expert_rows", choices * 4},
        {"prompt_expert_x", scratch * hidden * 2},
        {"prompt_gate_up", scratch * 2 * inter * 4},
        {"prompt_h", scratch * inter * 4},
        {"prompt_h_half", scratch * inter * 2},
        {"prompt_down", scratch * hidden * 4},
        {"prompt_moe_out", f32(hidden)},
        // prompt_float_inputs: the products of decode's expert kernels, one per choice.
        {"prompt_products_up", choices * sizeof(Inkling2ExpertProduct)},
        {"prompt_products_down", choices * sizeof(Inkling2ExpertProduct)},
        // The tiled attention: a window layer's keys and values in one buffer (ADR-075).
        {"prompt_stage_k",
         tiled_attention() ? staged_rows(tokens) * kv_size * kCacheValueBytes : 0},
        {"prompt_stage_v",
         tiled_attention() ? staged_rows(tokens) * kv_size * kCacheValueBytes : 0},
    };
    prompt_offsets_.clear();
    std::uint64_t at = 0;
    for (const auto& [name, bytes] : sizes) {
        prompt_offsets_[name] = at;
        at += (bytes + kPromptAlign - 1) / kPromptAlign * kPromptAlign;
    }
    return at;
}

// The tiled attention rounds its softmax weights to half, so prompt_float_inputs keeps the
// attention kernel with float weights.
bool GpuRunner::tiled_attention() const {
    return options_.prompt_tiled_attention && !options_.prompt_float_inputs &&
           config_.head_dim == MACINFER_INKLING2_TILED_DIM &&
           config_.rel_dim <= MACINFER_INKLING2_TILED_MAX_REL;
}

// The rows that a window layer stages for a pass of t tokens: from the tile of the first
// visible position, at most window + 63 positions before the pass, to the pass's last token,
// in whole tiles.
std::size_t GpuRunner::staged_rows(std::uint32_t tokens) const {
    constexpr std::size_t kTile = MACINFER_INKLING2_TILED_KEYS;
    const std::size_t rows = static_cast<std::size_t>(config_.sliding_window) + kTile + tokens;
    return (rows + kTile - 1) / kTile * kTile;
}

std::uint32_t GpuRunner::largest_prompt(std::uint32_t tokens) {
    const auto& pool = stores_[0]->pool();
    const std::uint64_t slot_size = pool.slot_size();
    const std::uint64_t most =
        std::min<std::uint64_t>(pool.live_slots() / 2, pool.slots_per_buffer());
    const auto fits = [&](std::uint32_t n) {
        return (layout_prompt(n) + slot_size - 1) / slot_size <= most;
    };
    // The buffers grow with the tokens, so a binary search finds the longest pass that fits.
    std::uint32_t best = 0;
    for (std::uint32_t lo = min_prompt_tokens(), hi = tokens; lo <= hi;) {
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

std::uint32_t GpuRunner::min_prompt_tokens() const {
    return u32(options_.prompt_min_tokens > 0 ? options_.prompt_min_tokens : kMinPromptTokens);
}

MTL::GPUAddress GpuRunner::prompt_address(std::string_view name) const {
    return prompt_loan_.gpu_address + prompt_offsets_.at(std::string(name));
}

template <class T> T* GpuRunner::prompt_data(std::string_view name) const {
    return reinterpret_cast<T*>(prompt_loan_.data + prompt_offsets_.at(std::string(name)));
}

// A pass borrows its buffers from the expert cache. If the cache has two stores, the pass
// borrows from store 0 (ADR-076). It takes the longest pass up to
// prompt_pass_tokens whose buffers fit into half of the cache's slots and into one buffer of
// the pool. A pass has at least kMinPromptTokens tokens. If the store finds no run of free
// slots that long, the pass halves. After the pass, when the GPU is done with it, the slots
// go back.
Status GpuRunner::prompt(std::span<const std::int32_t> tokens, std::span<float> logits) {
    if (tokens.empty()) {
        return fail(ErrorCode::InvalidArgument, "a prompt needs at least one token");
    }
    for (std::size_t first = 0; first < tokens.size();) {
        std::size_t count = std::min<std::size_t>(prompt_capacity_, tokens.size() - first);
        count = count >= min_prompt_tokens() ? largest_prompt(u32(static_cast<std::int64_t>(count)))
                                             : 0;
        std::optional<experts::SlotLoan> loan;
        while (count >= min_prompt_tokens() && !loan) {
            const std::uint64_t slot_size = stores_[0]->pool().slot_size();
            const std::uint64_t slots =
                (layout_prompt(u32(static_cast<std::int64_t>(count))) + slot_size - 1) / slot_size;
            loan = stores_[0]->lend(static_cast<std::size_t>(slots), queue_->completed_value());
            if (!loan) {
                count /= 2;
            }
        }
        if (!loan) {
            // Too few tokens left for a pass to pay off, no passes, or a cache too small to
            // lend their buffers: one by one.
            for (; first < tokens.size(); ++first) {
                if (auto done = forward(tokens[first], logits); !done) {
                    return done;
                }
            }
            break;
        }
        // The loan's size can come from a longer layout: lay out this pass again.
        (void)layout_prompt(u32(static_cast<std::int64_t>(count)));
        prompt_loan_ = *loan;
        prompt_profile_.lent_bytes = std::max<std::uint64_t>(
            prompt_profile_.lent_bytes, loan->count * stores_[0]->pool().slot_size());
        auto ran = run_prompt(tokens.subspan(first, count), logits);
        // After an error a command buffer can still run: wait before the slots go back.
        if (!ran) {
            (void)queue_->wait(queue_->last_submitted_value(), std::chrono::seconds(60));
        }
        stores_[0]->take_back(*loan);
        prompt_loan_ = {};
        if (!ran) {
            return ran;
        }
        first += count;
    }
    return {};
}

Status GpuRunner::run_prompt(std::span<const std::int32_t> tokens, std::span<float> logits) {
    const Inkling2Config& c = config_;
    const auto t = u32(static_cast<std::int64_t>(tokens.size()));
    if (position_ + t > options_.max_context) {
        return fail(ErrorCode::OutOfMemory, "positions {} to {} are past the context of {}",
                    position_, position_ + t - 1, options_.max_context);
    }
    if (logits.size() != static_cast<std::size_t>(c.unpadded_vocab_size)) {
        return fail(ErrorCode::InvalidArgument, "{} logits for a vocabulary of {}", logits.size(),
                    c.unpadded_vocab_size);
    }
    for (const std::int32_t token : tokens) {
        if (token < 0 || token >= c.vocab_size) {
            return fail(ErrorCode::InvalidArgument, "token {} is outside the vocabulary", token);
        }
    }
    const auto pass_start = std::chrono::steady_clock::now();
    queue_->drain_timings();

    // Each token's embedding row, from the file, into prompt_hidden1: the norm of the first
    // command buffer writes the first run's input into prompt_hidden0.
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    std::vector<std::uint16_t> row(hidden);
    auto* embed = prompt_data<float>("prompt_hidden1");
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (auto read = fixed_->read(*embed_, static_cast<std::uint64_t>(tokens[i]) * hidden * 2,
                                     std::as_writable_bytes(std::span(row)));
            !read) {
            return forward_error(read);
        }
        for (std::size_t v = 0; v < hidden; ++v) {
            embed[i * hidden + v] = bf16_to_float(row[v]);
        }
    }
    // The log scaling of the global layers' queries, one factor per token.
    auto* factors = prompt_data<float>("prompt_factors");
    for (std::uint32_t i = 0; i < t; ++i) {
        factors[i] = log_scale(static_cast<long>(position_) + static_cast<long>(i),
                               c.log_scaling_floor, c.log_scaling_alpha);
    }
    prompt_allowed_.clear();
    block_count_ = 0;

    // The memory watch sees each layer run as a token: from the end of the run before, or the
    // pass's start, to the end of the run's hand-off. The head after the last run counts as
    // one more. A run of a long pass takes about as long as a decode token, so the watch's
    // window of 16 tokens covers a similar time (ADR-078).
    auto sample_start = pass_start;
    const int runs = static_cast<int>(runs_.size());
    for (int r = 0; r <= runs; ++r) {
        // The CPU waited for every command buffer before this one, so nothing reads the
        // parameters any more.
        params_->reset();
        auto list = queue_->begin("inkling2 prompt", r);
        if (!list) {
            return forward_error(list);
        }
        MTL4::ComputeCommandEncoder* e = list->compute();
        const double encode_start = metal::host_time_seconds();
        if (r == 0) {
            encode_norm(e, prompt_address("prompt_hidden1"), embed_norm_,
                        prompt_address("prompt_hidden0"), t, c.rms_norm_eps);
            metal::barrier(e);
        } else {
            encode_prompt_run_end(e, r - 1, t);
        }
        if (r < runs) {
            encode_prompt_attention(e, r, t);
        } else {
            encode_prompt_head(e, t);
        }
        prompt_profile_.encode_seconds += metal::host_time_seconds() - encode_start;
        const std::uint64_t value = queue_->submit(*list);
        prompt_allowed_.emplace_back(value, metal::host_time_seconds());
        if (!queue_->wait_polling(value, kSpin, std::chrono::seconds(60))) {
            return fail(ErrorCode::Timeout,
                        "run {} of a prompt pass: the GPU did not finish in time", r);
        }
        if (r < runs) {
            if (auto handed = prompt_hand_off(r, t); !handed) {
                return handed;
            }
        }
        // The hand-off waited for its last chunk, so no command buffer runs, and a block can
        // go back. Only the block of the pass's loan and blocks whose slots the SSD still
        // fills must stay, and shrink() never takes those. A timing can arrive after its
        // command buffer's wait. Within the pass it counts at the next run. At the pass's end
        // the CPU waits for the last one.
        const double launch = take_prompt_timings(r < runs ? queue_->drain_timings()
                                                           : queue_->drain_timings_through(value));
        const auto now = std::chrono::steady_clock::now();
        observe_memory(std::chrono::duration<double>(now - sample_start).count(), launch);
        sample_start = now;
    }
    const auto* out = static_cast<const float*>(work_.at("logits")->contents());
    std::copy_n(out, logits.size(), logits.begin());
    // The cache policy counts a pass as one token, as the other runners do (ADR-016).
    for (const auto& store : stores_) {
        store->end_token();
    }
    position_ += t;
    if (awake_queue_) {
        (void)awake_queue_->drain_timings(); // nothing reads the pings' times
    }
    prompt_profile_.passes += 1;
    prompt_profile_.tokens += t;
    prompt_profile_.wall_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - pass_start).count();
    return {};
}

void GpuRunner::encode_matmul(MTL4::ComputeCommandEncoder* e, std::string_view kernel,
                              MTL::GPUAddress w, MTL::GPUAddress scales, std::uint32_t rows,
                              std::uint32_t cols, MTL::GPUAddress x, MTL::GPUAddress y,
                              std::uint32_t tokens, std::uint32_t y_stride, float factor) {
    const MTL::GPUAddress p = param(Inkling2MatmulParams{.tokens = tokens,
                                                         .rows = rows,
                                                         .cols = cols,
                                                         .x_stride = cols,
                                                         .y_stride = y_stride,
                                                         .factor = factor});
    if (scales != 0) {
        dispatch(e, kernel, {x, w, scales, y, p}, tiles(tokens, rows), kMatmulThreads);
    } else {
        dispatch(e, kernel, {x, w, y, p}, tiles(tokens, rows), kMatmulThreads);
    }
}

void GpuRunner::encode_to_half(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress x,
                               MTL::GPUAddress out, std::size_t count) {
    dispatch(e, "inkling2_to_half",
             {x, out,
              param(Inkling2CountParams{.count = u32(static_cast<std::int64_t>(count)), .pad = 0})},
             groups_of(count));
}

// encode_pass_start() of decode for the tokens of a prompt pass: before the first run of each
// pass of the loop. Pass 0 saves the running sums and the block count. A later pass copies
// the blocks that the pass before added, without the first one, into the sources of the
// messages. Its last running sums follow them. Then it starts again from the saved state.
void GpuRunner::encode_prompt_loop_start(MTL4::ComputeCommandEncoder* e, int run, std::uint32_t t) {
    const RunGpu& r = runs_[static_cast<std::size_t>(run)];
    const std::size_t rows = std::size_t{t} * static_cast<std::size_t>(config_.hidden_size);
    const MTL::GPUAddress hidden_in =
        run % 2 == 0 ? prompt_address("prompt_hidden0") : prompt_address("prompt_hidden1");
    if (r.pass == 0) {
        encode_copy(e, hidden_in, prompt_address("prompt_start_hidden"), rows);
        start_block_count_ = block_count_;
        metal::barrier(e);
        return;
    }
    const int first = start_block_count_ + 1;
    const int copied = std::max(block_count_ - first, 0);
    if (copied > 0) {
        encode_copy(
            e, prompt_address("prompt_blocks") + static_cast<std::uint64_t>(first) * rows * 4,
            prompt_address("prompt_message_sources"), static_cast<std::size_t>(copied) * rows);
    }
    encode_copy(e, hidden_in,
                prompt_address("prompt_message_sources") +
                    static_cast<std::uint64_t>(copied) * rows * 4,
                rows);
    message_count_ = copied + 1;
    metal::barrier(e);
    encode_copy(e, prompt_address("prompt_start_hidden"), hidden_in, rows);
    block_count_ = start_block_count_;
    metal::barrier(e);
}

// A message gate of the loop for the tokens of a pass, as encode_message_gate(): the unit
// norms of x and the message side by side, the low-rank product down, the products forget
// and gain, and the mix into x. The small products keep float inputs.
void GpuRunner::encode_prompt_message_gate(MTL4::ComputeCommandEncoder* e, const LayerGpu& g,
                                           int gate, MTL::GPUAddress x, MTL::GPUAddress message,
                                           std::uint32_t t) {
    const auto hidden = u32(config_.hidden_size);
    const auto rank = u32(config_.loop.gate_rank);
    const auto i = static_cast<std::size_t>(gate);
    // forget and gain hold the two norms until the products below overwrite them.
    encode_norm(e, x, 0, prompt_address("prompt_forget"), t, kResidualNormEps);
    encode_norm(e, message, 0, prompt_address("prompt_gain"), t, kResidualNormEps);
    metal::barrier(e);
    const auto side = [&](std::string_view from, std::uint64_t offset) {
        dispatch(e, "inkling2_copy_rows",
                 {prompt_address(from), prompt_address("prompt_both") + offset * 4,
                  param(Inkling2CopyRowsParams{
                      .rows = t, .cols = hidden, .src_stride = hidden, .dst_stride = 2 * hidden})},
                 groups_of(std::size_t{t} * hidden));
    };
    side("prompt_forget", 0);
    side("prompt_gain", hidden);
    metal::barrier(e);
    encode_matmul(e, "inkling2_matmul_bf16_f32", g.gate_down[i], 0, rank, 2 * hidden,
                  prompt_address("prompt_both"), prompt_address("prompt_low"), t, rank);
    metal::barrier(e);
    encode_matmul(e, "inkling2_matmul_bf16_f32", g.gate_forget[i], 0, hidden, rank,
                  prompt_address("prompt_low"), prompt_address("prompt_forget"), t, hidden);
    encode_matmul(e, "inkling2_matmul_bf16_f32", g.gate_gain[i], 0, hidden, rank,
                  prompt_address("prompt_low"), prompt_address("prompt_gain"), t, hidden);
    metal::barrier(e);
    dispatch(e, "inkling2_message_gate",
             {x, message, prompt_address("prompt_forget"), prompt_address("prompt_gain"),
              param(Inkling2MessageGateParams{.count = t * hidden, .pad = 0})},
             groups_of(std::size_t{t} * hidden));
    metal::barrier(e);
}

// encode_attention() of decode for the tokens of a prompt pass, at positions position_ to
// position_ + t - 1: the first half of run `run`, up to the router and the guess.
void GpuRunner::encode_prompt_attention(MTL4::ComputeCommandEncoder* e, int run, std::uint32_t t) {
    const Inkling2Config& c = config_;
    const RunGpu& r = runs_[static_cast<std::size_t>(run)];
    const LayerGpu& g = layers_[static_cast<std::size_t>(r.layer)];
    const auto hidden = u32(c.hidden_size);
    const auto heads = u32(c.num_heads);
    const auto kv_heads = u32(c.num_kv_heads);
    const auto head_dim = u32(c.head_dim);
    const auto q_size = heads * head_dim;
    const auto kv_size = kv_heads * head_dim;
    const auto rel_dim = u32(c.rel_dim);
    const auto taps = u32(c.conv_kernel_size);
    const std::size_t rows = std::size_t{t} * hidden;
    const std::uint64_t block_bytes = rows * 4; // one block of all tokens, or one input
    const MTL::GPUAddress hidden_in =
        run % 2 == 0 ? prompt_address("prompt_hidden0") : prompt_address("prompt_hidden1");
    const MTL::GPUAddress blocks = prompt_address("prompt_blocks");
    const auto mix = [&](MTL::GPUAddress sources, std::uint32_t count, MTL::GPUAddress extra,
                         MTL::GPUAddress queries, std::uint32_t queries_count,
                         MTL::GPUAddress out) {
        dispatch(
            e, "inkling2_block_mix_pass",
            {sources, extra != 0 ? extra : sources, queries, out,
             param(Inkling2BlockMixPassParams{.dim = hidden,
                                              .blocks = count,
                                              .has_extra = extra != 0 ? 1U : 0U,
                                              .queries = queries_count,
                                              .tokens = t,
                                              .block_stride = u32(static_cast<std::int64_t>(rows)),
                                              .eps = kResidualNormEps,
                                              .pad = 0})},
            MTL::Size{t, queries_count, 1}, kThreads);
    };

    if (r.layer == c.loop.start) {
        encode_prompt_loop_start(e, run, t);
    }
    const bool messages = c.looped(r.layer) && r.pass > 0;
    const MTL::GPUAddress message = prompt_address("prompt_messages");
    if (messages) {
        const auto loop_layer = static_cast<std::uint64_t>(r.layer - c.loop.start);
        mix(prompt_address("prompt_message_sources"), u32(message_count_), 0,
            message_queries_ + loop_layer * 4 * std::uint64_t{hidden} * 4, 4, message);
    }

    // The attention inputs: the block mix with one query, or three in a global layer. Layer 0
    // reads the running sum, the normed embedding.
    const std::uint32_t inputs = g.global ? 3 : 1;
    const MTL::GPUAddress attn_in = prompt_address("prompt_attn_in");
    if (g.attn_query == 0) {
        for (std::uint32_t i = 0; i < inputs; ++i) {
            encode_copy(e, hidden_in, attn_in + i * block_bytes, rows);
        }
    } else {
        mix(blocks, u32(block_count_), hidden_in, g.attn_query, inputs, attn_in);
    }
    metal::barrier(e);

    // The message gates, then the norms, as in decode.
    const MTL::GPUAddress normed = prompt_address("prompt_normed");
    if (messages) {
        if (!g.global) {
            encode_copy(e, attn_in, attn_in + block_bytes, rows);
            encode_copy(e, attn_in, attn_in + 2 * block_bytes, rows);
            metal::barrier(e);
        }
        for (int i = 0; i < 3; ++i) {
            encode_prompt_message_gate(e, g, i,
                                       attn_in + static_cast<std::uint64_t>(i) * block_bytes,
                                       message + static_cast<std::uint64_t>(i) * block_bytes, t);
        }
    }
    if (g.global) {
        encode_norm(e, attn_in, g.q_norm, normed, t, c.rms_norm_eps);
        encode_norm(e, attn_in + block_bytes, g.k_norm, normed + block_bytes, t, c.rms_norm_eps);
        encode_norm(e, attn_in + 2 * block_bytes, g.v_norm, normed + 2 * block_bytes, t,
                    c.rms_norm_eps);
    } else {
        encode_norm(e, attn_in, g.attn_norm, normed, messages ? 3 * t : t, c.rms_norm_eps);
    }
    const bool three = g.global || messages;
    metal::barrier(e);
    const MTL::GPUAddress normed_half = prompt_address("prompt_normed_half");
    encode_to_half(e, normed, normed_half, (three ? 3 : 1) * rows);
    metal::barrier(e);
    const std::uint64_t half_bytes = rows * 2;
    const MTL::GPUAddress q_in = normed;
    const MTL::GPUAddress k_in = three ? normed + block_bytes : normed;
    const MTL::GPUAddress v_in = three ? normed + 2 * block_bytes : normed;
    const MTL::GPUAddress q_half = normed_half;
    const MTL::GPUAddress k_half = three ? normed_half + half_bytes : normed_half;
    const MTL::GPUAddress v_half = three ? normed_half + 2 * half_bytes : normed_half;

    // The projections: the large ones on half inputs, the small ones on float inputs. With
    // prompt_float_inputs, all of them on float inputs.
    const bool floats = options_.prompt_float_inputs;
    const auto large = [&](MTL::GPUAddress w, std::uint32_t outputs, MTL::GPUAddress x,
                           std::string_view out) {
        const MTL::GPUAddress f = x == q_half ? q_in : x == k_half ? k_in : v_in;
        encode_matmul(e, floats ? "inkling2_matmul_bf16_f32" : "inkling2_matmul_bf16", w, 0,
                      outputs, hidden, floats ? f : x, prompt_address(out), t, outputs);
    };
    const auto small = [&](MTL::GPUAddress w, std::uint32_t outputs, MTL::GPUAddress x,
                           std::string_view out) {
        encode_matmul(e, "inkling2_matmul_bf16_f32", w, 0, outputs, hidden, x, prompt_address(out),
                      t, outputs);
    };
    large(g.wq, q_size, q_half, "prompt_q");
    large(g.wk, kv_size, k_half, "prompt_k");
    large(g.wv, kv_size, v_half, "prompt_v");
    large(g.gate, q_size, q_half, "prompt_gate");
    small(g.wr, heads * rel_dim, q_in, "prompt_rel");
    small(g.sink, heads, q_in, "prompt_sinks");
    if (g.global) {
        small(g.k_taps, kv_heads * taps, k_in, "prompt_k_taps");
        small(g.v_taps, kv_heads * taps, v_in, "prompt_v_taps");
    }
    metal::barrier(e);

    // The key and value convolutions over the pass.
    const auto conv = [&](MTL::GPUAddress x, MTL::GPUAddress state, MTL::GPUAddress weight,
                          MTL::GPUAddress token_taps, std::uint32_t channels, bool dynamic) {
        dispatch(e, "inkling2_conv_pass",
                 {x, state, weight, token_taps != 0 ? token_taps : weight,
                  param(Inkling2ConvPassParams{
                      .channels = channels,
                      .taps = taps,
                      .heads = dynamic ? kv_heads : 1,
                      .dynamic = dynamic ? 1U : 0U,
                      .tokens = t,
                      .norm = std::sqrt(static_cast<float>(dynamic ? 2 * taps + 1 : taps + 1))})},
                 groups_of(channels));
    };
    conv(prompt_address("prompt_k"), r.k_state, g.k_conv,
         g.global ? prompt_address("prompt_k_taps") : 0, kv_size, g.global);
    conv(prompt_address("prompt_v"), r.v_state, g.v_conv,
         g.global ? prompt_address("prompt_v_taps") : 0, kv_size, g.global);
    metal::barrier(e);

    // The length limits, in place. The queries and relative states of a global layer get
    // each token's log scaling. The keys and values get rounded to bfloat16, the format of
    // the cache (ADR-080), so the pass's own rows equal the rows that it stores.
    const auto limit = [&](std::string_view kernel, std::string_view x, MTL::GPUAddress scale,
                           std::uint32_t per_token, std::uint32_t dim, std::uint32_t mode,
                           float bound, bool factors) {
        const MTL::GPUAddress address = prompt_address(x);
        dispatch(e, kernel,
                 {address, scale != 0 ? scale : address, prompt_address("prompt_factors"), address,
                  param(Inkling2HeadLimitPassParams{.rows = t * per_token,
                                                    .dim = dim,
                                                    .mode = mode,
                                                    .has_scale = scale != 0 ? 1U : 0U,
                                                    .per_token = per_token,
                                                    .has_factors = factors ? 1U : 0U,
                                                    .limit = bound,
                                                    .eps = c.rms_norm_eps})},
                 std::size_t{t} * per_token, 32);
    };
    limit("inkling2_head_limit_pass", "prompt_q", g.q_scale, heads, head_dim, 0, c.qk_clip,
          g.global);
    limit("inkling2_head_limit_pass_rounded", "prompt_k", 0, kv_heads, head_dim, 0, c.qk_clip,
          false);
    limit("inkling2_head_limit_pass_rounded", "prompt_v", 0, kv_heads, head_dim, 1, 0.0f, false);
    limit("inkling2_head_limit_pass", "prompt_rel", g.rel_scale, heads, rel_dim, 0, c.rel_clip,
          g.global);
    metal::barrier(e);

    // The attention over the cache and the pass's own keys, and the store of the pass's keys
    // and values into the cache. The tiled attention (ADR-075) reads one buffer of rows in
    // position order. A window layer stages its rows there first, and stores the pass's rows
    // into its ring after the attention. A global layer stores the pass's rows into its cache
    // first and reads the cache.
    const std::uint32_t ring = g.global ? 0U : r.rows;
    const std::uint32_t start = u32(position_);
    const auto store = [&] {
        const std::uint32_t kept = ring > 0 ? std::min(t, ring) : t;
        dispatch(e, "inkling2_kv_store_pass",
                 {prompt_address("prompt_k"), prompt_address("prompt_v"), r.keys, r.values,
                  param(Inkling2KvStoreParams{
                      .dim = kv_size, .tokens = t, .start = start, .ring = ring})},
                 groups_of(std::size_t{kept} * kv_size));
    };
    const float scaling = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (tiled_attention()) {
        constexpr std::uint32_t kTile = MACINFER_INKLING2_TILED_KEYS;
        MTL::GPUAddress keys = r.keys;
        MTL::GPUAddress values = r.values;
        std::uint32_t base = 0;
        std::uint32_t capacity = r.rows;
        if (ring > 0) {
            const std::uint32_t first = start + 1 > ring ? start + 1 - ring : 0;
            base = first / kTile * kTile;
            capacity = (start + t - base + kTile - 1) / kTile * kTile;
            keys = prompt_address("prompt_stage_k");
            values = prompt_address("prompt_stage_v");
            dispatch(e, "inkling2_stage_pass",
                     {r.keys, r.values, prompt_address("prompt_k"), prompt_address("prompt_v"),
                      keys, values,
                      param(Inkling2StageParams{.dim = kv_size,
                                                .rows = capacity,
                                                .base = base,
                                                .start = start,
                                                .ring = ring,
                                                .tokens = t})},
                     groups_of(std::size_t{capacity} * kv_size));
        } else {
            store();
        }
        metal::barrier(e);
        dispatch(e, "inkling2_attention_tiled",
                 {prompt_address("prompt_q"), keys, values, prompt_address("prompt_rel"),
                  g.rel_profiles, prompt_address("prompt_sinks"), prompt_address("prompt_gate"),
                  prompt_address("prompt_attn_mix"),
                  param(Inkling2TiledAttentionParams{.heads = heads,
                                                     .kv_heads = kv_heads,
                                                     .rel_dim = rel_dim,
                                                     .extent = u32(c.rel_extent_of(r.layer)),
                                                     .tokens = t,
                                                     .start = start,
                                                     .window = ring,
                                                     .base = base,
                                                     .capacity = capacity,
                                                     .scaling = scaling})},
                 MTL::Size{heads,
                           (t + MACINFER_INKLING2_TILED_ROWS - 1) / MACINFER_INKLING2_TILED_ROWS,
                           1},
                 std::size_t{32} * MACINFER_INKLING2_TILED_SIMDGROUPS);
        metal::barrier(e);
        if (ring > 0) {
            store();
        }
    } else {
        dispatch(e, "inkling2_attention_pass",
                 {prompt_address("prompt_q"), r.keys, r.values, prompt_address("prompt_k"),
                  prompt_address("prompt_v"), prompt_address("prompt_rel"), g.rel_proj,
                  prompt_address("prompt_sinks"), prompt_address("prompt_gate"),
                  prompt_address("prompt_attn_mix"),
                  param(Inkling2AttentionPassParams{.heads = heads,
                                                    .kv_heads = kv_heads,
                                                    .head_dim = head_dim,
                                                    .rel_dim = rel_dim,
                                                    .extent = u32(c.rel_extent_of(r.layer)),
                                                    .tokens = t,
                                                    .start = start,
                                                    .ring = ring,
                                                    .window = ring,
                                                    .scaling = scaling})},
                 MTL::Size{kv_heads,
                           (t + MACINFER_INKLING2_PASS_TOKENS - 1) / MACINFER_INKLING2_PASS_TOKENS,
                           1},
                 std::size_t{32} * MACINFER_INKLING2_PASS_TOKENS);
        metal::barrier(e);
        store();
    }
    encode_to_half(e, prompt_address("prompt_attn_mix"), prompt_address("prompt_attn_mix_half"),
                   std::size_t{t} * q_size);
    metal::barrier(e);
    encode_matmul(e, floats ? "inkling2_matmul_bf16_f32" : "inkling2_matmul_bf16", g.wo, 0, hidden,
                  q_size, prompt_address(floats ? "prompt_attn_mix" : "prompt_attn_mix_half"),
                  prompt_address("prompt_attn_out"), t, hidden);
    metal::barrier(e);
    dispatch(e, "inkling2_conv_pass",
             {prompt_address("prompt_attn_out"), r.attn_state, g.attn_conv, g.attn_conv,
              param(Inkling2ConvPassParams{.channels = hidden,
                                           .taps = taps,
                                           .heads = 1,
                                           .dynamic = 0,
                                           .tokens = t,
                                           .norm = std::sqrt(static_cast<float>(taps + 1))})},
             groups_of(hidden));
    metal::barrier(e);

    // At a block boundary the layer input becomes a block, and the running sum starts again
    // from the attention output. Elsewhere the attention output adds to the running sum.
    if (c.block_boundary(r.layer)) {
        encode_copy(e, hidden_in, blocks + static_cast<std::uint64_t>(block_count_) * block_bytes,
                    rows);
        encode_copy(e, prompt_address("prompt_attn_out"), prompt_address("prompt_residual"), rows);
        block_count_ += 1;
    } else {
        dispatch(
            e, "inkling2_add",
            {prompt_address("prompt_attn_out"), hidden_in, prompt_address("prompt_residual"),
             param(Inkling2CountParams{.count = u32(static_cast<std::int64_t>(rows)), .pad = 0})},
            groups_of(rows));
    }
    metal::barrier(e);

    // The expert input: the block mix, the message gate and the norm. Then the router and the
    // guess of the next run.
    mix(blocks, u32(block_count_), prompt_address("prompt_residual"), g.mlp_query, 1,
        prompt_address("prompt_moe_mix"));
    metal::barrier(e);
    if (messages) {
        encode_prompt_message_gate(e, g, 3, prompt_address("prompt_moe_mix"),
                                   message + 3 * block_bytes, t);
    }
    encode_norm(e, prompt_address("prompt_moe_mix"), g.mlp_norm, prompt_address("prompt_moe_x"), t,
                c.rms_norm_eps);
    metal::barrier(e);
    encode_matmul(e, "inkling2_matmul_bf16_f32", g.router, 0, u32(c.num_experts), hidden,
                  prompt_address("prompt_moe_x"), prompt_address("prompt_router_logits"), t,
                  u32(c.num_experts));
    if (!prefetchers_.empty() && run + 1 < static_cast<int>(runs_.size())) {
        const LayerGpu& next =
            layers_[static_cast<std::size_t>(runs_[static_cast<std::size_t>(run) + 1].layer)];
        encode_matmul(e, "inkling2_matmul_bf16_f32", next.router, 0, u32(c.num_experts), hidden,
                      prompt_address("prompt_moe_x"), prompt_address("prompt_guess_logits"), t,
                      u32(c.num_experts));
    }
    metal::barrier(e);
    dispatch(e, "inkling2_route_pass",
             {prompt_address("prompt_router_logits"), g.router_bias, prompt_address("prompt_ids"),
              prompt_address("prompt_weights"),
              param(Inkling2RoutePassParams{.experts = u32(c.num_experts),
                                            .k = u32(c.experts_per_token),
                                            .route_scale = c.route_scale,
                                            .tokens = t})},
             t, MACINFER_INKLING2_ROUTER_THREADS);
}

// The end of run `run` after its expert chunks, as the end of encode_routed(): the
// convolution of the experts' sums and the new running sum, the next run's input.
void GpuRunner::encode_prompt_run_end(MTL4::ComputeCommandEncoder* e, int run, std::uint32_t t) {
    const Inkling2Config& c = config_;
    const RunGpu& r = runs_[static_cast<std::size_t>(run)];
    const LayerGpu& g = layers_[static_cast<std::size_t>(r.layer)];
    const auto hidden = u32(c.hidden_size);
    const std::size_t rows = std::size_t{t} * hidden;
    dispatch(e, "inkling2_conv_pass",
             {prompt_address("prompt_moe_out"), r.mlp_state, g.mlp_conv, g.mlp_conv,
              param(Inkling2ConvPassParams{
                  .channels = hidden,
                  .taps = u32(c.conv_kernel_size),
                  .heads = 1,
                  .dynamic = 0,
                  .tokens = t,
                  .norm = std::sqrt(static_cast<float>(c.conv_kernel_size + 1))})},
             groups_of(hidden));
    metal::barrier(e);
    const MTL::GPUAddress hidden_out =
        run % 2 == 0 ? prompt_address("prompt_hidden1") : prompt_address("prompt_hidden0");
    dispatch(e, "inkling2_add",
             {prompt_address("prompt_residual"), prompt_address("prompt_moe_out"), hidden_out,
              param(Inkling2CountParams{.count = u32(static_cast<std::int64_t>(rows)), .pad = 0})},
             groups_of(rows));
    metal::barrier(e);
}

// After the last run, for the last token only: the block mix with the output query into
// decode's final_mix, then the norm, the output head and the softcap of decode.
void GpuRunner::encode_prompt_head(MTL4::ComputeCommandEncoder* e, std::uint32_t t) {
    const Inkling2Config& c = config_;
    const auto hidden = u32(c.hidden_size);
    const auto vocab = u32(c.unpadded_vocab_size);
    const std::uint64_t last_row = std::uint64_t{t - 1} * hidden * 4;
    const MTL::GPUAddress last = (runs_.size() % 2 == 0 ? prompt_address("prompt_hidden0")
                                                        : prompt_address("prompt_hidden1")) +
                                 last_row;
    dispatch(e, "inkling2_block_mix_pass",
             {prompt_address("prompt_blocks") + last_row, last, output_query_, work("final_mix"),
              param(Inkling2BlockMixPassParams{.dim = hidden,
                                               .blocks = u32(block_count_),
                                               .has_extra = 1,
                                               .queries = 1,
                                               .tokens = 1,
                                               .block_stride = t * hidden,
                                               .eps = kResidualNormEps,
                                               .pad = 0})},
             MTL::Size{1, 1, 1}, kThreads);
    metal::barrier(e);
    encode_norm(e, work("final_mix"), final_norm_, work("final_mix"), 1, c.rms_norm_eps);
    metal::barrier(e);
    encode_matvec(e, head_, vocab, hidden, work("final_mix"), work("logits"));
    metal::barrier(e);
    dispatch(e, "inkling2_softcap",
             {work("logits"),
              param(Inkling2SoftcapParams{.count = vocab, .cap = c.final_logit_softcap})},
             groups_of(vocab));
}

Status GpuRunner::prompt_hand_off(int run, std::uint32_t t) {
    const Inkling2Config& c = config_;
    const int layer = runs_[static_cast<std::size_t>(run)].layer;
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const std::size_t choices = std::size_t{t} * k;
    const auto* ids = prompt_data<const std::int32_t>("prompt_ids");
    auto grouped = experts::group_tokens(std::span(ids, choices), k, c.num_experts);
    if (!grouped) {
        return forward_error(grouped, std::format("layer {} experts", layer));
    }
    prompt_groups_ = std::move(*grouped);
    std::ranges::copy(prompt_groups_.tokens, prompt_data<std::uint32_t>("prompt_expert_tokens"));
    std::ranges::copy(prompt_groups_.rows, prompt_data<std::uint32_t>("prompt_expert_rows"));

    const auto& groups = prompt_groups_.groups;
    const LayerStore at = layer_stores_[static_cast<std::size_t>(layer)];
    experts::ExpertStore& store = *stores_[at.store];
    const std::size_t live = store.pool().live_slots();
    const std::size_t lent = at.store == 0 ? prompt_loan_.count : 0;
    const std::size_t free_slots = live > lent + k ? live - lent - k : 1;
    const std::size_t per_chunk = std::max<std::size_t>(1, free_slots / 3);
    // A chunk ends after per_chunk groups, or before its rows outgrow the experts' scratch.
    const auto chunk_end = [&](std::size_t first) {
        std::size_t end = first + 1;
        while (end < groups.size() && end - first < per_chunk &&
               groups[end].first + groups[end].count - groups[first].first <=
                   prompt_scratch_rows_) {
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
        // The run's other guesses are for the later chunks: keep them.
        auto acquisition = store.begin_acquire(at.local, wanted, queue_->last_submitted_value() + 1,
                                               queue_->completed_value(), nullptr, false);
        if (!acquisition) {
            return forward_error(acquisition, std::format("layer {} experts", layer));
        }
        slots.clear();
        for (const int slot : acquisition->slots) {
            slots.push_back(store.pool().gpu_address(slot));
        }
        const double encode_start = metal::host_time_seconds();
        auto list = queue_->begin("inkling2 prompt experts", kExpertTag + run);
        if (!list) {
            return forward_error(list);
        }
        const std::uint64_t gate = ++gate_value_;
        auto encoded = encode_prompt_experts(list->compute(), run, first, end, slots);
        const std::uint64_t value = queue_->submit_gated(*list, gate_.get(), gate);
        prompt_profile_.encode_seconds += metal::host_time_seconds() - encode_start;
        // From here on the gate must open on every path, or the queue never runs again. After
        // an error, the CPU also waits for the chunk. So nothing runs when the next pass resets
        // the parameters.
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
            store.prefetch(at.local, next, queue_->completed_value());
        }
        while (!acquisition->done()) {
            if (awake_queue_) {
                ping_gpu();
            }
            double waited = 0;
            if (auto ready = store.wait_any(*acquisition, &waited); !ready) {
                return fail_open(forward_error(ready, std::format("layer {} experts", layer)));
            }
            prompt_profile_.expert_wait_seconds += waited;
        }
        // The chunk before this one shares the scratch and adds into the same sums first.
        const double wait_start = metal::host_time_seconds();
        if (last != 0 && !queue_->wait_polling(last, kSpin, std::chrono::seconds(60))) {
            return fail_open(
                fail(ErrorCode::Timeout, "layer {}: an expert chunk did not finish", layer));
        }
        prompt_profile_.chunk_wait_seconds += metal::host_time_seconds() - wait_start;
        gate_->setSignaledValue(gate);
        prompt_allowed_.emplace_back(value, metal::host_time_seconds());
        last = value;
    }
    // The next run's likely experts load while the GPU runs this run's last chunk and the
    // next attention.
    if (run + 1 < static_cast<int>(runs_.size())) {
        prompt_prefetch(run + 1, t);
    }
    const double wait_start = metal::host_time_seconds();
    if (last != 0 && !queue_->wait_polling(last, kSpin, std::chrono::seconds(60))) {
        return fail(ErrorCode::Timeout, "layer {}: the last expert chunk did not finish", layer);
    }
    prompt_profile_.chunk_wait_seconds += metal::host_time_seconds() - wait_start;
    return {};
}

// The attention command buffers carry their run as the tag, and the expert chunks kExpertTag
// plus their run. A command buffer's launch wait goes from the CPU's commit, or from the
// opening of its gate, to its start on the GPU. The timings arrive in the order of the
// timeline, so the times of the command buffers up to the last one are not needed any more.
double GpuRunner::take_prompt_timings(const std::vector<metal::GpuTiming>& timings) {
    double launch = 0;
    for (const metal::GpuTiming& timing : timings) {
        (timing.tag >= kExpertTag ? prompt_profile_.experts_gpu_seconds
                                  : prompt_profile_.attention_gpu_seconds) += timing.gpu_seconds();
        if (const auto it = std::ranges::find(prompt_allowed_, timing.value, &TimedValue::first);
            it != prompt_allowed_.end()) {
            launch += timing.gpu_start_s - it->second;
        }
    }
    if (!timings.empty()) {
        std::erase_if(prompt_allowed_, [&](const TimedValue& allowed) {
            return allowed.first <= timings.back().value;
        });
    }
    prompt_profile_.launch_seconds += launch;
    return launch;
}

// The reads of run `run`'s likely experts: every token's best guesses, ranked as the route
// kernel ranks them, in order of expert id, the order of the hand-off's chunks.
void GpuRunner::prompt_prefetch(int run, std::uint32_t t) {
    const Inkling2Config& c = config_;
    if (prefetchers_.empty()) {
        return;
    }
    const int layer = runs_[static_cast<std::size_t>(run)].layer;
    const std::vector<float>& bias = layers_[static_cast<std::size_t>(layer)].bias;
    const auto count = static_cast<std::size_t>(c.num_experts);
    const int guesses = options_.prefetch_guesses > 0
                            ? options_.prefetch_guesses
                            : std::min(kDefaultGuesses, c.experts_per_token);
    std::vector<bool> likely(count, false);
    const auto* logits = prompt_data<const float>("prompt_guess_logits");
    for (std::uint32_t i = 0; i < t; ++i) {
        const float* row = logits + std::size_t{i} * count;
        for (std::size_t e = 0; e < count; ++e) {
            guess_scores_[e] = 1.0f / (1.0f + std::exp(-row[e])) + bias[e];
        }
        for (const int e : experts::top_k(guess_scores_, guesses)) {
            likely[static_cast<std::size_t>(e)] = true;
        }
    }
    std::vector<int> ids;
    for (std::size_t e = 0; e < count; ++e) {
        if (likely[e]) {
            ids.push_back(static_cast<int>(e));
        }
    }
    if (!ids.empty()) {
        const LayerStore at = layer_stores_[static_cast<std::size_t>(layer)];
        stores_[at.store]->prefetch(at.local, ids, queue_->completed_value());
    }
}

// The experts of groups [first, end) of the hand-off of run `run`. Their rows lie next to
// each other, because the groups are in order of expert id: gather them as half into the
// experts' scratch, run w13 per expert, the softcapped SwiGLU and w2 per expert. Then each
// token adds this chunk's outputs times their weights to its sum in prompt_moe_out.
Status GpuRunner::encode_prompt_experts(MTL4::ComputeCommandEncoder* e, int run, std::size_t first,
                                        std::size_t end, std::span<const MTL::GPUAddress> slots) {
    const Inkling2Config& c = config_;
    const auto& groups = prompt_groups_.groups;
    const auto hidden = u32(c.hidden_size);
    const std::uint64_t row0 = groups[first].first;
    const std::uint64_t rows = groups[end - 1].first + groups[end - 1].count - row0;
    if (options_.prompt_float_inputs) {
        encode_prompt_float_experts(e, run, first, end, slots);
    } else {
        encode_prompt_half_experts(e, run, first, end, slots);
    }
    metal::barrier(e);
    const auto k = u32(c.experts_per_token);
    const auto tokens = u32(static_cast<std::int64_t>(prompt_groups_.rows.size() / k));
    dispatch(e, "inkling2_expert_accumulate",
             {prompt_address("prompt_ids"), prompt_address("prompt_expert_rows"),
              prompt_address("prompt_weights"), prompt_address("prompt_down"),
              prompt_address("prompt_moe_out"),
              param(Inkling2ExpertAccumulateParams{.k = k,
                                                   .hidden = hidden,
                                                   .tokens = tokens,
                                                   .first = u32(static_cast<std::int64_t>(row0)),
                                                   .rows = u32(static_cast<std::int64_t>(rows)),
                                                   .pad = 0})},
             groups_of(std::size_t{tokens} * hidden));
    return {};
}

// The experts of a chunk on TensorOps: the chunk's input rows as half, w13 per expert, the
// softcapped SwiGLU, its output as half, and w2 per expert, into prompt_down.
void GpuRunner::encode_prompt_half_experts(MTL4::ComputeCommandEncoder* e, int run,
                                           std::size_t first, std::size_t end,
                                           std::span<const MTL::GPUAddress> slots) {
    const Inkling2Config& c = config_;
    const int layer = runs_[static_cast<std::size_t>(run)].layer;
    const LayerGpu& g = layers_[static_cast<std::size_t>(layer)];
    const auto& groups = prompt_groups_.groups;
    const auto hidden = u32(c.hidden_size);
    const auto inter = u32(c.moe_intermediate_size);
    const std::string_view kernel = g.nvfp4 ? "inkling2_matmul_nvfp4" : "inkling2_matmul_mxfp8";
    const std::uint64_t row0 = groups[first].first;
    const std::uint64_t rows = groups[end - 1].first + groups[end - 1].count - row0;
    dispatch(e, "inkling2_gather_half",
             {prompt_address("prompt_moe_x"), prompt_address("prompt_expert_tokens") + row0 * 4,
              prompt_address("prompt_expert_x"),
              param(Inkling2CopyRowsParams{.rows = u32(static_cast<std::int64_t>(rows)),
                                           .cols = hidden,
                                           .src_stride = hidden,
                                           .dst_stride = hidden})},
             groups_of(rows * hidden));
    metal::barrier(e);
    // The groups write separate rows, so their dispatches need no barrier between them.
    for (std::size_t i = first; i < end; ++i) {
        const MTL::GPUAddress slot = slots[i - first];
        const std::uint64_t row = groups[i].first - row0;
        const auto expert = static_cast<std::size_t>(groups[i].expert);
        encode_matmul(e, kernel, slot + g.part_offsets[0], slot + g.part_offsets[1], 2 * inter,
                      hidden, prompt_address("prompt_expert_x") + row * hidden * 2,
                      prompt_address("prompt_gate_up") + row * 2 * inter * 4, groups[i].count,
                      2 * inter, g.nvfp4 ? g.factors[0][expert] : 1.0f);
    }
    metal::barrier(e);
    dispatch(e, "inkling2_swiglu",
             {prompt_address("prompt_gate_up"), prompt_address("prompt_h"),
              param(Inkling2SwigluParams{.rows = u32(static_cast<std::int64_t>(rows)),
                                         .inter = inter,
                                         .gate_cap = c.gate_softcap,
                                         .up_cap = c.up_softcap})},
             groups_of(rows * inter));
    metal::barrier(e);
    encode_to_half(e, prompt_address("prompt_h"), prompt_address("prompt_h_half"), rows * inter);
    metal::barrier(e);
    for (std::size_t i = first; i < end; ++i) {
        const MTL::GPUAddress slot = slots[i - first];
        const std::uint64_t row = groups[i].first - row0;
        const auto expert = static_cast<std::size_t>(groups[i].expert);
        encode_matmul(e, kernel, slot + g.part_offsets[2], slot + g.part_offsets[3], hidden, inter,
                      prompt_address("prompt_h_half") + row * inter * 2,
                      prompt_address("prompt_down") + row * hidden * 4, groups[i].count, hidden,
                      g.nvfp4 ? g.factors[1][expert] : 1.0f);
    }
}

// The experts of a chunk with the matrix-vector kernels of decode, on float inputs: one
// product per (token, expert) row, with the values of decode (prompt_float_inputs). Each
// row's product lies at its grouped row, so two chunks never share one.
void GpuRunner::encode_prompt_float_experts(MTL4::ComputeCommandEncoder* e, int run,
                                            std::size_t first, std::size_t end,
                                            std::span<const MTL::GPUAddress> slots) {
    const Inkling2Config& c = config_;
    const int layer = runs_[static_cast<std::size_t>(run)].layer;
    const LayerGpu& g = layers_[static_cast<std::size_t>(layer)];
    const auto& groups = prompt_groups_.groups;
    const auto hidden = u32(c.hidden_size);
    const auto inter = u32(c.moe_intermediate_size);
    const std::uint64_t row0 = groups[first].first;
    const std::uint64_t rows = groups[end - 1].first + groups[end - 1].count - row0;
    auto* up = prompt_data<Inkling2ExpertProduct>("prompt_products_up") + row0;
    auto* down = prompt_data<Inkling2ExpertProduct>("prompt_products_down") + row0;
    const auto* tokens = prompt_data<const std::uint32_t>("prompt_expert_tokens");
    for (std::size_t i = first; i < end; ++i) {
        const MTL::GPUAddress slot = slots[i - first];
        const auto expert = static_cast<std::size_t>(groups[i].expert);
        for (std::uint32_t j = 0; j < groups[i].count; ++j) {
            const std::uint64_t row = groups[i].first + j - row0;
            const auto r = u32(static_cast<std::int64_t>(row));
            up[row] = {.values = slot + g.part_offsets[0],
                       .scales = slot + g.part_offsets[1],
                       .factor = g.nvfp4 ? g.factors[0][expert] : 1.0f,
                       .x = tokens[groups[i].first + j] * hidden,
                       .y = r * 2 * inter,
                       .pad = 0};
            down[row] = {.values = slot + g.part_offsets[2],
                         .scales = slot + g.part_offsets[3],
                         .factor = g.nvfp4 ? g.factors[1][expert] : 1.0f,
                         .x = r * inter,
                         .y = r * hidden,
                         .pad = 0};
        }
    }
    const std::string_view kernel = g.nvfp4 ? "inkling2_matvec_nvfp4" : "inkling2_matvec_mxfp8";
    const auto products = u32(static_cast<std::int64_t>(rows));
    const auto up_groups = u32(static_cast<std::int64_t>(groups_of(2 * inter, kRowsPerGroup)));
    const auto down_groups = u32(static_cast<std::int64_t>(groups_of(hidden, kRowsPerGroup)));
    dispatch(e, kernel,
             {prompt_address("prompt_moe_x"), prompt_address("prompt_gate_up"),
              prompt_address("prompt_products_up") + row0 * sizeof(Inkling2ExpertProduct),
              param(Inkling2ExpertParams{.rows = 2 * inter,
                                         .cols = hidden,
                                         .products = products,
                                         .groups_per_product = up_groups})},
             std::size_t{products} * up_groups);
    metal::barrier(e);
    dispatch(e, "inkling2_swiglu",
             {prompt_address("prompt_gate_up"), prompt_address("prompt_h"),
              param(Inkling2SwigluParams{.rows = products,
                                         .inter = inter,
                                         .gate_cap = c.gate_softcap,
                                         .up_cap = c.up_softcap})},
             groups_of(rows * inter));
    metal::barrier(e);
    dispatch(e, kernel,
             {prompt_address("prompt_h"), prompt_address("prompt_down"),
              prompt_address("prompt_products_down") + row0 * sizeof(Inkling2ExpertProduct),
              param(Inkling2ExpertParams{.rows = hidden,
                                         .cols = inter,
                                         .products = products,
                                         .groups_per_product = down_groups})},
             std::size_t{products} * down_groups);
}

} // namespace macinfer::inkling2
