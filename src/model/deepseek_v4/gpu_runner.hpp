// The DeepSeek-V4 forward pass on the GPU, one token per pass (design doc: Architecture;
// Expert streaming; Kernels; milestone 9). It runs the decode kernels of kernels/v4_*.h on
// the repack of macinfer-repack (ADR-046), with the routed experts streamed from the SSD
// through the expert store.
//
// Memory. The fixed weights of each layer go into one shared Metal buffer, and the head's
// into another. The embedding table stays in fixed.safetensors: a token needs one row,
// which the CPU reads with pread. The expert store's slot pool gets what the GPU working set
// leaves (GpuRunnerOptions).
//
// A token runs as num_layers + 1 command buffers. The first holds the attention and the
// router of layer 0. Then each holds the experts of layer L, then the attention and router of
// layer L + 1, or the head after the last layer. Between two of them the CPU reads the
// router's choice, gets the experts' slots from the store (which reads the misses from the
// SSD), and writes the expert products' addresses. The host knows the token's position, so
// it encodes a compressor's emit step only for the token that completes a chunk.
//
// Encode ahead (ADR-051). The CPU encodes command buffer L + 1 while the GPU runs command
// buffer L, and submits it at once behind a gate: a shared event that the CPU sets after the
// hand-off of layer L. The GPU then starts it as soon as the gate opens, without the delay of
// a new commit, and the encoding is off the GPU's path. This works because a command buffer's
// work depends only on the token's position, which is fixed for the whole token. The hand-off
// writes the expert products into a buffer, and the encoded work only names that buffer.
//
// Prompt passes (ADR-053). prompt() reads many tokens per pass. Each layer runs the
// attention of all the pass's tokens in one command buffer, with the kernels of
// kernels/v4_matmul.h and kernels/v4_prompt.h. At the hand-off, the CPU groups the tokens by
// expert and loads the layer's experts in chunks that fit the cache. Each chunk's command
// buffer waits at a gate while the SSD reads it, and runs while the SSD reads the next chunk.
// The next layer's likely experts load during its attention. A pass reads each expert that it
// picks once, for all its tokens, so a long prompt reads each layer's experts once instead of
// once per token. The pass leaves the window ring, the compressors and the position in the
// same state as token by token. A pass keeps its work buffers in slots that it borrows from
// the expert cache and gives back at its end (ADR-054), so decode has the whole cache.
//
// Keep the GPU awake (ADR-051). While a hand-off waits for expert reads, the GPU has nothing
// to do. After a wait of a millisecond or more, it lowers its clocks or powers down, and the
// next command buffer starts up to 0.3 ms late and runs slower. So during the waits, the
// runner sends the GPU an empty kernel on a second queue each time a read ends.
//
// Prefetch (ADR-049). The hash layers route by token ID, so their experts are known when
// the token arrives: forward() starts their reads before the first command buffer. For a
// scored layer, the command buffer before it also runs that layer's router on the current
// layer's input. The hand-off ranks those guesses as the router would and starts their
// reads behind the current layer's misses, so they read while the GPU runs the next
// command buffer. A guess predictor next to the repack replaces the router's matrix in the
// guess, and with a cache bonus the guesses get the bonus too (ADR-064).
//
// Sharing the Mac (ADR-056). load() ends with a warm-up command buffer, so that Metal makes
// the whole working set resident before the first question. During decode, the memory watch
// (experts/memory_watch.hpp) looks at each token's launch waits and at macOS's swap reads.
// When RAM is short, the runner gives one block of the expert cache back to macOS at the end
// of the token, where no command buffer runs.
//
// The activations stay in float32, as in the CPU reference (src/model/deepseek_v4), so the
// FP8 and FP4 roundings of the reference happen at the same places.
#pragma once

#include <Metal/Metal.hpp>
#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/error.hpp"
#include "core/safetensors.hpp"
#include "experts/expert_store.hpp"
#include "experts/memory_watch.hpp"
#include "experts/prefetcher.hpp"
#include "experts/routing_trace.hpp"
#include "experts/token_groups.hpp"
#include "kernels/params.h"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/dispatch.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"
#include "metal/timestamps.hpp"
#include "model/deepseek_v4/config.hpp"
#include "model/deepseek_v4/rope.hpp"

namespace macinfer::deepseek_v4 {

struct GpuRunnerOptions {
    std::int64_t max_context = 4096; // the caches hold this many positions
    // Bytes for the expert slots. 0: the GPU's recommended working set minus the fixed
    // weights, the caches and work buffers, and kWorkingSetMargin.
    std::uint64_t expert_cache_bytes = 0;
    experts::ReaderConfig reader{};
    // The expert cache's policy. One pool for all layers (ADR-050): with prefetch it reads less
    // from the SSD than a quota of slots per layer, and it decodes as fast or faster (ADR-052).
    experts::CachePolicyConfig cache_policy{.shared_pool = true};
    // Copy the last token's streams after each layer into layer_streams(), for tests.
    bool keep_layer_streams = false;
    // Copy each layer's input to its experts and router (after ffn_norm) at the layer's
    // hand-off into ffn_inputs(), for research on expert guesses. Decode and one-by-one prompt
    // tokens only: a prompt pass keeps none.
    bool keep_ffn_inputs = false;
    // A precise GPU timestamp after each kernel, for kernel_times(). Each one makes the GPU
    // finish the kernel before the next one starts, so the run gets slower: use it only to
    // find the slow kernels, not for speeds.
    bool kernel_times = false;
    // Read the experts of the hash layers when a token arrives, and the guessed experts of
    // the next scored layer at each hand-off. One step of slots stays out of the guesses'
    // reach, so the next acquisition always finds its slots.
    bool prefetch = true;
    // Guesses per scored layer. 0: kDefaultGuesses, at most experts_per_token. When the
    // SSD is the limit, a wrong guess costs a whole expert read, and the guesses after the
    // first few are right less often (ADR-049).
    int prefetch_guesses = 0;
    // The guess predictor (ADR-064): when the repack folder holds predictor.safetensors
    // (tools/guess_predictor.py), the guess for a scored layer runs that file's matrix
    // instead of the layer's own router. Off: the router, as before ADR-064.
    bool guess_predictor = true;
    // With a cache bonus, rank the guesses as the cache-aware router ranks its choice: with the
    // bonus added to the guessed score of each expert in the cache, and experts_per_token
    // guesses. A guess in the cache costs no read, so the reads go to the uncached experts that
    // still win (ADR-064). Off, or without a bonus: prefetch_guesses guesses by score alone.
    bool bonus_guesses = true;
    // Encode the next command buffer while the GPU runs the current one, behind a gate
    // (ADR-051). Off: encode and submit it after the hand-off. Only for comparisons: both
    // ways give the same logits.
    bool encode_ahead = true;
    // During the expert waits, send the GPU an empty kernel each time a read ends, so that it
    // keeps its clocks up (ADR-051). Only with encode_ahead: without a command buffer waiting
    // at its gate, the next command buffer started about 90 ms late on the M5 Pro.
    bool keep_gpu_awake = true;
    // The most tokens of one prompt pass (ADR-053); a longer prompt runs in several passes.
    // A pass reads most of the experts whatever its size, so a longer pass costs little more
    // time. Its work buffers, about 1.4 GB for 2,048 tokens, live in slots that the pass
    // borrows from the expert cache, at most half of them (ADR-054). When they do not fit, the
    // pass gets shorter. 1: prompts token by token.
    int prompt_pass_tokens = 2048;
    // For tests: the tokens of an attention sub-batch and the rows of the experts' scratch of
    // a pass. 0: kPassSubTokens and kPassExpertRows. The scratch holds at least
    // prompt_pass_tokens rows.
    int pass_sub_tokens = 0;
    int pass_expert_rows = 0;
    // Make the memory of every residency set resident at the end of load() (ADR-056). Off:
    // the first command buffer waits for it instead. Only for comparisons.
    bool warm_up = true;
    // Give blocks of the expert cache back to macOS when the memory watch sees that RAM is
    // short (ADR-056). The cache never gets smaller than kMinCacheBlocks blocks.
    bool shrink_cache = true;
    // The size of the blocks. 0: kCacheBlockBytes. A block is at least as large as the loan
    // of the longest prompt pass, whose slots must lie in one buffer.
    std::uint64_t cache_block_bytes = 0;
    experts::MemoryWatchConfig memory_watch{};
    // Cache-aware routing (ADR-057), off at 0. During decode, each scored layer's router adds
    // this bonus to the score of every expert that is already in the cache, loaded or
    // loading, before it picks its experts. The weights stay the chosen experts' own scores.
    // The answers change: the model no longer matches the reference exactly. Prompt passes
    // keep the exact router.
    float cache_bonus = 0.0f;
    // When set, forward() writes a routing trace line for each token (experts/routing_trace.hpp):
    // the experts of each layer, the guesses for it one layer ahead (the prefetch's own), and
    // guesses two layers ahead, which only a trace computes. The cache simulator replays it to
    // compare prefetch strategies. The scores of the guesses are the router's own, with the
    // bias. A hash layer's guesses are its experts, which load when the token arrives. Prompt
    // passes write no lines. Needs prefetch.
    std::filesystem::path trace{};
};

// Where the time of the decoded tokens went, summed since reset_profile().
struct DecodeProfile {
    std::uint64_t tokens = 0;
    std::uint64_t command_buffers = 0;
    double wall_seconds = 0;        // forward() from its start to its end
    double gpu_busy_seconds = 0;    // the GPU ran the tokens' command buffers
    double gpu_idle_seconds = 0;    // the GPU waited between two command buffers of a token
    double handoff_seconds = 0;     // the CPU's hand-offs, the expert waits included
    double expert_wait_seconds = 0; // the part of the hand-offs that waited for SSD reads
    // The other parts of a gap between two command buffers (ADR-051). The GPU waits for all
    // of them, except the encoding of a command buffer that was encoded ahead.
    double encode_seconds = 0;     // the CPU encoded the command buffers
    double wake_seconds = 0;       // from a command buffer's end on the GPU to the CPU's return
    double launch_seconds = 0;     // from the commit or the gate's opening to the GPU's start
    std::uint64_t awake_pings = 0; // empty kernels that kept the GPU awake (keep_gpu_awake)
};

// Where the time of the prompt passes went, summed since reset_profile() (ADR-053).
struct PassProfile {
    std::uint64_t passes = 0;
    std::uint64_t tokens = 0;
    double wall_seconds = 0;          // run_pass() from its start to its end
    std::uint64_t lent_bytes = 0;     // the largest loan of cache slots for a pass's buffers
    double attention_gpu_seconds = 0; // the GPU ran the attention command buffers
    double experts_gpu_seconds = 0;   // the GPU ran the expert chunks
    double expert_wait_seconds = 0;   // the CPU waited for expert reads at the hand-offs
    double chunk_wait_seconds = 0;    // the CPU waited for the GPU to end an expert chunk
    double chunk_launch_seconds = 0;  // an expert chunk's gate opened until the GPU started it
    double encode_seconds = 0;        // the CPU encoded command buffers
    double guess_seconds = 0;         // the CPU ranked and started the next layer's guesses
};

// GPU time per kernel label: the seconds and the number of dispatches.
struct KernelTime {
    double seconds = 0;
    std::uint64_t dispatches = 0;
};

// The fewest tokens that prompt() reads in a pass. On the M5 Pro with an 8 GB cache, 8 tokens
// one by one took 1.9 s and in a pass 2.7 s, 16 tokens 3.3 s and 3.2 s, and 32 tokens 5.6 s
// and 4.1 s (ADR-053).
inline constexpr int kMinPassTokens = 16;

// The working set that the default expert cache leaves free, for the other GPU allocations
// of macOS and of other programs.
inline constexpr std::uint64_t kWorkingSetMargin = std::uint64_t{2} << 30;

// The blocks that the expert cache gives back one at a time when RAM is short (ADR-056), and
// the fewest blocks that it keeps. On the M5 Pro, a 2,048-token pass borrows about 1.4 GB, so
// its blocks are that large.
inline constexpr std::uint64_t kCacheBlockBytes = std::uint64_t{1} << 30;
inline constexpr std::size_t kMinCacheBlocks = 2;

// One block of the expert cache that went back to macOS (ADR-056).
struct CacheShrink {
    std::uint64_t bytes = 0;        // the block's bytes
    std::uint64_t cache_bytes = 0;  // the cache after the shrink
    double launch_seconds = 0;      // the window's launch waits per token
    double launch_share = 0;        // their part of the window's time
    std::uint64_t swapin_bytes = 0; // macOS's swap reads during the watch's window
    std::int64_t position = 0;      // the tokens of the sequence when it happened
};

class GpuRunner {
public:
    // repack_dir holds experts.json, experts.bin and fixed.safetensors.
    static Result<std::unique_ptr<GpuRunner>> create(const DeepseekV4Config& config,
                                                     const std::filesystem::path& repack_dir,
                                                     const GpuRunnerOptions& options);
    ~GpuRunner();
    GpuRunner(const GpuRunner&) = delete;
    GpuRunner& operator=(const GpuRunner&) = delete;

    // Decodes the token at position(), writes its logits ([vocab_size]) and moves to the next
    // position. Its router adds GpuRunnerOptions::cache_bonus (ADR-057).
    Status forward(std::int32_t token, std::span<float> logits);
    // Runs the tokens at position(), position() + 1, ... and writes the logits of the last
    // one ([vocab_size]). It reads them in passes of up to prompt_pass_tokens tokens
    // (ADR-053). A piece shorter than kMinPassTokens goes one by one, which is faster for so
    // few tokens. Every prompt token uses the exact router, in a pass and one by one.
    Status prompt(std::span<const std::int32_t> tokens, std::span<float> logits);
    // Starts a new sequence at position 0.
    void reset();
    // The experts of a layer alone, on x, the input of the experts after ffn_norm, for the
    // given token (hash layers route by it). Writes the sum of the routed experts and the
    // shared expert: [hidden_size]. It leaves the position and the caches as they are. For
    // tests: the exact check of each layer kind (ADR-044, ADR-047).
    Status run_experts(int layer, std::span<const float> x, std::int32_t token,
                       std::span<float> out);

    std::int64_t position() const { return position_; }

    // The state between calls, for a server that reuses the start of a prompt. A position's
    // state has two parts:
    //   - Entries: each compressor writes one entry per block of `ratio` positions, when it
    //     reads the block's last position, and never changes it after that. Attention at
    //     position q reads only the entries of blocks that end at or before q.
    //   - The rolling state: each layer's window ring (row q % sliding_window) and each
    //     compressor's open block. Every token overwrites part of it in place.
    // So a copy of the rolling state, taken between calls at position p, brings the runner
    // back to p, as long as the entries of the blocks that end before p stay unchanged:
    // restore_rolling() with the copy, then read on from p. All of the state lives in shared
    // memory, and no command buffer runs between calls, so the CPU copies it.
    std::uint64_t rolling_bytes() const;
    std::vector<std::byte> save_rolling() const;
    Status restore_rolling(std::span<const std::byte> bytes, std::int64_t position);
    // The entries of the blocks that reading the positions [from, to) writes: blocks
    // from / ratio up to to / ratio of each compressor. Reading from `from` again overwrites
    // them, so a saved copy lets the state go back to `to`.
    std::uint64_t entry_bytes(std::int64_t from, std::int64_t to) const;
    Status save_entries(std::int64_t from, std::int64_t to, std::span<std::byte> out) const;
    Status restore_entries(std::int64_t from, std::int64_t to, std::span<const std::byte> in);

    const DecodeProfile& profile() const { return profile_; }
    const PassProfile& pass_profile() const { return pass_profile_; }
    // With GpuRunnerOptions::kernel_times: the GPU time of each kernel label.
    const std::map<std::string, KernelTime>& kernel_times() const { return kernel_times_; }
    void reset_profile();
    const DeepseekV4Config& config() const { return config_; }
    // The streams of the last token after each layer: [num_layers][hc][hidden].
    std::span<const float> layer_streams() const { return layer_streams_; }
    // Whether load() found a guess predictor and uses it (GpuRunnerOptions::guess_predictor).
    bool has_guess_predictor() const { return guess_predictor_; }
    // With GpuRunnerOptions::keep_ffn_inputs: the last token's router input of each layer,
    // [num_layers][hidden].
    std::span<const float> ffn_inputs() const { return ffn_inputs_; }
    experts::ExpertStore& store() { return *store_; }
    // The guesses of the scored layers and their recall; nullptr without prefetch.
    const experts::PrefetchStats* prefetch_stats() const {
        return prefetcher_ ? &prefetcher_->stats() : nullptr;
    }
    // The bytes of the fixed weights in Metal buffers, and of the caches and work buffers.
    std::uint64_t fixed_bytes() const { return fixed_bytes_; }
    std::uint64_t state_bytes() const { return state_bytes_; }
    // Changes GpuRunnerOptions::cache_bonus from the next token on, for comparisons.
    void set_cache_bonus(float bonus) { options_.cache_bonus = bonus; }
    // The expert cache's bytes now, after the blocks that went back to macOS (ADR-056).
    std::uint64_t expert_cache_bytes() const { return store_->pool().live_bytes(); }
    // The blocks that went back to macOS since the last call.
    std::vector<CacheShrink> take_cache_shrinks() { return std::exchange(shrinks_, {}); }

    struct LayerGpu;      // the GPU addresses of one layer's weights and caches
    struct CompressorGpu; // the same for one compressor

private:
    GpuRunner(const DeepseekV4Config& config, metal::Device device,
              const GpuRunnerOptions& options);

    Status load(const std::filesystem::path& repack_dir);
    Result<MTL::Buffer*> new_buffer(std::size_t bytes, std::string_view label);
    MTL::GPUAddress work(std::string_view name) const;

    // label names the dispatch in kernel_times(); empty: the kernel's name.
    void dispatch(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                  std::initializer_list<MTL::GPUAddress> args, std::size_t groups,
                  std::size_t threads = 256, std::string_view label = {});
    void stamp(MTL4::ComputeCommandEncoder* encoder, std::string_view label);
    // Adds the kernel times of command buffer `index` of the token, after it finished.
    void account_kernel_times(int index);
    template <class T> MTL::GPUAddress param(const T& value);

    // The steps of a token (gpu_runner.cpp explains each).
    void encode_attention(MTL4::ComputeCommandEncoder* encoder, int layer, MTL::GPUAddress streams);
    void encode_compressor_update(MTL4::ComputeCommandEncoder* encoder, const CompressorGpu& c,
                                  MTL::GPUAddress x, MTL::GPUAddress kv, MTL::GPUAddress score);
    void encode_compressor_emit(MTL4::ComputeCommandEncoder* encoder, const CompressorGpu& c);
    void encode_hc_pre(MTL4::ComputeCommandEncoder* encoder, MTL::GPUAddress streams,
                       MTL::GPUAddress fn, MTL::GPUAddress scale, MTL::GPUAddress base,
                       MTL::GPUAddress mixes, MTL::GPUAddress y, MTL::GPUAddress post,
                       MTL::GPUAddress comb, const kernels::HcPreParams& params);
    void encode_ffn_input(MTL4::ComputeCommandEncoder* encoder, int layer);
    void encode_router_and_shared(MTL4::ComputeCommandEncoder* encoder, int layer);
    void encode_routed(MTL4::ComputeCommandEncoder* encoder);
    void encode_layer_end(MTL4::ComputeCommandEncoder* encoder, MTL::GPUAddress out);
    void encode_head(MTL4::ComputeCommandEncoder* encoder, MTL::GPUAddress streams);
    // Encodes command buffer `index` of the token (0 to num_layers) and submits it. With a
    // gate value other than 0, the GPU starts it only when gate_ reaches that value.
    Result<std::uint64_t> encode_and_submit(int index, std::uint64_t gate);
    // The next command buffer reads the experts' slots, so they stay until the timeline
    // reaches use_until, that command buffer's value. With keep_awake, the GPU gets an empty
    // kernel each time a read ends while the hand-off waits.
    Status hand_off(int layer, std::uint64_t use_until, bool keep_awake);
    // One token through every layer, with `bonus` for cache-aware routing: forward() passes
    // GpuRunnerOptions::cache_bonus, and the one-by-one path of prompt() passes 0. A prompt
    // then gives the same state whatever the cache holds (ADR-057, decision 3).
    Status run_token(std::int32_t token, std::span<float> logits, float bonus);
    // One empty kernel on awake_queue_.
    void ping_gpu();
    // Runs one empty command buffer and waits for it, so that Metal makes the memory of every
    // residency set resident now (ADR-056).
    Status warm_up();
    // Gives the token's time, its launch waits and the swap reads since the last token to the
    // memory watch, and gives a block of the cache back when the watch asks for it.
    void observe_memory(double token_seconds, double launch_seconds);

    // Prompt passes (gpu_runner_prompt.cpp, ADR-053, ADR-054).
    // Places the work buffers of a pass of `tokens` tokens at offsets of one block of memory,
    // into pass_offsets_, and returns the block's bytes.
    std::uint64_t layout_pass(std::uint32_t tokens);
    // The most tokens up to `tokens` whose pass buffers fit into half of the expert cache, or 0
    // when fewer than kMinPassTokens fit.
    std::uint32_t largest_pass(std::uint32_t tokens);
    // Borrows slots from the expert cache for the buffers of a pass of `tokens` tokens: at most
    // half of the cache. Nothing when they do not fit.
    std::optional<experts::SlotLoan> borrow_pass_slots(std::uint32_t tokens);
    // A pass buffer in the lent slots: its GPU address, or its bytes for the CPU.
    MTL::GPUAddress pass_address(std::string_view name) const;
    template <class T> T* pass_data(std::string_view name) const;
    Status run_pass(std::span<const std::int32_t> tokens, std::span<float> logits);
    void dispatch(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                  std::initializer_list<MTL::GPUAddress> args, MTL::Size groups,
                  std::size_t threads, std::string_view label = {});
    void dispatch_specialized(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                              std::span<const metal::FunctionConstant> constants,
                              std::initializer_list<MTL::GPUAddress> args, std::size_t groups,
                              std::size_t threads = 256, std::string_view label = {});
    void dispatch_specialized(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                              std::span<const metal::FunctionConstant> constants,
                              std::initializer_list<MTL::GPUAddress> args, MTL::Size groups,
                              std::size_t threads, std::string_view label = {});
    void encode_pass_attention(MTL4::ComputeCommandEncoder* encoder, int layer,
                               MTL::GPUAddress streams, std::uint32_t tokens);
    void encode_pass_compressor(MTL4::ComputeCommandEncoder* encoder, const CompressorGpu& c,
                                std::uint32_t tokens);
    void encode_pass_ffn(MTL4::ComputeCommandEncoder* encoder, int layer, std::uint32_t tokens);
    void encode_pass_layer_end(MTL4::ComputeCommandEncoder* encoder, MTL::GPUAddress out,
                               std::uint32_t tokens);
    // The hand-off of a pass: groups the tokens by expert, then loads the experts in chunks
    // and submits one command buffer per chunk.
    Status pass_hand_off(int layer, std::uint32_t tokens);
    // Starts the reads of the experts that the pass's tokens will likely pick in `layer`:
    // from tid2eid for a hash layer, else from the guesses of its router on the layer
    // before's input. They load while the GPU runs the layer's attention.
    Status prefetch_pass_layer(int layer, std::uint32_t tokens);
    Status encode_pass_experts(MTL4::ComputeCommandEncoder* encoder, int layer, std::size_t first,
                               std::size_t end, std::span<const MTL::GPUAddress> slots);
    // Steps that the pass encodes many times: the FP8 round trip of rows, a copy to half,
    // and the TensorOps products of kernels/v4_matmul.h.
    void encode_round(MTL4::ComputeCommandEncoder* encoder, MTL::GPUAddress x, std::uint32_t rows,
                      std::uint32_t stride, std::uint32_t count, std::uint32_t block,
                      std::uint32_t format);
    void encode_half(MTL4::ComputeCommandEncoder* encoder, MTL::GPUAddress x, MTL::GPUAddress out,
                     std::size_t count);
    // y = x w^T for `tokens` rows of x, with w an FP8 matrix [rows][cols] and its scales.
    // low: 0, or the low halves of a float x (split_half).
    void encode_matmul_fp8(MTL4::ComputeCommandEncoder* encoder, MTL::GPUAddress codes,
                           MTL::GPUAddress scales, std::uint32_t rows, std::uint32_t cols,
                           MTL::GPUAddress x, MTL::GPUAddress low, MTL::GPUAddress y,
                           std::uint32_t tokens, std::uint32_t x_stride, std::uint32_t y_stride);
    void encode_matmul_bf16(MTL4::ComputeCommandEncoder* encoder, MTL::GPUAddress w,
                            std::uint32_t rows, MTL::GPUAddress x, MTL::GPUAddress y,
                            std::uint32_t tokens, std::string_view label);
    Status prefetch_hash_layers(std::int32_t token);

    DeepseekV4Config config_;
    GpuRunnerOptions options_;
    metal::Device device_;
    std::optional<metal::PipelineCache> pipelines_;
    std::optional<metal::CommandQueue> queue_;
    std::optional<metal::CommandQueue> awake_queue_; // the empty kernels of keep_gpu_awake
    std::optional<metal::ResidencySet> residency_;
    std::optional<metal::ParamArena> params_;
    NS::SharedPtr<MTL4::ArgumentTable> table_;
    std::vector<NS::SharedPtr<MTL::Buffer>> buffers_;
    struct StringHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };
    std::unordered_map<std::string, MTL::Buffer*, StringHash, std::equal_to<>> work_;
    std::unordered_map<std::string, MTL::GPUAddress, StringHash, std::equal_to<>> work_addr_;
    std::vector<LayerGpu> layers_;
    std::unique_ptr<experts::ExpertStore> store_;
    std::optional<SafetensorsFile> fixed_;
    const TensorInfo* embed_ = nullptr;
    // The head's weights.
    MTL::GPUAddress hc_head_fn_ = 0;
    MTL::GPUAddress hc_head_base_ = 0;
    MTL::GPUAddress hc_head_scale_ = 0;
    MTL::GPUAddress final_norm_ = 0;
    MTL::GPUAddress head_ = 0;
    MTL::GPUAddress window_freq_ = 0;     // RoPE of the window layers
    MTL::GPUAddress compressed_freq_ = 0; // RoPE of the compressed layers
    std::uint64_t fixed_bytes_ = 0;
    std::uint64_t state_bytes_ = 0;
    std::int64_t position_ = 0;
    // The cache-aware routing bonus of the token that run_token() runs now. 0: exact.
    float token_bonus_ = 0.0f;
    // Where the state of save_rolling() and save_entries() lives, found on first use.
    struct EntryBuffer {
        std::byte* base = nullptr; // entry 0
        std::size_t entry = 0;     // bytes of one entry
        std::int64_t ratio = 0;    // positions per entry
    };
    struct StateLayout {
        std::vector<std::span<std::byte>> rolling;
        std::vector<EntryBuffer> entries;
    };
    const StateLayout& state_layout() const;
    mutable std::optional<StateLayout> state_layout_;
    std::vector<float> layer_streams_;
    bool guess_predictor_ = false;
    int plain_guesses_ = 0; // the guesses per scored layer without the bonus ranking
    std::vector<float> ffn_inputs_;
    std::vector<std::int32_t> experts_;  // the router's choice at the last hand-off
    std::uint32_t pass_capacity_ = 0;    // tokens that the pass buffers hold; 0: none
    std::uint32_t pass_sub_tokens_ = 0;  // tokens of an attention sub-batch of a pass
    std::uint32_t pass_expert_rows_ = 0; // the most rows of the experts' scratch of a pass
    // The pass that runs: its lent slots, its buffers' offsets in them, and its scratch rows.
    experts::SlotLoan pass_loan_;
    std::unordered_map<std::string, std::uint64_t, StringHash, std::equal_to<>> pass_offsets_;
    std::uint32_t pass_scratch_rows_ = 0;
    experts::TokenGroups pass_groups_; // the last pass hand-off's groups
    std::unique_ptr<experts::Prefetcher> prefetcher_;
    std::optional<experts::TraceWriter> trace_;
    experts::TokenRouting trace_token_; // the current token's line
    std::vector<float> trace_scores_;   // the scores of a guess two layers ahead
    experts::MemoryWatch watch_;
    std::vector<CacheShrink> shrinks_;
    std::uint64_t swapins_ = 0;                 // macOS's swap reads since boot, at the last token
    bool counters_ = false;                     // the memory counters can be read
    std::size_t min_cache_slots_ = 0;           // shrink() keeps at least this many slots
    std::vector<std::vector<float>> gate_bias_; // per layer, empty for hash layers: guesses
    std::vector<const TensorInfo*> tid2eid_;    // per hash layer: the experts of each token
    std::vector<float> guess_scores_;           // the guessed layer's score of each expert
    DecodeProfile profile_;
    PassProfile pass_profile_;
    // The gate of the command buffer encoded ahead: the GPU starts it when the event reaches
    // gate_value_.
    NS::SharedPtr<MTL::SharedEvent> gate_;
    std::uint64_t gate_value_ = 0;
    // (timeline value, host seconds) of the token's command buffers, for the launch and wake
    // times of the profile: when the GPU could start each one, and when the CPU's wait for it
    // returned.
    using TimedValue = std::pair<std::uint64_t, double>;
    std::vector<TimedValue> allowed_;
    std::vector<TimedValue> resumed_;
    std::vector<TimedValue> chunk_opened_; // a pass's expert chunks: when their gates opened
    // Two command buffers can hold timestamps at a time, the running one and the one encoded
    // ahead. Command buffer L writes into half L % 2 of the heap.
    std::optional<metal::TimestampHeap> timestamps_;
    bool stamping_ = true; // prompt passes write no kernel timestamps
    std::array<std::vector<std::string>, 2> stamp_labels_; // per half; "" starts a buffer
    int stamp_half_ = 0;                                   // the half that stamp() writes
    std::map<std::string, KernelTime> kernel_times_;
};

} // namespace macinfer::deepseek_v4
