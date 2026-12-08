// The Inkling-2-Mini forward pass on the GPU, one token per pass (design doc: Architecture,
// Expert streaming, Kernels, milestone 10). It runs the kernels of kernels/inkling2_*.h on
// the repack of macinfer-repack (ADR-068), with the experts streamed from the SSD through
// the expert store. It computes what Model in model.hpp computes, in float32.
//
// Layer runs. A token runs every layer once, and the loop layers once more for each extra
// pass: 48 layer runs for Inkling-2-Mini. Each run has its own KV cache and convolution
// states. A window run keeps its keys and values in a ring of sliding_window rows. A global
// run keeps one row for each position up to max_context.
//
// Command buffers. A token runs as layer_runs + 1 command buffers. The first holds the
// embedding norm, then the attention and the router of run 0. Command buffer r then holds
// the experts and the end of the run before it. After them it holds the attention and the
// router of run r, or the head after the last run. Between two of them, the CPU reads the
// router's choice and gets the experts' slots from the store. The store reads the misses
// from the SSD. Then the CPU writes the addresses of the expert products. As in the DeepSeek-V4
// runner (ADR-051), the CPU encodes the next command buffer while the GPU runs the current one. The
// next one waits at a gate that the CPU opens after the hand-off. During the expert reads, an empty
// kernel on a second queue keeps the GPU's clocks up.
//
// Block residuals and the loop. The GPU keeps the sums of the finished blocks in one buffer.
// The CPU counts them, because the count depends only on the layer and the pass. Before the
// first pass of the loop, the GPU saves the running sum. Before each later pass, it copies
// the blocks and the running sum of the pass before into the sources of the messages. Then
// it starts again from the saved state (model.cpp).
//
// Memory. The weights of each layer go into one Metal buffer, and the weights outside the
// layers into another. The embedding table stays in fixed.safetensors: a token needs one
// row, which the CPU reads with pread. The expert stores' slots get what the GPU
// working set leaves (GpuRunnerOptions). Some small BF16 tensors are decoded to float32 at
// load, because the kernels read them as float32: the scales of the length limits, the
// relative profiles and the convolution weights. BF16 to float32 is exact.
//
// Two stores. An NVFP4 record is about half the size of an MXFP8 record. So each format has
// its own expert store, with slots of its record size (ADR-076).
//
// Sharing the Mac. The default expert cache fills the GPU's working set. That is the fastest
// choice on an idle Mac. But if another app keeps its memory in use, macOS swaps, and decode
// slows down a lot. So the slot pool is made of blocks. After each token, the memory
// watch (experts/memory_watch.hpp) looks at the token's launch waits and at macOS's swap
// reads. When RAM is short, the runner gives one block back to macOS at the end of the token,
// where no command buffer runs. The DeepSeek-V4 runner does the same (ADR-056). The watch and
// ExpertStore::shrink() are shared code, and this runner uses them as they are. A prompt pass
// reports each of its layer runs to the watch as a token, and it can give a block back after
// each run (ADR-078). So a long prompt does not have to end before the cache shrinks.
//
// Prefetch. The command buffer that runs the router of run r also runs the router of run
// r + 1 on the same input. The input changes little from one run to the next, so the best
// experts of that early router are good guesses. The hand-off of run r ranks them as the
// route kernel does, by sigmoid plus bias. Then the shared Prefetcher starts the reads of
// the best guesses behind run r's misses. They read while run r waits and while the GPU runs
// the next command buffer. The real router always picks the experts, so the logits do not
// change. The DeepSeek-V4 runner guesses the same way (ADR-049).
#pragma once

#include <Metal/Metal.hpp>
#include <array>
#include <cstdint>
#include <filesystem>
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
#include "experts/token_groups.hpp"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/dispatch.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"
#include "model/inkling2/config.hpp"
#include "model/inkling2/weights.hpp"

namespace macinfer::inkling2 {

struct GpuRunnerOptions {
    std::int64_t max_context = 4096; // the global runs' caches hold this many positions
    // Bytes for the expert slots. 0: the GPU's recommended working set minus the fixed
    // weights, the caches and work buffers, kWorkingSetMargin, and the caller's RAM below.
    std::uint64_t expert_cache_bytes = 0;
    // RAM that the caller keeps next to the model, which the automatic expert cache leaves
    // free (ADR-077): copies of the rolling state, for example a server's checkpoints, and
    // other bytes, for example a parked conversation. The working set leaves the rest of the
    // RAM to macOS and the other apps, and without this room the caller's copies take from it.
    std::size_t rolling_copies = 0;
    std::uint64_t host_bytes = 0;
    experts::ReaderConfig reader{};
    // One pool for all layers, as the DeepSeek-V4 runner (ADR-052).
    experts::CachePolicyConfig cache_policy{.shared_pool = true};
    // Encode the next command buffer while the GPU runs the current one, behind a gate. Off:
    // encode and submit it after the hand-off. Both ways give the same logits.
    bool encode_ahead = true;
    // During the expert reads, send the GPU an empty kernel each time a read ends, so that
    // it keeps its clocks up. Only with encode_ahead.
    bool keep_gpu_awake = true;
    // Make the memory of every residency set resident at the end of load(). Off: the first
    // command buffer waits for it instead.
    bool warm_up = true;
    // If the memory watch sees that RAM is short, give blocks of the expert cache back to
    // macOS. The cache never gets smaller than kMinCacheBlocks blocks.
    bool shrink_cache = true;
    // The size of the blocks. 0: kCacheBlockBytes.
    std::uint64_t cache_block_bytes = 0;
    experts::MemoryWatchConfig memory_watch{};
    // Guess the experts of the next run and start their reads early.
    bool prefetch = true;
    // The guesses per run. 0: kDefaultGuesses, at most experts_per_token.
    int prefetch_guesses = 0;
    // Read a prompt in passes of up to this many tokens (ADR-074). 1: token by token.
    int prompt_pass_tokens = 2048;
    // A piece of a prompt shorter than this goes token by token. 0: kMinPromptTokens.
    int prompt_min_tokens = 0;
    // For tests: the rows of the experts' scratch of a prompt pass, at least the pass's
    // tokens. 0: kPromptExpertRows.
    int prompt_expert_rows = 0;
    // Run the attention of a prompt pass on the matrix units (ADR-075), where the heads have
    // 128 values and the relative states at most 16. Off: inkling2_attention_pass.
    bool prompt_tiled_attention = true;
    // One expert store per record size (ADR-076): the NVFP4 layers in slots of their record
    // size, the MXFP8 layers in larger ones. Off: one store whose slots have the larger size.
    bool two_slot_sizes = true;
    // Run every product of a prompt pass on float inputs, the experts with the matrix-vector
    // kernels of decode, and the attention with float weights. Slower, but a pass then
    // matches the CPU reference to float32 rounding. With half inputs, a router can pick
    // another expert at a near tie (ADR-074). For tests and comparisons.
    bool prompt_float_inputs = false;
    // Split the attention of a decoded token over its positions (ADR-079). It needs heads of
    // 128 values, at most 32 relative states, and at most 4 query heads per key head. Off:
    // inkling2_attention, one threadgroup per query head.
    bool split_attention = true;
    // The most chunks per key head of the split attention. 0: kAttentionChunks.
    int attention_chunks = 0;
    // For benches: write a GPU timestamp before and after the attention kernel of each
    // decode run, and sum the kernel's time per run in DecodeProfile::run_attention_seconds.
    // Precise timestamps can split an encoder, so a token can run a little slower.
    bool time_attention = false;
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
    double encode_seconds = 0;      // the CPU encoded the command buffers
    // Two more parts of the gaps between command buffers, as in the DeepSeek-V4 runner:
    double wake_seconds = 0;       // from a command buffer's end on the GPU to the CPU's return
    double launch_seconds = 0;     // from the gate's opening or the commit to the GPU's start
    std::uint64_t awake_pings = 0; // empty kernels that kept the GPU awake
    // The GPU time of each command buffer of a token (index 0 to layer_runs), summed.
    std::vector<double> buffer_seconds;
    // With GpuRunnerOptions::time_attention: the attention kernel's GPU time in each run.
    std::vector<double> run_attention_seconds;
};

// The working set that the default expert cache leaves free, for the other GPU allocations
// of macOS and of other programs.
inline constexpr std::uint64_t kWorkingSetMargin = std::uint64_t{2} << 30;

// If RAM is short, the expert cache gives back one block at a time. It keeps at least
// kMinCacheBlocks blocks. A block holds the fewest whole slots that reach its size.
inline constexpr std::uint64_t kCacheBlockBytes = std::uint64_t{1} << 30;
inline constexpr std::size_t kMinCacheBlocks = 2;

// The prefetch guesses per run without GpuRunnerOptions::prefetch_guesses. On the M5 Pro, 6
// of the 8 experts per token decode almost as fast as 8 and read about 12% less from the SSD
// with a 4 GB cache. 4 guesses decode 8% slower (ADR-073).
inline constexpr int kDefaultGuesses = 6;

// A prompt of fewer tokens goes token by token, because a pass of so few costs more than it
// saves. On the M5 Pro, 2 tokens took 0.28 s in a pass and 0.19 s one by one, 4 tokens 0.28 s
// and 0.32 s (ADR-074).
inline constexpr int kMinPromptTokens = 4;

// The split attention of a decoded token gives each key head at most this many chunks of
// positions, each a multiple of 32 positions. With 8 key heads, a dispatch then has up to 128
// threadgroups, enough to keep the reads of a long context in flight (ADR-079).
inline constexpr int kAttentionChunks = 16;

// Where the time of the prompt passes went, summed since reset_profile().
struct PromptProfile {
    std::uint64_t passes = 0;
    std::uint64_t tokens = 0;
    double wall_seconds = 0;
    double attention_gpu_seconds = 0; // the runs' attention command buffers on the GPU
    double experts_gpu_seconds = 0;   // the expert chunks' command buffers on the GPU
    double expert_wait_seconds = 0;   // the hand-offs waited for SSD reads
    double chunk_wait_seconds = 0;    // the CPU waited for the chunk before
    double encode_seconds = 0;        // the CPU encoded the command buffers
    // From the commit or the gate's opening of each command buffer to its start on the GPU.
    // When RAM is short, the GPU waits here while macOS brings back the cache's pages.
    double launch_seconds = 0;
    std::uint64_t lent_bytes = 0; // the largest loan of cache slots for the buffers
};

// One block of the expert cache that went back to macOS.
struct CacheShrink {
    std::uint64_t bytes = 0;        // the block's bytes
    std::uint64_t cache_bytes = 0;  // the cache after the shrink
    double launch_seconds = 0;      // the window's launch waits per token or layer run
    double launch_share = 0;        // their part of the window's time
    std::uint64_t swapin_bytes = 0; // macOS's swap reads during the watch's window
    // The tokens of the sequence when it happened. During a prompt pass, the tokens before
    // the pass.
    std::int64_t position = 0;
    bool prompt = false; // between two layer runs of a prompt pass (ADR-078)
};

class GpuRunner {
public:
    // repack_dir holds experts.json, experts.bin and fixed.safetensors.
    static Result<std::unique_ptr<GpuRunner>> create(const Inkling2Config& config,
                                                     const std::filesystem::path& repack_dir,
                                                     const GpuRunnerOptions& options);
    ~GpuRunner();
    GpuRunner(const GpuRunner&) = delete;
    GpuRunner& operator=(const GpuRunner&) = delete;

    // Decodes the token at position(), writes its logits ([unpadded_vocab_size]) and moves to
    // the next position.
    Status forward(std::int32_t token, std::span<float> logits);
    // Reads the tokens and writes the logits of the last one: in prompt passes of up to
    // GpuRunnerOptions::prompt_pass_tokens tokens, and the rest one by one.
    Status prompt(std::span<const std::int32_t> tokens, std::span<float> logits);
    // Starts a new sequence at position 0.
    void reset();

    std::int64_t position() const { return position_; }

    // The state between calls, for a server that reuses the start of a prompt (ADR-061). The
    // state at a position has two parts:
    //   - Entries: a global run writes the keys and values of position p into row p of its
    //     cache, and never changes that row after that.
    //   - The rolling state: each window run's ring (row p % sliding_window) and the
    //     convolution states of every run. Every token overwrites a part of it in place.
    // Take a copy of the rolling state between calls at position p. If the rows before p stay
    // unchanged, the copy brings the runner back to p: call restore_rolling() with the copy,
    // then read on from p. All of the state lives in shared memory, and no command buffer
    // runs between calls, so the CPU copies it.
    //
    // A row after the position can hold any finite value. The tiled attention of a prompt
    // pass reads some of those rows with a weight of 0 (ADR-075), and 0 times a NaN is NaN. So
    // restore_entries() takes only finite values, for example a saved copy.
    std::uint64_t rolling_bytes() const;
    std::vector<std::byte> save_rolling() const;
    Status restore_rolling(std::span<const std::byte> bytes, std::int64_t position);
    // The rows that reading the positions [from, to) writes into the global caches. Reading
    // from `from` again overwrites them, so a saved copy lets the state go back to `to`.
    std::uint64_t entry_bytes(std::int64_t from, std::int64_t to) const;
    Status save_entries(std::int64_t from, std::int64_t to, std::span<std::byte> out) const;
    Status restore_entries(std::int64_t from, std::int64_t to, std::span<const std::byte> in);

    const Inkling2Config& config() const { return config_; }
    const DecodeProfile& profile() const { return profile_; }
    const PromptProfile& prompt_profile() const { return prompt_profile_; }
    void reset_profile() {
        profile_ = {};
        prompt_profile_ = {};
    }
    // The expert stores: one per record size, or one for all layers (ADR-076).
    std::size_t store_count() const { return stores_.size(); }
    experts::ExpertStore& store(std::size_t i) { return *stores_[i]; }
    const experts::ExpertStore& store(std::size_t i) const { return *stores_[i]; }
    // The counters of all stores together.
    experts::StoreStats expert_stats() const;
    // The slots of all stores, and their bytes before any block went back to macOS.
    std::size_t expert_slots() const;
    std::uint64_t expert_slot_bytes() const;
    // The bytes of the fixed weights in Metal buffers, and of the caches and work buffers.
    std::uint64_t fixed_bytes() const { return fixed_bytes_; }
    std::uint64_t state_bytes() const { return state_bytes_; }
    // The expert cache's bytes now, after the blocks that went back to macOS.
    std::uint64_t expert_cache_bytes() const;
    // The blocks that went back to macOS since the last call.
    std::vector<CacheShrink> take_cache_shrinks() { return std::exchange(shrinks_, {}); }
    // The guesses and how many of the real choices they found. Nothing without prefetch.
    std::optional<experts::PrefetchStats> prefetch_stats() const;

    struct LayerGpu; // the GPU addresses of one layer's weights
    struct RunGpu;   // the GPU addresses of one layer run's caches and states

private:
    GpuRunner(const Inkling2Config& config, metal::Device device, const GpuRunnerOptions& options);

    Status load(const std::filesystem::path& repack_dir);
    Status load_layers();
    Status load_runs();
    // The relative profiles of a layer transposed, for the tiled attention (ADR-075).
    Result<MTL::GPUAddress> load_rel_profiles(int layer);
    Status load_work_buffers();
    Status open_store(const std::filesystem::path& repack_dir);
    Result<MTL::Buffer*> new_buffer(std::size_t bytes, std::string_view label);
    MTL::GPUAddress work(std::string_view name) const;
    template <class T> MTL::GPUAddress param(const T& value);
    void dispatch(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                  std::initializer_list<MTL::GPUAddress> args, std::size_t groups,
                  std::size_t threads = 256);
    void dispatch(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                  std::initializer_list<MTL::GPUAddress> args, MTL::Size groups,
                  std::size_t threads);
    void dispatch_specialized(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                              std::span<const metal::FunctionConstant> constants,
                              std::initializer_list<MTL::GPUAddress> args, std::size_t groups,
                              std::size_t threads = 256);
    void dispatch_specialized(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                              std::span<const metal::FunctionConstant> constants,
                              std::initializer_list<MTL::GPUAddress> args, MTL::Size groups,
                              std::size_t threads);

    // The steps of a token (gpu_runner.cpp explains each).
    void encode_copy(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress from, MTL::GPUAddress to,
                     std::size_t count);
    void encode_matvec(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress w, std::uint32_t rows,
                       std::uint32_t cols, MTL::GPUAddress x, MTL::GPUAddress y);
    void encode_norm(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress x, MTL::GPUAddress weight,
                     MTL::GPUAddress out, std::uint32_t rows, float eps);
    void encode_message_gate(MTL4::ComputeCommandEncoder* e, const LayerGpu& g, int gate,
                             MTL::GPUAddress x, MTL::GPUAddress message);
    void encode_pass_start(MTL4::ComputeCommandEncoder* e, int run);
    void encode_attention(MTL4::ComputeCommandEncoder* e, int run);
    void encode_routed(MTL4::ComputeCommandEncoder* e, int run);
    void encode_head(MTL4::ComputeCommandEncoder* e);
    // Encodes command buffer `index` of the token (0 to layer_runs) and submits it. If gate
    // is not 0, the GPU starts it when gate_ reaches that value.
    Result<std::uint64_t> encode_and_submit(int index, std::uint64_t gate);
    // Reads the router's choice of run `run`, gets the experts' slots and writes the
    // products. The next command buffer reads the slots, so they stay until the timeline
    // reaches use_until. With prefetch, it also starts the reads of the next run's guesses.
    Status hand_off(int run, std::uint64_t use_until, bool keep_awake);
    // Ranks the early router's logits of run `run` and gives them to the prefetcher.
    void guess(int run, std::uint64_t completed_value);
    void ping_gpu();
    Status warm_up();
    // Gives the memory watch the time of a decode token or of a prompt pass's layer run, its
    // launch waits, and the swap reads since the last call. If the watch asks for it, gives a
    // block of the cache back. No command buffer may run on the queue during the call.
    void observe_memory(double token_seconds, double launch_seconds);

    // Prompt passes (gpu_runner_prompt.cpp, ADR-074). In this runner a "pass" without
    // "prompt" is a pass of the loop, so these names say "prompt".
    // Places the buffers of a prompt pass of `tokens` tokens at offsets of one block of
    // memory, and returns its size.
    std::uint64_t layout_prompt(std::uint32_t tokens);
    // Counts the most blocks and message sources that a token's runs hold at a time.
    void count_prompt_sources();
    // The longest pass up to `tokens` whose buffers fit into the slots that the cache can
    // lend: half of its slots, in one buffer of the pool. 0 below kMinPromptTokens.
    std::uint32_t largest_prompt(std::uint32_t tokens);
    std::uint32_t min_prompt_tokens() const;
    // True when the passes run their attention on the matrix units (ADR-075).
    bool tiled_attention() const;
    // True when decode splits its attention over the positions (ADR-079), and the most chunks
    // per key head.
    bool split_attention() const;
    int attention_chunks() const;
    std::size_t staged_rows(std::uint32_t tokens) const;
    MTL::GPUAddress prompt_address(std::string_view name) const;
    template <class T> T* prompt_data(std::string_view name) const;
    Status run_prompt(std::span<const std::int32_t> tokens, std::span<float> logits);
    void encode_prompt_loop_start(MTL4::ComputeCommandEncoder* e, int run, std::uint32_t t);
    void encode_prompt_message_gate(MTL4::ComputeCommandEncoder* e, const LayerGpu& g, int gate,
                                    MTL::GPUAddress x, MTL::GPUAddress message, std::uint32_t t);
    void encode_prompt_attention(MTL4::ComputeCommandEncoder* e, int run, std::uint32_t t);
    void encode_prompt_run_end(MTL4::ComputeCommandEncoder* e, int run, std::uint32_t t);
    void encode_prompt_head(MTL4::ComputeCommandEncoder* e, std::uint32_t t);
    Status prompt_hand_off(int run, std::uint32_t t);
    Status encode_prompt_experts(MTL4::ComputeCommandEncoder* e, int run, std::size_t first,
                                 std::size_t end, std::span<const MTL::GPUAddress> slots);
    void encode_prompt_half_experts(MTL4::ComputeCommandEncoder* e, int run, std::size_t first,
                                    std::size_t end, std::span<const MTL::GPUAddress> slots);
    void encode_prompt_float_experts(MTL4::ComputeCommandEncoder* e, int run, std::size_t first,
                                     std::size_t end, std::span<const MTL::GPUAddress> slots);
    void prompt_prefetch(int run, std::uint32_t t);
    // Adds the GPU times of a pass's command buffers to the profile, and returns the sum of
    // their launch waits.
    double take_prompt_timings(const std::vector<metal::GpuTiming>& timings);
    void encode_matmul(MTL4::ComputeCommandEncoder* e, std::string_view kernel, MTL::GPUAddress w,
                       MTL::GPUAddress scales, std::uint32_t rows, std::uint32_t cols,
                       MTL::GPUAddress x, MTL::GPUAddress y, std::uint32_t tokens,
                       std::uint32_t y_stride, float factor = 1.0f);
    void encode_to_half(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress x, MTL::GPUAddress out,
                        std::size_t count);

    Inkling2Config config_;
    GpuRunnerOptions options_;
    metal::Device device_;
    std::optional<metal::PipelineCache> pipelines_;
    std::optional<metal::CommandQueue> queue_;
    std::optional<metal::CommandQueue> awake_queue_;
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
    std::optional<SafetensorsFile> fixed_;
    const TensorInfo* embed_ = nullptr;
    std::vector<LayerGpu> layers_;
    std::vector<RunGpu> runs_;
    // The expert stores, the NVFP4 one first, and for each model layer its store and its place
    // in that store's index (ADR-076). A prompt pass borrows its buffers from store 0.
    struct LayerStore {
        std::size_t store = 0;
        int local = 0;
    };
    std::vector<std::unique_ptr<experts::ExpertStore>> stores_;
    std::vector<LayerStore> layer_stores_;
    std::vector<std::uint64_t> store_expert_bytes_; // the bytes of all experts of each store
    // The weights outside the layers.
    MTL::GPUAddress embed_norm_ = 0;   // BF16 [hidden]
    MTL::GPUAddress final_norm_ = 0;   // BF16 [hidden]
    MTL::GPUAddress output_query_ = 0; // F32 [hidden]
    MTL::GPUAddress head_ = 0;         // BF16 [vocab][hidden], tokens in the first unpadded rows
    MTL::GPUAddress message_queries_ =
        0; // F32 [loop layers][4][hidden]: query, key, value, experts
    std::uint64_t fixed_bytes_ = 0;
    std::uint64_t state_bytes_ = 0;
    std::int64_t position_ = 0;
    // The block sums that the GPU holds while the command buffers of a token are encoded:
    // the encoding runs ahead of the GPU, in the same order.
    int block_count_ = 0;
    int start_block_count_ = 0;         // at the start of the loop
    int message_count_ = 0;             // the sources of the messages of the current pass
    std::vector<std::int32_t> experts_; // the router's choice at the last hand-off
    DecodeProfile profile_;
    // With GpuRunnerOptions::time_attention: two timestamps per run, and the seconds of a tick.
    NS::SharedPtr<MTL4::CounterHeap> timestamps_;
    double tick_seconds_ = 0;
    NS::SharedPtr<MTL::SharedEvent> gate_;
    std::uint64_t gate_value_ = 0;
    // (timeline value, host seconds) of the token's command buffers: when each one was free to
    // start, and when the CPU's wait for it returned. The profile's launch and wake times.
    using TimedValue = std::pair<std::uint64_t, double>;
    std::vector<TimedValue> allowed_;
    std::vector<TimedValue> resumed_;
    experts::MemoryWatch watch_;
    std::vector<CacheShrink> shrinks_;
    std::uint64_t swapins_ = 0;                // macOS's swap reads since boot, at the last token
    bool counters_ = false;                    // the memory counters can be read
    std::vector<std::size_t> min_cache_slots_; // per store: shrink() keeps this many slots
    std::vector<std::unique_ptr<experts::Prefetcher>> prefetchers_; // per store, with prefetch
    std::vector<float> guess_scores_; // the guessed run's ranking score of each expert
    // Prompt passes: the slots that the pass borrows and its buffers' offsets in them. Then
    // the groups of its tokens by expert at the last hand-off, and the rows of the experts'
    // scratch. The most blocks and message sources of a token size the per-token rows.
    experts::SlotLoan prompt_loan_{};
    std::unordered_map<std::string, std::uint64_t, StringHash, std::equal_to<>> prompt_offsets_;
    experts::TokenGroups prompt_groups_;
    std::uint32_t prompt_scratch_rows_ = 0;
    std::uint32_t prompt_capacity_ = 0; // the longest pass that the pool's blocks hold
    int most_blocks_ = 0;
    int most_messages_ = 0;
    PromptProfile prompt_profile_;
    // (timeline value, host seconds) of a pass's command buffers whose timings did not arrive
    // yet: when the CPU committed each attention command buffer or opened each expert chunk's
    // gate.
    std::vector<TimedValue> prompt_allowed_;
};

} // namespace macinfer::inkling2
