// Qwen 4 decode on the GPU (design doc: Expert streaming; Kernels), milestone 11. It runs
// one token at a time with the kernels of kernels/qwen4_*.h, step for step as the CPU
// reference in this folder computes it.
//
// It reads a repack (weights.hpp): the dense weights of fixed.safetensors go into GPU memory
// once, the experts stream from experts.bin through the shared expert store
// (experts/expert_store.hpp), and the n-gram table stays in ngram.safetensors. For each token
// the CPU reads the embedding row and the n-gram rows from the mapped files.
//
// A token runs one command buffer per layer: the experts of the layer before, then this
// layer's n-gram step, attention block and router. The CPU waits for the router's picks,
// asks the store for those experts, and goes on. A last command buffer runs the last layer's
// experts, the last mix of the streams and the output head.
//
// The attention keeps its keys and values in bfloat16, and the indexer its keys rounded to
// bfloat16, as the CPU reference does with bf16_kv_cache.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "experts/cache_watch.hpp"
#include "experts/expert_store.hpp"
#include "model/qwen4/config.hpp"

namespace macinfer::qwen4 {

struct GpuRunnerOptions {
    // The RAM of the expert cache. 0: what is left of Metal's working set after the fixed
    // weights, the state, a 2 GiB margin and the caller's RAM below, at most all experts.
    std::uint64_t cache_bytes = 0;
    // RAM that the caller keeps next to the model, which the automatic expert cache leaves
    // free, as in the Inkling-2-Mini runner (ADR-077): copies of the rolling state, for example
    // a server's checkpoints, and other bytes, for example a parked conversation. Without this
    // room the caller's copies take RAM from macOS and the other apps.
    std::size_t rolling_copies = 0;
    std::uint64_t host_bytes = 0;
    // The longest context, which sets the size of the attention caches. The model's
    // max_position_embeddings caps it.
    std::int64_t max_context = 8192;
    // engine.metallib. Empty: find_metallib().
    std::filesystem::path metallib;
    // Prefetch: each layer also runs the next layer's router on its own expert input, and the
    // CPU starts the reads of the likeliest guessed experts a layer early.
    bool prefetch = true;
    // The guesses per layer that prefetch reads, the likeliest first. 0: all experts_per_token.
    // The first guesses are right most often: on the M5 Pro 85% of the first, 68% of the
    // fourth, 34% of the eighth. Four saved as much waiting as eight, with 60% fewer reads.
    int prefetch_guesses = 4;
    // Encode ahead: the CPU encodes the next command buffer while the GPU runs one, and
    // releases it once the experts are in their slots.
    bool encode_ahead = true;
    // Keep the GPU awake: while the CPU waits for expert reads, it sends an empty kernel on a
    // second queue each time a read ends, as the DeepSeek-V4 runner does (ADR-051). An idle
    // GPU lowers its clocks, and then needs about 0.3 ms to start the next command buffer.
    // Only with encode_ahead, where the next command buffer waits at its gate.
    bool keep_gpu_awake = true;
    // GPU timestamps between the parts of each layer, for DecodeProfile::part_seconds. They
    // need one command buffer at a time, so they turn encode_ahead off.
    bool profile_parts = false;
    // Make the memory of every residency set resident at the end of open(). Off: the first
    // command buffer waits for it instead.
    bool warm_up = true;
    // If the memory watch sees that RAM is short, give blocks of the expert cache back to macOS
    // (ADR-056, experts/cache_watch.hpp). The cache keeps at least kMinCacheBlocks blocks.
    bool shrink_cache = true;
    // The size of the blocks that a shrink gives back. 0: kCacheBlockBytes.
    std::uint64_t cache_block_bytes = 0;
    experts::MemoryWatchConfig memory_watch{};
    // Prompt passes: prompt() reads up to this many tokens per pass, each layer for all of them
    // at once. 0 or 1 reads a prompt token by token.
    int prompt_pass_tokens = 2048;
    // A piece of a prompt with fewer tokens goes token by token. At least 2.
    int prompt_min_tokens = 4;
    // Every product of a pass on float inputs instead of half inputs for the large ones, so
    // that a pass matches decode to float rounding. For tests.
    bool prompt_float_inputs = false;
    // The most expert rows of one chunk of a pass. 0: 4,096.
    int prompt_expert_rows = 0;
    // Opt-in cache-aware routing for decode (ADR-057): adds cache_bonus to the logit of each
    // cached expert during top-k selection while keeping exact softmax probabilities as weights.
    // 0 keeps the exact router. Prompt passes always use the exact router.
    float cache_bonus = 0.0f;
    // Loads <repack>/predictor.safetensors when present for next-layer expert guesses (ADR-064).
    bool guess_predictor = true;
    // With cache_bonus > 0, ranks next-layer guesses with the bonus on the CPU so prefetch
    // reads only uncached experts that still win with the bonus (ADR-064).
    bool bonus_guesses = true;
};

// Where the time of the prompt passes went, summed since the runner opened.
struct PromptProfile {
    std::uint64_t passes = 0;
    std::uint64_t tokens = 0;
    double wall_seconds = 0;
    double expert_wait_seconds = 0; // the CPU waited for expert reads
    double prepare_seconds = 0;     // the CPU read the embedding and n-gram rows
    double layer_wait_seconds = 0;  // the CPU waited for the layers' command buffers
    double chunk_wait_seconds = 0;  // the CPU waited for expert chunks
    double prefetch_seconds = 0;    // the CPU started the reads of the next layers' guesses
    double launch_seconds = 0;      // from a commit or an opened gate to the GPU's start
    double layer_gpu_seconds = 0;   // the GPU ran the layers' command buffers
    double expert_gpu_seconds = 0;  // the GPU ran the expert chunks
    std::uint64_t chunks = 0;
    std::uint64_t lent_bytes = 0; // the largest loan of the expert cache for a pass
};

// The expert pool is made of blocks of this size, which the memory watch gives back one at a
// time, and it keeps at least kMinCacheBlocks of them. A block holds the fewest whole slots
// that reach its size. A prompt pass's buffers lie in one block, so a block holds the buffers
// of the longest pass that fits.
inline constexpr std::uint64_t kCacheBlockBytes = std::uint64_t{1} << 30;
inline constexpr std::size_t kMinCacheBlocks = 2;

// The parts of a decode step that DecodeProfile::part_seconds times.
enum class DecodePart { Experts, Ngram, Mix, DeltaNet, Attention, Inject, Router, Head, Count };
const char* part_name(DecodePart part);

// Where decode time goes, summed over the tokens since the last reset_profile().
struct DecodeProfile {
    std::uint64_t tokens = 0;
    std::uint64_t submits = 0;
    double wall_seconds = 0;        // inside decode()
    double gpu_busy_seconds = 0;    // the GPU ran the submits
    double gpu_idle_seconds = 0;    // the GPU had nothing to run between two submits
    double gpu_wait_seconds = 0;    // the CPU waited for the GPU
    double expert_wait_seconds = 0; // the CPU waited for expert reads
    double encode_seconds = 0;      // the CPU encoded and submitted
    double prefetch_seconds = 0;    // the CPU started the reads of guessed experts
    // From the commit or the gate's opening of each command buffer to its start on the GPU.
    // When RAM is short, the GPU waits here while macOS brings back the cache's pages.
    double launch_seconds = 0;
    std::uint64_t awake_pings = 0; // empty kernels that kept the GPU awake
    std::uint64_t expert_misses = 0;
    std::uint64_t expert_hits = 0;
    // GPU seconds of each DecodePart, with GpuRunnerOptions::profile_parts.
    std::array<double, static_cast<std::size_t>(DecodePart::Count)> part_seconds{};
};

class GpuRunner {
public:
    // model_dir holds config.json and the repack in model_dir/macinfer.
    static Result<std::unique_ptr<GpuRunner>> open(const std::filesystem::path& model_dir,
                                                   const GpuRunnerOptions& options = {});
    ~GpuRunner();
    GpuRunner(const GpuRunner&) = delete;
    GpuRunner& operator=(const GpuRunner&) = delete;

    // Reads one token at the next position and returns its logits, [vocab_size] floats that
    // stay valid until the next call.
    Result<std::span<const float>> decode(std::int32_t token);

    // Reads the tokens at the next positions, in prompt passes when they are enough, and
    // returns the logits of the last one, as decode() does. A pass computes each layer for all
    // its tokens at once and borrows its buffers from the expert cache.
    Result<std::span<const float>> prompt(std::span<const std::int32_t> tokens);

    // Back to position 0, with empty states. The entries stay: no read uses an entry past the
    // position, and a server's parked conversation keeps its entries in the buffers.
    //
    // After a failed decode() or prompt(), the GPU can still run the failed step's work. The
    // runner then waits for that work at the next call that uses the state (up to 60 s), and
    // starts again at position 0 with cleared states and entries.
    void reset();

    // For tests: after `waits` more waits for a step's command buffers succeed, the next one
    // gives up at once, as a GPU that takes too long would make it. The GPU still runs that
    // work. -1 turns it off.
    void fail_a_wait_after(int waits);

    // Copies of the state for prompt reuse (generate/model_state.hpp). The rolling state is
    // what each token overwrites: the DeltaNet states and convolution rings, the indexer's
    // open groups, the n-gram ring and its token context. A copy saved at position p brings
    // the runner back to p, as long as the entries before p are unchanged. The entries are
    // what each position writes once: the attention layers' keys and values and the indexer's
    // group keys. Call these only between decode() and prompt() calls.
    std::vector<std::byte> save_rolling() const;
    Status restore_rolling(std::span<const std::byte> bytes, std::int64_t position);
    std::uint64_t entry_bytes(std::int64_t from, std::int64_t to) const;
    Status save_entries(std::int64_t from, std::int64_t to, std::span<std::byte> out) const;
    Status restore_entries(std::int64_t from, std::int64_t to, std::span<const std::byte> in);

    std::int64_t position() const;
    // The longest context: the option, capped by the model's max_position_embeddings.
    std::int64_t max_context() const;
    const Qwen4Config& config() const;
    // The bytes of the weights that stay in GPU memory, and of the expert cache now.
    std::uint64_t fixed_bytes() const;
    std::uint64_t cache_bytes() const;
    // The blocks of the expert cache that went back to macOS since the last call.
    std::vector<experts::CacheShrink> take_cache_shrinks();
    experts::StoreStats store_stats() const;
    // The slots of the expert cache that a prompt pass borrows: 0 between calls.
    std::size_t lent_slots() const;
    DecodeProfile profile() const;
    void reset_profile();
    PromptProfile prompt_profile() const;
    bool has_guess_predictor() const;

private:
    struct Impl;
    explicit GpuRunner(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace macinfer::qwen4
