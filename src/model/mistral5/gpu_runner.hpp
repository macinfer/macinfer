// Mistral 5 (NemoChonk Nano and Flash) decode on the GPU (design doc: Expert streaming; Kernels).
//
// Reads a repack (weights.hpp): fixed.safetensors stays in GPU memory, and routed MXFP4 experts of
// the MoE sublayers stream from experts.bin through experts::ExpertStore. Dense FFN sublayers and
// mixer-only blocks run from fixed.safetensors with no expert store traffic.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "experts/cache_watch.hpp"
#include "experts/expert_store.hpp"
#include "model/mistral5/config.hpp"

namespace macinfer::mistral5 {

struct GpuRunnerOptions {
    // Expert cache budget in bytes. 0 uses Metal's working set minus fixed weights, state, and a
    // 2 GiB margin, capped at all experts.
    std::uint64_t cache_bytes = 0;
    // Extra host RAM reserved for caller rolling state copies and parked conversations.
    std::size_t rolling_copies = 0;
    std::uint64_t host_bytes = 0;
    // Maximum context length, capped by config.max_position_embeddings.
    std::int64_t max_context = 8192;
    // Path to engine.metallib. Empty calls find_metallib().
    std::filesystem::path metallib;
    // Warm up Metal residency sets during open().
    bool warm_up = true;
    // Shrink expert cache blocks if macOS swaps.
    bool shrink_cache = true;
    std::uint64_t cache_block_bytes = 0;
    experts::MemoryWatchConfig memory_watch{};
    // Prefetch the next MoE block's guessed experts while the current block runs.
    bool prefetch = true;
    // Number of guesses per block to prefetch (0: experts_per_token).
    int prefetch_guesses = 0;
    // Maximum tokens per batched prompt pass (0 uses kDefaultPromptPassTokens; 1 runs token by
    // token).
    int prompt_pass_tokens = 0;
    // Score/logit bonus added to resident experts during routing (0 keeps the exact model).
    float cache_bonus = 0.0f;
};

inline constexpr std::uint64_t kCacheBlockBytes = std::uint64_t{512} << 20;
inline constexpr std::size_t kMinCacheBlocks = 2;
inline constexpr int kDefaultPromptPassTokens = 512;

struct DecodeProfile {
    std::uint64_t tokens = 0;
    std::uint64_t submits = 0;
    double wall_seconds = 0;
    double gpu_busy_seconds = 0;
    double gpu_wait_seconds = 0;
    double expert_wait_seconds = 0;
    std::uint64_t expert_hits = 0;
    std::uint64_t expert_misses = 0;
};

class GpuRunner {
public:
    // model_dir holds params.json (or config.json) and the repack in model_dir/macinfer.
    static Result<std::unique_ptr<GpuRunner>> open(const std::filesystem::path& model_dir,
                                                   const GpuRunnerOptions& options = {});
    ~GpuRunner();
    GpuRunner(const GpuRunner&) = delete;
    GpuRunner& operator=(const GpuRunner&) = delete;

    // Reads one token at the next position and returns its logits [vocab_size].
    Result<std::span<const float>> decode(std::int32_t token);

    // Reads tokens in sequence and returns the logits of the last token.
    Result<std::span<const float>> prompt(std::span<const std::int32_t> tokens);

    // Resets rolling state and position to 0.
    void reset();

    // Rolling state (GDP conv and recurrent state) and append-only entries (Sparse MQA K, V, and
    // DSA indexer keys) for prompt reuse in `macinfer serve`.
    std::vector<std::byte> save_rolling() const;
    Status restore_rolling(std::span<const std::byte> bytes, std::int64_t position);
    std::uint64_t entry_bytes(std::int64_t from, std::int64_t to) const;
    Status save_entries(std::int64_t from, std::int64_t to, std::span<std::byte> out) const;
    Status restore_entries(std::int64_t from, std::int64_t to, std::span<const std::byte> in);

    std::int64_t position() const;
    std::int64_t max_context() const;
    const Mistral5Config& config() const;
    std::uint64_t fixed_bytes() const;
    std::uint64_t cache_bytes() const;
    std::vector<experts::CacheShrink> take_cache_shrinks();
    experts::StoreStats store_stats() const;
    DecodeProfile profile() const;
    void reset_profile();

private:
    struct Impl;
    explicit GpuRunner(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace macinfer::mistral5
