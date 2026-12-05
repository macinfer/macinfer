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
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

#include "core/error.hpp"
#include "experts/expert_store.hpp"
#include "model/qwen4/config.hpp"

namespace macinfer::qwen4 {

struct GpuRunnerOptions {
    // The RAM of the expert cache. 0: what is left of Metal's working set after the fixed
    // weights, the state and a 2 GiB margin, at most all experts.
    std::uint64_t cache_bytes = 0;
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
};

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
    std::uint64_t awake_pings = 0;  // empty kernels that kept the GPU awake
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

    // Back to position 0, with empty caches and states.
    void reset();

    std::int64_t position() const;
    // The longest context: the option, capped by the model's max_position_embeddings.
    std::int64_t max_context() const;
    const Qwen4Config& config() const;
    // The bytes of the weights that stay in GPU memory, and of the expert cache.
    std::uint64_t fixed_bytes() const;
    std::uint64_t cache_bytes() const;
    experts::StoreStats store_stats() const;
    DecodeProfile profile() const;
    void reset_profile();

private:
    struct Impl;
    explicit GpuRunner(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace macinfer::qwen4
