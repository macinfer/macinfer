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
    const Qwen4Config& config() const;
    // The bytes of the weights that stay in GPU memory, and of the expert cache.
    std::uint64_t fixed_bytes() const;
    std::uint64_t cache_bytes() const;
    experts::StoreStats store_stats() const;

private:
    struct Impl;
    explicit GpuRunner(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace macinfer::qwen4
