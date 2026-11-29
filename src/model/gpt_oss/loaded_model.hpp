// The memory of one gpt-oss model, opened once for a runner (design doc: Architecture,
// Expert streaming, "Pool size").
//
// Both runners need the same six parts: the config, the fixed weights in shared Metal
// buffers, the expert store with its slot pool, the KV cache, the RoPE tables and the decode
// plan. load_model() opens them in that order. It sizes the expert pool from the part of the
// GPU working set that the other parts leave. The CPU runner (cpu_runner.hpp) runs CPU math
// on this memory, and the GPU runner (gpu_runner.hpp) runs the kernels on it. The CPU and the
// GPU share the RAM, so both read the same bytes.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>

#include "core/error.hpp"
#include "experts/expert_store.hpp"
#include "metal/device.hpp"
#include "model/gpt_oss/config.hpp"
#include "model/gpt_oss/plan.hpp"
#include "model/gpt_oss/rope.hpp"
#include "model/kv_cache.hpp"
#include "model/weights.hpp"

namespace macinfer::gpt_oss {

struct ModelLoadOptions {
    std::filesystem::path repacked{};     // the macinfer-repack output; empty: <model>/macinfer
    std::int64_t max_context = 4096;      // the KV cache holds this many positions
    std::int64_t max_chunk = 1;           // the most tokens in one pass
    std::int64_t kv_row_multiple = 1;     // the KV cache rounds its rows up to this (ADR-039)
    std::uint64_t expert_cache_bytes = 0; // 0: as many experts as fit in the GPU working set
    // Slots that prefetch always leaves to the next acquire(), counted in steps of experts:
    // 1 keeps the experts of one token (experts_per_token slots). 0 without prefetch.
    int prefetch_reserve_steps = 0;
    experts::ReaderConfig reader{}; // the threads and the chunk size of the SSD reads
    PlanOptions plan{};
    // The bytes of the work buffers that the runner allocates after the load, from the
    // configuration and the plan. The automatic expert cache leaves room for them (ADR-040).
    std::function<std::uint64_t(const GptOssConfig&, const ForwardPlan&)> workspace_bytes{};
};

struct LoadedModel {
    GptOssConfig config;
    WeightStore weights;
    KvCache kv; // keys and values in float32
    std::unique_ptr<experts::ExpertStore> store;
    Rope rope;
    ForwardPlan plan;
};

// If the expert pool holds fewer than two steps of experts, load_model() fails with
// OutOfMemory.
Result<LoadedModel> load_model(const metal::Device& device, const std::filesystem::path& model_dir,
                               const ModelLoadOptions& options);

} // namespace macinfer::gpt_oss
