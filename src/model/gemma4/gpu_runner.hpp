// The Gemma 4 forward pass on Metal 4 (design doc: Kernels; Expert streaming; ADR-099).
//
// Runs google/gemma-4-26B-A4B-it from its macinfer-repack folder (fixed.safetensors +
// experts.bin + experts.json):
//   - Fixed weights (embeddings, norms, attention, dense MLPs, routers) stay in shared Metal
//     buffers. Tied lm_head reuses embed_tokens.weight directly.
//   - Routed BF16 experts stream through experts::ExpertStore with F_NOCACHE reads and GPU
//     timeline safety.
//   - KV caches live in bfloat16: ring buffers of sliding_window rows on the 25 sliding
//     layers and linear buffers of max_context rows on the 5 global layers.
//   - Decode runs fused BF16 expert gate_up+GeGLU and down+accumulate kernels with one
//     CPU-GPU hand-off per layer. Prompt passes process chunks with batched BF16 matmul and
//     expert token grouping so each expert loads at most once per chunk.
#pragma once

#include <Metal/Metal.hpp>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "core/error.hpp"
#include "experts/cache_watch.hpp"
#include "experts/expert_store.hpp"
#include "experts/memory_watch.hpp"
#include "experts/prefetcher.hpp"
#include "generate/model_state.hpp"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/dispatch.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"
#include "model/gemma4/config.hpp"

namespace macinfer::gemma4 {

struct GpuRunnerOptions {
    std::filesystem::path metallib{};     // empty: find_metallib()
    std::filesystem::path repacked{};     // empty: <model_dir>/macinfer
    std::int64_t max_context = 4096;      // max total sequence length
    std::uint64_t expert_cache_bytes = 0; // 0: automatic from GPU working set
    std::int64_t prefill_chunk = 128;     // max prompt tokens per batched pass
    // Reserved host RAM when automatic cache sizing runs inside macinfer serve.
    std::size_t rolling_copies = 0;
    std::uint64_t host_bytes = 0;
    // One shared pool across all layers, matching DeepSeek-V4 and Inkling-2 (ADR-052).
    experts::CachePolicyConfig cache_policy{.shared_pool = true};
    // Vectorized bfloat4 split-KV decode attention for head_dim multiples of 128 (ADR-079).
    bool split_attention = true;
    // Wire residency sets once at open() so the first prompt does not stall (ADR-056).
    bool warm_up = true;
    // Return cache blocks to macOS when MemoryWatch detects swap pressure (ADR-056).
    bool shrink_cache = true;
    std::uint64_t cache_block_bytes = 0; // 0: 512 MiB default when cache fits multiple blocks
    experts::MemoryWatchConfig memory_watch{};
    bool encode_ahead = true;
    bool keep_gpu_awake = true;
    bool prefetch = false;
    int prefetch_guesses = 0; // 0: default (2)
    experts::ReaderConfig reader{};
};

class GpuRunner {
public:
    static Result<std::unique_ptr<GpuRunner>> open(const metal::Device& device,
                                                   const std::filesystem::path& model_dir,
                                                   const GpuRunnerOptions& options = {});
    ~GpuRunner();

    // Processes tokens at the next positions and returns logits for the last token
    // ([vocab_size] floats in shared GPU memory, valid until the next step() or reset()).
    Result<std::span<const float>> step(std::span<const std::int32_t> tokens);

    // Resets the KV cache to position 0 for a new sequence.
    void reset();

    // Prefix checkpoint and KV state hooks for macinfer serve (generate/model_state.hpp).
    std::vector<std::byte> save_rolling() const;
    Status restore_rolling(std::span<const std::byte> bytes, std::int64_t position);
    std::uint64_t entry_bytes(std::int64_t from, std::int64_t to) const;
    Status save_entries(std::int64_t from, std::int64_t to, std::span<std::byte> dst) const;
    Status restore_entries(std::int64_t from, std::int64_t to, std::span<const std::byte> src);
    generate::ModelState model_state();

    const Gemma4Config& config() const { return config_; }
    std::int64_t position() const { return position_; }
    std::int64_t max_context() const { return max_context_; }
    experts::StoreStats expert_stats() const { return store_->stats(); }
    std::optional<experts::PrefetchStats> prefetch_stats() const {
        if (!prefetcher_) {
            return std::nullopt;
        }
        return prefetcher_->stats();
    }
    metal::QueueStats queue_stats() const { return queue_->stats(); }
    std::uint64_t fixed_bytes() const { return fixed_bytes_; }
    std::uint64_t expert_cache_bytes() const { return store_->pool().live_bytes(); }
    std::size_t expert_cache_slots() const { return store_->pool().live_slots(); }
    std::vector<experts::CacheShrink> take_cache_shrinks() { return cache_watch_.take_shrinks(); }

private:
    struct LayerGpuWeights {
        MTL::GPUAddress input_norm = 0;
        MTL::GPUAddress post_attn_norm = 0;
        MTL::GPUAddress pre_ff_norm = 0;
        MTL::GPUAddress post_ff_norm = 0;
        MTL::GPUAddress post_ff_norm_1 = 0;
        MTL::GPUAddress pre_ff_norm_2 = 0;
        MTL::GPUAddress post_ff_norm_2 = 0;

        MTL::GPUAddress wq = 0;
        MTL::GPUAddress wk = 0;
        MTL::GPUAddress wv = 0;
        MTL::GPUAddress wo = 0;
        MTL::GPUAddress q_norm = 0;
        MTL::GPUAddress k_norm = 0;

        MTL::GPUAddress mlp_gate = 0;
        MTL::GPUAddress mlp_up = 0;
        MTL::GPUAddress mlp_down = 0;

        MTL::GPUAddress router_proj = 0;
        MTL::GPUAddress router_scale = 0;
        MTL::GPUAddress per_expert_scale = 0;

        float layer_scalar = 1.0f;
    };

    struct KvLayer {
        NS::SharedPtr<MTL::Buffer> k;
        NS::SharedPtr<MTL::Buffer> v;
        std::uint32_t ring = 0; // >0 for sliding ring, 0 for linear global cache
    };

    struct Pipelines {
        MTL::ComputePipelineState* embed = nullptr;
        MTL::ComputePipelineState* rms_norm = nullptr;
        MTL::ComputePipelineState* rope = nullptr;
        MTL::ComputePipelineState* matvec_bf16 = nullptr;
        MTL::ComputePipelineState* matmul_bf16 = nullptr;
        MTL::ComputePipelineState* matmul2d_bf16_f32 = nullptr;
        MTL::ComputePipelineState* geglu_separate = nullptr;
        MTL::ComputePipelineState* geglu_chunked = nullptr;
        MTL::ComputePipelineState* router_prep = nullptr;
        MTL::ComputePipelineState* router_topk = nullptr;
        MTL::ComputePipelineState* experts_gate_up_geglu = nullptr;
        MTL::ComputePipelineState* experts_down_ranked = nullptr;
        MTL::ComputePipelineState* experts_reduce = nullptr;
        MTL::ComputePipelineState* experts_down_accum = nullptr;
        MTL::ComputePipelineState* gather_rows = nullptr;
        MTL::ComputePipelineState* scatter_weighted_add = nullptr;
        MTL::ComputePipelineState* zero = nullptr;
        MTL::ComputePipelineState* add_inplace = nullptr;
        MTL::ComputePipelineState* add_scale = nullptr;
        MTL::ComputePipelineState* softcap = nullptr;
        MTL::ComputePipelineState* kv_store = nullptr;
        MTL::ComputePipelineState* attention = nullptr;
        MTL::ComputePipelineState* attention_split = nullptr;
        MTL::ComputePipelineState* attention_merge = nullptr;
        MTL::ComputePipelineState* noop = nullptr;
    };

    GpuRunner() = default;

    Status warm_up();
    void observe_memory(double token_seconds, double launch_seconds);
    bool can_split_attention(int layer, std::uint32_t start_pos) const;
    Result<std::uint64_t> encode_decode_segment(int index, std::uint32_t start_pos,
                                                std::uint64_t gate);
    void ping_gpu();
    Result<std::span<const float>> run_decode_token(std::int32_t token_id);
    Result<std::span<const float>> run_prompt_chunk(std::span<const std::int32_t> tokens);

    void encode_linear(MTL4::ComputeCommandEncoder* enc, MTL::GPUAddress w, MTL::GPUAddress x,
                       MTL::GPUAddress y, std::uint32_t rows, std::uint32_t cols,
                       std::uint32_t tokens);
    void encode_layer_attn_router(MTL4::ComputeCommandEncoder* enc, int layer, std::uint32_t tokens,
                                  std::uint32_t start_pos);
    void encode_layer_dense_mlp(MTL4::ComputeCommandEncoder* enc, int layer, std::uint32_t tokens);
    void encode_layer_pre_moe(MTL4::ComputeCommandEncoder* enc, int layer, std::uint32_t tokens,
                              std::uint32_t start_pos);
    void encode_layer_post_moe(MTL4::ComputeCommandEncoder* enc, int layer, std::uint32_t tokens);
    void encode_final_head(MTL4::ComputeCommandEncoder* enc, std::uint32_t tokens);

    Gemma4Config config_;
    std::int64_t max_context_ = 0;
    std::int64_t prefill_chunk_ = 128;
    std::int64_t position_ = 0;
    std::uint64_t expert_cache_bytes_ = 0;
    std::uint64_t part_offset_gate_up_ = 0;
    std::uint64_t part_offset_down_ = 0;

    std::unique_ptr<metal::CommandQueue> queue_;
    std::unique_ptr<metal::CommandQueue> awake_queue_;
    bool encode_ahead_ = true;
    bool split_attention_ = true;
    bool shrink_cache_ = true;
    NS::SharedPtr<MTL::SharedEvent> gate_;
    std::uint64_t gate_value_ = 0;
    std::unique_ptr<metal::PipelineCache> pipelines_cache_;
    Pipelines p_;
    std::unique_ptr<metal::ParamArena> params_;
    NS::SharedPtr<MTL4::ArgumentTable> arg_table_;
    std::unique_ptr<metal::ResidencySet> residency_;
    std::unique_ptr<experts::ExpertStore> store_;
    std::unique_ptr<experts::Prefetcher> prefetcher_;
    experts::CacheWatch cache_watch_;
    std::size_t min_cache_slots_ = 0;
    std::uint64_t fixed_bytes_ = 0;
    std::vector<std::pair<std::uint64_t, double>> allowed_;

    // Fixed weight buffers (kept alive and resident).
    std::vector<NS::SharedPtr<MTL::Buffer>> fixed_buffers_;
    MTL::GPUAddress embed_addr_ = 0;
    MTL::GPUAddress final_norm_addr_ = 0;
    MTL::GPUAddress head_addr_ = 0;
    std::vector<LayerGpuWeights> layers_;

    // Cached RoPE inverse frequencies (sliding and full).
    NS::SharedPtr<MTL::Buffer> sliding_inv_freq_;
    NS::SharedPtr<MTL::Buffer> full_inv_freq_;
    std::uint32_t sliding_rotated_ = 0;
    std::uint32_t full_rotated_ = 0;

    // KV caches (bfloat16).
    std::vector<KvLayer> kv_;

    // Work buffers (sized for up to prefill_chunk_ tokens).
    NS::SharedPtr<MTL::Buffer> token_ids_buf_;
    NS::SharedPtr<MTL::Buffer> residual_buf_;
    NS::SharedPtr<MTL::Buffer> work_buf_;
    NS::SharedPtr<MTL::Buffer> q_buf_;
    NS::SharedPtr<MTL::Buffer> k_buf_;
    NS::SharedPtr<MTL::Buffer> v_buf_;
    NS::SharedPtr<MTL::Buffer> attn_ctx_buf_;
    NS::SharedPtr<MTL::Buffer> attn_partials_buf_;
    NS::SharedPtr<MTL::Buffer> attn_out_buf_;
    NS::SharedPtr<MTL::Buffer> mlp_gate_buf_;
    NS::SharedPtr<MTL::Buffer> mlp_up_buf_;
    NS::SharedPtr<MTL::Buffer> mlp_out_buf_;
    NS::SharedPtr<MTL::Buffer> router_logits_buf_;
    NS::SharedPtr<MTL::Buffer> router_idx_buf_;
    NS::SharedPtr<MTL::Buffer> router_weights_buf_;
    NS::SharedPtr<MTL::Buffer> guess_work_buf_;
    NS::SharedPtr<MTL::Buffer> guess_logits_buf_;
    NS::SharedPtr<MTL::Buffer> moe_in_buf_;
    NS::SharedPtr<MTL::Buffer> moe_out_buf_;
    NS::SharedPtr<MTL::Buffer> expert_slots_buf_;
    NS::SharedPtr<MTL::Buffer> expert_act_buf_;
    NS::SharedPtr<MTL::Buffer> expert_out_buf_;
    // Prompt MoE scratch buffers (sized for prefill_chunk_ tokens).
    NS::SharedPtr<MTL::Buffer> exp_batch_x_buf_;
    NS::SharedPtr<MTL::Buffer> exp_batch_gu_buf_;
    NS::SharedPtr<MTL::Buffer> exp_batch_act_buf_;
    NS::SharedPtr<MTL::Buffer> exp_batch_down_buf_;
    NS::SharedPtr<MTL::Buffer> exp_tok_idx_buf_;
    NS::SharedPtr<MTL::Buffer> exp_tok_w_buf_;
    NS::SharedPtr<MTL::Buffer> logits_buf_;
};

} // namespace macinfer::gemma4
