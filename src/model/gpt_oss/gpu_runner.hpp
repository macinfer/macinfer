// The gpt-oss forward pass on the GPU (design doc: Architecture; Expert streaming,
// "Synchronization per layer"; Kernels; milestone 3; ADR-020).
//
// It walks the decode plan (plan.hpp) as the CPU runner does, but it encodes one Metal
// kernel per step instead of running CPU math. Each segment of the plan becomes one command
// buffer. At the end of a segment the CPU takes over: it reads the experts that the router
// chose, gets their slots from the expert store, which reads from the SSD the experts that
// are not in RAM, and writes the GPU addresses of those slots into the product tables of
// the next segment's expert kernels. The last segment ends with the logits, which the CPU
// reads in place: CPU and GPU share the memory.
//
// A decode pass holds one token. When the expert cache holds every expert, a token runs as
// one command buffer with no hand-off (ADR-023). With a
// smaller cache, the runner prefetches (milestone 6, ADR-026). At the hand-off of layer L,
// the CPU first queues the reads of the layer's misses. Then it queues the reads of its
// guesses for layer L + 1, from the router of layer L + 1 run early on the hidden state of
// layer L. The guesses read while layer L waits and while the GPU runs the next segment.
//
// A prompt goes in passes of up to prefill_chunk tokens (milestone 7, ADR-031). Such a pass
// runs its products on TensorOps with half inputs (kernels/matmul.h). At each hand-off the
// CPU groups the pass's tokens by expert (experts/token_groups.hpp), and the next segment
// runs one matmul per expert on its group. The code of the prompt pass is in
// gpu_runner_prefill.cpp. When the GPU or the cache cannot run such a pass, the prompt goes
// in token by token.
//
// With a trace file, the runner writes the routing of each token (ADR-012, ADR-025): the
// experts that each layer picked, and the guesses of the early routers one and two layers
// ahead. The buffers of the router's choice and of the early routers' scores hold one row
// per layer, so a token's routing stays in memory until the CPU reads it after the token.
#pragma once

#include <Metal/Metal.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/error.hpp"
#include "experts/expert_store.hpp"
#include "experts/prefetcher.hpp"
#include "experts/routing_trace.hpp"
#include "experts/token_groups.hpp"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/dispatch.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"
#include "metal/timestamps.hpp"
#include "model/gpt_oss/loaded_model.hpp"

namespace macinfer::gpt_oss {

// Where the time between two segments goes, summed over all segments so far, in host
// seconds. bench_decode prints it (milestone 4).
struct SegmentTimes {
    std::uint64_t segments = 0;
    double encode_s = 0;  // the CPU encodes a segment: from begin() to submit()
    double launch_s = 0;  // from the moment the GPU may start (commit or gate) to its start
    double wake_s = 0;    // from the GPU's end of the work until the CPU goes on
    double handoff_s = 0; // the router's experts to slots, and the product tables
};

struct GpuRunnerOptions {
    std::filesystem::path metallib{};     // empty: find_metallib()
    std::filesystem::path repacked{};     // the macinfer-repack output folder
    std::int64_t max_context = 4096;      // the KV cache holds this many tokens
    std::uint64_t expert_cache_bytes = 0; // 0: as many experts as fit in the GPU working set
    // The resident fast path (ADR-023): when the expert cache can hold every expert, load
    // them all at open and run each token as one command buffer, with no hand-off to the CPU.
    // false keeps the hand-offs, as with a smaller cache.
    bool resident = true;
    // A precise GPU timestamp after each kernel, for kernel_times(). Each one makes the GPU
    // wait for all earlier work, so the run gets slower: use it to find slow steps only.
    bool kernel_times = false;
    // The reader threads and chunk size for the experts that stream from the SSD. A hand-off
    // often reads one expert alone, and 8 threads with 1 MiB chunks keep 8 reads of it in
    // flight. On the M5 Pro this read 11.5 GB/s instead of 11.1 with a 2 GB cache, and 10.9
    // instead of 9.3 to 10.4 with 4 GB (ADR-024). The reader's own default is 4 threads with
    // 4 MiB chunks.
    experts::ReaderConfig reader{.threads = 8, .chunk_bytes = std::size_t{1} << 20};
    // With a cache that cannot hold every expert, guess the next layer's experts at each
    // hand-off and start their reads early (ADR-006, ADR-026). prefetch_guesses is the
    // number of guesses per layer; 0 means the experts of one token.
    bool prefetch = true;
    int prefetch_guesses = 0;
    // The most prompt tokens in one pass (ADR-031); 1 reads a prompt token by token. The
    // runner also reads it token by token when the GPU has no Metal 4 tensors, when the
    // prefill kernels do not build, or when the expert cache cannot hold one layer's experts.
    // A pass of 2,048 tokens loads each layer's experts once for 2,048 tokens, where 512 needed
    // four loads. With a small expert cache that cut an 8,192-token prompt of gpt-oss-20b on
    // the M5 Pro from 15.5 s to 6.5 s, for about 0.6 GB more buffers (ADR-040).
    std::int64_t prefill_chunk = 2048;
    // For bench_prefill only: the experts of a prompt pass run as the dequantize-to-fp16
    // baseline of milestone 7 (ADR-032). Each expert's MXFP4 matrices become half weights
    // first, and matmul_f16 multiplies them.
    bool prefill_baseline = false;
    // Prompt passes run attention in tiles on TensorOps (ADR-036). false keeps the decode
    // attention kernel in prompt passes too, for tests and benchmarks.
    bool tiled_prompt_attention = true;
    // The routing trace: one JSON line per token (experts/routing_trace.hpp). Empty: none.
    // The trace adds the early routers to the plan: a small matrix-vector product per layer
    // for each guess, which changes no logit.
    std::filesystem::path trace{};
};

// GPU seconds per kind of step, summed over all passes, with kernel_times on.
using KernelTimes = std::map<std::string, double, std::less<>>;

class GpuRunner {
public:
    // device must outlive the runner.
    static Result<std::unique_ptr<GpuRunner>> open(const metal::Device& device,
                                                   const std::filesystem::path& model_dir,
                                                   const GpuRunnerOptions& options);

    // Reads the tokens at the next positions and returns the logits of the last one. Several
    // tokens are a prompt, which goes in passes of up to prefill_chunk() tokens. The span
    // points into GPU memory and stays valid until the next call.
    Result<std::span<const float>> step(std::span<const std::int32_t> tokens);

    // Starts a new sequence: the KV cache forgets every position.
    void reset();

    // Reads every expert into the cache, when the cache can hold them all. A benchmark of the
    // kernels and hand-offs then measures no SSD reads. Fails with OutOfMemory otherwise.
    Status preload();

    // The bytes of the work buffers that a runner with passes of up to `chunk` tokens
    // allocates. The automatic expert cache leaves room for them (ADR-040).
    static std::uint64_t work_buffer_bytes(const GptOssConfig& config, const ForwardPlan& plan,
                                           std::size_t chunk, bool trace, bool baseline);

    const GptOssConfig& config() const { return model_.config; }
    const ForwardPlan& plan() const { return model_.plan; }
    // The experts that the last router chose for the last token, best first.
    const std::vector<int>& last_experts() const { return last_experts_; }
    experts::StoreStats expert_stats() const { return model_.store->stats(); }
    // The guesses per layer, or 0 when the runner does not prefetch: on the resident path,
    // or with prefetch off.
    int prefetch_guesses() const { return prefetch_guesses_; }
    experts::PrefetchStats prefetch_stats() const {
        return prefetcher_ ? prefetcher_->stats() : experts::PrefetchStats{};
    }
    std::size_t expert_slots() const { return model_.store->pool().num_slots(); }
    metal::QueueStats queue_stats() const { return queue_.stats(); }
    const SegmentTimes& segment_times() const { return times_; }
    const KernelTimes& kernel_times() const { return kernel_times_; }
    // True when the runner runs the resident fast path.
    bool resident() const { return resident_; }
    // The most prompt tokens in one pass: 1 when the runner reads a prompt token by token.
    std::size_t prefill_chunk() const { return prefill_chunk_; }
    // True when prompt passes run the tiled attention kernel (ADR-036).
    bool tiled_prompt_attention() const { return tiled_prompt_attention_; }
    std::uint64_t fixed_bytes() const { return model_.weights.total_bytes(); }
    std::uint64_t expert_cache_bytes() const { return model_.store->pool().total_bytes(); }
    std::uint64_t expert_total_bytes() const { return model_.store->index().total_bytes(); }

private:
    GpuRunner(const metal::Device& device, LoadedModel model, metal::PipelineCache pipelines,
              metal::CommandQueue queue, metal::ParamArena params,
              NS::SharedPtr<MTL4::ArgumentTable> table, metal::ResidencySet residency)
        : device_(device), model_(std::move(model)), pipelines_(std::move(pipelines)),
          queue_(std::move(queue)), params_(std::move(params)), table_(std::move(table)),
          residency_(std::move(residency)) {}

    // One shared buffer per activation of the plan, plus the runner's own: the expert down
    // outputs, the RoPE frequencies and the two expert product tables. All join the
    // runner's residency set, which the queue uses with the weights', the slots' and the
    // KV cache's.
    Status create_buffers();
    // One pass over the plan for one token at position kv.length(). prefill marks a prompt
    // token in the trace.
    Status run_pass(std::int32_t token, bool prefill);

    // The prompt pass (ADR-031), in gpu_runner_prefill.cpp.
    // Sets prefill_chunk_ to `chunk` when the GPU and the cache can run a prompt pass: Metal 4
    // tensors, the prefill kernels, and room for one layer's experts. Leaves it at 1 otherwise.
    void enable_prefill(std::size_t chunk);
    // One pass over the plan for the tokens at positions kv.length() and after.
    Status run_prompt_pass(std::span<const std::int32_t> tokens);
    // The hand-off of a prompt pass: groups the pass's tokens by the experts of `layer`, gets
    // the experts' slots, and writes the row lists of the next segment's expert steps.
    Status prompt_hand_off(int layer, std::uint64_t use_until);
    // Y = X W^T + bias on TensorOps, for the pass's rows of activation x. It reads x's half
    // copy, and writes y_name at the address y.
    Status encode_matmul_bf16(MTL4::ComputeCommandEncoder* encoder, std::string_view label,
                              std::string_view weight_name, std::string_view bias_name,
                              std::string_view x, std::string_view y_name, MTL::GPUAddress y);
    // The expert steps of a prompt pass, one matmul per group of the last prompt hand-off.
    Status encode_expert_groups(MTL4::ComputeCommandEncoder* encoder, const Step& step);
    // The same matmuls as the baseline of bench_prefill (ADR-032): each group's expert as
    // half weights first, then matmul_f16. The offsets are the matrix's parts in a record.
    void encode_baseline_groups(MTL4::ComputeCommandEncoder* encoder, std::string_view label,
                                std::uint64_t blocks, std::uint64_t scales, std::uint64_t bias,
                                std::string_view x, std::size_t in_cols, std::string_view y,
                                std::size_t out_cols);
    // The hand-off path: one command buffer per segment, with the CPU between them.
    Status run_segments();
    // The kernels of one step, for the pass's tokens. In a prompt pass, every activation that
    // a TensorOps product reads also gets a half copy, "<name>_half", made once (ADR-029).
    Status encode_step(MTL4::ComputeCommandEncoder* encoder, const Step& step);
    Status encode_kernels(MTL4::ComputeCommandEncoder* encoder, const Step& step);
    void encode_to_half(MTL4::ComputeCommandEncoder* encoder, std::string_view name);
    // x W^T + b, with the BF16 matrix W and the bias b from the fixed weights. An empty
    // bias name means no bias. The caller orders the dispatch.
    Status encode_bf16(MTL4::ComputeCommandEncoder* encoder, std::string_view label,
                       std::string_view weight_name, std::string_view bias_name, MTL::GPUAddress x,
                       MTL::GPUAddress y);
    // One trace line for each token of this pass, from the rows of every layer.
    Status write_trace(bool prefill);
    // The CPU part between two segments: the router's experts to slots, the reads of the
    // next layer's guesses, and the slots' addresses into the product tables of the layer's
    // expert kernels. use_until is the timeline value of the command buffer that reads the
    // slots.
    Status hand_off(int layer, std::uint64_t use_until);
    // Encodes segment s into a command buffer and submits it, behind the gate value `gate`
    // when it is not 0. Returns the timeline value of the work.
    Result<std::uint64_t> encode_and_submit(std::size_t s, std::uint64_t gate);
    // The resident fast path: the table of slot addresses, every expert loaded, and then one
    // command buffer per token (ADR-023).
    Status start_resident();
    Status run_resident_pass();
    // The expert product tables of `layer`, built on the GPU from the router's ids.
    void encode_expert_tables(MTL4::ComputeCommandEncoder* encoder, int layer);
    // Reads the GPU times of finished command buffers from the queue's log into times_, and
    // reports a GPU error. The log fills when the commit feedback arrives, after the CPU has
    // gone on, so an error shows at the end of the pass that caused it or of the next one.
    Status account_timings();

    // Hazards inside one command buffer (ADR-019): a dispatch that reads a buffer that an
    // earlier dispatch wrote, or writes a buffer that an earlier dispatch read or wrote,
    // must wait for it. order() puts a barrier only then, so independent steps such as q, k
    // and v can run at the same time. Buffers are named as in the plan, "kv.<layer>" for a
    // layer's KV cache.
    void order(MTL4::ComputeCommandEncoder* encoder, std::initializer_list<std::string_view> reads,
               std::initializer_list<std::string_view> writes);
    // label names the kind of step for kernel_times().
    void dispatch(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                  std::string_view label, std::initializer_list<MTL::GPUAddress> args,
                  std::size_t groups, std::size_t threads);
    void dispatch(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                  std::string_view label, std::initializer_list<MTL::GPUAddress> args,
                  MTL::Size groups, std::size_t threads);
    void dispatch_specialized(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                              std::span<const metal::FunctionConstant> constants,
                              std::string_view label, std::initializer_list<MTL::GPUAddress> args,
                              std::size_t groups, std::size_t threads);
    void dispatch_specialized(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                              std::span<const metal::FunctionConstant> constants,
                              std::string_view label, std::initializer_list<MTL::GPUAddress> args,
                              MTL::Size groups, std::size_t threads);
    // With kernel_times on: a timestamp after the work encoded so far. An empty label marks
    // the start of a command buffer.
    void stamp(MTL4::ComputeCommandEncoder* encoder, std::string_view label);
    // Adds the pass's timestamps to kernel_times_. All its command buffers must be done.
    void account_kernel_times();
    // Copies a kernel's parameters into the arena. A full arena is reported after the
    // encoding, through param_error_.
    template <class T> MTL::GPUAddress param(const T& value) {
        auto address = params_.push(value);
        if (!address) {
            param_error_ = address.error();
            return 0;
        }
        return *address;
    }

    MTL::Buffer* buffer(std::string_view name) const;
    MTL::GPUAddress address(std::string_view name) const;
    // In a buffer with one row per layer, the row of `layer`. In any other buffer, the whole
    // buffer. contents() gives the same place for the CPU.
    std::size_t row_offset(std::string_view name, int layer) const;
    MTL::GPUAddress address(std::string_view name, int layer) const {
        return address(name) + row_offset(name, layer);
    }
    const void* contents(std::string_view name, int layer) const {
        return static_cast<const std::byte*>(buffer(name)->contents()) + row_offset(name, layer);
    }
    Result<const WeightTensor*> weight(std::string_view name) const;

    const metal::Device& device_;
    LoadedModel model_;
    metal::PipelineCache pipelines_;
    metal::CommandQueue queue_;
    metal::ParamArena params_;
    NS::SharedPtr<MTL4::ArgumentTable> table_;
    metal::ResidencySet residency_;
    struct StringHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };

    std::size_t order_bit(std::string_view name);
    void clear_order();

    struct BufferEntry {
        NS::SharedPtr<MTL::Buffer> buffer;
        MTL::GPUAddress address = 0;
        std::size_t length = 0;
    };
    std::unordered_map<std::string, BufferEntry, StringHash, std::equal_to<>> buffers_;
    std::unordered_map<std::string, std::size_t, StringHash, std::equal_to<>> order_ids_;
    std::array<std::uint64_t, 2> written_bits_{}; // since the last barrier
    std::array<std::uint64_t, 2> read_bits_{};
    std::set<std::string, std::less<>> written_overflow_;
    std::set<std::string, std::less<>> read_overflow_;
    std::int64_t position_ = 0;   // of the first token in the current pass
    std::size_t pass_tokens_ = 1; // tokens in the current pass
    std::size_t prefill_chunk_ = 1;
    bool prefill_baseline_ = false;
    bool tiled_prompt_attention_ = false; // set by enable_prefill() when the kernel can run
    // The groups of the last prompt hand-off, of layer groups_layer_, and the slot address of
    // each group's expert.
    experts::TokenGroups groups_;
    std::vector<MTL::GPUAddress> group_slots_;
    int groups_layer_ = -1;
    // The values per token of each activation of the plan, and the activations that get a
    // half copy in a prompt pass.
    std::map<std::string, std::size_t, std::less<>> elements_;
    std::set<std::string, std::less<>> half_copies_;
    std::vector<int> last_experts_;
    std::optional<Error> param_error_; // a full parameter arena, reported after encoding
    bool resident_ = false;
    SegmentTimes times_;
    // When the CPU went on after each command buffer, until account_timings() matches it
    // with the GPU's end time: (timeline value, host seconds).
    using Resumed = std::pair<std::uint64_t, double>;
    std::vector<Resumed> resumed_;
    std::optional<metal::TimestampHeap> timestamps_;
    std::vector<std::string> stamp_labels_; // the label of each entry written in this pass
    KernelTimes kernel_times_;
    // When the GPU was allowed to start each command buffer: its commit, or the moment the
    // CPU opened its gate. (timeline value, host seconds), as above.
    std::vector<Resumed> allowed_;
    // The gate of the segment submitted ahead (ADR-021): the GPU starts it when the event
    // reaches gate_value_.
    NS::SharedPtr<MTL::SharedEvent> gate_;
    std::uint64_t gate_value_ = 0;
    std::optional<experts::TraceWriter> trace_;
    std::unique_ptr<experts::Prefetcher> prefetcher_;
    int prefetch_guesses_ = 0;
};

} // namespace macinfer::gpt_oss
