// The gpt-oss forward pass on the CPU (ADR-005; design doc: Correctness and testing).
//
// It walks the decode plan (plan.hpp) step by step, as the GPU runner will, and runs each
// step with the CPU math of cpu/ops.hpp. So the plan, the hand-offs and the expert store
// work end to end with the real weights before the Metal kernels exist, and the kernel
// tests get a C++ reference.
//
// The memory is the one the GPU runner will use: the fixed weights in the shared Metal
// buffers of WeightStore, the experts in the slots of ExpertStore (streamed from the SSD
// when they do not all fit), and the keys and values in KvCache, in float32 here. Unified
// memory makes all of them plain CPU memory too.
//
// A pass runs every step of the plan on a group of tokens (ADR-016). Decode passes hold
// one token. A prompt goes in chunks of up to prefill_chunk tokens: each weight row and
// each expert is read once per chunk instead of once per token, and the expert reads of a
// layer serve all the chunk's tokens that chose those experts. Each value is computed in
// the same order as in a one-token pass, so a chunk gives the same logits, bit for bit.
// Only the last token of a pass runs the output head: only its logits are needed.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/error.hpp"
#include "cpu/ops.hpp"
#include "experts/expert_store.hpp"
#include "experts/prefetcher.hpp"
#include "experts/routing_trace.hpp"
#include "metal/device.hpp"
#include "model/gpt_oss/config.hpp"
#include "model/gpt_oss/plan.hpp"
#include "model/gpt_oss/rope.hpp"
#include "model/kv_cache.hpp"
#include "model/weights.hpp"
#include "profile/profile.hpp"

namespace macinfer::gpt_oss {

struct CpuRunnerOptions {
    std::filesystem::path repacked{};     // the macinfer-repack output folder
    std::int64_t max_context = 4096;      // the KV cache holds this many tokens
    std::uint64_t expert_cache_bytes = 0; // 0: as many experts as fit in the GPU working set
    bool prefetch = true;                 // run the next layer's router early
    int prefetch_guesses = 0;             // guesses per layer; 0: the experts of one token
    // With a writer, each one-token step writes one row per segment. The CPU time of the
    // segment stands in for its GPU time, and the hand-off before it for the GPU idle time.
    profile::Writer* profile = nullptr;
    // When set, each token writes one line of routing to this file: the chosen experts and
    // the guesses one and two layers ahead (experts/routing_trace.hpp, ADR-012). The guesses
    // need prefetch on, because they come from the plan's RouterGuess steps.
    std::filesystem::path trace{};
    // The most prompt tokens in one pass (ADR-016); 1 reads a prompt one token per pass.
    // Prefetch guesses run only in one-token passes.
    std::int64_t prefill_chunk = 512;
};

class CpuRunner {
public:
    static Result<std::unique_ptr<CpuRunner>> open(const metal::Device& device,
                                                   const std::filesystem::path& model_dir,
                                                   const CpuRunnerOptions& options);

    // Reads the tokens at the next positions, in passes of up to prefill_chunk tokens, and
    // returns the logits of the last one. The span stays valid until the next call.
    Result<std::span<const float>> step(std::span<const std::int32_t> tokens);

    // One layer for one token, for the one-layer tests: the attention block at `position`
    // (which must be the next position of the KV cache), the router, the hand-off and the
    // expert block. `hidden` is the residual stream, read and overwritten. The KV cache
    // advances for this layer only, so call reset() before step() is used again.
    Status run_layer(int layer, std::span<float> hidden, std::int64_t position);

    // The final norm and the output head on one residual stream, for the full-model test:
    // logits gets one value per vocabulary entry.
    Status run_head(std::span<const float> hidden, std::span<float> logits);

    // Starts a new sequence: the KV cache forgets every position.
    void reset();

    const GptOssConfig& config() const { return config_; }
    // The experts that the last router chose for the last token, best first.
    const std::vector<int>& last_experts() const { return last_experts_; }
    std::int64_t prefill_chunk() const { return static_cast<std::int64_t>(max_chunk_); }
    const ForwardPlan& plan() const { return plan_; }
    experts::StoreStats expert_stats() const { return store_->stats(); }
    std::uint64_t fixed_bytes() const { return weights_.total_bytes(); }
    std::uint64_t expert_cache_bytes() const { return store_->pool().total_bytes(); }
    std::uint64_t expert_total_bytes() const { return store_->index().total_bytes(); }

private:
    CpuRunner(GptOssConfig config, ForwardPlan plan, Rope rope, WeightStore weights,
              std::unique_ptr<experts::ExpertStore> store, KvCache kv, std::size_t max_chunk);

    // One activation buffer of the plan, as float32, with room for max_chunk_ tokens: token
    // t's values start at t * width. A per-pass buffer (the logits) has one row. Integer
    // buffers live in the fields below.
    struct Buffer {
        std::vector<float> values;
        std::size_t width = 0; // values per token
        bool per_token = true;
    };
    // `count` tokens of a buffer from token `first`, or token t alone. A per-pass buffer
    // always gives its one row.
    std::span<float> rows(const std::string& name, std::size_t first, std::size_t count);
    std::span<float> row(const std::string& name, std::size_t t) { return rows(name, t, 1); }
    std::size_t width(const std::string& name) const { return buffers_.at(name).width; }

    // One pass of the plan over tokens.size() tokens, at most max_chunk_. `decoding` marks
    // a step() call for one generated token: only those write profile rows, and the other
    // tokens are prompt tokens in the trace.
    Status run_pass(std::span<const std::int32_t> tokens, bool decoding);
    // The tokens of the pass that a step runs on, as [first, end): all of them, or only
    // the last one for the output head.
    std::pair<std::size_t, std::size_t> token_range(const Step& step) const;
    // True when a RouterGuess step must run: its scores feed prefetch in one-token passes,
    // and the trace in any pass.
    bool guess_needed() const { return pass_tokens_ == 1 || trace_.has_value(); }
    // Runs steps[0], or steps[0] together with the BF16 products right after it that read
    // the same input, in one parallel loop (ADR-009), or a layer's three expert steps.
    // Returns how many steps it took.
    Result<std::size_t> run_steps(std::span<const Step> steps);
    Status run_step(const Step& step);
    // The BF16 product of a Linear, Router or RouterGuess step for the step's tokens, and
    // what the step does with the product's output afterwards.
    Result<cpu::Bf16Product> bf16_product(const Step& step, std::size_t* cols);
    Status after_bf16_product(const Step& step);
    // For the trace: the router of layer `layer` run on token t's hidden state of two
    // layers before it, the guess that a deeper prefetch would make.
    Status trace_second_guess(const Step& guess_step, int layer, std::size_t t);
    // Collects the experts that the pass's tokens chose in this layer and starts the first
    // acquisition.
    Status hand_off(int layer);
    // Starts the acquisition of the next batch of layer_experts_: all of them, unless the
    // expert cache holds fewer slots.
    Status begin_batch(int layer);
    // A layer's expert steps (gate_up, SwiGLU, down) as one block that works on the experts
    // already in RAM while the others load (ADR-013), batch after batch.
    Status run_expert_block(const Step& gate_up, const Step& swiglu, const Step& down);
    // The expert steps for the experts at these positions of the acquisition, for all the
    // tokens that chose them. Each (token, expert) pair writes its own part of the buffers,
    // so the order of the calls changes nothing.
    Status expert_products(const Step& step, std::span<const std::size_t> positions, bool gate_up);
    void expert_swiglu(const Step& step, std::span<const std::size_t> positions);
    // moe_out of each token = sum over its experts of weight * down output, always in the
    // router's order.
    void sum_experts(const Step& down_step);
    const std::uint16_t* bf16_weight(const std::string& name, std::size_t* rows = nullptr,
                                     std::size_t* cols = nullptr) const;

    GptOssConfig config_;
    ForwardPlan plan_;
    Rope rope_;
    WeightStore weights_;
    std::unique_ptr<experts::ExpertStore> store_;
    std::unique_ptr<experts::Prefetcher> prefetcher_;
    KvCache kv_;
    std::size_t max_chunk_ = 1;   // the most tokens in one pass
    std::size_t max_acquire_ = 1; // the most experts in one acquisition: what the cache holds

    std::map<std::string, Buffer, std::less<>> buffers_;
    // The current pass: its token IDs, how many, and the position of the first.
    std::span<const std::int32_t> pass_ids_;
    std::size_t pass_tokens_ = 1;
    std::int64_t pass_start_ = 0;
    std::vector<int> expert_ids_;       // [tokens][k]: each token's experts, best first
    std::vector<float> expert_weights_; // [tokens][k]
    std::vector<int> last_experts_;     // the last token's experts, for last_experts()
    // The experts of this layer that the pass's tokens chose, each once, in order of first
    // use (for one token: the router's order), and for each the pairs that use it, as
    // token * k + rank.
    std::vector<int> layer_experts_;
    std::vector<std::vector<std::size_t>> expert_uses_;
    std::vector<int> expert_position_; // expert ID to its index in layer_experts_, or -1
    std::size_t batch_begin_ = 0;      // the index in layer_experts_ of acquisition_'s first
    experts::Acquisition acquisition_; // the current batch of experts, some maybe still loading
    double segment_wait_s_ = 0;        // expert wait inside the current segment
    std::uint64_t uses_ = 0; // acquire() calls so far: the CPU's stand-in for a GPU timeline
    std::vector<float> cos_;
    std::vector<float> sin_;
    std::vector<const float*> keys_;
    std::vector<const float*> values_;
    std::vector<float> down_;          // [tokens][k][hidden]: each (token, expert) down output
    std::vector<const float*> x_rows_; // per (token, expert) pair: the input of its product
    std::vector<float*> y_rows_;       // and its output
    profile::Writer* profile_ = nullptr;
    std::int64_t decode_steps_ = 0; // one-token steps so far: the token index of the profile
    experts::AcquireInfo last_acquire_;
    std::optional<experts::TraceWriter> trace_;
    std::vector<experts::TokenRouting> routings_; // the pass's tokens, for the trace
    std::vector<float> trace_logits_;
};

} // namespace macinfer::gpt_oss
