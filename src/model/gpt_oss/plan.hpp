// The gpt-oss forward pass as a list of kernel steps (design doc: Architecture; Expert
// streaming, "Synchronization per layer"; Kernels; Profiling; milestone 3).
//
// One decode step turns one token into the logits of the next token. Per layer it runs:
//
//   attention block                          expert block
//     RMS norm of the residual                 gate_up matvec of the 4 chosen experts
//     q, k and v projections                   clamped SwiGLU
//     RoPE on q and k                          down matvec, weighted sum of the 4
//     k and v into the KV cache                add to the residual
//     attention with the sinks
//     output projection, add to the residual
//     RMS norm, router: top 4 of 32 experts
//
// The CPU must see the router's choice before the expert block: it maps the 4 experts to
// slots and waits for any expert that still streams from the SSD. So the GPU work splits
// at each router into segments, as the design doc says. A segment holds the expert block
// of layer L and the attention block and router of layer L + 1. For 24 layers that makes
// 25 segments and 25 hand-offs to the CPU: 24 router choices, then the logits.
//
// The plan is data. Later the runner walks it and encodes one kernel per step. Until the
// kernels exist, it answers what one token costs: the weight bytes of each step, and so
// its time at the memory bandwidth, which is the performance model of the design doc
// applied step by step.
//
// Activations between kernels are float32. At one token they are a few kilobytes, so
// their precision costs no bandwidth. The weights stay in their checkpoint formats: BF16,
// and MXFP4 for the experts.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "core/tensor_view.hpp"
#include "model/gpt_oss/config.hpp"
#include "model/kv_cache.hpp"

namespace macinfer::gpt_oss {

enum class Op {
    Embed,        // the token's row of the embedding table becomes the residual
    RmsNorm,      // x / sqrt(mean(x^2) + eps) * weight
    Linear,       // x W^T + b, BF16 weights
    Rope,         // rotates q and k by the position (rope.hpp)
    KvWrite,      // k and v into the KV cache row of the position
    Attention,    // softmax over the visible keys and the head's sink, times the values
    Add,          // residual += the step's other input
    Router,       // x W^T + b, top 4, softmax over the 4
    RouterGuess,  // the next layer's router on this hidden state, for prefetch
    ExpertGateUp, // MXFP4 matvec of each chosen expert, plus its bias
    SwiGlu,       // gate * sigmoid(1.702 gate) * (up + 1), clamped at 7
    ExpertDown,   // MXFP4 matvec of each chosen expert, plus its bias, weighted sum
};
std::string_view op_name(Op op);

struct Step {
    Op op = Op::Linear;
    int layer = -1; // -1 for the embedding and the output head
    std::string label{};
    std::vector<std::string> weights{}; // checkpoint tensor names that the step reads
    std::uint64_t weight_bytes = 0;     // weight bytes read for one token
    std::vector<std::string> inputs{};  // activation buffers, "kv.<layer>" for the KV cache
    std::vector<std::string> outputs{};
    std::int64_t window = 0; // Attention only: the sliding window, or 0 for full attention
};

enum class Handoff {
    RouterChoice, // the CPU reads expert_ids (and guess_logits), writes expert_slots
    Logits,       // the CPU reads logits and samples the next token
};

struct Segment {
    std::vector<Step> steps;
    Handoff handoff = Handoff::Logits;
    int handoff_layer = -1; // RouterChoice: the layer whose experts the CPU resolves
};

struct Activation {
    std::string name;
    DType dtype = DType::F32;
    std::int64_t elements = 0; // per token, or per pass when per_token is false
    bool per_token = true;     // false: only the last token of a pass needs it (logits)
};

struct PlanOptions {
    bool prefetch_guess = true; // run the next layer's router early, for prefetch
};

struct ForwardPlan {
    std::vector<Segment> segments;
    std::vector<Activation> activations;

    std::size_t step_count() const;
    std::uint64_t weight_bytes_per_token() const;
    // The activation buffers for a pass of `tokens` tokens. The KV cache is not included.
    std::uint64_t workspace_bytes(std::int64_t tokens) const;
};

using TensorBytes = std::function<std::optional<std::uint64_t>(std::string_view)>;

// The plan for one decode token. tensor_bytes gives the byte size of a checkpoint tensor;
// a missing tensor is an error.
Result<ForwardPlan> decode_plan(const GptOssConfig& config, const TensorBytes& tensor_bytes,
                                const PlanOptions& options = {});

// The KV cache layers of gpt-oss: sliding-window or full attention, from config.json.
std::vector<KvLayerSpec> kv_layers(const GptOssConfig& config);

} // namespace macinfer::gpt_oss
