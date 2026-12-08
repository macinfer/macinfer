// The prompt pass of the GPU runner (design doc: Kernels, "MXFP4 expert matmul"; milestone 7;
// ADR-028 to ADR-031).
//
// A prompt pass reads up to prefill_chunk tokens at once. It walks the same plan as a decode
// pass, and most steps run the same kernels for all the pass's tokens. Three kinds of step
// differ:
//
//   BF16 products    matmul_bf16 on TensorOps, with the half copy of the input that
//                    encode_step() makes after the step that wrote it.
//   expert steps     at the hand-off of a layer, the CPU groups the pass's tokens by expert
//                    and gets every expert that the pass picked. The next segment gathers
//                    each expert's rows, runs one matmul_mxfp4 per expert for gate_up and for
//                    down, and adds each token's outputs in the router's order.
//   output head      only the last token's logits are needed, so the head reads that row.
//
// The expert dispatches of a segment depend on the groups of the hand-off before it. So the
// CPU encodes a segment only after that hand-off, and the GPU waits between segments. A pass
// has 25 such gaps for gpt-oss-20b, small next to its work. The pass prefetches nothing.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>

#include "kernels/params.h"
#include "metal/foundation.hpp"
#include "model/gpt_oss/gpu_runner.hpp"

namespace macinfer::gpt_oss {
namespace {

using namespace kernels;

constexpr std::size_t kThreads = 256; // threadgroup size of the element-wise kernels
constexpr std::size_t kMatmulThreads = std::size_t{32} * MACINFER_MATMUL_SIMDGROUPS;

std::size_t groups_for(std::size_t values) {
    return (values + kThreads - 1) / kThreads;
}

// The grid of a matmul: one threadgroup per tile of tokens by outputs.
MTL::Size matmul_tiles(std::size_t tokens, std::size_t outputs) {
    return {(outputs + MACINFER_MATMUL_TILE_OUTPUTS - 1) / MACINFER_MATMUL_TILE_OUTPUTS,
            (tokens + MACINFER_MATMUL_TILE_TOKENS - 1) / MACINFER_MATMUL_TILE_TOKENS, 1};
}

// The kernels that only a prompt pass uses. The matmuls need Metal 4 tensors (TensorOps).
const std::vector<std::string> kPrefillKernels = {"to_half", "gather_half", "matmul_bf16",
                                                  "matmul_mxfp4", "expert_combine"};
// The kernels of the baseline that bench_prefill compares with (ADR-032).
const std::vector<std::string> kBaselineKernels = {"dequantize_mxfp4", "matmul_f16"};
// The tiled attention of prompt passes (ADR-036).
const std::vector<std::string> kPrefillAttentionKernels = {"attention_prefill"};

} // namespace

void GpuRunner::enable_prefill(std::size_t chunk) {
    prefill_chunk_ = 1;
    const bool want_tiled_attention = tiled_prompt_attention_;
    tiled_prompt_attention_ = false;
    // One acquisition at a hand-off holds every expert of the layer that the pass picked. A
    // pass of many tokens picks most of them, so the pool must hold one layer's experts, and
    // the guesses that a decode pass can leave loading.
    const auto& c = model_.config;
    const auto needed =
        static_cast<std::size_t>(c.num_experts) + static_cast<std::size_t>(c.experts_per_token);
    if (chunk <= 1 || !device_.info().supports_metal4 ||
        model_.store->pool().num_slots() < needed) {
        return;
    }
    // A GPU that cannot build the matmul pipelines reads a prompt token by token (ADR-010).
    if (!pipelines_.precompile(kPrefillKernels) ||
        (prefill_baseline_ && !pipelines_.precompile(kBaselineKernels))) {
        return;
    }
    prefill_chunk_ = chunk;
    // The tiled attention needs heads of 64 values (ADR-036). A model with other heads, or a
    // GPU that cannot build the kernel, keeps the decode attention kernel in prompt passes.
    // It also reads whole tiles of cache rows, so every layer's rows must be a multiple of
    // the key tile (ADR-039).
    bool whole_tiles = true;
    for (int layer = 0; layer < model_.kv.num_layers(); ++layer) {
        whole_tiles =
            whole_tiles && model_.kv.capacity(layer) % MACINFER_PREFILL_ATTENTION_KEYS == 0;
    }
    tiled_prompt_attention_ = want_tiled_attention && whole_tiles &&
                              c.head_dim == MACINFER_PREFILL_ATTENTION_DIM &&
                              pipelines_.precompile(kPrefillAttentionKernels).has_value();
}

Status GpuRunner::run_prompt_pass(std::span<const std::int32_t> tokens) {
    const auto count = tokens.size();
    if (auto room = model_.kv.check_append(static_cast<std::int64_t>(count)); !room) {
        return room;
    }
    position_ = model_.kv.length();
    pass_tokens_ = count;
    std::memcpy(buffer("token")->contents(), tokens.data(), count * sizeof(std::int32_t));
    const auto& segments = model_.plan.segments;
    for (std::size_t s = 0; s < segments.size(); ++s) {
        params_.reset(); // the GPU finished the segment before, so nothing reads them
        auto submitted = encode_and_submit(s, 0);
        if (!submitted) {
            return forward_error(submitted);
        }
        if (!queue_.wait_polling(*submitted, std::chrono::milliseconds(20),
                                 std::chrono::seconds(60))) {
            return fail(ErrorCode::Timeout,
                        "the GPU did not finish segment {} of a prompt pass in 60 s", s);
        }
        resumed_.emplace_back(*submitted, metal::host_time_seconds());
        // A segment of a long pass has about 80 dispatches, so the timestamps of a whole pass
        // do not fit in the heap. Read them after each segment.
        account_kernel_times();
        if (segments[s].handoff == Handoff::RouterChoice) {
            const double start = metal::host_time_seconds();
            // The next segment reads the experts' slots. It gets the next timeline value.
            if (auto ok =
                    prompt_hand_off(segments[s].handoff_layer, queue_.last_submitted_value() + 1);
                !ok) {
                return ok;
            }
            times_.handoff_s += metal::host_time_seconds() - start;
        }
    }
    if (auto ok = model_.kv.advance(static_cast<std::int64_t>(count)); !ok) {
        return ok;
    }
    // The cache policy counts a pass as one token, as in the CPU runner (ADR-016).
    model_.store->end_token();
    account_kernel_times();
    if (auto ok = account_timings(); !ok) {
        return ok;
    }
    return write_trace(true);
}

Status GpuRunner::prompt_hand_off(int layer, std::uint64_t use_until) {
    const auto& c = model_.config;
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const std::size_t choices = pass_tokens_ * k;
    const auto* ids = static_cast<const std::int32_t*>(contents("expert_ids", layer));
    auto groups = experts::group_tokens(std::span(ids, choices), k, c.num_experts);
    if (!groups) {
        return forward_error(groups, std::format("layer {} experts", layer));
    }
    std::vector<int> wanted;
    for (const auto& g : groups->groups) {
        wanted.push_back(g.expert);
    }
    auto slots = model_.store->acquire(layer, wanted, use_until, queue_.completed_value());
    if (!slots) {
        return forward_error(slots, std::format("layer {} experts", layer));
    }
    group_slots_.clear();
    for (const int slot : *slots) {
        group_slots_.push_back(model_.store->pool().gpu_address(slot));
    }
    std::ranges::copy(groups->tokens,
                      static_cast<std::uint32_t*>(buffer("expert_tokens")->contents()));
    std::ranges::copy(groups->rows,
                      static_cast<std::uint32_t*>(buffer("expert_rows_map")->contents()));
    groups_ = std::move(*groups);
    groups_layer_ = layer;
    std::copy(ids + choices - k, ids + choices, last_experts_.begin());
    return {};
}

Status GpuRunner::encode_matmul_bf16(MTL4::ComputeCommandEncoder* encoder, std::string_view label,
                                     std::string_view weight_name, std::string_view bias_name,
                                     std::string_view x, std::string_view y_name,
                                     MTL::GPUAddress y) {
    auto w = weight(weight_name);
    if (!w) {
        return forward_error(w);
    }
    const auto half = std::string(x) + "_half";
    if ((*w)->dtype != DType::BF16 || (*w)->shape.size() != 2 ||
        static_cast<std::size_t>((*w)->shape[1]) != elements_.find(x)->second) {
        return fail(ErrorCode::Format, "{}: matmul_bf16 needs a BF16 matrix with {} columns",
                    weight_name, elements_.find(x)->second);
    }
    const WeightTensor* bias = nullptr;
    if (!bias_name.empty()) {
        auto found = weight(bias_name);
        if (!found) {
            return forward_error(found);
        }
        bias = *found;
    }
    const auto rows = static_cast<std::uint32_t>((*w)->shape[0]);
    order(encoder, {half}, {y_name});
    const std::array fc = {
        metal::FunctionConstant::from_bool(MACINFER_GPTOSS_FC_HAS_BIAS, bias != nullptr)};
    dispatch_specialized(encoder, "matmul_bf16", fc, label,
                         {address(half), (*w)->gpu_address(),
                          bias != nullptr ? bias->gpu_address() : (*w)->gpu_address(), y,
                          param(MatmulParams{.tokens = static_cast<std::uint32_t>(pass_tokens_),
                                             .rows = rows,
                                             .cols = static_cast<std::uint32_t>((*w)->shape[1]),
                                             .has_bias = bias != nullptr ? 1u : 0u})},
                         matmul_tiles(pass_tokens_, rows), kMatmulThreads);
    return {};
}

Status GpuRunner::encode_expert_groups(MTL4::ComputeCommandEncoder* encoder, const Step& step) {
    if (step.layer != groups_layer_) {
        return fail(ErrorCode::InvalidArgument, "{}: no hand-off grouped layer {}", step.label,
                    step.layer);
    }
    const auto& c = model_.config;
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    const auto inter = static_cast<std::size_t>(c.intermediate_size);
    const auto k = static_cast<std::uint32_t>(c.experts_per_token);
    const std::size_t rows = pass_tokens_ * k;
    const bool gate_up = step.op == Op::ExpertGateUp;
    const auto& index = model_.store->index().layers[static_cast<std::size_t>(step.layer)];
    const auto* blocks = index.find_part(gate_up ? "gate_up_proj_blocks" : "down_proj_blocks");
    const auto* scales = index.find_part(gate_up ? "gate_up_proj_scales" : "down_proj_scales");
    const auto* bias = index.find_part(gate_up ? "gate_up_proj_bias" : "down_proj_bias");
    if (!blocks || !scales || !bias) {
        return fail(ErrorCode::NotFound, "layer {}: an expert part is missing", step.layer);
    }
    // One matmul per expert, on its group's rows of x. The groups write separate rows of y,
    // so their dispatches need no barrier between them.
    const auto per_expert = [&](std::string_view x, std::size_t in_cols, std::string_view y,
                                std::size_t out_cols) {
        if (prefill_baseline_) {
            encode_baseline_groups(encoder, gate_up ? "experts gate_up" : "experts down",
                                   blocks->offset, scales->offset, bias->offset, x, in_cols, y,
                                   out_cols);
            return;
        }
        const std::array fc = {
            metal::FunctionConstant::from_bool(MACINFER_GPTOSS_FC_HAS_BIAS, true)};
        for (std::size_t g = 0; g < groups_.groups.size(); ++g) {
            const auto& group = groups_.groups[g];
            const MTL::GPUAddress slot = group_slots_[g];
            dispatch_specialized(encoder, "matmul_mxfp4", fc,
                                 gate_up ? "experts gate_up" : "experts down",
                                 {address(x) + std::size_t{group.first} * in_cols * 2,
                                  slot + blocks->offset, slot + scales->offset, slot + bias->offset,
                                  address(y) + std::size_t{group.first} * out_cols * sizeof(float),
                                  param(MatmulParams{.tokens = group.count,
                                                     .rows = static_cast<std::uint32_t>(out_cols),
                                                     .cols = static_cast<std::uint32_t>(in_cols),
                                                     .has_bias = 1})},
                                 matmul_tiles(group.count, out_cols), kMatmulThreads);
        }
    };
    if (gate_up) {
        // Inputs: normed, slots. Each token's row once for each of its experts, as half.
        order(encoder, {step.inputs[0], "expert_tokens"}, {"expert_rows"});
        dispatch(encoder, "gather_half", "expert gather",
                 {address(step.inputs[0]), address("expert_tokens"), address("expert_rows"),
                  param(GatherParams{.rows = static_cast<std::uint32_t>(rows),
                                     .cols = static_cast<std::uint32_t>(hidden)})},
                 groups_for(rows * hidden), kThreads);
        order(encoder, {"expert_rows"}, {step.outputs[0]});
        per_expert("expert_rows", hidden, step.outputs[0], 2 * inter);
        return {};
    }
    // Inputs: the SwiGLU output, the router's weights, slots. The SwiGLU output has its half
    // copy from encode_step().
    const auto act = std::string(step.inputs[0]) + "_half";
    order(encoder, {act}, {"expert_down"});
    per_expert(act, inter, "expert_down", hidden);
    order(encoder, {"expert_down", "expert_rows_map", step.inputs[1]}, {step.outputs[0]});
    dispatch(encoder, "expert_combine", "expert sum",
             {address("expert_down"), address("expert_rows_map"), address(step.inputs[1]),
              address(step.outputs[0]),
              param(ExpertSumParams{.hidden = static_cast<std::uint32_t>(hidden),
                                    .k = k,
                                    .tokens = static_cast<std::uint32_t>(pass_tokens_),
                                    .pad = 0})},
             groups_for(pass_tokens_ * hidden), kThreads);
    return {};
}

void GpuRunner::encode_baseline_groups(MTL4::ComputeCommandEncoder* encoder, std::string_view label,
                                       std::uint64_t blocks, std::uint64_t scales,
                                       std::uint64_t bias, std::string_view x, std::size_t in_cols,
                                       std::string_view y, std::size_t out_cols) {
    // Group g's expert goes into slice g of the scratch, so all groups dequantize at once.
    // The barrier before the matmuls lets every slice finish first.
    const std::size_t values = out_cols * in_cols;
    const std::size_t slice = buffer("expert_weights_half")->length() /
                              static_cast<std::size_t>(model_.config.num_experts);
    const auto dims = MatmulParams{.tokens = 0,
                                   .rows = static_cast<std::uint32_t>(out_cols),
                                   .cols = static_cast<std::uint32_t>(in_cols),
                                   .has_bias = 0};
    order(encoder, {}, {"expert_weights_half"});
    for (std::size_t g = 0; g < groups_.groups.size(); ++g) {
        const MTL::GPUAddress slot = group_slots_[g];
        dispatch(
            encoder, "dequantize_mxfp4", "experts dequantize",
            {slot + blocks, slot + scales, address("expert_weights_half") + g * slice, param(dims)},
            groups_for(values / 4), kThreads);
    }
    order(encoder, {"expert_weights_half", x}, {y});
    const std::array fc = {metal::FunctionConstant::from_bool(MACINFER_GPTOSS_FC_HAS_BIAS, true)};
    for (std::size_t g = 0; g < groups_.groups.size(); ++g) {
        const auto& group = groups_.groups[g];
        dispatch_specialized(encoder, "matmul_f16", fc, label,
                             {address(x) + std::size_t{group.first} * in_cols * 2,
                              address("expert_weights_half") + g * slice, group_slots_[g] + bias,
                              address(y) + std::size_t{group.first} * out_cols * sizeof(float),
                              param(MatmulParams{.tokens = group.count,
                                                 .rows = static_cast<std::uint32_t>(out_cols),
                                                 .cols = static_cast<std::uint32_t>(in_cols),
                                                 .has_bias = 1})},
                             matmul_tiles(group.count, out_cols), kMatmulThreads);
    }
}

} // namespace macinfer::gpt_oss
