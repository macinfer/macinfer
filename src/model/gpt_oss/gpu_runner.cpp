#include "model/gpt_oss/gpu_runner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <future>
#include <numeric>

#include "core/metallib_path.hpp"
#include "kernels/params.h"
#include "metal/foundation.hpp"

namespace macinfer::gpt_oss {
namespace {

using namespace kernels;

constexpr std::size_t kThreads = 256; // threadgroup size of every kernel but the router
constexpr std::size_t kMatvecRows = MACINFER_MATVEC_ROWS_PER_GROUP;

std::size_t groups_for(std::size_t values) {
    return (values + kThreads - 1) / kThreads;
}

std::size_t matvec_groups(std::size_t rows) {
    return (rows + kMatvecRows - 1) / kMatvecRows;
}

// Every kernel that the runner uses, built at startup so that the first token does not
// pay for it.
const std::vector<std::string> kKernels = {
    "embed", "rms_norm",     "matvec_bf16",  "rope",   "kv_write",   "attention",
    "add",   "router_top_k", "matvec_mxfp4", "swiglu", "expert_sum", "expert_tables"};

// The buffers with one row per layer (ADR-025). The router of each layer writes its own row
// of expert_ids. Each early router writes the row of the layer that it guesses for. So the
// routing of a whole token stays in memory until the CPU reads it after the token. That
// costs a few kilobytes: 24 x 4 ids and 2 x 24 x 32 scores for gpt-oss-20b.
constexpr std::array<std::string_view, 3> kLayerRows = {"expert_ids", "guess_logits",
                                                        "guess2_logits"};

bool has_layer_rows(std::string_view name) {
    return std::ranges::find(kLayerRows, name) != kLayerRows.end();
}

std::size_t dtype_bytes(DType dtype) {
    switch (dtype) {
    case DType::U64:
        return 8;
    case DType::BF16:
    case DType::F16:
        return 2;
    default:
        return 4; // F32 and I32
    }
}

} // namespace

Result<std::unique_ptr<GpuRunner>> GpuRunner::open(const metal::Device& device,
                                                   const std::filesystem::path& model_dir,
                                                   const GpuRunnerOptions& options) {
    const std::filesystem::path metallib = find_metallib(options.metallib);
    if (!std::filesystem::exists(metallib)) {
        return fail(ErrorCode::NotFound,
                    "{}: the Metal kernels, which build only with the Metal compiler of full "
                    "Xcode",
                    metallib.string());
    }
    // A decode pass holds one token, a prompt pass up to `chunk` (ADR-031). The KV cache's
    // sliding rings make room for a whole pass. Prefetch and the trace need the RouterGuess
    // steps. With prefetch, one step of slots stays out of the guesses' reach, so the next
    // acquisition always finds its slots.
    const bool tracing = !options.trace.empty();
    const auto chunk =
        std::max<std::int64_t>(1, std::min(options.prefill_chunk, options.max_context));
    auto model =
        load_model(device, model_dir,
                   {.repacked = options.repacked,
                    .max_context = options.max_context,
                    .max_chunk = chunk,
                    .kv_row_multiple = MACINFER_PREFILL_ATTENTION_KEYS,
                    .expert_cache_bytes = options.expert_cache_bytes,
                    .prefetch_reserve_steps = options.prefetch ? 1 : 0,
                    .reader = options.reader,
                    .plan = {.prefetch_guess = options.prefetch || tracing},
                    .workspace_bytes = [chunk, tracing, baseline = options.prefill_baseline](
                                           const GptOssConfig& config, const ForwardPlan& plan) {
                        return work_buffer_bytes(config, plan, static_cast<std::size_t>(chunk),
                                                 tracing, baseline);
                    }});
    if (!model) {
        return forward_error(model);
    }
    // The simple kernels' limits: attention splits a head over 32 lanes (at most 4 values
    // each), MXFP4 rows hold blocks of 32 values, and matvec_bf16 reads 4 values at a time.
    const auto& c = model->config;
    if (c.head_dim % 32 != 0 || c.head_dim > 128 || c.hidden_size % 32 != 0 ||
        c.intermediate_size % 32 != 0 || c.experts_per_token > 8) {
        return fail(ErrorCode::Unsupported,
                    "the GPU kernels need head_dim a multiple of 32 up to 128, hidden and "
                    "intermediate sizes that are multiples of 32, and at most 8 experts per "
                    "token; this model has {}, {}, {} and {}",
                    c.head_dim, c.hidden_size, c.intermediate_size, c.experts_per_token);
    }
    auto pipelines = metal::PipelineCache::load_metallib(device, metallib);
    if (!pipelines) {
        return forward_error(pipelines);
    }
    if (auto built = pipelines->precompile(kKernels); !built) {
        return forward_error(built, "the kernels of engine.metallib");
    }
    auto queue = metal::CommandQueue::create(device, "gpt-oss");
    if (!queue) {
        return forward_error(queue);
    }
    // A decode pass needs about 25 segments x 20 parameter structs of at most 48 bytes, and
    // the arena resets after each pass. A prompt pass resets it after each segment.
    auto params = metal::ParamArena::create(device, 64 << 10, "gpt-oss params");
    if (!params) {
        return forward_error(params);
    }
    auto table = metal::new_argument_table(device);
    if (!table) {
        return forward_error(table);
    }
    auto residency = metal::ResidencySet::create(device, "gpt-oss activations", 32);
    if (!residency) {
        return forward_error(residency);
    }
    std::unique_ptr<GpuRunner> runner(
        new GpuRunner(device, std::move(*model), std::move(*pipelines), std::move(*queue),
                      std::move(*params), std::move(*table), std::move(*residency)));
    // Before the buffers, which are sized for the longest pass and the trace: a trace also
    // needs the scores of the router two layers ahead.
    runner->prefill_baseline_ = options.prefill_baseline;
    runner->tiled_prompt_attention_ = options.tiled_prompt_attention;
    runner->enable_prefill(static_cast<std::size_t>(chunk));
    if (tracing) {
        auto writer = experts::TraceWriter::create(options.trace);
        if (!writer) {
            return forward_error(writer);
        }
        runner->trace_.emplace(std::move(*writer));
    }
    if (auto ok = runner->create_buffers(); !ok) {
        return forward_error(ok);
    }
    if (options.kernel_times) {
        // One pass writes about 25 segments x 20 entries.
        auto heap = metal::TimestampHeap::create(device, 2048, "gpt-oss kernel times");
        if (!heap) {
            return forward_error(heap);
        }
        runner->timestamps_.emplace(std::move(*heap));
    }
    runner->gate_ = NS::TransferPtr(device.get()->newSharedEvent());
    if (!runner->gate_) {
        return fail(ErrorCode::Metal, "cannot create the gate event of the segments");
    }
    auto& store = *runner->model_.store;
    if (options.resident && store.pool().total_bytes() >= store.index().total_bytes()) {
        if (auto ok = runner->start_resident(); !ok) {
            return forward_error(ok);
        }
    } else if (options.prefetch) {
        // As many guesses as a token uses, as in the CPU runner (ADR-006). Milestone 6 tunes
        // the number for the GPU runner.
        const auto& config = runner->model_.config;
        runner->prefetch_guesses_ =
            options.prefetch_guesses > 0 ? options.prefetch_guesses : config.experts_per_token;
        runner->prefetcher_ = std::make_unique<experts::Prefetcher>(store, config.num_layers,
                                                                    runner->prefetch_guesses_);
    }
    return runner;
}

namespace {

// The inputs that a prompt pass copies to half for its TensorOps products (ADR-029, ADR-030):
// the input of each BF16 product, and the SwiGLU output that the experts' down product reads.
std::set<std::string, std::less<>> half_copy_inputs(const ForwardPlan& plan) {
    std::set<std::string, std::less<>> names;
    for (const auto& segment : plan.segments) {
        for (const auto& step : segment.steps) {
            const bool product =
                step.op == Op::Linear || step.op == Op::Router || step.op == Op::RouterGuess;
            if ((product && step.layer >= 0) || step.op == Op::ExpertDown) {
                names.insert(step.inputs[0]);
            }
        }
    }
    return names;
}

struct BufferSpec {
    std::string name;
    std::size_t bytes = 0;
};

// The work buffers of a runner whose passes hold up to `chunk` tokens, without the few small
// tables of create_buffers(). Each activation holds one row per token of the longest pass, or
// that per layer. load_model() sums them to size the automatic expert cache (ADR-040).
std::vector<BufferSpec> work_buffers(const GptOssConfig& c, const ForwardPlan& plan,
                                     std::size_t chunk, bool trace, bool baseline) {
    std::vector<BufferSpec> specs;
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const auto layers = static_cast<std::size_t>(c.num_layers);
    std::map<std::string, std::size_t, std::less<>> elements;
    for (const auto& activation : plan.activations) {
        const auto rows =
            (has_layer_rows(activation.name) ? layers : 1) * (activation.per_token ? chunk : 1);
        elements[activation.name] = static_cast<std::size_t>(activation.elements);
        specs.push_back({activation.name, rows * static_cast<std::size_t>(activation.elements) *
                                              dtype_bytes(activation.dtype)});
    }
    const auto num_experts = static_cast<std::size_t>(c.num_experts);
    if (trace) {
        // The scores of the router two layers ahead. Only the trace reads them.
        specs.push_back({"guess2_logits", layers * chunk * num_experts * sizeof(float)});
    }
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    specs.push_back({"expert_down", chunk * k * hidden * sizeof(float)});
    if (chunk > 1) {
        // The prompt pass's own buffers: the half copies of the inputs of its TensorOps
        // products, the grouped rows of the experts, and the two row lists.
        for (const auto& name : half_copy_inputs(plan)) {
            specs.push_back({name + "_half", chunk * elements.at(name) * 2});
        }
        specs.push_back({"expert_rows", chunk * k * hidden * 2});
        for (const char* list : {"expert_tokens", "expert_rows_map"}) {
            specs.push_back({list, chunk * k * sizeof(std::uint32_t)});
        }
        if (baseline) {
            // Every expert of a layer as half weights, gate_up or down, for the baseline.
            const auto inter = static_cast<std::size_t>(c.intermediate_size);
            const std::size_t matrix = std::max(2 * inter * hidden, hidden * inter);
            specs.push_back({"expert_weights_half", num_experts * matrix * 2});
        }
    }
    return specs;
}

} // namespace

std::uint64_t GpuRunner::work_buffer_bytes(const GptOssConfig& config, const ForwardPlan& plan,
                                           std::size_t chunk, bool trace, bool baseline) {
    std::uint64_t total = 0;
    for (const auto& spec : work_buffers(config, plan, chunk, trace, baseline)) {
        total += spec.bytes;
    }
    return total;
}

Status GpuRunner::create_buffers() {
    const auto& c = model_.config;
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    auto add = [&](const std::string& name, std::size_t bytes) -> Status {
        auto made = device_.new_shared_buffer(bytes, name);
        if (!made) {
            return forward_error(made, name);
        }
        residency_.add(made->get());
        const MTL::GPUAddress addr = (*made)->gpuAddress();
        const std::size_t len = (*made)->length();
        buffers_.insert_or_assign(
            name, BufferEntry{.buffer = std::move(*made), .address = addr, .length = len});
        return {};
    };
    for (const auto& activation : model_.plan.activations) {
        elements_[activation.name] = static_cast<std::size_t>(activation.elements);
    }
    if (prefill_chunk_ > 1) {
        half_copies_ = half_copy_inputs(model_.plan);
    }
    for (const auto& spec :
         work_buffers(c, model_.plan, prefill_chunk_, trace_.has_value(), prefill_baseline_)) {
        if (auto ok = add(spec.name, spec.bytes); !ok) {
            return ok;
        }
    }
    if (auto ok = add("inv_freq", model_.rope.inv_freq.size() * sizeof(float)); !ok) {
        return ok;
    }
    for (const char* table : {"gate_up_products", "down_products"}) {
        if (auto ok = add(table, k * sizeof(Mxfp4Product)); !ok) {
            return ok;
        }
    }
    std::memcpy(buffer("inv_freq")->contents(), model_.rope.inv_freq.data(),
                model_.rope.inv_freq.size() * sizeof(float));
    residency_.add(params_.buffer());
    residency_.commit();
    queue_.add_residency_set(residency_);
    queue_.add_residency_set(model_.weights.residency());
    queue_.add_residency_set(model_.kv.residency());
    queue_.add_residency_set(model_.store->pool().residency());
    last_experts_.resize(k);
    return {};
}

MTL::Buffer* GpuRunner::buffer(std::string_view name) const {
    return buffers_.find(name)->second.buffer.get();
}

MTL::GPUAddress GpuRunner::address(std::string_view name) const {
    return buffers_.find(name)->second.address;
}

std::size_t GpuRunner::row_offset(std::string_view name, int layer) const {
    if (!has_layer_rows(name)) {
        return 0;
    }
    const auto layers = static_cast<std::size_t>(model_.config.num_layers);
    return static_cast<std::size_t>(layer) * (buffers_.find(name)->second.length / layers);
}

Result<const WeightTensor*> GpuRunner::weight(std::string_view name) const {
    const WeightTensor* tensor = model_.weights.find(name);
    if (tensor == nullptr) {
        return fail(ErrorCode::NotFound, "the fixed weights have no tensor {}", name);
    }
    return tensor;
}

std::size_t GpuRunner::order_bit(std::string_view name) {
    if (const auto it = order_ids_.find(name); it != order_ids_.end()) {
        return it->second;
    }
    const std::size_t id = order_ids_.size();
    order_ids_.emplace(std::string(name), id);
    return id;
}

void GpuRunner::clear_order() {
    written_bits_ = {};
    read_bits_ = {};
    if (!written_overflow_.empty()) {
        written_overflow_.clear();
    }
    if (!read_overflow_.empty()) {
        read_overflow_.clear();
    }
}

void GpuRunner::order(MTL4::ComputeCommandEncoder* encoder,
                      std::initializer_list<std::string_view> reads,
                      std::initializer_list<std::string_view> writes) {
    std::array<std::uint64_t, 2> r_mask{};
    std::array<std::uint64_t, 2> w_mask{};
    bool wait = false;
    for (const auto name : reads) {
        const std::size_t bit = order_bit(name);
        if (bit < 128) {
            r_mask[bit >> 6] |= std::uint64_t{1} << (bit & 63);
        } else {
            wait = wait || written_overflow_.contains(name);
        }
    }
    for (const auto name : writes) {
        const std::size_t bit = order_bit(name);
        if (bit < 128) {
            w_mask[bit >> 6] |= std::uint64_t{1} << (bit & 63);
        } else {
            wait = wait || written_overflow_.contains(name) || read_overflow_.contains(name);
        }
    }
    if (!wait) {
        const std::uint64_t hit0 =
            (r_mask[0] & written_bits_[0]) | (w_mask[0] & (written_bits_[0] | read_bits_[0]));
        const std::uint64_t hit1 =
            (r_mask[1] & written_bits_[1]) | (w_mask[1] & (written_bits_[1] | read_bits_[1]));
        wait = (hit0 | hit1) != 0;
    }
    if (wait) {
        metal::barrier(encoder);
        clear_order();
    }
    read_bits_[0] |= r_mask[0];
    read_bits_[1] |= r_mask[1];
    written_bits_[0] |= w_mask[0];
    written_bits_[1] |= w_mask[1];
    for (const auto name : reads) {
        if (order_bit(name) >= 128) {
            read_overflow_.emplace(name);
        }
    }
    for (const auto name : writes) {
        if (order_bit(name) >= 128) {
            written_overflow_.emplace(name);
        }
    }
}

void GpuRunner::dispatch(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                         std::string_view label, std::initializer_list<MTL::GPUAddress> args,
                         std::size_t groups, std::size_t threads) {
    dispatch(encoder, kernel, label, args, MTL::Size(groups, 1, 1), threads);
}

void GpuRunner::dispatch(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                         std::string_view label, std::initializer_list<MTL::GPUAddress> args,
                         MTL::Size groups, std::size_t threads) {
    // open() built every kernel that a pass can use, so get() finds it in the cache.
    metal::dispatch(encoder, table_.get(), *pipelines_.get(kernel), args, groups, threads);
    stamp(encoder, label);
}

void GpuRunner::dispatch_specialized(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                                     std::span<const metal::FunctionConstant> constants,
                                     std::string_view label,
                                     std::initializer_list<MTL::GPUAddress> args,
                                     std::size_t groups, std::size_t threads) {
    dispatch_specialized(encoder, kernel, constants, label, args, MTL::Size(groups, 1, 1), threads);
}

void GpuRunner::dispatch_specialized(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                                     std::span<const metal::FunctionConstant> constants,
                                     std::string_view label,
                                     std::initializer_list<MTL::GPUAddress> args, MTL::Size groups,
                                     std::size_t threads) {
    auto pipeline = pipelines_.get(kernel, constants);
    metal::dispatch(encoder, table_.get(), pipeline ? *pipeline : nullptr, args, groups, threads);
    stamp(encoder, label);
}

void GpuRunner::stamp(MTL4::ComputeCommandEncoder* encoder, std::string_view label) {
    if (!timestamps_ || stamp_labels_.size() >= timestamps_->size()) {
        return;
    }
    timestamps_->write(encoder, stamp_labels_.size());
    stamp_labels_.emplace_back(label);
}

void GpuRunner::account_kernel_times() {
    if (!timestamps_ || stamp_labels_.empty()) {
        return;
    }
    // A kernel's time runs from the timestamp before it, in the same command buffer, to its
    // own. The start mark of each command buffer has an empty label.
    const auto times = timestamps_->resolve(0, stamp_labels_.size());
    std::optional<double> previous;
    for (std::size_t i = 0; i < times.size(); ++i) {
        if (stamp_labels_[i].empty()) {
            previous = times[i];
            continue;
        }
        if (previous && times[i]) {
            kernel_times_[stamp_labels_[i]] += *times[i] - *previous;
        }
        previous = times[i];
    }
    timestamps_->invalidate(0, stamp_labels_.size());
    stamp_labels_.clear();
}

Status GpuRunner::encode_step(MTL4::ComputeCommandEncoder* encoder, const Step& step) {
    if (auto ok = encode_kernels(encoder, step); !ok) {
        return ok;
    }
    if (pass_tokens_ > 1 && step.layer >= 0) {
        for (const auto& output : step.outputs) {
            if (half_copies_.contains(output)) {
                encode_to_half(encoder, output);
            }
        }
    }
    return {};
}

void GpuRunner::encode_to_half(MTL4::ComputeCommandEncoder* encoder, std::string_view name) {
    const auto half = std::string(name) + "_half";
    const auto count = static_cast<std::uint32_t>(pass_tokens_ * elements_.find(name)->second);
    order(encoder, {name}, {half});
    dispatch(encoder, "to_half", "to half",
             {address(name), address(half), param(CountParams{.count = count, .pad = 0})},
             groups_for(count), kThreads);
}

Status GpuRunner::encode_kernels(MTL4::ComputeCommandEncoder* encoder, const Step& step) {
    const auto& c = model_.config;
    const auto hidden = static_cast<std::uint32_t>(c.hidden_size);
    const auto inter = static_cast<std::uint32_t>(c.intermediate_size);
    const auto k = static_cast<std::uint32_t>(c.experts_per_token);
    const auto heads = static_cast<std::uint32_t>(c.num_heads);
    const auto kv_heads = static_cast<std::uint32_t>(c.num_kv_heads);
    const auto head_dim = static_cast<std::uint32_t>(c.head_dim);
    const auto position = static_cast<std::uint64_t>(position_);
    // A prompt pass has several tokens. Its output head reads only the last token's row:
    // the logits of the earlier tokens are not needed. last is that row's byte offset.
    const auto tokens = static_cast<std::uint32_t>(pass_tokens_);
    const bool prompt = tokens > 1;
    const bool head = step.layer < 0 && step.op != Op::Embed;
    const std::size_t last = head ? (pass_tokens_ - 1) * hidden * sizeof(float) : 0;
    if (prompt && (step.op == Op::ExpertGateUp || step.op == Op::ExpertDown)) {
        return encode_expert_groups(encoder, step);
    }

    switch (step.op) {
    case Op::Embed: {
        auto table = weight(step.weights[0]);
        if (!table) {
            return forward_error(table);
        }
        order(encoder, {step.inputs[0]}, {step.outputs[0]});
        dispatch(encoder, "embed", "embedding",
                 {(*table)->gpu_address(), address(step.inputs[0]), address(step.outputs[0]),
                  param(EmbedParams{.cols = hidden, .tokens = tokens})},
                 groups_for(std::size_t{tokens} * hidden), kThreads);
        return {};
    }
    case Op::RmsNorm: {
        auto norm = weight(step.weights[0]);
        if (!norm) {
            return forward_error(norm);
        }
        order(encoder, {step.inputs[0]}, {step.outputs[0]});
        const std::uint32_t rows = head ? 1 : tokens;
        const auto norm_cols = static_cast<std::uint32_t>((*norm)->shape[0]);
        const std::array norm_fc = {
            metal::FunctionConstant::from_uint(MACINFER_GPTOSS_FC_NORM_COLS, norm_cols),
            metal::FunctionConstant::from_bool(MACINFER_GPTOSS_FC_NORM_NO_WEIGHT, false)};
        dispatch_specialized(
            encoder, "rms_norm", norm_fc, "rms norm",
            {address(step.inputs[0]) + last, (*norm)->gpu_address(),
             address(step.outputs[0]) + last,
             param(RmsNormParams{
                 .cols = norm_cols, .tokens = rows, .eps = c.rms_norm_eps, .no_weight = 0})},
            rows, kThreads);
        return {};
    }
    case Op::Linear:
    case Op::Router: {
        const std::string_view bf16_label = step.op == Op::Router ? "router"
                                            : step.layer < 0      ? "lm_head"
                                                                  : "attention projections";
        const std::string_view bias =
            step.weights.size() > 1 ? step.weights[1] : std::string_view{};
        Status ok;
        if (prompt && !head) {
            ok = encode_matmul_bf16(encoder, bf16_label, step.weights[0], bias, step.inputs[0],
                                    step.outputs[0], address(step.outputs[0]));
        } else {
            order(encoder, {step.inputs[0]}, {step.outputs[0]});
            ok = encode_bf16(encoder, bf16_label, step.weights[0], bias,
                             address(step.inputs[0]) + last, address(step.outputs[0]));
        }
        if (!ok) {
            return ok;
        }
        if (step.op == Op::Router) {
            // The router's logits, then its top k, one thread per token: outputs are logits,
            // ids, weights. The ids go into the layer's own rows.
            order(encoder, {step.outputs[0]}, {step.outputs[1], step.outputs[2]});
            const std::array router_fc = {
                metal::FunctionConstant::from_uint(MACINFER_GPTOSS_FC_NUM_EXPERTS,
                                                   static_cast<std::uint32_t>(c.num_experts)),
                metal::FunctionConstant::from_uint(MACINFER_GPTOSS_FC_EXPERTS_K, k)};
            dispatch_specialized(
                encoder, "router_top_k", router_fc, "router top-k",
                {address(step.outputs[0]), address(step.outputs[1], step.layer),
                 address(step.outputs[2]),
                 param(RouterParams{.experts = static_cast<std::uint32_t>(c.num_experts),
                                    .k = k,
                                    .tokens = tokens,
                                    .pad = 0})},
                (tokens + 31) / 32, 32);
        }
        return {};
    }
    case Op::RouterGuess: {
        // The router of the next layer on this layer's hidden state. Its scores go into the
        // next layer's row of guess_logits. For a trace, the router two layers ahead runs on
        // the same hidden state, as in the CPU runner (ADR-012).
        // A prompt pass prefetches nothing, so only its trace needs the guesses.
        if (prompt && !trace_) {
            return {};
        }
        const int next = step.layer + 1;
        const auto guess = [&](const std::string& weight_name, const std::string& bias_name,
                               std::string_view out, int layer) -> Status {
            if (prompt) {
                return encode_matmul_bf16(encoder, "router guess", weight_name, bias_name,
                                          step.inputs[0], out, address(out, layer));
            }
            order(encoder, {step.inputs[0]}, {out});
            return encode_bf16(encoder, "router guess", weight_name, bias_name,
                               address(step.inputs[0]), address(out, layer));
        };
        if (auto ok = guess(step.weights[0], step.weights[1], step.outputs[0], next); !ok) {
            return ok;
        }
        if (trace_ && next + 1 < c.num_layers) {
            return guess(layer_tensor(next + 1, "mlp.router.weight"),
                         layer_tensor(next + 1, "mlp.router.bias"), "guess2_logits", next + 1);
        }
        return {};
    }
    case Op::Rope:
        order(encoder, {step.inputs[0], step.inputs[1]}, {step.outputs[0], step.outputs[1]});
        dispatch(encoder, "rope", "rope",
                 {address(step.inputs[0]), address(step.inputs[1]), address("inv_freq"),
                  param(RopeParams{.heads = heads,
                                   .kv_heads = kv_heads,
                                   .head_dim = head_dim,
                                   .tokens = tokens,
                                   .start_position = position,
                                   .attention_scaling = model_.rope.attention_scaling,
                                   .pad = 0})},
                 groups_for(std::size_t{tokens} * (heads + kv_heads) * head_dim / 2), kThreads);
        return {};
    case Op::KvWrite: {
        const int layer = step.layer;
        order(encoder, {step.inputs[0], step.inputs[1]}, {step.outputs[0]});
        const auto cap = static_cast<std::uint64_t>(model_.kv.capacity(layer));
        const std::array kv_fc = {
            metal::FunctionConstant::from_uint(MACINFER_GPTOSS_FC_KV_ROW_FLOATS,
                                               kv_heads * head_dim),
            metal::FunctionConstant::from_uint(MACINFER_GPTOSS_FC_CAPACITY,
                                               static_cast<std::uint32_t>(cap))};
        dispatch_specialized(encoder, "kv_write", kv_fc, "kv write",
                             {address(step.inputs[0]), address(step.inputs[1]),
                              model_.kv.keys_address(layer), model_.kv.values_address(layer),
                              param(KvWriteParams{.row_floats = kv_heads * head_dim,
                                                  .tokens = tokens,
                                                  .start_position = position,
                                                  .capacity = cap})},
                             groups_for(std::size_t{tokens} * kv_heads * head_dim), kThreads);
        return {};
    }
    case Op::Attention: {
        const int layer = step.layer;
        auto sinks = weight(step.weights[0]);
        if (!sinks) {
            return forward_error(sinks);
        }
        order(encoder, {step.inputs[0], step.inputs[1]}, {step.outputs[0]});
        const std::initializer_list<MTL::GPUAddress> args = {
            address(step.inputs[0]),
            model_.kv.keys_address(layer),
            model_.kv.values_address(layer),
            (*sinks)->gpu_address(),
            address(step.outputs[0]),
            param(AttentionParams{.heads = heads,
                                  .kv_heads = kv_heads,
                                  .head_dim = head_dim,
                                  .tokens = tokens,
                                  .start_position = position,
                                  .capacity = static_cast<std::uint64_t>(model_.kv.capacity(layer)),
                                  .window = static_cast<std::uint64_t>(step.window),
                                  .scale = 1.0f / std::sqrt(static_cast<float>(head_dim)),
                                  .pad = 0})};
        if (tokens > 1 && tiled_prompt_attention_) {
            // One threadgroup per query head and tile of tokens (ADR-036).
            const std::size_t tiles =
                (tokens + MACINFER_PREFILL_ATTENTION_ROWS - 1) / MACINFER_PREFILL_ATTENTION_ROWS;
            dispatch(encoder, "attention_prefill", "attention", args, MTL::Size(heads, tiles, 1),
                     std::size_t{32} * MACINFER_PREFILL_ATTENTION_SIMDGROUPS);
            return {};
        }
        std::vector<metal::FunctionConstant> attn_fc = {
            metal::FunctionConstant::from_uint(MACINFER_GPTOSS_FC_HEADS, heads),
            metal::FunctionConstant::from_uint(MACINFER_GPTOSS_FC_KV_HEADS, kv_heads),
            metal::FunctionConstant::from_uint(MACINFER_GPTOSS_FC_HEAD_DIM, head_dim),
            metal::FunctionConstant::from_uint(
                MACINFER_GPTOSS_FC_CAPACITY,
                static_cast<std::uint32_t>(model_.kv.capacity(layer)))};
        if (step.window == 0 || step.window >= 8) {
            attn_fc.push_back(metal::FunctionConstant::from_uint(
                MACINFER_GPTOSS_FC_WINDOW, static_cast<std::uint32_t>(step.window)));
        }
        dispatch_specialized(encoder, "attention", attn_fc, "attention", args,
                             std::size_t{heads} * tokens, kThreads);
        return {};
    }
    case Op::Add: {
        const auto count = tokens * hidden; // the residual of the pass's tokens
        order(encoder, {step.inputs[0], step.inputs[1]}, {step.outputs[0]});
        dispatch(encoder, "add", "residual add",
                 {address(step.outputs[0]), address(step.inputs[1]),
                  param(CountParams{.count = count, .pad = 0})},
                 groups_for(count), kThreads);
        return {};
    }
    case Op::ExpertGateUp: {
        const std::uint32_t rows = 2 * inter;
        order(encoder, {step.inputs[0], "gate_up_products"}, {step.outputs[0]});
        dispatch(encoder, "matvec_mxfp4", "experts gate_up",
                 {address(step.inputs[0]), address(step.outputs[0]), address("gate_up_products"),
                  param(Mxfp4Params{.rows = rows,
                                    .cols = hidden,
                                    .products = k,
                                    .groups_per_product =
                                        static_cast<std::uint32_t>(matvec_groups(rows))})},
                 k * matvec_groups(rows), kThreads);
        return {};
    }
    case Op::SwiGlu:
        order(encoder, {step.inputs[0]}, {step.outputs[0]});
        dispatch(encoder, "swiglu", "swiglu",
                 {address(step.inputs[0]), address(step.outputs[0]),
                  param(SwiGluParams{.inter = inter,
                                     .rows = tokens * k,
                                     .alpha = c.swiglu_alpha,
                                     .limit = c.swiglu_limit})},
                 groups_for(std::size_t{tokens} * k * inter), kThreads);
        return {};
    case Op::ExpertDown: {
        // Each expert's down product into its own row of expert_down, then the router's
        // weighted sum of the k rows into moe_out. Inputs: act, weights, slots.
        order(encoder, {step.inputs[0], "down_products"}, {"expert_down"});
        dispatch(encoder, "matvec_mxfp4", "experts down",
                 {address(step.inputs[0]), address("expert_down"), address("down_products"),
                  param(Mxfp4Params{.rows = hidden,
                                    .cols = inter,
                                    .products = k,
                                    .groups_per_product =
                                        static_cast<std::uint32_t>(matvec_groups(hidden))})},
                 k * matvec_groups(hidden), kThreads);
        order(encoder, {"expert_down", step.inputs[1]}, {step.outputs[0]});
        dispatch(encoder, "expert_sum", "expert sum",
                 {address("expert_down"), address(step.inputs[1]), address(step.outputs[0]),
                  param(ExpertSumParams{.hidden = hidden, .k = k, .tokens = 1, .pad = 0})},
                 groups_for(hidden), kThreads);
        return {};
    }
    }
    return fail(ErrorCode::Unsupported, "{}: the GPU runner has no kernel for this step",
                step.label);
}

Status GpuRunner::encode_bf16(MTL4::ComputeCommandEncoder* encoder, std::string_view label,
                              std::string_view weight_name, std::string_view bias_name,
                              MTL::GPUAddress x, MTL::GPUAddress y) {
    auto w = weight(weight_name);
    if (!w) {
        return forward_error(w);
    }
    if ((*w)->dtype != DType::BF16 || (*w)->shape.size() != 2 || (*w)->shape[1] % 4 != 0) {
        return fail(ErrorCode::Format,
                    "{}: matvec_bf16 needs a BF16 matrix with a multiple of 4 columns",
                    weight_name);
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
    const std::array fc = {
        metal::FunctionConstant::from_bool(MACINFER_GPTOSS_FC_HAS_BIAS, bias != nullptr)};
    dispatch_specialized(encoder, "matvec_bf16", fc, label,
                         {(*w)->gpu_address(), x,
                          bias != nullptr ? bias->gpu_address() : (*w)->gpu_address(), y,
                          param(MatvecParams{.rows = rows,
                                             .cols = static_cast<std::uint32_t>((*w)->shape[1]),
                                             .has_bias = bias != nullptr ? 1u : 0u,
                                             .pad = 0})},
                         matvec_groups(rows), kThreads);
    return {};
}

Status GpuRunner::account_timings() {
    std::optional<Error> error;
    for (const auto& timing : queue_.drain_timings()) {
        const auto allowed = std::ranges::find(allowed_, timing.value, &Resumed::first);
        if (allowed != allowed_.end()) {
            times_.launch_s += timing.gpu_start_s - allowed->second;
            allowed_.erase(allowed);
        }
        const auto resumed = std::ranges::find(resumed_, timing.value, &Resumed::first);
        if (resumed != resumed_.end()) {
            times_.wake_s += resumed->second - timing.gpu_end_s;
            resumed_.erase(resumed);
        }
        if (timing.error && !error) {
            error = timing.error;
        }
    }
    if (error) {
        return std::unexpected(*error);
    }
    return {};
}

Status GpuRunner::hand_off(int layer, std::uint64_t use_until) {
    const auto& c = model_.config;
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const auto* ids = static_cast<const std::int32_t*>(contents("expert_ids", layer));
    for (std::size_t r = 0; r < k; ++r) {
        if (ids[r] < 0 || ids[r] >= c.num_experts) {
            return fail(ErrorCode::Format, "layer {}: the router chose expert {}", layer, ids[r]);
        }
        last_experts_[r] = ids[r];
    }
    // The next segment's command buffer reads the slots, so they stay until the timeline
    // passes its value. begin_acquire() queues the reads of the misses and returns at once.
    const std::uint64_t completed = queue_.completed_value();
    auto acquisition = model_.store->begin_acquire(layer, last_experts_, use_until, completed);
    if (!acquisition) {
        return forward_error(acquisition, std::format("layer {} experts", layer));
    }
    // The guesses for the next layer queue behind those reads (ADR-026). They read while
    // this layer waits, and while the GPU runs the next segment.
    if (prefetcher_) {
        prefetcher_->on_real_choice(layer, last_experts_);
        if (layer + 1 < c.num_layers) {
            const auto* scores = static_cast<const float*>(contents("guess_logits", layer + 1));
            prefetcher_->on_early_scores(
                layer + 1, std::span(scores, static_cast<std::size_t>(c.num_experts)), completed);
        }
    }
    while (!acquisition->done()) {
        if (auto ready = model_.store->wait_any(*acquisition); !ready) {
            return forward_error(ready, std::format("layer {} experts", layer));
        }
    }
    const auto& slots = acquisition->slots;
    const auto& index = model_.store->index().layers[static_cast<std::size_t>(layer)];
    const auto part = [&](const char* name) { return index.find_part(name); };
    const auto* gate_up_blocks = part("gate_up_proj_blocks");
    const auto* gate_up_scales = part("gate_up_proj_scales");
    const auto* gate_up_bias = part("gate_up_proj_bias");
    const auto* down_blocks = part("down_proj_blocks");
    const auto* down_scales = part("down_proj_scales");
    const auto* down_bias = part("down_proj_bias");
    if (!gate_up_blocks || !gate_up_scales || !gate_up_bias || !down_blocks || !down_scales ||
        !down_bias) {
        return fail(ErrorCode::NotFound, "layer {}: an expert part is missing", layer);
    }
    auto* gate_up = static_cast<Mxfp4Product*>(buffer("gate_up_products")->contents());
    auto* down = static_cast<Mxfp4Product*>(buffer("down_products")->contents());
    const auto inter = static_cast<std::uint32_t>(c.intermediate_size);
    const auto hidden = static_cast<std::uint32_t>(c.hidden_size);
    for (std::size_t r = 0; r < k; ++r) {
        const std::uint64_t slot = model_.store->pool().gpu_address(slots[r]);
        const auto rank = static_cast<std::uint32_t>(r);
        // gate_up reads the normed hidden state and writes rank r's 2 x inter values; down
        // reads rank r's inter activations and writes its row of expert_down.
        gate_up[r] = {.blocks = slot + gate_up_blocks->offset,
                      .scales = slot + gate_up_scales->offset,
                      .bias = slot + gate_up_bias->offset,
                      .x = 0,
                      .y = rank * 2 * inter};
        down[r] = {.blocks = slot + down_blocks->offset,
                   .scales = slot + down_scales->offset,
                   .bias = slot + down_bias->offset,
                   .x = rank * inter,
                   .y = rank * hidden};
    }
    return {};
}

Status GpuRunner::run_pass(std::int32_t token, bool prefill) {
    if (auto room = model_.kv.check_append(1); !room) {
        return room;
    }
    position_ = model_.kv.length();
    pass_tokens_ = 1;
    std::memcpy(buffer("token")->contents(), &token, sizeof token);
    params_.reset(); // the last pass waited for its last segment, so nothing reads them
    if (auto ran = resident_ ? run_resident_pass() : run_segments(); !ran) {
        return ran;
    }
    return write_trace(prefill);
}

Status GpuRunner::run_segments() {
    // Segment s + 1 is encoded and submitted while the GPU runs segment s, behind a gate
    // that the CPU opens after the hand-off of segment s (ADR-021). The GPU then starts it
    // as soon as the gate opens, without the delay of a new commit.
    const auto& segments = model_.plan.segments;
    auto first = encode_and_submit(0, 0);
    if (!first) {
        return forward_error(first);
    }
    std::uint64_t current = *first;
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const bool last = s + 1 == segments.size();
        std::uint64_t next = 0;
        std::uint64_t gate = 0;
        if (!last) {
            gate = ++gate_value_;
            auto submitted = encode_and_submit(s + 1, gate);
            if (!submitted) {
                return forward_error(submitted);
            }
            next = *submitted;
        }
        // From here on the gate must open on every path, or the next segment never runs.
        const auto open_gate = [&] {
            if (gate != 0) {
                gate_->setSignaledValue(gate);
                allowed_.emplace_back(next, metal::host_time_seconds());
                gate = 0;
            }
        };
        if (!queue_.wait_polling(current, std::chrono::milliseconds(20),
                                 std::chrono::seconds(60))) {
            open_gate();
            return fail(ErrorCode::Timeout, "the GPU did not finish segment {} in 60 s", s);
        }
        resumed_.emplace_back(current, metal::host_time_seconds());
        if (segments[s].handoff == Handoff::RouterChoice) {
            const double handoff = metal::host_time_seconds();
            if (auto ok = hand_off(segments[s].handoff_layer, next); !ok) {
                open_gate();
                return ok;
            }
            times_.handoff_s += metal::host_time_seconds() - handoff;
        }
        open_gate();
        current = next;
    }
    if (auto ok = model_.kv.advance(1); !ok) {
        return ok;
    }
    model_.store->end_token();
    account_kernel_times();
    return account_timings();
}

Result<std::uint64_t> GpuRunner::encode_and_submit(std::size_t s, std::uint64_t gate) {
    const double begin = metal::host_time_seconds();
    auto list = queue_.begin(std::format("segment {}", s), static_cast<std::int64_t>(s));
    if (!list) {
        return forward_error(list);
    }
    auto* encoder = list->compute();
    // Hazards inside this command buffer only: the segment before it is ordered by the
    // gate, which opens after the CPU saw it finish.
    clear_order();
    stamp(encoder, "");
    for (const auto& step : model_.plan.segments[s].steps) {
        if (auto ok = encode_step(encoder, step); !ok) {
            encoder->endEncoding();
            return forward_error(ok);
        }
    }
    if (param_error_) {
        encoder->endEncoding();
        return std::unexpected(*std::exchange(param_error_, std::nullopt));
    }
    times_.encode_s += metal::host_time_seconds() - begin;
    ++times_.segments;
    if (gate == 0) {
        const std::uint64_t value = queue_.submit(*list);
        allowed_.emplace_back(value, metal::host_time_seconds());
        return value;
    }
    return queue_.submit_gated(*list, gate_.get(), gate);
}

Result<std::span<const float>> GpuRunner::step(std::span<const std::int32_t> tokens) {
    if (tokens.empty()) {
        return fail(ErrorCode::InvalidArgument, "no tokens to read");
    }
    for (const std::int32_t token : tokens) {
        if (token < 0 || token >= model_.config.vocab_size) {
            return fail(ErrorCode::InvalidArgument, "token {} is outside the embedding", token);
        }
    }
    // As in the CPU runner, a call with several tokens reads a prompt, and a call with one
    // token decodes. A prompt goes in passes of up to prefill_chunk_ tokens, or token by
    // token where the GPU or the cache cannot run such a pass.
    const bool prefill = tokens.size() > 1;
    if (prefill && prefill_chunk_ > 1) {
        for (std::size_t begin = 0; begin < tokens.size(); begin += prefill_chunk_) {
            const auto count = std::min(prefill_chunk_, tokens.size() - begin);
            auto ok = count > 1 ? run_prompt_pass(tokens.subspan(begin, count))
                                : run_pass(tokens[begin], true);
            if (!ok) {
                return forward_error(ok);
            }
        }
    } else {
        for (const std::int32_t token : tokens) {
            if (auto ok = run_pass(token, prefill); !ok) {
                return forward_error(ok);
            }
        }
    }
    return std::span<const float>(static_cast<const float*>(buffer("logits")->contents()),
                                  static_cast<std::size_t>(model_.config.vocab_size));
}

Status GpuRunner::preload() {
    auto& store = *model_.store;
    if (store.pool().total_bytes() < store.index().total_bytes()) {
        return fail(ErrorCode::OutOfMemory,
                    "the expert cache of {:.2f} GB cannot hold all {:.2f} GB of experts",
                    static_cast<double>(store.pool().total_bytes()) / 1e9,
                    static_cast<double>(store.index().total_bytes()) / 1e9);
    }
    // No command buffer reads these slots, so they may be evicted at once: use_until is the
    // timeline value that the GPU has already passed.
    // With every expert in RAM, nothing is ever evicted later, because only a miss evicts.
    const std::uint64_t done = queue_.completed_value();
    const auto records = buffers_.find("expert_records");
    const auto stride = static_cast<std::size_t>(model_.config.num_experts);
    for (const auto& layer : store.index().layers) {
        std::vector<int> all(static_cast<std::size_t>(layer.num_experts));
        std::iota(all.begin(), all.end(), 0);
        auto slots = store.acquire(layer.layer, all, done, done);
        if (!slots) {
            return forward_error(slots, std::format("layer {} experts", layer.layer));
        }
        if (records != buffers_.end()) {
            auto* table = static_cast<std::uint64_t*>(records->second.buffer->contents());
            for (std::size_t e = 0; e < all.size(); ++e) {
                table[static_cast<std::size_t>(layer.layer) * stride + e] =
                    store.pool().gpu_address((*slots)[e]);
            }
        }
    }
    return {};
}

Status GpuRunner::start_resident() {
    const auto& c = model_.config;
    const auto bytes = static_cast<std::size_t>(c.num_layers) *
                       static_cast<std::size_t>(c.num_experts) * sizeof(std::uint64_t);
    auto records = device_.new_shared_buffer(bytes, "expert_records");
    if (!records) {
        return forward_error(records);
    }
    residency_.add(records->get());
    residency_.commit();
    const MTL::GPUAddress addr = (*records)->gpuAddress();
    const std::size_t len = (*records)->length();
    buffers_.insert_or_assign(
        "expert_records",
        BufferEntry{.buffer = std::move(*records), .address = addr, .length = len});
    if (auto ok = preload(); !ok) {
        return ok;
    }
    resident_ = true;
    return {};
}

void GpuRunner::encode_expert_tables(MTL4::ComputeCommandEncoder* encoder, int layer) {
    const auto& c = model_.config;
    const auto& index = model_.store->index().layers[static_cast<std::size_t>(layer)];
    const auto offset = [&](const char* name) -> std::uint64_t {
        const auto* part = index.find_part(name);
        return part != nullptr ? part->offset : 0; // the repack index has every part
    };
    order(encoder, {"expert_ids"}, {"gate_up_products", "down_products"});
    dispatch(encoder, "expert_tables", "expert tables",
             {address("expert_ids", layer), address("expert_records"), address("gate_up_products"),
              address("down_products"),
              param(ExpertTablesParams{.gate_up_blocks = offset("gate_up_proj_blocks"),
                                       .gate_up_scales = offset("gate_up_proj_scales"),
                                       .gate_up_bias = offset("gate_up_proj_bias"),
                                       .down_blocks = offset("down_proj_blocks"),
                                       .down_scales = offset("down_proj_scales"),
                                       .down_bias = offset("down_proj_bias"),
                                       .layer = static_cast<std::uint32_t>(layer),
                                       .experts = static_cast<std::uint32_t>(c.num_experts),
                                       .k = static_cast<std::uint32_t>(c.experts_per_token),
                                       .inter = static_cast<std::uint32_t>(c.intermediate_size),
                                       .hidden = static_cast<std::uint32_t>(c.hidden_size),
                                       .pad = 0})},
             1, 32);
}

Status GpuRunner::run_resident_pass() {
    // The whole token in one command buffer: after each router, expert_tables writes the
    // product tables that the CPU's hand-off would write, so the GPU never waits for the CPU.
    const double begin = metal::host_time_seconds();
    auto list = queue_.begin("token", -1);
    if (!list) {
        return forward_error(list);
    }
    auto* encoder = list->compute();
    clear_order();
    stamp(encoder, "");
    for (const auto& segment : model_.plan.segments) {
        for (const auto& step : segment.steps) {
            if (step.op == Op::RouterGuess && !trace_) {
                continue; // every expert is in RAM: only a trace reads the guesses
            }
            if (auto ok = encode_step(encoder, step); !ok) {
                encoder->endEncoding();
                return ok;
            }
            if (step.op == Op::Router) {
                encode_expert_tables(encoder, step.layer);
            }
        }
    }
    if (param_error_) {
        encoder->endEncoding();
        return std::unexpected(*std::exchange(param_error_, std::nullopt));
    }
    times_.encode_s += metal::host_time_seconds() - begin;
    ++times_.segments;
    const std::uint64_t value = queue_.submit(*list);
    allowed_.emplace_back(value, metal::host_time_seconds());
    if (!queue_.wait_polling(value, std::chrono::milliseconds(50), std::chrono::seconds(60))) {
        return fail(ErrorCode::Timeout, "the GPU did not finish a token in 60 s");
    }
    resumed_.emplace_back(value, metal::host_time_seconds());
    // The last router's choice, for last_experts(), as on the hand-off path.
    const auto* ids =
        static_cast<const std::int32_t*>(contents("expert_ids", model_.config.num_layers - 1));
    std::copy(ids, ids + last_experts_.size(), last_experts_.begin());
    if (auto ok = model_.kv.advance(1); !ok) {
        return ok;
    }
    account_kernel_times();
    return account_timings();
}

Status GpuRunner::write_trace(bool prefill) {
    if (!trace_) {
        return {};
    }
    // The pass waited for its last command buffer, so every row holds this pass's values.
    // Inside a layer's rows, token t of the pass has row t. Layer 0 has no guess, and layer 1
    // no guess from two layers ahead.
    const auto& c = model_.config;
    const auto layers = static_cast<std::size_t>(c.num_layers);
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const auto num_experts = static_cast<std::size_t>(c.num_experts);
    for (std::size_t t = 0; t < pass_tokens_; ++t) {
        experts::TokenRouting routing{.token = position_ + static_cast<std::int64_t>(t),
                                      .prefill = prefill};
        routing.experts.resize(layers);
        routing.guess1.resize(layers);
        routing.guess1_p.resize(layers);
        routing.guess2.resize(layers);
        routing.guess2_p.resize(layers);
        const auto scores = [&](std::string_view name, int layer) {
            return std::span(static_cast<const float*>(contents(name, layer)) + t * num_experts,
                             num_experts);
        };
        for (int l = 0; l < c.num_layers; ++l) {
            const auto row = static_cast<std::size_t>(l);
            const auto* ids = static_cast<const std::int32_t*>(contents("expert_ids", l)) + t * k;
            routing.experts[row].assign(ids, ids + k);
            if (l >= 1) {
                experts::rank_guesses(scores("guess_logits", l), routing.guess1[row],
                                      routing.guess1_p[row]);
            }
            if (l >= 2) {
                experts::rank_guesses(scores("guess2_logits", l), routing.guess2[row],
                                      routing.guess2_p[row]);
            }
        }
        if (auto ok = trace_->write(routing); !ok) {
            return ok;
        }
    }
    return {};
}

void GpuRunner::reset() {
    model_.kv.reset();
    position_ = 0;
}

} // namespace macinfer::gpt_oss
