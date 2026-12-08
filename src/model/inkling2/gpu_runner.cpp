#include "model/inkling2/gpu_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <numeric>

#include "core/memory_stats.hpp"
#include "core/metallib_path.hpp"
#include "core/quant.hpp"
#include "kernels/inkling2_params.h"
#include "metal/foundation.hpp"
#include "model/inkling2/gpu_runner_internal.hpp"
#include "model/inkling2/ops.hpp"

namespace macinfer::inkling2 {

using namespace kernels;

namespace {

constexpr std::size_t kAlign = 256; // offset of each tensor in a weight buffer

// A tensor of a weight group. Stored: copied as it is, and it must be BF16. Floats: decoded
// to float32 from F32 or BF16, for the kernels that read float32.
enum class Load { Stored, Floats };

struct Entry {
    std::string name; // after kTextPrefix
    std::vector<std::int64_t> shape;
    Load load = Load::Stored;
};

std::uint64_t elements(const std::vector<std::int64_t>& shape) {
    std::uint64_t n = 1;
    for (const auto d : shape) {
        n *= static_cast<std::uint64_t>(d);
    }
    return n;
}

} // namespace

GpuRunner::GpuRunner(const Inkling2Config& config, metal::Device device,
                     const GpuRunnerOptions& options)
    : config_(config), options_(options), device_(std::move(device)) {}

GpuRunner::~GpuRunner() = default;

Result<std::unique_ptr<GpuRunner>> GpuRunner::create(const Inkling2Config& config,
                                                     const std::filesystem::path& repack_dir,
                                                     const GpuRunnerOptions& options) {
    auto device = metal::Device::create_default();
    if (!device) {
        return forward_error(device);
    }
    std::unique_ptr<GpuRunner> runner(new GpuRunner(config, std::move(*device), options));
    if (auto loaded = runner->load(repack_dir); !loaded) {
        return forward_error(loaded);
    }
    return runner;
}

Result<MTL::Buffer*> GpuRunner::new_buffer(std::size_t bytes, std::string_view label) {
    auto made = device_.new_shared_buffer(std::max<std::size_t>(bytes, 16), label);
    if (!made) {
        return forward_error(made);
    }
    buffers_.push_back(std::move(*made));
    residency_->add(buffers_.back().get());
    return buffers_.back().get();
}

MTL::GPUAddress GpuRunner::work(std::string_view name) const {
    return work_addr_.find(name)->second;
}

void GpuRunner::dispatch(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                         std::initializer_list<MTL::GPUAddress> args, std::size_t groups,
                         std::size_t threads) {
    auto pipeline = pipelines_->get(kernel);
    metal::dispatch(encoder, table_.get(), pipeline ? *pipeline : nullptr, args, groups, threads);
}

void GpuRunner::dispatch(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                         std::initializer_list<MTL::GPUAddress> args, MTL::Size groups,
                         std::size_t threads) {
    auto pipeline = pipelines_->get(kernel);
    metal::dispatch(encoder, table_.get(), pipeline ? *pipeline : nullptr, args, groups, threads);
}

void GpuRunner::dispatch_specialized(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                                     std::span<const metal::FunctionConstant> constants,
                                     std::initializer_list<MTL::GPUAddress> args,
                                     std::size_t groups, std::size_t threads) {
    auto pipeline = pipelines_->get(kernel, constants);
    metal::dispatch(encoder, table_.get(), pipeline ? *pipeline : nullptr, args, groups, threads);
}

void GpuRunner::dispatch_specialized(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                                     std::span<const metal::FunctionConstant> constants,
                                     std::initializer_list<MTL::GPUAddress> args, MTL::Size groups,
                                     std::size_t threads) {
    auto pipeline = pipelines_->get(kernel, constants);
    metal::dispatch(encoder, table_.get(), pipeline ? *pipeline : nullptr, args, groups, threads);
}

Status GpuRunner::load(const std::filesystem::path& repack_dir) {
    const Inkling2Config& c = config_;
    // The limits of the kernels in kernels/inkling2_*.h.
    const int max_blocks = (c.num_layers + c.layers_per_block - 1) / c.layers_per_block;
    if (c.num_experts > MACINFER_INKLING2_ROUTER_THREADS ||
        c.experts_per_token > MACINFER_INKLING2_MAX_TOP_K ||
        c.head_dim > MACINFER_INKLING2_MAX_HEAD_DIM || c.rel_dim > 32 || c.hidden_size % 4 != 0 ||
        c.moe_intermediate_size % 32 != 0 || c.hidden_size % 32 != 0 ||
        c.num_heads % c.num_kv_heads != 0 || max_blocks + 1 > MACINFER_INKLING2_MAX_SOURCES ||
        c.loop.gate_rank % 4 != 0) {
        return fail(ErrorCode::Unsupported,
                    "the Inkling GPU kernels need at most {} experts and {} per token, heads of "
                    "at most {} values, relative states of at most 32, sizes that are multiples "
                    "of 32, and at most {} block sums",
                    MACINFER_INKLING2_ROUTER_THREADS, MACINFER_INKLING2_MAX_TOP_K,
                    MACINFER_INKLING2_MAX_HEAD_DIM, MACINFER_INKLING2_MAX_SOURCES - 1);
    }
    auto pipelines = metal::PipelineCache::load_metallib(device_, find_metallib());
    if (!pipelines) {
        return forward_error(pipelines);
    }
    pipelines_.emplace(std::move(*pipelines));
    auto queue = metal::CommandQueue::create(device_, "inkling2");
    if (!queue) {
        return forward_error(queue);
    }
    queue_.emplace(std::move(*queue));
    if (options_.keep_gpu_awake && options_.encode_ahead) {
        auto awake = metal::CommandQueue::create(device_, "inkling2 keep awake");
        if (!awake) {
            return forward_error(awake);
        }
        awake_queue_.emplace(std::move(*awake));
    }
    gate_ = NS::TransferPtr(device_.get()->newSharedEvent());
    if (!gate_) {
        return fail(ErrorCode::Metal, "cannot create the gate event of the command buffers");
    }
    if (options_.time_attention) {
        auto descriptor = NS::TransferPtr(MTL4::CounterHeapDescriptor::alloc()->init());
        descriptor->setType(MTL4::CounterHeapTypeTimestamp);
        descriptor->setCount(static_cast<NS::UInteger>(2 * c.layer_runs()));
        NS::Error* error = nullptr;
        timestamps_ = NS::TransferPtr(device_.get()->newCounterHeap(descriptor.get(), &error));
        const std::uint64_t frequency = device_.get()->queryTimestampFrequency();
        if (!timestamps_ || frequency == 0) {
            return fail(ErrorCode::Metal, "cannot create the timestamp heap of the attention");
        }
        tick_seconds_ = 1.0 / static_cast<double>(frequency);
    }
    auto residency = metal::ResidencySet::create(device_, "inkling2");
    if (!residency) {
        return forward_error(residency);
    }
    residency_.emplace(std::move(*residency));
    auto params = metal::ParamArena::create(device_, std::size_t{4} << 20, "inkling2 params");
    if (!params) {
        return forward_error(params);
    }
    params_.emplace(std::move(*params));
    residency_->add(params_->buffer());
    auto table = metal::new_argument_table(device_);
    if (!table) {
        return forward_error(table);
    }
    table_ = std::move(*table);

    auto fixed = SafetensorsFile::open(repack_dir / "fixed.safetensors");
    if (!fixed) {
        return forward_error(fixed);
    }
    fixed_.emplace(std::move(*fixed));
    embed_ = fixed_->find(std::string(kTextPrefix) + "embed.weight");
    if (embed_ == nullptr || embed_->dtype != DType::BF16 ||
        embed_->shape != std::vector<std::int64_t>{c.vocab_size, c.hidden_size}) {
        return fail(ErrorCode::Format, "{}: no BF16 embed.weight [{}, {}]", fixed_->path().string(),
                    c.vocab_size, c.hidden_size);
    }

    for (auto step :
         {&GpuRunner::load_layers, &GpuRunner::load_runs, &GpuRunner::load_work_buffers}) {
        if (auto done = (this->*step)(); !done) {
            return done;
        }
    }
    residency_->commit();
    queue_->add_residency_set(*residency_);
    if (awake_queue_) {
        awake_queue_->add_residency_set(*residency_);
    }
    if (auto opened = open_store(repack_dir); !opened) {
        return opened;
    }
    // Metal makes the memory of the residency sets resident for the first command buffer
    // that runs. The warm-up lets that happen at load, not during the first question.
    if (options_.warm_up) {
        if (auto warmed = warm_up(); !warmed) {
            return warmed;
        }
    }
    // The memory watch counts from here, so the start's own swapping does not count.
    watch_ = experts::MemoryWatch(options_.memory_watch);
    if (auto counters = read_memory_counters(); counters) {
        counters_ = true;
        swapins_ = counters->swapins;
    }
    reset();
    return {};
}

Status GpuRunner::load_layers() {
    const Inkling2Config& c = config_;
    const std::int64_t hidden = c.hidden_size;
    const std::int64_t heads = c.num_heads;
    const std::int64_t kv_heads = c.num_kv_heads;
    const std::int64_t head_dim = c.head_dim;
    const std::int64_t q_size = heads * head_dim;
    const std::int64_t kv_size = kv_heads * head_dim;
    const std::int64_t rel_dim = c.rel_dim;
    const std::int64_t taps = c.conv_kernel_size;
    const std::int64_t rank = c.loop.gate_rank;

    // Copies or decodes the tensors of `entries` into one new buffer, each at a 256-byte
    // boundary, and returns their GPU addresses by name.
    const auto load_group =
        [&](const std::vector<Entry>& entries,
            std::string_view label) -> Result<std::unordered_map<std::string, MTL::GPUAddress>> {
        std::vector<const TensorInfo*> infos;
        std::size_t bytes = 0;
        for (const Entry& e : entries) {
            const std::string name = std::string(kTextPrefix) + e.name;
            const TensorInfo* info = fixed_->find(name);
            if (info == nullptr) {
                return fail(ErrorCode::NotFound, "fixed.safetensors has no tensor {}", name);
            }
            const bool stored_ok = e.load == Load::Stored && info->dtype == DType::BF16;
            const bool floats_ok =
                e.load == Load::Floats && (info->dtype == DType::BF16 || info->dtype == DType::F32);
            if ((!stored_ok && !floats_ok) || info->shape != e.shape) {
                return fail(ErrorCode::Format, "{}: unexpected dtype {} or shape", name,
                            dtype_name(info->dtype));
            }
            infos.push_back(info);
            const std::uint64_t size = e.load == Load::Stored ? info->size : elements(e.shape) * 4;
            bytes = (bytes + kAlign - 1) / kAlign * kAlign + size;
        }
        auto buffer = new_buffer(bytes, label);
        if (!buffer) {
            return forward_error(buffer);
        }
        std::unordered_map<std::string, MTL::GPUAddress> addresses;
        std::size_t at = 0;
        std::vector<std::byte> raw;
        for (std::size_t i = 0; i < infos.size(); ++i) {
            at = (at + kAlign - 1) / kAlign * kAlign;
            addresses[entries[i].name] = (*buffer)->gpuAddress() + at;
            auto* contents = static_cast<std::byte*>((*buffer)->contents()) + at;
            const TensorInfo& info = *infos[i];
            if (entries[i].load == Load::Stored || info.dtype == DType::F32) {
                // As stored: a BF16 tensor for the kernels that decode it, or float32 already.
                if (auto read = fixed_->read(info, 0, {contents, info.size}); !read) {
                    return forward_error(read);
                }
                at += info.size;
                continue;
            }
            raw.resize(info.size);
            if (auto read = fixed_->read(info, 0, raw); !read) {
                return forward_error(read);
            }
            auto* out = reinterpret_cast<float*>(contents);
            for (std::size_t v = 0; v < info.size / 2; ++v) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, raw.data() + 2 * v, 2);
                out[v] = bf16_to_float(bits);
            }
            at += info.size * 2;
        }
        fixed_bytes_ += bytes;
        return addresses;
    };
    // Reads a small F32 tensor for the CPU.
    const auto read_floats = [&](const std::string& name,
                                 std::int64_t count) -> Result<std::vector<float>> {
        const TensorInfo* info = fixed_->find(std::string(kTextPrefix) + name);
        if (info == nullptr || info->dtype != DType::F32 ||
            elements(info->shape) != static_cast<std::uint64_t>(count)) {
            return fail(ErrorCode::Format, "fixed.safetensors: no F32 {} of {} values", name,
                        count);
        }
        std::vector<float> values(static_cast<std::size_t>(count));
        if (auto read = fixed_->read(*info, 0, std::as_writable_bytes(std::span(values))); !read) {
            return forward_error(read);
        }
        return values;
    };

    for (int l = 0; l < c.num_layers; ++l) {
        const std::string p = std::format("layers.{}.", l);
        LayerGpu g;
        g.global = c.attention(l) == AttentionKind::Global;
        std::vector<Entry> entries{
            {std::format("attn_res.mlp_queries.{}", l), {hidden}, Load::Floats},
            {p + "attn.wq_du.weight", {q_size, hidden}},
            {p + "attn.wk_dv.weight", {kv_size, hidden}},
            {p + "attn.wv_dv.weight", {kv_size, hidden}},
            {p + "attn.wr_du.weight", {heads * rel_dim, hidden}},
            {p + "attn.gate_attn.weight", {q_size, hidden}},
            {p + "attn.wo_ud.weight", {hidden, q_size}},
            {p + "attn.attn_sink_proj.weight", {heads, hidden}},
            {p + "attn.q_l2_clip.scale", {heads, head_dim}, Load::Floats},
            {p + "attn.rel_l2_clip.scale", {heads, rel_dim}, Load::Floats},
            {p + "attn.rel_logits_proj.proj", {rel_dim, c.rel_extent_of(l)}, Load::Floats},
            {p + "attn_sconv.weight", {hidden, 1, taps}, Load::Floats},
            {p + "mlp_sconv.weight", {hidden, 1, taps}, Load::Floats},
            {p + "mlp_norm.weight", {hidden}},
            {p + "mlp.gate.weight", {c.num_experts, hidden}},
            {p + "mlp.gate.bias", {c.num_experts}, Load::Floats},
        };
        if (l > 0) {
            entries.push_back({std::format("attn_res.attn_queries.{}", l - 1),
                               g.global ? std::vector<std::int64_t>{3, hidden}
                                        : std::vector<std::int64_t>{hidden},
                               Load::Floats});
        }
        if (g.global) {
            for (const char* name : {"k", "v"}) {
                entries.push_back({std::format("{}attn.{}_sconv.static_w", p, name),
                                   {taps, kv_size},
                                   Load::Floats});
                entries.push_back({std::format("{}attn.{}_sconv.weight_proj", p, name),
                                   {kv_heads * taps, hidden}});
            }
            for (const char* name : {"q", "k", "v"}) {
                entries.push_back({std::format("{}{}_input_norm.weight", p, name), {hidden}});
            }
        } else {
            for (const char* name : {"k", "v"}) {
                entries.push_back({std::format("{}attn.{}_sconv.weight", p, name),
                                   {kv_size, 1, taps},
                                   Load::Floats});
            }
            entries.push_back({p + "attn_norm.weight", {hidden}});
        }
        const std::array<const char*, 4> gate_names{"attn", "k", "v", "mlp"};
        if (c.looped(l)) {
            for (const char* name : gate_names) {
                const std::string base = std::format("{}controllers.{}.", p, name);
                entries.push_back({base + "down_weight", {rank, 2 * hidden}});
                entries.push_back({base + "forget_weight", {hidden, rank}});
                entries.push_back({base + "gain_weight", {hidden, rank}});
            }
        }
        auto a = load_group(entries, std::format("inkling2 layer {}", l));
        if (!a) {
            return forward_error(a);
        }
        const auto at = [&](const std::string& name) { return a->at(p + name); };
        g.mlp_query = a->at(std::format("attn_res.mlp_queries.{}", l));
        if (l > 0) {
            g.attn_query = a->at(std::format("attn_res.attn_queries.{}", l - 1));
        }
        g.wq = at("attn.wq_du.weight");
        g.wk = at("attn.wk_dv.weight");
        g.wv = at("attn.wv_dv.weight");
        g.wr = at("attn.wr_du.weight");
        g.gate = at("attn.gate_attn.weight");
        g.wo = at("attn.wo_ud.weight");
        g.sink = at("attn.attn_sink_proj.weight");
        g.q_scale = at("attn.q_l2_clip.scale");
        g.rel_scale = at("attn.rel_l2_clip.scale");
        g.rel_proj = at("attn.rel_logits_proj.proj");
        g.attn_conv = at("attn_sconv.weight");
        g.mlp_conv = at("mlp_sconv.weight");
        g.mlp_norm = at("mlp_norm.weight");
        g.router = at("mlp.gate.weight");
        g.router_bias = at("mlp.gate.bias");
        if (g.global) {
            g.k_conv = at("attn.k_sconv.static_w");
            g.v_conv = at("attn.v_sconv.static_w");
            g.k_taps = at("attn.k_sconv.weight_proj");
            g.v_taps = at("attn.v_sconv.weight_proj");
            g.q_norm = at("q_input_norm.weight");
            g.k_norm = at("k_input_norm.weight");
            g.v_norm = at("v_input_norm.weight");
        } else {
            g.k_conv = at("attn.k_sconv.weight");
            g.v_conv = at("attn.v_sconv.weight");
            g.attn_norm = at("attn_norm.weight");
        }
        if (c.looped(l)) {
            for (std::size_t i = 0; i < gate_names.size(); ++i) {
                const std::string base = std::format("controllers.{}.", gate_names[i]);
                g.gate_down[i] = at(base + "down_weight");
                g.gate_forget[i] = at(base + "forget_weight");
                g.gate_gain[i] = at(base + "gain_weight");
            }
        }
        // The tiled attention of prompt passes reads the rel_dim values of one distance at a
        // time, so it gets the relative profiles transposed (ADR-075).
        auto profiles = load_rel_profiles(l);
        if (!profiles) {
            return forward_error(profiles);
        }
        g.rel_profiles = *profiles;
        layers_.push_back(std::move(g));
    }

    // The weights outside the layers.
    auto model = load_group({{"embed_norm.weight", {hidden}},
                             {"norm.weight", {hidden}},
                             {"attn_res.output_query", {hidden}, Load::Floats},
                             {"unembed.weight", {c.vocab_size, hidden}}},
                            "inkling2 head");
    if (!model) {
        return forward_error(model);
    }
    embed_norm_ = model->at("embed_norm.weight");
    final_norm_ = model->at("norm.weight");
    output_query_ = model->at("attn_res.output_query");
    head_ = model->at("unembed.weight");

    // The message queries: [query, experts] of each loop layer in one tensor, [key, value] in
    // the other. The kernels read [query, key, value, experts], as ModelWeightStore orders them.
    const std::int64_t loop_layers = c.loop.layers();
    auto queries = read_floats("middle_cycle_cross_pass_queries", 2 * loop_layers * hidden);
    auto kv_queries = read_floats("middle_cycle_cross_pass_kv_queries", 2 * loop_layers * hidden);
    if (!queries || !kv_queries) {
        return forward_error(!queries ? queries : kv_queries);
    }
    const auto h = static_cast<std::size_t>(hidden);
    const std::size_t message_bytes = static_cast<std::size_t>(loop_layers) * 4 * h * 4;
    auto messages = new_buffer(message_bytes, "inkling2 message queries");
    if (!messages) {
        return forward_error(messages);
    }
    auto* out = static_cast<float*>((*messages)->contents());
    for (std::size_t l = 0; l < static_cast<std::size_t>(loop_layers); ++l) {
        const float* sources[4] = {queries->data() + (2 * l) * h, kv_queries->data() + (2 * l) * h,
                                   kv_queries->data() + (2 * l + 1) * h,
                                   queries->data() + (2 * l + 1) * h};
        for (std::size_t m = 0; m < 4; ++m) {
            std::copy_n(sources[m], h, out + (l * 4 + m) * h);
        }
    }
    message_queries_ = (*messages)->gpuAddress();
    fixed_bytes_ += message_bytes;

    // The NVFP4 factors stay on the CPU: the hand-off writes them into the products.
    for (int l = 0; l < c.num_layers; ++l) {
        const std::string base = std::format("layers.{}.mlp.experts.", l);
        if (fixed_->find(std::string(kTextPrefix) + base + "w13_weight_amax") == nullptr) {
            continue; // an MXFP8 layer
        }
        for (std::size_t m = 0; m < 2; ++m) {
            const std::string name = base + (m == 0 ? "w13_weight" : "w2_weight");
            auto amax = read_floats(name + "_amax", c.num_experts);
            auto denominator = read_floats(name + "_outer_scale_denominator", 1);
            if (!amax || !denominator) {
                return forward_error(!amax ? amax : denominator);
            }
            auto& factors = layers_[static_cast<std::size_t>(l)].factors[m];
            factors.resize(amax->size());
            for (std::size_t e = 0; e < amax->size(); ++e) {
                // transformers divides in float32: amax / denominator.
                factors[e] = (*amax)[e] / (*denominator)[0];
            }
        }
    }

    // With prefetch, the CPU ranks the guesses with each layer's router bias.
    for (int l = 0; options_.prefetch && l < c.num_layers; ++l) {
        auto bias = read_floats(std::format("layers.{}.mlp.gate.bias", l), c.num_experts);
        if (!bias) {
            return forward_error(bias);
        }
        layers_[static_cast<std::size_t>(l)].bias = std::move(*bias);
    }
    return {};
}

Result<MTL::GPUAddress> GpuRunner::load_rel_profiles(int layer) {
    const Inkling2Config& c = config_;
    const std::string name =
        std::format("{}layers.{}.attn.rel_logits_proj.proj", kTextPrefix, layer);
    const TensorInfo* info = fixed_->find(name);
    const auto rel_dim = static_cast<std::size_t>(c.rel_dim);
    const auto extent = static_cast<std::size_t>(c.rel_extent_of(layer));
    if (info == nullptr || (info->dtype != DType::BF16 && info->dtype != DType::F32) ||
        elements(info->shape) != rel_dim * extent) {
        return fail(ErrorCode::Format, "fixed.safetensors: no relative profile {}", name);
    }
    std::vector<std::byte> raw(info->size);
    if (auto read = fixed_->read(*info, 0, raw); !read) {
        return forward_error(read);
    }
    auto buffer =
        new_buffer(rel_dim * extent * 4, std::format("inkling2 layer {} profiles", layer));
    if (!buffer) {
        return forward_error(buffer);
    }
    auto* out = static_cast<float*>((*buffer)->contents());
    for (std::size_t r = 0; r < rel_dim; ++r) {
        for (std::size_t d = 0; d < extent; ++d) {
            const std::size_t at = r * extent + d;
            float value = 0.0f;
            if (info->dtype == DType::F32) {
                std::memcpy(&value, raw.data() + at * 4, 4);
            } else {
                std::uint16_t bits = 0;
                std::memcpy(&bits, raw.data() + at * 2, 2);
                value = bf16_to_float(bits);
            }
            out[d * rel_dim + r] = value;
        }
    }
    fixed_bytes_ += rel_dim * extent * 4;
    return (*buffer)->gpuAddress();
}

Status GpuRunner::load_runs() {
    const Inkling2Config& c = config_;
    const auto kv_size = static_cast<std::size_t>(c.num_kv_heads * c.head_dim);
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    const auto history = static_cast<std::size_t>(c.conv_kernel_size - 1);
    const LoopConfig& loop = c.loop;
    // The runs in the order of a token: the layers before the loop, each pass of the loop,
    // and the layers after it. Model::run_index numbers the CPU's states the same way.
    std::vector<std::pair<int, int>> order;
    for (int l = 0; l < loop.start; ++l) {
        order.emplace_back(l, 0);
    }
    for (int pass = 0; pass < loop.passes; ++pass) {
        for (int l = loop.start; l < loop.end; ++l) {
            order.emplace_back(l, pass);
        }
    }
    for (int l = loop.end; l < c.num_layers; ++l) {
        order.emplace_back(l, 0);
    }
    for (const auto& [layer, pass] : order) {
        RunGpu run;
        run.layer = layer;
        run.pass = pass;
        const bool global = c.attention(layer) == AttentionKind::Global;
        run.global = global;
        // The tiled attention of a prompt pass reads a global cache in tiles of 64 rows, so
        // its rows are a multiple of 64 (ADR-075).
        constexpr std::int64_t kTile = MACINFER_INKLING2_TILED_KEYS;
        run.rows =
            u32(global ? (options_.max_context + kTile - 1) / kTile * kTile : c.sliding_window);
        // The keys and values are bfloat16, as in the reference's cache (ADR-080).
        const std::size_t cache = std::size_t{run.rows} * kv_size * kCacheValueBytes;
        run.state_bytes = history * (2 * kv_size + 2 * hidden) * 4;
        auto buffer = new_buffer(2 * cache + run.state_bytes,
                                 std::format("inkling2 run of layer {} pass {}", layer, pass));
        if (!buffer) {
            return forward_error(buffer);
        }
        // A tile of the tiled attention reads rows of a global cache that its tokens must not
        // see, with a weight of 0. They must be finite, so these caches start at zero.
        if (global) {
            std::memset((*buffer)->contents(), 0, 2 * cache);
        }
        const MTL::GPUAddress base = (*buffer)->gpuAddress();
        run.keys = base;
        run.values = base + cache;
        run.k_state = base + 2 * cache;
        run.v_state = run.k_state + history * kv_size * 4;
        run.attn_state = run.v_state + history * kv_size * 4;
        run.mlp_state = run.attn_state + history * hidden * 4;
        run.keys_data = static_cast<std::byte*>((*buffer)->contents());
        run.cache_bytes = cache;
        run.states = run.keys_data + 2 * cache;
        state_bytes_ += 2 * cache + run.state_bytes;
        runs_.push_back(run);
    }
    return {};
}

Status GpuRunner::load_work_buffers() {
    const Inkling2Config& c = config_;
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    const auto q_size = static_cast<std::size_t>(c.num_heads * c.head_dim);
    const auto kv_size = static_cast<std::size_t>(c.num_kv_heads * c.head_dim);
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const auto inter = static_cast<std::size_t>(c.moe_intermediate_size);
    const auto experts = static_cast<std::size_t>(c.num_experts);
    const auto taps = static_cast<std::size_t>(c.conv_kernel_size);
    const std::size_t sources = MACINFER_INKLING2_MAX_SOURCES;
    const std::vector<std::pair<std::string, std::size_t>> sizes{
        {"embed", hidden * 4},
        {"hidden0", hidden * 4},
        {"hidden1", hidden * 4},
        {"start_hidden", hidden * 4},
        {"blocks", sources * hidden * 4},
        {"message_sources", sources * hidden * 4},
        {"messages", 4 * hidden * 4},
        {"attn_in", 3 * hidden * 4},
        {"normed", 3 * hidden * 4},
        {"both", 2 * hidden * 4},
        {"low", static_cast<std::size_t>(c.loop.gate_rank) * 4},
        {"forget", hidden * 4},
        {"gain", hidden * 4},
        {"q", q_size * 4},
        {"k", kv_size * 4},
        {"v", kv_size * 4},
        {"rel", static_cast<std::size_t>(c.num_heads * c.rel_dim) * 4},
        {"sinks", static_cast<std::size_t>(c.num_heads) * 4},
        {"gate", q_size * 4},
        {"k_taps", static_cast<std::size_t>(c.num_kv_heads) * taps * 4},
        {"v_taps", static_cast<std::size_t>(c.num_kv_heads) * taps * 4},
        {"attn_mix", q_size * 4},
        // The split attention's partial results: one per query head and chunk (ADR-079).
        {"attn_partials", split_attention()
                              ? static_cast<std::size_t>(c.num_heads * attention_chunks()) *
                                    MACINFER_INKLING2_SPLIT_STRIDE * 4
                              : 16},
        {"attn_out", hidden * 4},
        {"residual", hidden * 4},
        {"moe_mix", hidden * 4},
        {"moe_x", hidden * 4},
        {"router_logits", experts * 4},
        {"guess_logits", experts * 4},
        {"route_bonus", experts * 4},
        {"ids", k * 4},
        {"weights", k * 4},
        {"gate_up", k * 2 * inter * 4},
        {"h", k * inter * 4},
        {"routed", k * hidden * 4},
        {"moe_out", hidden * 4},
        {"gate_up_products", k * sizeof(Inkling2ExpertProduct)},
        {"down_products", k * sizeof(Inkling2ExpertProduct)},
        {"final_mix", hidden * 4},
        {"logits", static_cast<std::size_t>(c.unpadded_vocab_size) * 4},
        {"zeros", 16}, // the arguments of the empty kernel of ping_gpu()
    };
    for (const auto& [name, bytes] : sizes) {
        auto buffer = new_buffer(bytes, "inkling2 " + name);
        if (!buffer) {
            return forward_error(buffer);
        }
        std::memset((*buffer)->contents(), 0, (*buffer)->length());
        work_[name] = *buffer;
        work_addr_[name] = (*buffer)->gpuAddress();
        state_bytes_ += bytes;
    }
    experts_.resize(k);
    return {};
}

Status GpuRunner::open_store(const std::filesystem::path& repack_dir) {
    const Inkling2Config& c = config_;
    // Each layer's format and part offsets, from the repack's index (ADR-068).
    auto index = experts::read_expert_index(repack_dir / "experts.json");
    if (!index) {
        return forward_error(index);
    }
    if (index->layers.size() != static_cast<std::size_t>(c.num_layers)) {
        return fail(ErrorCode::Format, "experts.json has {} layers, the config {}",
                    index->layers.size(), c.num_layers);
    }
    for (int l = 0; l < c.num_layers; ++l) {
        const auto& layer = index->layers[static_cast<std::size_t>(l)];
        LayerGpu& g = layers_[static_cast<std::size_t>(l)];
        for (std::size_t p = 0; p < kExpertParts.size(); ++p) {
            const experts::ExpertPart* part = layer.find_part(kExpertParts[p]);
            if (part == nullptr) {
                return fail(ErrorCode::Format, "experts.json: layer {} has no part {}", l,
                            kExpertParts[p]);
            }
            g.part_offsets[p] = part->offset;
        }
        g.nvfp4 = layer.find_part(kExpertParts[0])->dtype != DType::F8_E4M3;
        if (g.nvfp4 && g.factors[0].size() != static_cast<std::size_t>(c.num_experts)) {
            return fail(ErrorCode::Format, "layer {} has NVFP4 experts but no factors", l);
        }
    }

    std::uint64_t pool = options_.expert_cache_bytes;
    if (pool == 0) {
        const std::uint64_t set = device_.info().recommended_max_working_set;
        const std::uint64_t used = fixed_bytes_ + state_bytes_ + kWorkingSetMargin +
                                   options_.rolling_copies * rolling_bytes() + options_.host_bytes;
        if (set <= used) {
            return fail(ErrorCode::OutOfMemory,
                        "the GPU working set of {:.2f} GB leaves no room for experts",
                        static_cast<double>(set) / 1e9);
        }
        pool = set - used;
    }
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    experts::StoreConfig store_config;
    // The guesses never take the slots that the next step needs.
    store_config.prefetch_reserve = options_.prefetch ? static_cast<int>(k) : 0;
    store_config.reader = options_.reader;
    store_config.policy = options_.cache_policy;
    store_config.max_buffer_bytes = device_.info().max_buffer_length / 2;
    // Each pool is made of blocks that shrink() can give back one at a time.
    store_config.block_bytes =
        options_.cache_block_bytes > 0 ? options_.cache_block_bytes : kCacheBlockBytes;
    // Two steps' experts, the slots that the GPU still reads and those of the next step, and
    // the slots that the guesses leave free.
    const std::size_t min_slots = 2 * k + static_cast<std::size_t>(store_config.prefetch_reserve);

    // The stores' folders: one per format (ADR-076), or the repack itself. If the index of a
    // format cannot be written, for example in a read-only folder, one store holds all layers.
    std::vector<std::filesystem::path> dirs;
    if (options_.two_slot_sizes) {
        if (auto split = write_format_indexes(repack_dir)) {
            dirs = std::move(*split);
        }
    }
    // Each store gets a part of the budget in proportion to the bytes of its experts. So both
    // stores hold about the same share of their experts. If a part cannot hold min_slots slots
    // and one slot per layer, one store holds all layers.
    std::vector<std::uint64_t> budgets;
    if (!dirs.empty()) {
        std::vector<std::uint64_t> bytes;
        std::vector<std::uint64_t> slot_sizes;
        std::vector<std::size_t> least;
        for (const std::filesystem::path& dir : dirs) {
            auto part = experts::read_expert_index(dir / "experts.json");
            if (!part) {
                return forward_error(part);
            }
            std::uint64_t sum = 0;
            for (const experts::ExpertLayer& layer : part->layers) {
                sum += layer.record_size * static_cast<std::uint64_t>(layer.num_experts);
            }
            bytes.push_back(sum);
            slot_sizes.push_back(part->slot_size());
            // A store needs a slot for each of its layers (ExpertStore::open).
            least.push_back(std::max(min_slots, part->layers.size()));
        }
        const double total =
            static_cast<double>(std::accumulate(bytes.begin(), bytes.end(), std::uint64_t{0}));
        for (std::size_t i = 0; i < dirs.size(); ++i) {
            budgets.push_back(static_cast<std::uint64_t>(static_cast<double>(pool) *
                                                         static_cast<double>(bytes[i]) / total));
            if (budgets[i] / slot_sizes[i] < least[i]) {
                dirs.clear();
                budgets.clear();
                break;
            }
        }
    }
    if (dirs.empty()) {
        dirs = {repack_dir};
        budgets = {pool};
    }

    // The buffers of the longest prompt pass lie in the slots of one block of store 0
    // (ADR-074). So the blocks of store 0 are at least that large.
    count_prompt_sources();
    if (options_.prompt_pass_tokens > 1) {
        prompt_capacity_ = u32(options_.prompt_pass_tokens);
    }
    constexpr std::size_t kNoStore = ~std::size_t{0};
    layer_stores_.assign(static_cast<std::size_t>(c.num_layers), {.store = kNoStore, .local = 0});
    for (std::size_t i = 0; i < dirs.size(); ++i) {
        experts::StoreConfig config = store_config;
        config.pool_bytes = budgets[i];
        if (i == 0 && prompt_capacity_ > 0) {
            config.block_bytes = std::max(config.block_bytes, layout_prompt(prompt_capacity_));
        }
        auto store = experts::ExpertStore::open(device_, dirs[i], config);
        if (!store) {
            return forward_error(store);
        }
        experts::ExpertStore& s = **store;
        if (s.pool().num_slots() < k) {
            return fail(ErrorCode::OutOfMemory,
                        "{} expert slots cannot hold the {} experts of a step",
                        s.pool().num_slots(), k);
        }
        min_cache_slots_.push_back(
            std::max(kMinCacheBlocks * s.pool().slots_per_buffer(), min_slots));
        queue_->add_residency_set(s.pool().residency());
        // A store numbers its layers by their place in its index.
        std::uint64_t bytes = 0;
        const auto& layers = s.index().layers;
        for (std::size_t local = 0; local < layers.size(); ++local) {
            const int layer = layers[local].layer;
            if (layer < 0 || layer >= c.num_layers ||
                layer_stores_[static_cast<std::size_t>(layer)].store != kNoStore) {
                return fail(ErrorCode::Format, "{}: layer {} is out of range or twice",
                            (dirs[i] / "experts.json").string(), layer);
            }
            layer_stores_[static_cast<std::size_t>(layer)] = {.store = i,
                                                              .local = static_cast<int>(local)};
            bytes +=
                layers[local].record_size * static_cast<std::uint64_t>(layers[local].num_experts);
        }
        store_expert_bytes_.push_back(bytes);
        stores_.push_back(std::move(*store));
    }
    for (int l = 0; l < c.num_layers; ++l) {
        if (layer_stores_[static_cast<std::size_t>(l)].store == kNoStore) {
            return fail(ErrorCode::Format, "no expert store holds layer {}", l);
        }
    }
    if (options_.prefetch) {
        const int guesses = options_.prefetch_guesses > 0
                                ? options_.prefetch_guesses
                                : std::min(kDefaultGuesses, c.experts_per_token);
        for (const auto& store : stores_) {
            prefetchers_.push_back(std::make_unique<experts::Prefetcher>(
                *store, static_cast<int>(store->index().layers.size()), guesses));
        }
        guess_scores_.resize(static_cast<std::size_t>(c.num_experts));
    }
    return {};
}

experts::StoreStats GpuRunner::expert_stats() const {
    experts::StoreStats sum;
    for (const auto& store : stores_) {
        const experts::StoreStats s = store->stats();
        sum.hits += s.hits;
        sum.misses += s.misses;
        sum.prefetches += s.prefetches;
        sum.prefetch_hits += s.prefetch_hits;
        sum.prefetch_waste += s.prefetch_waste;
        sum.promotions += s.promotions;
        sum.prefetch_cancelled += s.prefetch_cancelled;
        sum.evictions += s.evictions;
        sum.shrinks += s.shrinks;
        sum.wait_seconds += s.wait_seconds;
        sum.reader.requests += s.reader.requests;
        sum.reader.reads += s.reader.reads;
        sum.reader.bytes += s.reader.bytes;
        sum.reader.read_seconds += s.reader.read_seconds;
        sum.reader.promoted += s.reader.promoted;
        sum.reader.cancelled += s.reader.cancelled;
    }
    return sum;
}

std::size_t GpuRunner::expert_slots() const {
    std::size_t sum = 0;
    for (const auto& store : stores_) {
        sum += store->pool().num_slots();
    }
    return sum;
}

std::uint64_t GpuRunner::expert_slot_bytes() const {
    std::uint64_t sum = 0;
    for (const auto& store : stores_) {
        sum += store->pool().total_bytes();
    }
    return sum;
}

std::uint64_t GpuRunner::expert_cache_bytes() const {
    std::uint64_t sum = 0;
    for (const auto& store : stores_) {
        sum += store->pool().live_bytes();
    }
    return sum;
}

std::optional<experts::PrefetchStats> GpuRunner::prefetch_stats() const {
    if (prefetchers_.empty()) {
        return std::nullopt;
    }
    experts::PrefetchStats sum;
    for (const auto& prefetcher : prefetchers_) {
        sum.guesses += prefetcher->stats().guesses;
        sum.picked += prefetcher->stats().picked;
        sum.correct += prefetcher->stats().correct;
    }
    return sum;
}

void GpuRunner::reset() {
    position_ = 0;
    for (const RunGpu& run : runs_) {
        std::memset(run.states, 0, run.state_bytes);
    }
}

namespace {

// The rolling part of a run. A window run's ring of keys and values and its convolution
// states lie next to each other, so they make one span. A global run's rows are entries, so
// only its convolution states roll.
std::span<std::byte> rolling_part(const GpuRunner::RunGpu& run) {
    if (run.global) {
        return {run.states, run.state_bytes};
    }
    return {run.keys_data, 2 * run.cache_bytes + run.state_bytes};
}

} // namespace

std::uint64_t GpuRunner::rolling_bytes() const {
    std::uint64_t bytes = 0;
    for (const RunGpu& run : runs_) {
        bytes += rolling_part(run).size();
    }
    return bytes;
}

std::vector<std::byte> GpuRunner::save_rolling() const {
    std::vector<std::byte> out;
    out.reserve(rolling_bytes());
    for (const RunGpu& run : runs_) {
        const auto part = rolling_part(run);
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

Status GpuRunner::restore_rolling(std::span<const std::byte> bytes, std::int64_t position) {
    if (bytes.size() != rolling_bytes() || position < 0 || position > options_.max_context) {
        return fail(ErrorCode::InvalidArgument,
                    "restore_rolling: {} bytes for {}, position {} of {}", bytes.size(),
                    rolling_bytes(), position, options_.max_context);
    }
    for (const RunGpu& run : runs_) {
        const auto part = rolling_part(run);
        std::copy_n(bytes.begin(), part.size(), part.begin());
        bytes = bytes.subspan(part.size());
    }
    position_ = position;
    return {};
}

std::uint64_t GpuRunner::entry_bytes(std::int64_t from, std::int64_t to) const {
    const auto row =
        static_cast<std::uint64_t>(config_.num_kv_heads * config_.head_dim) * kCacheValueBytes;
    const auto globals = static_cast<std::uint64_t>(std::ranges::count_if(runs_, &RunGpu::global));
    // A key row and a value row of each global run.
    return static_cast<std::uint64_t>(to - from) * globals * 2 * row;
}

Status GpuRunner::save_entries(std::int64_t from, std::int64_t to, std::span<std::byte> out) const {
    if (from < 0 || from > to || to > options_.max_context || out.size() != entry_bytes(from, to)) {
        return fail(ErrorCode::InvalidArgument, "save_entries: positions {} to {}, {} bytes", from,
                    to, out.size());
    }
    const auto row =
        static_cast<std::size_t>(config_.num_kv_heads * config_.head_dim) * kCacheValueBytes;
    const auto first = static_cast<std::size_t>(from) * row;
    const auto size = static_cast<std::size_t>(to - from) * row;
    for (const RunGpu& run : runs_) {
        if (!run.global) {
            continue;
        }
        for (const std::byte* cache : {run.keys_data, run.keys_data + run.cache_bytes}) {
            std::copy_n(cache + first, size, out.begin());
            out = out.subspan(size);
        }
    }
    return {};
}

Status GpuRunner::restore_entries(std::int64_t from, std::int64_t to,
                                  std::span<const std::byte> in) {
    if (from < 0 || from > to || to > options_.max_context || in.size() != entry_bytes(from, to)) {
        return fail(ErrorCode::InvalidArgument, "restore_entries: positions {} to {}, {} bytes",
                    from, to, in.size());
    }
    const auto row =
        static_cast<std::size_t>(config_.num_kv_heads * config_.head_dim) * kCacheValueBytes;
    const auto first = static_cast<std::size_t>(from) * row;
    const auto size = static_cast<std::size_t>(to - from) * row;
    for (const RunGpu& run : runs_) {
        if (!run.global) {
            continue;
        }
        for (std::byte* cache : {run.keys_data, run.keys_data + run.cache_bytes}) {
            std::copy_n(in.begin(), size, cache + first);
            in = in.subspan(size);
        }
    }
    return {};
}

void GpuRunner::ping_gpu() {
    auto list = awake_queue_->begin("inkling2 keep awake");
    if (!list) {
        return;
    }
    const MTL::GPUAddress zeros = work("zeros");
    auto pipeline = pipelines_->get("inkling2_add");
    metal::dispatch(list->compute(), table_.get(), pipeline ? *pipeline : nullptr,
                    {zeros, zeros, zeros, zeros}, 1, 32);
    awake_queue_->submit(*list);
    profile_.awake_pings += 1;
}

Status GpuRunner::warm_up() {
    auto list = queue_->begin("inkling2 warm up");
    if (!list) {
        return forward_error(list);
    }
    auto pipeline = pipelines_->get("inkling2_add");
    if (!pipeline) {
        return forward_error(pipeline);
    }
    const MTL::GPUAddress zeros = work("zeros");
    metal::dispatch(list->compute(), table_.get(), *pipeline, {zeros, zeros, zeros, zeros}, 1, 32);
    const std::uint64_t value = queue_->submit(*list);
    if (!queue_->wait(value, std::chrono::seconds(120))) {
        return fail(ErrorCode::Timeout, "the warm-up command buffer did not finish in 120 s");
    }
    (void)queue_->drain_timings_through(value); // the first token's profile starts clean
    return {};
}

void GpuRunner::observe_memory(double token_seconds, double launch_seconds) {
    if (!options_.shrink_cache || !counters_) {
        return;
    }
    const auto counters = read_memory_counters();
    if (!counters) {
        return;
    }
    const std::uint64_t swapins = counters->swapins - std::min(swapins_, counters->swapins);
    swapins_ = counters->swapins;
    if (!watch_.record(token_seconds, launch_seconds, counters->bytes(swapins))) {
        return;
    }
    // The token's command buffers are done, so only reads that still run keep a block. When
    // no block qualifies, the watch still says yes at the next token, which tries again. The
    // store whose slots hold the larger share of its experts gives a block first, so both keep
    // about the same share (ADR-076). If it has no block to give, the other one tries.
    //
    // During a prompt pass, store 0 lends slots for the pass's buffers. shrink() never takes
    // the block of a loan. The lent slots hold no experts, so they do not count in the share,
    // and store 0 keeps its minimum of experts on top of them (ADR-078).
    const bool in_prompt = prompt_loan_.count > 0;
    const auto lent = [&](std::size_t s) { return s == 0 ? prompt_loan_.count : 0; };
    std::vector<std::size_t> order(stores_.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    const auto share = [&](std::size_t s) {
        const auto& pool = stores_[s]->pool();
        return static_cast<double>(pool.live_bytes() - lent(s) * pool.slot_size()) /
               static_cast<double>(std::max<std::uint64_t>(1, store_expert_bytes_[s]));
    };
    std::ranges::stable_sort(order,
                             [&](std::size_t a, std::size_t b) { return share(a) > share(b); });
    std::optional<std::uint64_t> freed;
    for (const std::size_t s : order) {
        freed = stores_[s]->shrink(queue_->completed_value(), min_cache_slots_[s] + lent(s));
        if (freed) {
            break;
        }
    }
    if (!freed) {
        return;
    }
    shrinks_.push_back({.bytes = *freed,
                        .cache_bytes = expert_cache_bytes(),
                        .launch_seconds = watch_.launch_seconds_per_token(),
                        .launch_share = watch_.launch_share(),
                        .swapin_bytes = watch_.window_swapin_bytes(),
                        .position = position_,
                        .prompt = in_prompt});
    watch_.shrank();
}

// ----- The steps of a token -----

void GpuRunner::encode_copy(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress from,
                            MTL::GPUAddress to, std::size_t count) {
    dispatch(e, "inkling2_copy",
             {from, to,
              param(Inkling2CountParams{.count = u32(static_cast<std::int64_t>(count)), .pad = 0})},
             groups_of(count));
}

void GpuRunner::encode_matvec(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress w, std::uint32_t rows,
                              std::uint32_t cols, MTL::GPUAddress x, MTL::GPUAddress y) {
    dispatch(e, "inkling2_matvec_bf16",
             {w, x, y, param(Inkling2MatvecParams{.rows = rows, .cols = cols})},
             groups_of(rows, kRowsPerGroup));
}

// weight 0: the RMS norm without weight.
void GpuRunner::encode_norm(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress x,
                            MTL::GPUAddress weight, MTL::GPUAddress out, std::uint32_t rows,
                            float eps) {
    const std::array fc = {
        metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_HIDDEN, u32(config_.hidden_size)),
        metal::FunctionConstant::from_bool(MACINFER_INKLING2_FC_NORM_NO_WEIGHT, weight == 0)};
    dispatch_specialized(e, "inkling2_rms_norm", fc,
                         {x, weight != 0 ? weight : x, out,
                          param(Inkling2RmsNormParams{.cols = u32(config_.hidden_size),
                                                      .rows = rows,
                                                      .eps = eps,
                                                      .no_weight = weight != 0 ? 0U : 1U})},
                         rows);
}

// A message gate of the loop (ops.cpp: message_gate) on the row x with its message: the two
// unit norms side by side, the low-rank product down, the products forget and gain, and the
// mix into x.
void GpuRunner::encode_message_gate(MTL4::ComputeCommandEncoder* e, const LayerGpu& g, int gate,
                                    MTL::GPUAddress x, MTL::GPUAddress message) {
    const auto hidden = u32(config_.hidden_size);
    const auto rank = u32(config_.loop.gate_rank);
    const auto i = static_cast<std::size_t>(gate);
    encode_norm(e, x, 0, work("both"), 1, kResidualNormEps);
    encode_norm(e, message, 0, work("both") + std::uint64_t{hidden} * 4, 1, kResidualNormEps);
    metal::barrier(e);
    encode_matvec(e, g.gate_down[i], rank, 2 * hidden, work("both"), work("low"));
    metal::barrier(e);
    encode_matvec(e, g.gate_forget[i], hidden, rank, work("low"), work("forget"));
    encode_matvec(e, g.gate_gain[i], hidden, rank, work("low"), work("gain"));
    metal::barrier(e);
    dispatch(e, "inkling2_message_gate",
             {x, message, work("forget"), work("gain"),
              param(Inkling2MessageGateParams{.count = hidden, .pad = 0})},
             groups_of(hidden));
    metal::barrier(e);
}

// Before the first run of each pass of the loop (model.cpp). Pass 0 saves the running sum
// and the block count. A later pass copies two things into the sources of the messages: the
// blocks that the pass before added, without the first one, and its last running sum. Then
// it starts again from the saved state.
void GpuRunner::encode_pass_start(MTL4::ComputeCommandEncoder* e, int run) {
    const RunGpu& r = runs_[static_cast<std::size_t>(run)];
    const auto hidden = static_cast<std::size_t>(config_.hidden_size);
    const MTL::GPUAddress hidden_in = run % 2 == 0 ? work("hidden0") : work("hidden1");
    if (r.pass == 0) {
        encode_copy(e, hidden_in, work("start_hidden"), hidden);
        start_block_count_ = block_count_;
        metal::barrier(e);
        return;
    }
    const int first = start_block_count_ + 1;
    const int copied = std::max(block_count_ - first, 0);
    if (copied > 0) {
        encode_copy(e, work("blocks") + static_cast<std::uint64_t>(first) * hidden * 4,
                    work("message_sources"), static_cast<std::size_t>(copied) * hidden);
    }
    encode_copy(e, hidden_in,
                work("message_sources") + static_cast<std::uint64_t>(copied) * hidden * 4, hidden);
    message_count_ = copied + 1;
    metal::barrier(e);
    encode_copy(e, work("start_hidden"), hidden_in, hidden);
    block_count_ = start_block_count_;
    metal::barrier(e);
}

// The split attention needs heads of 128 values (one float4 per lane) and relative states
// that fit the 32 lanes. At most MACINFER_INKLING2_SPLIT_MAX_GROUP query heads share a key head.
bool GpuRunner::split_attention() const {
    const Inkling2Config& c = config_;
    return options_.split_attention && c.head_dim == MACINFER_INKLING2_SPLIT_DIM &&
           c.rel_dim <= 32 && c.num_heads / c.num_kv_heads <= MACINFER_INKLING2_SPLIT_MAX_GROUP;
}

int GpuRunner::attention_chunks() const {
    return options_.attention_chunks > 0 ? options_.attention_chunks : kAttentionChunks;
}

// The first half of a layer run (layer.cpp: run_layer): the attention inputs, the attention,
// its convolution and the residual, the expert input, and the router.
void GpuRunner::encode_attention(MTL4::ComputeCommandEncoder* e, int run) {
    const Inkling2Config& c = config_;
    const RunGpu& r = runs_[static_cast<std::size_t>(run)];
    const LayerGpu& g = layers_[static_cast<std::size_t>(r.layer)];
    const auto hidden = u32(c.hidden_size);
    const auto h4 = std::uint64_t{hidden} * 4;
    const auto heads = u32(c.num_heads);
    const auto kv_heads = u32(c.num_kv_heads);
    const auto head_dim = u32(c.head_dim);
    const auto q_size = heads * head_dim;
    const auto kv_size = kv_heads * head_dim;
    const auto rel_dim = u32(c.rel_dim);
    const auto taps = u32(c.conv_kernel_size);
    const MTL::GPUAddress hidden_in = run % 2 == 0 ? work("hidden0") : work("hidden1");

    if (r.layer == c.loop.start) {
        encode_pass_start(e, run);
    }
    const bool messages = c.looped(r.layer) && r.pass > 0;
    const MTL::GPUAddress message = work("messages");
    if (messages) {
        const auto loop_layer = static_cast<std::uint64_t>(r.layer - c.loop.start);
        dispatch(e, "inkling2_block_mix",
                 {work("message_sources"), work("message_sources"),
                  message_queries_ + loop_layer * 4 * h4, message,
                  param(Inkling2BlockMixParams{.dim = hidden,
                                               .blocks = u32(message_count_),
                                               .has_extra = 0,
                                               .queries = 4,
                                               .eps = kResidualNormEps,
                                               .pad = 0})},
                 4);
    }

    // The attention inputs: the block mix with one query, or three in a global layer.
    // Layer 0 reads the running sum, the normed embedding.
    const std::uint32_t inputs = g.global ? 3 : 1;
    const MTL::GPUAddress attn_in = work("attn_in");
    if (g.attn_query == 0) {
        for (std::uint32_t i = 0; i < inputs; ++i) {
            encode_copy(e, hidden_in, attn_in + i * h4, hidden);
        }
    } else {
        dispatch(e, "inkling2_block_mix",
                 {work("blocks"), hidden_in, g.attn_query, attn_in,
                  param(Inkling2BlockMixParams{.dim = hidden,
                                               .blocks = u32(block_count_),
                                               .has_extra = 1,
                                               .queries = inputs,
                                               .eps = kResidualNormEps,
                                               .pad = 0})},
                 inputs);
    }
    metal::barrier(e);

    // The message gates, then the norms. A window layer gates its one mix three times and
    // norms each result with the same weight. Without messages the three are the same.
    const MTL::GPUAddress normed = work("normed");
    MTL::GPUAddress q_in = normed;
    MTL::GPUAddress k_in = normed;
    MTL::GPUAddress v_in = normed;
    if (messages) {
        if (!g.global) {
            encode_copy(e, attn_in, attn_in + h4, hidden);
            encode_copy(e, attn_in, attn_in + 2 * h4, hidden);
            metal::barrier(e);
        }
        for (int i = 0; i < 3; ++i) {
            encode_message_gate(e, g, i, attn_in + static_cast<std::uint64_t>(i) * h4,
                                message + static_cast<std::uint64_t>(i) * h4);
        }
    }
    if (g.global) {
        encode_norm(e, attn_in, g.q_norm, normed, 1, c.rms_norm_eps);
        encode_norm(e, attn_in + h4, g.k_norm, normed + h4, 1, c.rms_norm_eps);
        encode_norm(e, attn_in + 2 * h4, g.v_norm, normed + 2 * h4, 1, c.rms_norm_eps);
    } else {
        encode_norm(e, attn_in, g.attn_norm, normed, messages ? 3 : 1, c.rms_norm_eps);
    }
    if (g.global || messages) {
        k_in = normed + h4;
        v_in = normed + 2 * h4;
    }
    metal::barrier(e);

    // The projections.
    encode_matvec(e, g.wq, q_size, hidden, q_in, work("q"));
    encode_matvec(e, g.wk, kv_size, hidden, k_in, work("k"));
    encode_matvec(e, g.wv, kv_size, hidden, v_in, work("v"));
    encode_matvec(e, g.wr, heads * rel_dim, hidden, q_in, work("rel"));
    encode_matvec(e, g.sink, heads, hidden, q_in, work("sinks"));
    encode_matvec(e, g.gate, q_size, hidden, q_in, work("gate"));
    if (g.global) {
        encode_matvec(e, g.k_taps, kv_heads * taps, hidden, k_in, work("k_taps"));
        encode_matvec(e, g.v_taps, kv_heads * taps, hidden, v_in, work("v_taps"));
    }
    metal::barrier(e);

    // The key and value convolutions.
    if (g.global) {
        const Inkling2ConvParams conv{.channels = kv_size,
                                      .taps = taps,
                                      .heads = kv_heads,
                                      .dynamic = 1,
                                      .norm = std::sqrt(static_cast<float>(2 * taps + 1)),
                                      .pad = 0};
        dispatch(e, "inkling2_dynamic_conv",
                 {work("k"), r.k_state, g.k_conv, work("k_taps"), param(conv)}, groups_of(kv_size));
        dispatch(e, "inkling2_dynamic_conv",
                 {work("v"), r.v_state, g.v_conv, work("v_taps"), param(conv)}, groups_of(kv_size));
    } else {
        const Inkling2ConvParams conv{.channels = kv_size,
                                      .taps = taps,
                                      .heads = 1,
                                      .dynamic = 0,
                                      .norm = std::sqrt(static_cast<float>(taps + 1)),
                                      .pad = 0};
        dispatch(e, "inkling2_short_conv", {work("k"), r.k_state, g.k_conv, param(conv)},
                 groups_of(kv_size));
        dispatch(e, "inkling2_short_conv", {work("v"), r.v_state, g.v_conv, param(conv)},
                 groups_of(kv_size));
    }
    metal::barrier(e);

    // The length limits. The keys and values go straight into their bfloat16 cache row.
    const auto position = static_cast<std::uint64_t>(position_);
    const std::uint64_t row = g.global ? position : position % r.rows;
    const MTL::GPUAddress key_row = r.keys + row * kv_size * kCacheValueBytes;
    const MTL::GPUAddress value_row = r.values + row * kv_size * kCacheValueBytes;
    const float log_factor =
        g.global ? log_scale(static_cast<long>(position_), c.log_scaling_floor, c.log_scaling_alpha)
                 : 1.0f;
    const auto limit = [&](std::string_view kernel, MTL::GPUAddress in, MTL::GPUAddress scale,
                           MTL::GPUAddress out, std::uint32_t rows, std::uint32_t dim,
                           std::uint32_t mode, float bound, float factor) {
        dispatch(e, kernel,
                 {in, scale != 0 ? scale : in, out,
                  param(Inkling2HeadLimitParams{.rows = rows,
                                                .dim = dim,
                                                .mode = mode,
                                                .has_scale = scale != 0 ? 1U : 0U,
                                                .limit = bound,
                                                .factor = factor,
                                                .eps = c.rms_norm_eps,
                                                .pad = 0})},
                 rows, 32);
    };
    limit("inkling2_head_limit", work("q"), g.q_scale, work("q"), heads, head_dim, 0, c.qk_clip,
          log_factor);
    limit("inkling2_head_limit_bf16", work("k"), 0, key_row, kv_heads, head_dim, 0, c.qk_clip,
          1.0f);
    limit("inkling2_head_limit_bf16", work("v"), 0, value_row, kv_heads, head_dim, 1, 0.0f, 1.0f);
    limit("inkling2_head_limit", work("rel"), g.rel_scale, work("rel"), heads, rel_dim, 0,
          c.rel_clip, log_factor);
    metal::barrier(e);

    // The attention, the output projection and its convolution.
    const std::int64_t seen = position_ + 1;
    const std::uint32_t count = g.global ? u32(seen) : u32(std::min<std::int64_t>(seen, r.rows));
    const auto timestamp_index = static_cast<NS::UInteger>(2 * run);
    if (timestamps_) {
        e->writeTimestamp(MTL4::TimestampGranularityPrecise, timestamps_.get(), timestamp_index);
    }
    const float scaling = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const auto extent = u32(c.rel_extent_of(r.layer));
    const std::uint32_t ring = g.global ? 0U : r.rows;
    if (split_attention()) {
        // Chunks of a multiple of 32 positions, at most attention_chunks() per key head. The
        // merge then joins them with the sink and applies the gate.
        const auto most = static_cast<std::uint32_t>(attention_chunks());
        const std::uint32_t chunk = (((count + most - 1) / most) + 31) / 32 * 32;
        const std::uint32_t chunks = (count + chunk - 1) / chunk;
        const std::array split_fc = {
            metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_HEADS, heads),
            metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_KV_HEADS, kv_heads),
            metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_REL_DIM, rel_dim),
            metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_EXTENT, extent),
            metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_RING, ring)};
        dispatch_specialized(
            e, "inkling2_attention_split", split_fc,
            {work("q"), r.keys, r.values, work("rel"), g.rel_profiles, work("attn_partials"),
             param(Inkling2SplitAttentionParams{.heads = heads,
                                                .kv_heads = kv_heads,
                                                .rel_dim = rel_dim,
                                                .extent = extent,
                                                .count = count,
                                                .position = u32(position_),
                                                .ring = ring,
                                                .chunk = chunk,
                                                .chunks = chunks,
                                                .scaling = scaling})},
            MTL::Size{kv_heads, chunks, 1}, std::size_t{32} * MACINFER_INKLING2_SPLIT_SIMDGROUPS);
        metal::barrier(e);
        const std::array merge_fc = {
            metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_HEADS, heads)};
        dispatch_specialized(
            e, "inkling2_attention_merge", merge_fc,
            {work("attn_partials"), work("sinks"), work("gate"), work("attn_mix"),
             param(Inkling2AttentionMergeParams{.heads = heads, .chunks = chunks})},
            MTL::Size{heads, 1, 1}, 32);
    } else {
        const std::array attn_fc = {
            metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_HEADS, heads),
            metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_KV_HEADS, kv_heads),
            metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_HEAD_DIM, head_dim),
            metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_REL_DIM, rel_dim),
            metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_EXTENT, extent),
            metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_RING, ring)};
        dispatch_specialized(e, "inkling2_attention", attn_fc,
                             {work("q"), r.keys, r.values, work("rel"), g.rel_proj, work("sinks"),
                              work("gate"), work("attn_mix"),
                              param(Inkling2AttentionParams{.heads = heads,
                                                            .kv_heads = kv_heads,
                                                            .head_dim = head_dim,
                                                            .rel_dim = rel_dim,
                                                            .extent = extent,
                                                            .count = count,
                                                            .position = u32(position_),
                                                            .ring = ring,
                                                            .scaling = scaling,
                                                            .pad = 0})},
                             MTL::Size{heads, 1, 1}, kThreads);
    }
    metal::barrier(e);
    if (timestamps_) {
        e->writeTimestamp(MTL4::TimestampGranularityPrecise, timestamps_.get(),
                          timestamp_index + 1);
    }
    encode_matvec(e, g.wo, hidden, q_size, work("attn_mix"), work("attn_out"));
    metal::barrier(e);
    const Inkling2ConvParams hidden_conv{.channels = hidden,
                                         .taps = taps,
                                         .heads = 1,
                                         .dynamic = 0,
                                         .norm = std::sqrt(static_cast<float>(taps + 1)),
                                         .pad = 0};
    dispatch(e, "inkling2_short_conv",
             {work("attn_out"), r.attn_state, g.attn_conv, param(hidden_conv)}, groups_of(hidden));
    metal::barrier(e);

    // At a block boundary the layer input becomes a block, and the running sum starts again
    // from the attention output. Elsewhere the attention output adds to the running sum.
    if (c.block_boundary(r.layer)) {
        encode_copy(e, hidden_in, work("blocks") + static_cast<std::uint64_t>(block_count_) * h4,
                    hidden);
        encode_copy(e, work("attn_out"), work("residual"), hidden);
        block_count_ += 1;
    } else {
        dispatch(e, "inkling2_add",
                 {work("attn_out"), hidden_in, work("residual"),
                  param(Inkling2CountParams{.count = hidden, .pad = 0})},
                 groups_of(hidden));
    }
    metal::barrier(e);

    // The expert input: the block mix, the message gate and the norm. Then the router.
    dispatch(e, "inkling2_block_mix",
             {work("blocks"), work("residual"), g.mlp_query, work("moe_mix"),
              param(Inkling2BlockMixParams{.dim = hidden,
                                           .blocks = u32(block_count_),
                                           .has_extra = 1,
                                           .queries = 1,
                                           .eps = kResidualNormEps,
                                           .pad = 0})},
             1);
    metal::barrier(e);
    if (messages) {
        encode_message_gate(e, g, 3, work("moe_mix"), message + 3 * h4);
    }
    encode_norm(e, work("moe_mix"), g.mlp_norm, work("moe_x"), 1, c.rms_norm_eps);
    metal::barrier(e);
    encode_matvec(e, g.router, u32(c.num_experts), hidden, work("moe_x"), work("router_logits"));
    metal::barrier(e);
    dispatch(e, "inkling2_route",
             {work("router_logits"), g.router_bias, work("route_bonus"), work("ids"),
              work("weights"),
              param(Inkling2RouteParams{.experts = u32(c.num_experts),
                                        .k = u32(c.experts_per_token),
                                        .route_scale = c.route_scale,
                                        .has_bonus = 0})},
             1, MACINFER_INKLING2_ROUTER_THREADS);
    // The guess for the next run: its layer's router on this run's expert input. It reads
    // moe_x as the router does, so it needs no barrier.
    if (!prefetchers_.empty() && run + 1 < static_cast<int>(runs_.size())) {
        const LayerGpu& next =
            layers_[static_cast<std::size_t>(runs_[static_cast<std::size_t>(run) + 1].layer)];
        encode_matvec(e, next.router, u32(c.num_experts), hidden, work("moe_x"),
                      work("guess_logits"));
    }
}

// The second half of a layer run, after the hand-off wrote the products: the experts, the
// softcapped SwiGLU, the weighted sum in expert order, its convolution, and the new running
// sum.
void GpuRunner::encode_routed(MTL4::ComputeCommandEncoder* e, int run) {
    const Inkling2Config& c = config_;
    const RunGpu& r = runs_[static_cast<std::size_t>(run)];
    const LayerGpu& g = layers_[static_cast<std::size_t>(r.layer)];
    const auto hidden = u32(c.hidden_size);
    const auto inter = u32(c.moe_intermediate_size);
    const auto k = u32(c.experts_per_token);
    const std::string_view kernel = g.nvfp4 ? "inkling2_matvec_nvfp4" : "inkling2_matvec_mxfp8";
    const auto up_groups = u32(static_cast<std::int64_t>(groups_of(2 * inter, kRowsPerGroup)));
    const auto down_groups = u32(static_cast<std::int64_t>(groups_of(hidden, kRowsPerGroup)));
    dispatch(
        e, kernel,
        {work("moe_x"), work("gate_up"), work("gate_up_products"),
         param(Inkling2ExpertParams{
             .rows = 2 * inter, .cols = hidden, .products = k, .groups_per_product = up_groups})},
        std::size_t{k} * up_groups);
    metal::barrier(e);
    dispatch(e, "inkling2_swiglu",
             {work("gate_up"), work("h"),
              param(Inkling2SwigluParams{
                  .rows = k, .inter = inter, .gate_cap = c.gate_softcap, .up_cap = c.up_softcap})},
             groups_of(std::size_t{k} * inter));
    metal::barrier(e);
    dispatch(
        e, kernel,
        {work("h"), work("routed"), work("down_products"),
         param(Inkling2ExpertParams{
             .rows = hidden, .cols = inter, .products = k, .groups_per_product = down_groups})},
        std::size_t{k} * down_groups);
    metal::barrier(e);
    const std::array sum_fc = {
        metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_HIDDEN, hidden),
        metal::FunctionConstant::from_uint(MACINFER_INKLING2_FC_EXPERTS_K, k)};
    dispatch_specialized(e, "inkling2_expert_sum", sum_fc,
                         {work("ids"), work("weights"), work("routed"), work("moe_out"),
                          param(Inkling2ExpertSumParams{.k = k, .hidden = hidden})},
                         groups_of(hidden));
    metal::barrier(e);
    dispatch(
        e, "inkling2_short_conv",
        {work("moe_out"), r.mlp_state, g.mlp_conv,
         param(Inkling2ConvParams{.channels = hidden,
                                  .taps = u32(c.conv_kernel_size),
                                  .heads = 1,
                                  .dynamic = 0,
                                  .norm = std::sqrt(static_cast<float>(c.conv_kernel_size + 1)),
                                  .pad = 0})},
        groups_of(hidden));
    metal::barrier(e);
    const MTL::GPUAddress hidden_out = run % 2 == 0 ? work("hidden1") : work("hidden0");
    dispatch(e, "inkling2_add",
             {work("residual"), work("moe_out"), hidden_out,
              param(Inkling2CountParams{.count = hidden, .pad = 0})},
             groups_of(hidden));
    metal::barrier(e);
}

// After the last run: the block mix of every block and the last running sum with the output
// query, the norm, the output head and the softcap (model.cpp).
void GpuRunner::encode_head(MTL4::ComputeCommandEncoder* e) {
    const Inkling2Config& c = config_;
    const auto hidden = u32(c.hidden_size);
    const auto vocab = u32(c.unpadded_vocab_size);
    const MTL::GPUAddress last = runs_.size() % 2 == 0 ? work("hidden0") : work("hidden1");
    dispatch(e, "inkling2_block_mix",
             {work("blocks"), last, output_query_, work("final_mix"),
              param(Inkling2BlockMixParams{.dim = hidden,
                                           .blocks = u32(block_count_),
                                           .has_extra = 1,
                                           .queries = 1,
                                           .eps = kResidualNormEps,
                                           .pad = 0})},
             1);
    metal::barrier(e);
    encode_norm(e, work("final_mix"), final_norm_, work("final_mix"), 1, c.rms_norm_eps);
    metal::barrier(e);
    encode_matvec(e, head_, vocab, hidden, work("final_mix"), work("logits"));
    metal::barrier(e);
    dispatch(e, "inkling2_softcap",
             {work("logits"),
              param(Inkling2SoftcapParams{.count = vocab, .cap = c.final_logit_softcap})},
             groups_of(vocab));
}

Status GpuRunner::hand_off(int run, std::uint64_t use_until, bool keep_awake) {
    const Inkling2Config& c = config_;
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const int layer = runs_[static_cast<std::size_t>(run)].layer;
    const auto* ids = static_cast<const std::int32_t*>(work_.at("ids")->contents());
    for (std::size_t i = 0; i < k; ++i) {
        if (ids[i] < 0 || ids[i] >= c.num_experts) {
            return fail(ErrorCode::Format, "layer {}: the router chose expert {}", layer, ids[i]);
        }
        experts_[i] = ids[i];
    }
    // begin_acquire() queues the reads of the misses and returns at once.
    const std::uint64_t completed = queue_->completed_value();
    const LayerStore at = layer_stores_[static_cast<std::size_t>(layer)];
    experts::ExpertStore& store = *stores_[at.store];
    auto acquisition = store.begin_acquire(at.local, experts_, use_until, completed);
    if (!acquisition) {
        return forward_error(acquisition, std::format("layer {} experts", layer));
    }
    // The guesses for the next run queue behind those reads. Run 0 has no guess, because
    // the token before is another token.
    if (!prefetchers_.empty()) {
        if (run > 0) {
            prefetchers_[at.store]->on_real_choice(at.local, experts_);
        }
        if (run + 1 < static_cast<int>(runs_.size())) {
            guess(run + 1, completed);
        }
    }
    while (!acquisition->done()) {
        if (keep_awake) {
            ping_gpu();
        }
        double waited = 0;
        if (auto ready = store.wait_any(*acquisition, &waited); !ready) {
            return forward_error(ready, std::format("layer {} experts", layer));
        }
        profile_.expert_wait_seconds += waited;
    }
    const LayerGpu& g = layers_[static_cast<std::size_t>(layer)];
    auto* gate_up = static_cast<Inkling2ExpertProduct*>(work_.at("gate_up_products")->contents());
    auto* down = static_cast<Inkling2ExpertProduct*>(work_.at("down_products")->contents());
    const auto inter = u32(c.moe_intermediate_size);
    const auto hidden = u32(c.hidden_size);
    for (std::size_t i = 0; i < k; ++i) {
        const std::uint64_t slot = store.pool().gpu_address(acquisition->slots[i]);
        const auto rank = static_cast<std::uint32_t>(i);
        const auto expert = static_cast<std::size_t>(experts_[i]);
        gate_up[i] = {.values = slot + g.part_offsets[0],
                      .scales = slot + g.part_offsets[1],
                      .factor = g.nvfp4 ? g.factors[0][expert] : 1.0f,
                      .x = 0,
                      .y = rank * 2 * inter,
                      .pad = 0};
        down[i] = {.values = slot + g.part_offsets[2],
                   .scales = slot + g.part_offsets[3],
                   .factor = g.nvfp4 ? g.factors[1][expert] : 1.0f,
                   .x = rank * inter,
                   .y = rank * hidden,
                   .pad = 0};
    }
    return {};
}

void GpuRunner::guess(int run, std::uint64_t completed_value) {
    // The command buffer that wrote the logits is done, and the next one waits at its gate.
    // The route kernel ranks by sigmoid(logit) + bias.
    const int layer = runs_[static_cast<std::size_t>(run)].layer;
    const std::vector<float>& bias = layers_[static_cast<std::size_t>(layer)].bias;
    const auto* logits = static_cast<const float*>(work_.at("guess_logits")->contents());
    for (std::size_t e = 0; e < guess_scores_.size(); ++e) {
        guess_scores_[e] = 1.0f / (1.0f + std::exp(-logits[e])) + bias[e];
    }
    const LayerStore at = layer_stores_[static_cast<std::size_t>(layer)];
    prefetchers_[at.store]->on_early_scores(at.local, guess_scores_, completed_value);
}

// Command buffer `index` of a token: the experts and the end of run index - 1, then the
// attention and router of run index, or the head after the last run.
Result<std::uint64_t> GpuRunner::encode_and_submit(int index, std::uint64_t gate) {
    const double begin = metal::host_time_seconds();
    auto list = queue_->begin("inkling2", index);
    if (!list) {
        return forward_error(list);
    }
    MTL4::ComputeCommandEncoder* e = list->compute();
    const int runs = static_cast<int>(runs_.size());
    if (index == 0) {
        block_count_ = 0;
        encode_norm(e, work("embed"), embed_norm_, work("hidden0"), 1, config_.rms_norm_eps);
        metal::barrier(e);
    } else {
        encode_routed(e, index - 1);
    }
    if (index < runs) {
        encode_attention(e, index);
    } else {
        encode_head(e);
    }
    profile_.encode_seconds += metal::host_time_seconds() - begin;
    if (gate == 0) {
        const std::uint64_t value = queue_->submit(*list);
        allowed_.emplace_back(value, metal::host_time_seconds());
        return value;
    }
    return queue_->submit_gated(*list, gate_.get(), gate);
}

Status GpuRunner::forward(std::int32_t token, std::span<float> logits) {
    const Inkling2Config& c = config_;
    if (position_ >= options_.max_context) {
        return fail(ErrorCode::OutOfMemory, "position {} is past the context of {} positions",
                    position_, options_.max_context);
    }
    if (token < 0 || token >= c.vocab_size ||
        logits.size() != static_cast<std::size_t>(c.unpadded_vocab_size)) {
        return fail(ErrorCode::InvalidArgument, "token {} or {} logits", token, logits.size());
    }
    const auto start = std::chrono::steady_clock::now();
    // No command buffer runs between tokens, so the parameters can start over.
    params_->reset();
    queue_->drain_timings(); // the timing log holds this token's command buffers only
    const auto hidden = static_cast<std::size_t>(c.hidden_size);

    // The token's embedding row, from the file.
    std::vector<std::uint16_t> row(hidden);
    if (auto read = fixed_->read(*embed_, static_cast<std::uint64_t>(token) * hidden * 2,
                                 std::as_writable_bytes(std::span(row)));
        !read) {
        return forward_error(read);
    }
    auto* embed = static_cast<float*>(work_.at("embed")->contents());
    for (std::size_t i = 0; i < hidden; ++i) {
        embed[i] = bf16_to_float(row[i]);
    }

    // The CPU encodes and submits command buffer r + 1 while the GPU runs command buffer r.
    // It waits behind a gate that the CPU opens after the hand-off of run r.
    const bool ahead = options_.encode_ahead;
    const bool keep_awake = ahead && awake_queue_.has_value();
    const int runs = static_cast<int>(runs_.size());
    allowed_.clear();
    resumed_.clear();
    auto first = encode_and_submit(0, 0);
    if (!first) {
        return forward_error(first);
    }
    std::uint64_t current = *first;
    for (int r = 0; r <= runs; ++r) {
        const bool last = r == runs;
        std::uint64_t next = 0;
        std::uint64_t gate = 0;
        if (!last && ahead) {
            gate = ++gate_value_;
            auto submitted = encode_and_submit(r + 1, gate);
            if (!submitted) {
                return forward_error(submitted);
            }
            next = *submitted;
        }
        // From here on the gate must open on every path, or the next command buffer never
        // runs. On an error, the CPU also waits for that command buffer. So no command buffer
        // still runs at the next token, which resets the parameters.
        const auto open_gate = [&] {
            if (gate != 0) {
                gate_->setSignaledValue(gate);
                allowed_.emplace_back(next, metal::host_time_seconds());
                gate = 0;
            }
        };
        const auto fail_open = [&](std::unexpected<Error> error) -> Status {
            const bool gated = gate != 0;
            open_gate();
            if (gated) {
                (void)queue_->wait(next, std::chrono::seconds(60));
            }
            return error;
        };
        if (!queue_->wait_polling(current, kSpin, std::chrono::seconds(60))) {
            return fail_open(fail(ErrorCode::Timeout, "run {}: the GPU did not finish in time", r));
        }
        resumed_.emplace_back(current, metal::host_time_seconds());
        if (last) {
            break;
        }
        const auto handoff_start = std::chrono::steady_clock::now();
        const std::uint64_t use_until = ahead ? next : queue_->last_submitted_value() + 1;
        if (auto handed = hand_off(r, use_until, keep_awake); !handed) {
            return fail_open(forward_error(handed));
        }
        profile_.handoff_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - handoff_start).count();
        if (ahead) {
            open_gate();
        } else {
            auto submitted = encode_and_submit(r + 1, 0);
            if (!submitted) {
                return forward_error(submitted);
            }
            next = *submitted;
        }
        current = next;
    }
    const auto* out = static_cast<const float*>(work_.at("logits")->contents());
    std::copy_n(out, logits.size(), logits.begin());
    for (const auto& store : stores_) {
        store->end_token();
    }
    position_ += 1;

    // The GPU's busy time, and its idle time between this token's command buffers.
    const auto timings = queue_->drain_timings_through(queue_->last_submitted_value());
    double token_launch = 0;
    profile_.buffer_seconds.resize(static_cast<std::size_t>(runs) + 1, 0.0);
    for (std::size_t i = 0; i < timings.size(); ++i) {
        const metal::GpuTiming& timing = timings[i];
        profile_.gpu_busy_seconds += timing.gpu_seconds();
        if (timing.tag >= 0 && timing.tag <= runs) {
            profile_.buffer_seconds[static_cast<std::size_t>(timing.tag)] += timing.gpu_seconds();
        }
        if (i > 0) {
            profile_.gpu_idle_seconds += timing.idle_before_s;
        }
        if (const auto it = std::ranges::find(allowed_, timing.value, &TimedValue::first);
            it != allowed_.end()) {
            token_launch += timing.gpu_start_s - it->second;
        }
        if (const auto it = std::ranges::find(resumed_, timing.value, &TimedValue::first);
            it != resumed_.end()) {
            profile_.wake_seconds += it->second - timing.gpu_end_s;
        }
    }
    profile_.launch_seconds += token_launch;
    profile_.command_buffers += timings.size();
    if (timestamps_) {
        // All command buffers of the token are done, so the CPU can read the heap.
        metal::ScopedPool pool;
        NS::Data* data = timestamps_->resolveCounterRange(
            NS::Range::Make(0, static_cast<NS::UInteger>(2 * runs)));
        profile_.run_attention_seconds.resize(static_cast<std::size_t>(runs), 0.0);
        if (data != nullptr &&
            data->length() >= sizeof(std::uint64_t) * 2 * static_cast<std::size_t>(runs)) {
            const auto* ticks = static_cast<const std::uint64_t*>(data->bytes());
            for (int r = 0; r < runs; ++r) {
                const std::uint64_t begin = ticks[2 * r];
                const std::uint64_t end = ticks[2 * r + 1];
                if (end > begin) {
                    profile_.run_attention_seconds[static_cast<std::size_t>(r)] +=
                        static_cast<double>(end - begin) * tick_seconds_;
                }
            }
        }
    }
    if (awake_queue_) {
        (void)awake_queue_->drain_timings(); // nothing reads the pings' times
    }
    const double token_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    observe_memory(token_seconds, token_launch);
    profile_.tokens += 1;
    profile_.wall_seconds += token_seconds;
    return {};
}

} // namespace macinfer::inkling2
