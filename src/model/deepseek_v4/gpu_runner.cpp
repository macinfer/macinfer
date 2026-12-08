#include "model/deepseek_v4/gpu_runner.hpp"
#include "model/deepseek_v4/gpu_runner_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>

#include "core/memory_stats.hpp"
#include "core/metallib_path.hpp"
#include "core/quant.hpp"
#include "kernels/params.h"
#include "metal/foundation.hpp"

namespace macinfer::deepseek_v4 {
namespace {

using namespace kernels;

constexpr std::size_t kAlign = 256; // offset of each tensor in a weight buffer
// Prefetch guesses per scored layer by default. On the M5 Pro with V4-Flash (6 experts per
// token), 4 guesses decode as fast as 6 with an 8 GB cache and faster with 4 GB, and read
// 16 to 18% less from the SSD (ADR-049).
constexpr int kDefaultGuesses = 4;
// Timestamps per command buffer with GpuRunnerOptions::kernel_times. A command buffer holds
// at most about 80 dispatches.
constexpr std::size_t kStampsPerBuffer = 256;

// A guess ranking for a routing trace: the kTraceGuesses highest scores, highest first, and
// the scores themselves.
void trace_guess(std::span<const float> scores, std::vector<int>& ids, std::vector<float>& kept) {
    ids = experts::top_k(scores, experts::kTraceGuesses);
    kept.clear();
    for (const int id : ids) {
        kept.push_back(scores[static_cast<std::size_t>(id)]);
    }
}

// What a weight tensor of fixed.safetensors must look like.
struct Expect {
    std::string name;
    DType dtype;
    std::vector<std::int64_t> shape;
};

} // namespace

GpuRunner::GpuRunner(const DeepseekV4Config& config, metal::Device device,
                     const GpuRunnerOptions& options)
    : config_(config), options_(options), device_(std::move(device)) {}

GpuRunner::~GpuRunner() = default;

Result<std::unique_ptr<GpuRunner>> GpuRunner::create(const DeepseekV4Config& config,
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
                         std::size_t threads, std::string_view label) {
    auto pipeline = pipelines_->get(kernel);
    metal::dispatch(encoder, table_.get(), pipeline ? *pipeline : nullptr, args, groups, threads);
    stamp(encoder, label.empty() ? kernel : label);
}

void GpuRunner::dispatch_specialized(MTL4::ComputeCommandEncoder* encoder, std::string_view kernel,
                                     std::span<const metal::FunctionConstant> constants,
                                     std::initializer_list<MTL::GPUAddress> args,
                                     std::size_t groups, std::size_t threads,
                                     std::string_view label) {
    auto pipeline = pipelines_->get(kernel, constants);
    metal::dispatch(encoder, table_.get(), pipeline ? *pipeline : nullptr, args, groups, threads);
    stamp(encoder, label.empty() ? kernel : label);
}

void GpuRunner::stamp(MTL4::ComputeCommandEncoder* encoder, std::string_view label) {
    auto& labels = stamp_labels_[static_cast<std::size_t>(stamp_half_)];
    if (!timestamps_ || !stamping_ || labels.size() >= kStampsPerBuffer) {
        return;
    }
    timestamps_->write(encoder,
                       static_cast<std::size_t>(stamp_half_) * kStampsPerBuffer + labels.size());
    labels.emplace_back(label);
}

// A kernel's time runs from the timestamp before it, in the same command buffer, to its own.
// The first timestamp of each command buffer has an empty label.
void GpuRunner::account_kernel_times(int index) {
    const auto half = static_cast<std::size_t>(index % 2);
    auto& labels = stamp_labels_[half];
    if (!timestamps_ || labels.empty()) {
        return;
    }
    const auto times = timestamps_->resolve(half * kStampsPerBuffer, labels.size());
    std::optional<double> previous;
    for (std::size_t i = 0; i < times.size(); ++i) {
        if (!labels[i].empty() && previous && times[i]) {
            KernelTime& k = kernel_times_[labels[i]];
            k.seconds += *times[i] - *previous;
            k.dispatches += 1;
        }
        previous = times[i];
    }
    timestamps_->invalidate(half * kStampsPerBuffer, labels.size());
    labels.clear();
}

void GpuRunner::reset_profile() {
    profile_ = {};
    pass_profile_ = {};
    kernel_times_.clear();
}

Status GpuRunner::load(const std::filesystem::path& repack_dir) {
    const DeepseekV4Config& c = config_;
    // The limits of the kernels in kernels/v4_ops.h: v4_route has one thread per expert in
    // a threadgroup of 256 and keeps at most 8 picks, hc_pre is compiled for 4 streams, and
    // hc_mixes reads the streams as float4.
    // The attention kernels (v4_attention.h, v4_prompt.h) give each lane 4 neighboring values
    // of every 128, at most 512 (ADR-082).
    if (c.num_experts > 256 || c.experts_per_token > 8 || c.hc_mult != 4 ||
        c.hidden_size % 4 != 0 || c.head_dim % 128 != 0 || c.head_dim > 512) {
        return fail(ErrorCode::Unsupported,
                    "the GPU kernels handle at most 256 experts and 8 per token, 4 streams, "
                    "and a hidden size that is a multiple of 4; the config has {} experts, {} "
                    "per token, {} streams of {} values",
                    c.num_experts, c.experts_per_token, c.hc_mult, c.hidden_size);
    }
    auto pipelines = metal::PipelineCache::load_metallib(device_, find_metallib());
    if (!pipelines) {
        return forward_error(pipelines);
    }
    pipelines_.emplace(std::move(*pipelines));
    auto queue = metal::CommandQueue::create(device_, "deepseek-v4");
    if (!queue) {
        return forward_error(queue);
    }
    queue_.emplace(std::move(*queue));
    if (options_.keep_gpu_awake) {
        auto awake = metal::CommandQueue::create(device_, "deepseek-v4 keep awake");
        if (!awake) {
            return forward_error(awake);
        }
        awake_queue_.emplace(std::move(*awake));
    }
    gate_ = NS::TransferPtr(device_.get()->newSharedEvent());
    if (!gate_) {
        return fail(ErrorCode::Metal, "cannot create the gate event of the command buffers");
    }
    auto residency = metal::ResidencySet::create(device_, "deepseek-v4");
    if (!residency) {
        return forward_error(residency);
    }
    residency_.emplace(std::move(*residency));
    auto params = metal::ParamArena::create(device_, std::size_t{4} << 20, "deepseek-v4 params");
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
    if (options_.kernel_times) {
        // One half for the running command buffer, one for the command buffer encoded ahead.
        auto heap =
            metal::TimestampHeap::create(device_, 2 * kStampsPerBuffer, "deepseek-v4 kernel times");
        if (!heap) {
            return forward_error(heap);
        }
        timestamps_.emplace(std::move(*heap));
    }

    auto fixed = SafetensorsFile::open(repack_dir / "fixed.safetensors");
    if (!fixed) {
        return forward_error(fixed);
    }
    fixed_.emplace(std::move(*fixed));
    embed_ = fixed_->find("embed.weight");
    if (embed_ == nullptr || embed_->dtype != DType::BF16 ||
        embed_->shape != std::vector<std::int64_t>{c.vocab_size, c.hidden_size}) {
        return fail(ErrorCode::Format, "{}: no BF16 embed.weight [{}, {}]", fixed_->path().string(),
                    c.vocab_size, c.hidden_size);
    }

    // Copies the tensors of `expects` into one new buffer, each at a 256-byte boundary.
    const auto load_group =
        [&](const std::vector<Expect>& expects,
            std::string_view label) -> Result<std::unordered_map<std::string, MTL::GPUAddress>> {
        std::vector<const TensorInfo*> infos;
        std::size_t bytes = 0;
        for (const Expect& e : expects) {
            const TensorInfo* info = fixed_->find(e.name);
            if (info == nullptr) {
                return fail(ErrorCode::NotFound, "fixed.safetensors has no tensor {}", e.name);
            }
            if (info->dtype != e.dtype || info->shape != e.shape) {
                return fail(ErrorCode::Format, "{}: unexpected dtype {} or shape", e.name,
                            dtype_name(info->dtype));
            }
            infos.push_back(info);
            bytes = (bytes + kAlign - 1) / kAlign * kAlign + info->size;
        }
        auto buffer = new_buffer(bytes, label);
        if (!buffer) {
            return forward_error(buffer);
        }
        std::unordered_map<std::string, MTL::GPUAddress> addresses;
        std::size_t at = 0;
        for (std::size_t i = 0; i < infos.size(); ++i) {
            at = (at + kAlign - 1) / kAlign * kAlign;
            auto* contents = static_cast<std::byte*>((*buffer)->contents()) + at;
            if (auto read = fixed_->read(*infos[i], 0, {contents, infos[i]->size}); !read) {
                return forward_error(read);
            }
            addresses[expects[i].name] = (*buffer)->gpuAddress() + at;
            at += infos[i]->size;
        }
        fixed_bytes_ += bytes;
        return addresses;
    };

    const std::int64_t hidden = c.hidden_size;
    const std::int64_t heads = c.num_heads;
    const std::int64_t head_dim = c.head_dim;
    const std::int64_t q_rank = c.q_lora_rank;
    const std::int64_t groups = c.o_groups;
    const std::int64_t o_rank = c.o_lora_rank;
    const std::int64_t hc = c.hc_mult;
    const std::int64_t mix = (2 + hc) * hc;
    const std::int64_t inter = c.moe_intermediate_size;
    const auto fp8 = [](const std::string& base, std::int64_t rows, std::int64_t cols) {
        return std::vector<Expect>{
            {base + ".weight", DType::F8_E4M3, {rows, cols}},
            {base + ".scale", DType::F8_E8M0, {(rows + 127) / 128, (cols + 127) / 128}}};
    };
    const auto append = [](std::vector<Expect>& to, std::vector<Expect> more) {
        to.insert(to.end(), more.begin(), more.end());
    };

    // The state of a compressor: [rows][width] candidates and scores, and its entries.
    const auto make_compressor = [&](std::int64_t ratio, std::int64_t dim, bool rotate,
                                     std::string_view label) -> Result<CompressorGpu> {
        CompressorGpu comp;
        comp.ratio = u32(ratio);
        comp.dim = u32(dim);
        comp.width = u32((ratio == 4 ? 2 : 1) * dim);
        comp.rows = u32((ratio == 4 ? 2 : 1) * ratio);
        comp.rotate = rotate;
        const std::size_t state = std::size_t{comp.rows} * comp.width * 4;
        const std::size_t entries = static_cast<std::size_t>(options_.max_context / ratio + 1) *
                                    comp.dim * kCacheValueBytes;
        auto buffer = new_buffer(2 * state + entries, label);
        if (!buffer) {
            return forward_error(buffer);
        }
        comp.state_kv = (*buffer)->gpuAddress();
        comp.state_score = comp.state_kv + state;
        comp.entries = comp.state_score + state;
        state_bytes_ += 2 * state + entries;
        return comp;
    };

    for (int l = 0; l < c.num_layers; ++l) {
        const std::string p = std::format("layers.{}.", l);
        const AttentionKind kind = c.attention(l);
        const std::int64_t ratio = c.compress_ratios[static_cast<std::size_t>(l)];
        std::vector<Expect> expects{
            {p + "hc_attn_fn", DType::F32, {mix, hc * hidden}},
            {p + "hc_attn_base", DType::F32, {mix}},
            {p + "hc_attn_scale", DType::F32, {3}},
            {p + "hc_ffn_fn", DType::F32, {mix, hc * hidden}},
            {p + "hc_ffn_base", DType::F32, {mix}},
            {p + "hc_ffn_scale", DType::F32, {3}},
            {p + "attn_norm.weight", DType::BF16, {hidden}},
            {p + "ffn_norm.weight", DType::BF16, {hidden}},
            {p + "attn.q_norm.weight", DType::BF16, {q_rank}},
            {p + "attn.kv_norm.weight", DType::BF16, {head_dim}},
            {p + "attn.attn_sink", DType::F32, {heads}},
            {p + "ffn.gate.weight", DType::BF16, {c.num_experts, hidden}},
        };
        append(expects, fp8(p + "attn.wq_a", q_rank, hidden));
        append(expects, fp8(p + "attn.wq_b", heads * head_dim, q_rank));
        append(expects, fp8(p + "attn.wkv", head_dim, hidden));
        append(expects, fp8(p + "attn.wo_a", groups * o_rank, heads * head_dim / groups));
        append(expects, fp8(p + "attn.wo_b", hidden, groups * o_rank));
        append(expects, fp8(p + "ffn.shared_experts.w1", inter, hidden));
        append(expects, fp8(p + "ffn.shared_experts.w2", hidden, inter));
        append(expects, fp8(p + "ffn.shared_experts.w3", inter, hidden));
        if (c.hash_routed(l)) {
            expects.push_back(
                {p + "ffn.gate.tid2eid", DType::I64, {c.vocab_size, c.experts_per_token}});
        } else {
            expects.push_back({p + "ffn.gate.bias", DType::F32, {c.num_experts}});
        }
        const auto compressor_expects = [&](const std::string& base, std::int64_t r,
                                            std::int64_t dim) {
            const std::int64_t width = (r == 4 ? 2 : 1) * dim;
            return std::vector<Expect>{{base + ".wkv.weight", DType::BF16, {width, hidden}},
                                       {base + ".wgate.weight", DType::BF16, {width, hidden}},
                                       {base + ".ape", DType::F32, {r, width}},
                                       {base + ".norm.weight", DType::BF16, {dim}}};
        };
        if (kind != AttentionKind::Window) {
            append(expects, compressor_expects(p + "attn.compressor", ratio, head_dim));
        }
        if (kind == AttentionKind::Csa) {
            append(expects, fp8(p + "attn.indexer.wq_b", c.index_heads * c.index_head_dim, q_rank));
            expects.push_back(
                {p + "attn.indexer.weights_proj.weight", DType::BF16, {c.index_heads, hidden}});
            append(expects, compressor_expects(p + "attn.indexer.compressor", 4, c.index_head_dim));
        }
        auto a = load_group(expects, std::format("deepseek-v4 layer {}", l));
        if (!a) {
            return forward_error(a);
        }
        const auto at = [&](const std::string& name) { return a->at(p + name); };
        const auto matrix = [&](const std::string& base, std::int64_t rows, std::int64_t cols) {
            return LayerGpu::Fp8{.codes = at(base + ".weight"),
                                 .scales = at(base + ".scale"),
                                 .rows = u32(rows),
                                 .cols = u32(cols)};
        };
        LayerGpu g;
        g.kind = kind;
        g.hash = c.hash_routed(l);
        g.hc_attn_fn = at("hc_attn_fn");
        g.hc_attn_base = at("hc_attn_base");
        g.hc_attn_scale = at("hc_attn_scale");
        g.hc_ffn_fn = at("hc_ffn_fn");
        g.hc_ffn_base = at("hc_ffn_base");
        g.hc_ffn_scale = at("hc_ffn_scale");
        g.attn_norm = at("attn_norm.weight");
        g.ffn_norm = at("ffn_norm.weight");
        g.q_norm = at("attn.q_norm.weight");
        g.kv_norm = at("attn.kv_norm.weight");
        g.sink = at("attn.attn_sink");
        g.wq_a = matrix("attn.wq_a", q_rank, hidden);
        g.wq_b = matrix("attn.wq_b", heads * head_dim, q_rank);
        g.wkv = matrix("attn.wkv", head_dim, hidden);
        g.wo_a = matrix("attn.wo_a", groups * o_rank, heads * head_dim / groups);
        g.wo_b = matrix("attn.wo_b", hidden, groups * o_rank);
        g.shared_w1 = matrix("ffn.shared_experts.w1", inter, hidden);
        g.shared_w2 = matrix("ffn.shared_experts.w2", hidden, inter);
        g.shared_w3 = matrix("ffn.shared_experts.w3", inter, hidden);
        g.gate = at("ffn.gate.weight");
        if (g.hash) {
            g.tid2eid = at("ffn.gate.tid2eid");
        } else {
            g.gate_bias = at("ffn.gate.bias");
        }
        const auto fill = [&](CompressorGpu& comp, const std::string& base) {
            comp.wkv = at(base + ".wkv.weight");
            comp.wgate = at(base + ".wgate.weight");
            comp.ape = at(base + ".ape");
            comp.norm = at(base + ".norm.weight");
        };
        if (kind != AttentionKind::Window) {
            auto comp = make_compressor(ratio, head_dim, false, "deepseek-v4 compressor");
            if (!comp) {
                return forward_error(comp);
            }
            g.compressor = *comp;
            fill(g.compressor, "attn.compressor");
        }
        if (kind == AttentionKind::Csa) {
            g.index_wq_b = matrix("attn.indexer.wq_b", c.index_heads * c.index_head_dim, q_rank);
            g.weights_proj = at("attn.indexer.weights_proj.weight");
            auto comp = make_compressor(4, c.index_head_dim, true, "deepseek-v4 index keys");
            if (!comp) {
                return forward_error(comp);
            }
            g.index_compressor = *comp;
            fill(g.index_compressor, "attn.indexer.compressor");
        }
        auto ring =
            new_buffer(static_cast<std::size_t>(c.sliding_window * head_dim) * kCacheValueBytes,
                       "deepseek-v4 window");
        if (!ring) {
            return forward_error(ring);
        }
        g.ring = (*ring)->gpuAddress();
        state_bytes_ += static_cast<std::size_t>(c.sliding_window * head_dim) * kCacheValueBytes;
        g.guess = g.gate;
        layers_.push_back(g);
    }

    // The guess predictor (ADR-064): one BF16 matrix [experts][hidden] per scored layer, for
    // the guess on the layer before's router input. A layer without one keeps its router.
    const std::filesystem::path predictor_path = repack_dir / "predictor.safetensors";
    if (options_.guess_predictor && std::filesystem::exists(predictor_path)) {
        auto predictor = SafetensorsFile::open(predictor_path);
        if (!predictor) {
            return forward_error(predictor);
        }
        const std::vector<std::int64_t> shape{c.num_experts, hidden};
        std::vector<std::pair<int, const TensorInfo*>> found;
        std::size_t bytes = 0;
        for (int l = 0; l < c.num_layers; ++l) {
            const TensorInfo* info = predictor->find(std::format("layers.{}.guess.weight", l));
            if (info == nullptr || c.hash_routed(l)) {
                continue;
            }
            if (info->dtype != DType::BF16 || info->shape != shape) {
                return fail(ErrorCode::Format, "{}: layer {} is not BF16 [{}, {}]",
                            predictor_path.string(), l, c.num_experts, c.hidden_size);
            }
            found.emplace_back(l, info);
            bytes = (bytes + kAlign - 1) / kAlign * kAlign + info->size;
        }
        auto buffer = new_buffer(bytes, "deepseek-v4 guess predictor");
        if (!buffer) {
            return forward_error(buffer);
        }
        std::size_t at = 0;
        for (const auto& [l, info] : found) {
            at = (at + kAlign - 1) / kAlign * kAlign;
            auto* contents = static_cast<std::byte*>((*buffer)->contents()) + at;
            if (auto read = predictor->read(*info, 0, {contents, info->size}); !read) {
                return forward_error(read);
            }
            layers_[static_cast<std::size_t>(l)].guess = (*buffer)->gpuAddress() + at;
            at += info->size;
        }
        fixed_bytes_ += bytes;
        guess_predictor_ = !found.empty();
    }

    auto head = load_group({{"hc_head_fn", DType::F32, {hc, hc * hidden}},
                            {"hc_head_base", DType::F32, {hc}},
                            {"hc_head_scale", DType::F32, {1}},
                            {"norm.weight", DType::BF16, {hidden}},
                            {"head.weight", DType::BF16, {c.vocab_size, hidden}}},
                           "deepseek-v4 head");
    if (!head) {
        return forward_error(head);
    }
    hc_head_fn_ = head->at("hc_head_fn");
    hc_head_base_ = head->at("hc_head_base");
    hc_head_scale_ = head->at("hc_head_scale");
    final_norm_ = head->at("norm.weight");
    head_ = head->at("head.weight");

    // The RoPE frequencies of the two tables.
    const auto freq_buffer = [&](const RopeTable& table) -> Result<MTL::GPUAddress> {
        const auto freq = table.inverse_frequencies();
        auto buffer = new_buffer(freq.size_bytes(), "deepseek-v4 rope");
        if (!buffer) {
            return forward_error(buffer);
        }
        std::memcpy((*buffer)->contents(), freq.data(), freq.size_bytes());
        return (*buffer)->gpuAddress();
    };
    auto window_freq = freq_buffer(RopeTable::window(c));
    auto compressed_freq = freq_buffer(RopeTable::compressed(c));
    if (!window_freq || !compressed_freq) {
        return fail(ErrorCode::OutOfMemory, "cannot allocate the RoPE tables");
    }
    window_freq_ = *window_freq;
    compressed_freq_ = *compressed_freq;

    // The work buffers of one token, reused by every layer.
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    const std::size_t stream = static_cast<std::size_t>(hc * hidden);
    const std::size_t max_index_entries = static_cast<std::size_t>(options_.max_context / 4 + 1);
    const std::size_t comp_width =
        static_cast<std::size_t>(2 * std::max<std::int64_t>(head_dim, c.index_head_dim));
    const std::vector<std::pair<std::string, std::size_t>> work_sizes{
        {"streams0", stream * 4},
        {"streams1", stream * 4},
        {"mid", stream * 4},
        {"y", static_cast<std::size_t>(hidden) * 4},
        {"xa", static_cast<std::size_t>(hidden) * 4},
        {"xr", static_cast<std::size_t>(hidden) * 4},
        {"qr", static_cast<std::size_t>(q_rank) * 4},
        {"q", static_cast<std::size_t>(heads * head_dim) * 4},
        {"o", static_cast<std::size_t>(heads * head_dim) * 4},
        // The float32 rows that decode builds before v4_store_bf16 puts them into the bfloat16
        // ring and entries (ADR-082).
        {"kv_row", static_cast<std::size_t>(head_dim) * 4},
        {"entry", static_cast<std::size_t>(std::max<std::int64_t>(head_dim, c.index_head_dim)) * 4},
        {"low_rank", static_cast<std::size_t>(groups * o_rank) * 4},
        {"attn_out", static_cast<std::size_t>(hidden) * 4},
        {"mixes", static_cast<std::size_t>(mix) * 4},
        {"post_attn", static_cast<std::size_t>(hc) * 4},
        {"comb_attn", static_cast<std::size_t>(hc * hc) * 4},
        {"post_ffn", static_cast<std::size_t>(hc) * 4},
        {"comb_ffn", static_cast<std::size_t>(hc * hc) * 4},
        {"xf", static_cast<std::size_t>(hidden) * 4},
        {"xfr", static_cast<std::size_t>(hidden) * 4},
        {"router_logits", static_cast<std::size_t>(c.num_experts) * 4},
        {"guess_logits", static_cast<std::size_t>(c.num_experts) * 4},
        {"guess2_logits", static_cast<std::size_t>(c.num_experts) * 4},
        {"route_bonus", static_cast<std::size_t>(c.num_experts) * 4},
        {"token", 16},
        {"zeros", 16}, // the arguments of the empty kernel of ping_gpu()
        {"ids", k * 4},
        {"weights", k * 4},
        {"gate_up", k * 2 * static_cast<std::size_t>(inter) * 4},
        {"h", k * static_cast<std::size_t>(inter) * 4},
        {"routed", k * static_cast<std::size_t>(hidden) * 4},
        {"shared_gate_up", 2 * static_cast<std::size_t>(inter) * 4},
        {"shared_h", static_cast<std::size_t>(inter) * 4},
        {"shared_out", static_cast<std::size_t>(hidden) * 4},
        {"ffn_out", static_cast<std::size_t>(hidden) * 4},
        {"gate_up_products", 2 * k * sizeof(Mxfp4Product)},
        {"down_products", k * sizeof(Mxfp4Product)},
        {"comp_kv", comp_width * 4},
        {"comp_score", comp_width * 4},
        {"qi", static_cast<std::size_t>(c.index_heads * c.index_head_dim) * 4},
        {"wi", static_cast<std::size_t>(c.index_heads) * 4},
        {"scores", max_index_entries * 4},
        {"chosen", static_cast<std::size_t>(c.index_topk) * 4},
        {"head_y", static_cast<std::size_t>(hidden) * 4},
        {"logits", static_cast<std::size_t>(c.vocab_size) * 4},
    };
    for (const auto& [name, bytes] : work_sizes) {
        auto buffer = new_buffer(bytes, "deepseek-v4 " + name);
        if (!buffer) {
            return forward_error(buffer);
        }
        work_[name] = *buffer;
        work_addr_[name] = (*buffer)->gpuAddress();
        state_bytes_ += bytes;
    }
    std::memset(work_.at("zeros")->contents(), 0, 16);
    // Prompt passes (ADR-053, ADR-054): their work buffers live in slots that each pass
    // borrows from the expert cache, so load() only sets the limits.
    if (options_.prompt_pass_tokens > 1) {
        pass_capacity_ = u32(options_.prompt_pass_tokens);
        pass_sub_tokens_ =
            std::min(pass_capacity_,
                     options_.pass_sub_tokens > 0 ? u32(options_.pass_sub_tokens) : kPassSubTokens);
        pass_expert_rows_ =
            std::max(pass_capacity_, options_.pass_expert_rows > 0 ? u32(options_.pass_expert_rows)
                                                                   : kPassExpertRows);
    }
    residency_->commit();
    queue_->add_residency_set(*residency_);
    if (awake_queue_) {
        awake_queue_->add_residency_set(*residency_);
    }

    // The expert store over the repack's records.
    std::uint64_t pool = options_.expert_cache_bytes;
    if (pool == 0) {
        const std::uint64_t set = device_.info().recommended_max_working_set;
        const std::uint64_t used = fixed_bytes_ + state_bytes_ + kWorkingSetMargin;
        if (set <= used) {
            return fail(ErrorCode::OutOfMemory,
                        "the GPU working set of {:.2f} GB leaves no room for experts",
                        static_cast<double>(set) / 1e9);
        }
        pool = set - used;
    }
    experts::StoreConfig store_config;
    store_config.pool_bytes = pool;
    store_config.prefetch_reserve = options_.prefetch ? static_cast<int>(k) : 0;
    store_config.reader = options_.reader;
    store_config.policy = options_.cache_policy;
    store_config.max_buffer_bytes = device_.info().max_buffer_length / 2;
    // The pool is made of blocks that shrink() can give back one at a time (ADR-056). The loan
    // of the longest pass must fit into one block, because its slots lie next to each other.
    std::uint64_t block =
        options_.cache_block_bytes > 0 ? options_.cache_block_bytes : kCacheBlockBytes;
    if (pass_capacity_ > 0) {
        block = std::max(block, layout_pass(pass_capacity_));
    }
    store_config.block_bytes = block;
    auto store = experts::ExpertStore::open(device_, repack_dir, store_config);
    if (!store) {
        return forward_error(store);
    }
    store_ = std::move(*store);
    if (store_->pool().num_slots() < k) {
        return fail(ErrorCode::OutOfMemory, "{} expert slots cannot hold the {} experts of a step",
                    store_->pool().num_slots(), k);
    }
    min_cache_slots_ = std::max(kMinCacheBlocks * store_->pool().slots_per_buffer(),
                                2 * k + static_cast<std::size_t>(store_config.prefetch_reserve));
    queue_->add_residency_set(store_->pool().residency());
    experts_.resize(k);

    // Prefetch: the CPU ranks a scored layer's guesses with that layer's bias, and reads a
    // token's experts of the hash layers from tid2eid in the file.
    gate_bias_.assign(static_cast<std::size_t>(c.num_layers), {});
    tid2eid_.assign(static_cast<std::size_t>(c.num_layers), nullptr);
    guess_scores_.resize(static_cast<std::size_t>(c.num_experts));
    if (options_.prefetch) {
        for (int l = 0; l < c.num_layers; ++l) {
            const std::string name = std::format("layers.{}.ffn.gate.", l);
            const TensorInfo* info = fixed_->find(name + (c.hash_routed(l) ? "tid2eid" : "bias"));
            if (info == nullptr) {
                return fail(ErrorCode::NotFound,
                            "fixed.safetensors: layer {} has no router "
                            "bias or tid2eid",
                            l);
            }
            if (c.hash_routed(l)) {
                tid2eid_[static_cast<std::size_t>(l)] = info;
                continue;
            }
            auto& bias = gate_bias_[static_cast<std::size_t>(l)];
            bias.resize(static_cast<std::size_t>(c.num_experts));
            if (auto read = fixed_->read(*info, 0, std::as_writable_bytes(std::span(bias)));
                !read) {
                return forward_error(read);
            }
        }
        plain_guesses_ = options_.prefetch_guesses > 0
                             ? options_.prefetch_guesses
                             : std::min(kDefaultGuesses, c.experts_per_token);
        prefetcher_ = std::make_unique<experts::Prefetcher>(*store_, c.num_layers, plain_guesses_);
    }
    layer_streams_.resize(
        options_.keep_layer_streams ? static_cast<std::size_t>(c.num_layers) * stream : 0);
    ffn_inputs_.resize(options_.keep_ffn_inputs ? static_cast<std::size_t>(c.num_layers) *
                                                      static_cast<std::size_t>(c.hidden_size)
                                                : 0);
    // Metal makes the memory of the residency sets resident for the first command buffer
    // that runs: 17 GB with the automatic cache on a 24 GB Mac. To find that much, macOS may
    // first move other apps' memory to the swap file. Without this warm-up, the first
    // question waited for it: 6.9 to 9.1 s for 5 tokens on the M5 Pro with apps open (ADR-056).
    if (options_.warm_up) {
        if (auto warmed = warm_up(); !warmed) {
            return warmed;
        }
    }
    if (!options_.trace.empty()) {
        if (!prefetcher_) {
            return fail(ErrorCode::InvalidArgument, "a routing trace needs prefetch");
        }
        auto writer = experts::TraceWriter::create(options_.trace);
        if (!writer) {
            return forward_error(writer);
        }
        trace_.emplace(std::move(*writer));
        trace_scores_.resize(static_cast<std::size_t>(c.num_experts));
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

void GpuRunner::reset() {
    position_ = 0;
    // The scores of a compressor's state start at -infinity: the first chunk has no
    // previous chunk.
    const auto clear = [&](const CompressorGpu& comp) {
        if (comp.dim == 0) {
            return;
        }
        for (const auto& buffer : buffers_) {
            const MTL::GPUAddress base = buffer->gpuAddress();
            if (comp.state_kv >= base && comp.state_kv < base + buffer->length()) {
                auto* kv = reinterpret_cast<float*>(static_cast<std::byte*>(buffer->contents()) +
                                                    (comp.state_kv - base));
                const std::size_t values = std::size_t{comp.rows} * comp.width;
                std::fill_n(kv, values, 0.0f);
                std::fill_n(kv + values, values, -std::numeric_limits<float>::infinity());
            }
        }
    };
    for (const LayerGpu& g : layers_) {
        clear(g.compressor);
        clear(g.index_compressor);
    }
}

const GpuRunner::StateLayout& GpuRunner::state_layout() const {
    if (state_layout_) {
        return *state_layout_;
    }
    const auto host = [&](MTL::GPUAddress address) -> std::byte* {
        for (const auto& buffer : buffers_) {
            const MTL::GPUAddress base = buffer->gpuAddress();
            if (address >= base && address < base + buffer->length()) {
                return static_cast<std::byte*>(buffer->contents()) + (address - base);
            }
        }
        return nullptr;
    };
    const auto window_bytes =
        static_cast<std::size_t>(config_.sliding_window * config_.head_dim) * kCacheValueBytes;
    StateLayout layout;
    const auto add = [&](const CompressorGpu& comp) {
        if (comp.dim == 0) {
            return;
        }
        // state_kv and state_score lie next to each other, and the entries follow them.
        const std::size_t state = std::size_t{comp.rows} * comp.width * 4;
        layout.rolling.emplace_back(host(comp.state_kv), 2 * state);
        layout.entries.push_back(
            {host(comp.entries), std::size_t{comp.dim} * kCacheValueBytes, comp.ratio});
    };
    for (const LayerGpu& g : layers_) {
        layout.rolling.emplace_back(host(g.ring), window_bytes);
        add(g.compressor);
        add(g.index_compressor);
    }
    state_layout_ = std::move(layout);
    return *state_layout_;
}

std::uint64_t GpuRunner::rolling_bytes() const {
    std::uint64_t bytes = 0;
    for (const auto& span : state_layout().rolling) {
        bytes += span.size();
    }
    return bytes;
}

std::vector<std::byte> GpuRunner::save_rolling() const {
    std::vector<std::byte> out;
    out.reserve(rolling_bytes());
    for (const auto& span : state_layout().rolling) {
        out.insert(out.end(), span.begin(), span.end());
    }
    return out;
}

Status GpuRunner::restore_rolling(std::span<const std::byte> bytes, std::int64_t position) {
    if (bytes.size() != rolling_bytes() || position < 0 || position > options_.max_context) {
        return fail(ErrorCode::InvalidArgument,
                    "restore_rolling: {} bytes for {}, position {} of {}", bytes.size(),
                    rolling_bytes(), position, options_.max_context);
    }
    for (const auto& span : state_layout().rolling) {
        std::copy_n(bytes.begin(), span.size(), span.begin());
        bytes = bytes.subspan(span.size());
    }
    position_ = position;
    return {};
}

std::uint64_t GpuRunner::entry_bytes(std::int64_t from, std::int64_t to) const {
    std::uint64_t bytes = 0;
    for (const EntryBuffer& buffer : state_layout().entries) {
        bytes += static_cast<std::uint64_t>(to / buffer.ratio - from / buffer.ratio) * buffer.entry;
    }
    return bytes;
}

Status GpuRunner::save_entries(std::int64_t from, std::int64_t to, std::span<std::byte> out) const {
    if (from < 0 || from > to || to > options_.max_context || out.size() != entry_bytes(from, to)) {
        return fail(ErrorCode::InvalidArgument, "save_entries: positions {} to {}, {} bytes", from,
                    to, out.size());
    }
    for (const EntryBuffer& buffer : state_layout().entries) {
        const auto first = static_cast<std::size_t>(from / buffer.ratio) * buffer.entry;
        const auto size =
            static_cast<std::size_t>(to / buffer.ratio - from / buffer.ratio) * buffer.entry;
        std::copy_n(buffer.base + first, size, out.begin());
        out = out.subspan(size);
    }
    return {};
}

Status GpuRunner::restore_entries(std::int64_t from, std::int64_t to,
                                  std::span<const std::byte> in) {
    if (from < 0 || from > to || to > options_.max_context || in.size() != entry_bytes(from, to)) {
        return fail(ErrorCode::InvalidArgument, "restore_entries: positions {} to {}, {} bytes",
                    from, to, in.size());
    }
    for (const EntryBuffer& buffer : state_layout().entries) {
        const auto first = static_cast<std::size_t>(from / buffer.ratio) * buffer.entry;
        const auto size =
            static_cast<std::size_t>(to / buffer.ratio - from / buffer.ratio) * buffer.entry;
        std::copy_n(in.begin(), size, buffer.base + first);
        in = in.subspan(size);
    }
    return {};
}

// hc_pre of the reference in two kernels: hc_mixes computes the mixes, one threadgroup per
// mix row, and hc_pre turns them into pre, post and comb and mixes the streams into y.
void GpuRunner::encode_hc_pre(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress streams,
                              MTL::GPUAddress fn, MTL::GPUAddress scale, MTL::GPUAddress base,
                              MTL::GPUAddress mixes, MTL::GPUAddress y, MTL::GPUAddress post,
                              MTL::GPUAddress comb, const HcPreParams& p) {
    const MTL::GPUAddress params = param(p);
    dispatch(e, "hc_mixes", {streams, fn, mixes, params}, std::size_t{p.tokens} * p.mixes);
    metal::barrier(e);
    dispatch(e, "hc_pre", {streams, mixes, scale, base, y, post, comb, params}, p.tokens);
    metal::barrier(e);
}

// The attention of a layer for the token at position_, from its input streams to `mid`:
//   hc_pre and attn_norm give xa, and its FP8 rounding xr feeds wq_a and wkv.
//   q:  wq_a, q_norm, FP8 rounding, wq_b, the norm of each head, RoPE.
//   kv: wkv into the window ring's row, kv_norm, RoPE, the FP8 round trip of the first
//       nope values.
//   CSA: the indexer's query, its weights, its compressor, its scores and its top-k.
//   The compressor of CSA and HCA layers.
//   The attention over the window and the compressed entries, the inverse RoPE, the
//   grouped wo_a, the FP8 rounding, wo_b, and hc_post into `mid`.
void GpuRunner::encode_attention(MTL4::ComputeCommandEncoder* e, int layer,
                                 MTL::GPUAddress streams) {
    const DeepseekV4Config& c = config_;
    LayerGpu& g = layers_[static_cast<std::size_t>(layer)];
    const auto position = u32(position_);
    const std::uint32_t hidden = u32(c.hidden_size);
    const std::uint32_t heads = u32(c.num_heads);
    const std::uint32_t dim = u32(c.head_dim);
    const std::uint32_t rope = u32(c.rope_head_dim);
    const std::uint32_t nope = dim - rope;
    const std::uint32_t q_rank = u32(c.q_lora_rank);
    const MTL::GPUAddress freq = g.kind == AttentionKind::Window ? window_freq_ : compressed_freq_;
    // The token's kv row in float32. v4_store_bf16 then puts it into the ring (ADR-082).
    const MTL::GPUAddress kv_row = work("kv_row");
    const MTL::GPUAddress ring_row =
        g.ring + std::uint64_t{position % u32(c.sliding_window)} * dim * kCacheValueBytes;
    const auto round = [&](MTL::GPUAddress x, std::uint32_t rows, std::uint32_t stride,
                           std::uint32_t count, std::uint32_t block, std::uint32_t format) {
        const std::array fc = {
            metal::FunctionConstant::from_uint(MACINFER_V4_FC_ROUND_BLOCK, block),
            metal::FunctionConstant::from_uint(MACINFER_V4_FC_ROUND_FORMAT, format)};
        dispatch_specialized(e, "round_trip", fc,
                             {x, param(RoundTripParams{.rows = rows,
                                                       .row_stride = stride,
                                                       .count = count,
                                                       .block = block,
                                                       .format = format,
                                                       .pad0 = 0,
                                                       .pad1 = 0,
                                                       .pad2 = 0})},
                             groups_of(std::size_t{rows} * (count / block), 8));
    };
    const auto matvec = [&](const LayerGpu::Fp8& w, MTL::GPUAddress x, MTL::GPUAddress y,
                            std::uint32_t rows_per_input) {
        dispatch(e, "fp8_matvec",
                 {x, y, w.codes, w.scales,
                  param(Fp8MatvecParams{
                      .rows = w.rows, .cols = w.cols, .rows_per_input = rows_per_input, .pad = 0})},
                 groups_of(w.rows, 8), kThreads, std::format("fp8_matvec {}x{}", w.rows, w.cols));
    };
    const auto norm = [&](MTL::GPUAddress x, MTL::GPUAddress weight, MTL::GPUAddress out,
                          std::uint32_t cols, std::uint32_t rows, bool no_weight) {
        dispatch(e, "rms_norm",
                 {x, weight, out,
                  param(RmsNormParams{.cols = cols,
                                      .tokens = rows,
                                      .eps = c.rms_norm_eps,
                                      .no_weight = no_weight ? 1U : 0U})},
                 rows);
    };
    const auto rotate = [&](MTL::GPUAddress x, MTL::GPUAddress table, std::uint32_t rows,
                            std::uint32_t stride, std::uint32_t offset, std::uint32_t at,
                            bool inverse) {
        dispatch(e, "rope_pairs",
                 {x, table,
                  param(RopePairsParams{.rows = rows,
                                        .row_stride = stride,
                                        .offset = offset,
                                        .pairs = rope / 2,
                                        .position = at,
                                        .inverse = inverse ? 1U : 0U,
                                        .rows_per_position = 0,
                                        .position_step = 0})},
                 groups_of(std::size_t{rows} * (rope / 2)));
    };
    const auto bf16_matvec = [&](MTL::GPUAddress w, MTL::GPUAddress x, MTL::GPUAddress y,
                                 std::uint32_t rows) {
        dispatch(e, "matvec_bf16",
                 {w, x, w, y,
                  param(MatvecParams{.rows = rows, .cols = hidden, .has_bias = 0, .pad = 0})},
                 groups_of(rows, 8), kThreads, std::format("matvec_bf16 {}x{}", rows, hidden));
    };
    const HcPreParams hc_params{.tokens = 1,
                                .hc = u32(c.hc_mult),
                                .dim = hidden,
                                .mixes = u32((2 + c.hc_mult) * c.hc_mult),
                                .sinkhorn_iters = u32(c.hc_sinkhorn_iters),
                                .head = 0,
                                .norm_eps = c.rms_norm_eps,
                                .hc_eps = c.hc_eps};

    encode_hc_pre(e, streams, g.hc_attn_fn, g.hc_attn_scale, g.hc_attn_base, work("mixes"),
                  work("y"), work("post_attn"), work("comb_attn"), hc_params);
    norm(work("y"), g.attn_norm, work("xa"), hidden, 1, false);
    norm(work("y"), g.attn_norm, work("xr"), hidden, 1, false);
    metal::barrier(e);
    round(work("xr"), 1, hidden, hidden, 128, 0);
    metal::barrier(e);
    matvec(g.wq_a, work("xr"), work("qr"), g.wq_a.rows);
    matvec(g.wkv, work("xr"), kv_row, g.wkv.rows);
    metal::barrier(e);
    norm(work("qr"), g.q_norm, work("qr"), q_rank, 1, false);
    norm(kv_row, g.kv_norm, kv_row, dim, 1, false);
    metal::barrier(e);
    // wq_b and the indexer's wq_b both round qr to FP8 first: once is enough.
    round(work("qr"), 1, q_rank, q_rank, 128, 0);
    rotate(kv_row, freq, 1, dim, nope, position, false);
    metal::barrier(e);
    matvec(g.wq_b, work("qr"), work("q"), g.wq_b.rows);
    round(kv_row, 1, dim, nope, kKvBlock, 0);
    metal::barrier(e);
    dispatch(e, "v4_store_bf16", {kv_row, ring_row, param(CountParams{.count = dim, .pad = 0})},
             groups_of(dim));
    const bool csa = g.kind == AttentionKind::Csa;
    if (csa) {
        matvec(g.index_wq_b, work("qr"), work("qi"), g.index_wq_b.rows);
    }
    metal::barrier(e);
    norm(work("q"), work("q"), work("q"), dim, heads, true);
    metal::barrier(e);
    rotate(work("q"), freq, heads, dim, nope, position, false);
    const auto index_heads = u32(c.index_heads);
    const auto index_dim = u32(c.index_head_dim);
    if (csa) {
        rotate(work("qi"), freq, index_heads, index_dim, index_dim - rope, position, false);
        metal::barrier(e);
        dispatch(e, "hadamard",
                 {work("qi"),
                  param(HadamardParams{
                      .rows = index_heads,
                      .row_stride = index_dim,
                      .scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(index_dim))),
                      .pad = 0})},
                 groups_of(index_heads, 8));
        metal::barrier(e);
        round(work("qi"), index_heads, index_dim, index_dim, 32, 1);
        bf16_matvec(g.weights_proj, work("xa"), work("wi"), index_heads);
    }
    metal::barrier(e);

    // The compressors. A chunk ends at this token when (position + 1) % ratio == 0.
    std::uint32_t compressed = 0;
    if (g.kind != AttentionKind::Window) {
        CompressorGpu& comp = g.compressor;
        comp.chunk = (position + 1) % comp.ratio == 0 ? std::int64_t{position / comp.ratio} : -1;
        encode_compressor_update(e, comp, work("xa"), work("comp_kv"), work("comp_score"));
        if (comp.chunk >= 0) {
            encode_compressor_emit(e, comp);
        }
        compressed = (position + 1) / comp.ratio;
    }
    if (csa) {
        CompressorGpu& comp = g.index_compressor;
        comp.chunk = (position + 1) % comp.ratio == 0 ? std::int64_t{position / comp.ratio} : -1;
        encode_compressor_update(e, comp, work("xa"), work("comp_kv"), work("comp_score"));
        if (comp.chunk >= 0) {
            encode_compressor_emit(e, comp);
        }
        const std::uint32_t visible = (position + 1) / 4;
        if (visible > 0) {
            const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(index_dim)) /
                                                   std::sqrt(static_cast<double>(index_heads)));
            dispatch(e, "indexer_scores",
                     {work("qi"), comp.entries, work("wi"), work("scores"),
                      param(IndexerScoresParams{.heads = index_heads,
                                                .dim = index_dim,
                                                .entries = visible,
                                                .weight_scale = scale})},
                     groups_of(visible, 8));
            metal::barrier(e);
            dispatch(
                e, "top_k",
                {work("scores"), work("chosen"),
                 param(TopKParams{.count = visible, .k = u32(c.index_topk), .pad0 = 0, .pad1 = 0})},
                1, 1024);
            metal::barrier(e);
        }
        compressed = std::min(visible, u32(c.index_topk));
    }

    const std::array attn_fc = {
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_ATTN_HEADS, heads),
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_HEAD_DIM, dim),
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_WINDOW, u32(c.sliding_window)),
        metal::FunctionConstant::from_bool(MACINFER_V4_FC_USE_CHOSEN, csa)};
    dispatch_specialized(
        e, "v4_attention", attn_fc,
        {work("q"), g.ring, g.compressor.entries != 0 ? g.compressor.entries : g.ring,
         work("chosen"), g.sink, work("o"),
         param(V4AttentionParams{.heads = heads,
                                 .dim = dim,
                                 .window = u32(c.sliding_window),
                                 .position = position,
                                 .compressed = compressed,
                                 .use_chosen = csa ? 1U : 0U,
                                 .softmax_scale = 1.0f / std::sqrt(static_cast<float>(dim)),
                                 .pad = 0})},
        heads);
    metal::barrier(e);
    rotate(work("o"), freq, heads, dim, nope, position, true);
    metal::barrier(e);
    matvec(g.wo_a, work("o"), work("low_rank"), u32(c.o_lora_rank));
    metal::barrier(e);
    round(work("low_rank"), 1, g.wo_a.rows, g.wo_a.rows, 128, 0);
    metal::barrier(e);
    matvec(g.wo_b, work("low_rank"), work("attn_out"), g.wo_b.rows);
    metal::barrier(e);
    dispatch(e, "hc_post",
             {work("attn_out"), streams, work("post_attn"), work("comb_attn"), work("mid"),
              param(HcPostParams{.tokens = 1, .hc = u32(c.hc_mult), .dim = hidden, .pad = 0})},
             groups_of(std::size_t{u32(c.hc_mult)} * hidden));
    metal::barrier(e);
}

// One token into a compressor's state: its candidates and scores from x (BF16 products,
// no FP8 step), then compressor_update into the open chunk's row.
void GpuRunner::encode_compressor_update(MTL4::ComputeCommandEncoder* e, const CompressorGpu& comp,
                                         MTL::GPUAddress x, MTL::GPUAddress kv,
                                         MTL::GPUAddress score) {
    const auto hidden = u32(config_.hidden_size);
    const MatvecParams mv{.rows = comp.width, .cols = hidden, .has_bias = 0, .pad = 0};
    const std::string label = std::format("matvec_bf16 compressor {}x{}", comp.width, hidden);
    dispatch(e, "matvec_bf16", {comp.wkv, x, comp.wkv, kv, param(mv)}, groups_of(comp.width, 8),
             kThreads, label);
    dispatch(e, "matvec_bf16", {comp.wgate, x, comp.wgate, score, param(mv)},
             groups_of(comp.width, 8), kThreads, label);
    metal::barrier(e);
    const std::uint32_t slot = u32(position_) % comp.ratio;
    dispatch(e, "compressor_update",
             {kv, score, comp.ape, comp.state_kv, comp.state_score,
              param(CompressorUpdateParams{.width = comp.width,
                                           .row = (comp.ratio == 4 ? comp.ratio : 0) + slot,
                                           .slot = slot,
                                           .pad = 0})},
             groups_of(comp.width));
    metal::barrier(e);
}

// The entry of the chunk that ends at this token: the weighted sum, the RMS norm, RoPE at
// the chunk's first position, then the FP8 round trip of the values without RoPE, or for
// the indexer the Hadamard transform and the FP4 round trip.
void GpuRunner::encode_compressor_emit(MTL4::ComputeCommandEncoder* e, const CompressorGpu& comp) {
    const DeepseekV4Config& c = config_;
    // The entry in float32, then into the bfloat16 entries (ADR-082).
    const MTL::GPUAddress entry = work("entry");
    const std::uint32_t rope = u32(c.rope_head_dim);
    dispatch(e, "compressor_emit",
             {comp.state_kv, comp.state_score, entry,
              param(CompressorEmitParams{.dim = comp.dim,
                                         .width = comp.width,
                                         .rows = comp.rows,
                                         .ratio = comp.ratio,
                                         .overlap = comp.ratio == 4 ? 1U : 0U,
                                         .pad0 = 0,
                                         .pad1 = 0,
                                         .pad2 = 0})},
             groups_of(comp.dim));
    metal::barrier(e);
    dispatch(e, "rms_norm",
             {entry, comp.norm, entry,
              param(RmsNormParams{
                  .cols = comp.dim, .tokens = 1, .eps = c.rms_norm_eps, .no_weight = 0})},
             1);
    metal::barrier(e);
    dispatch(e, "rope_pairs",
             {entry, compressed_freq_,
              param(RopePairsParams{.rows = 1,
                                    .row_stride = comp.dim,
                                    .offset = comp.dim - rope,
                                    .pairs = rope / 2,
                                    .position = u32(comp.chunk) * comp.ratio,
                                    .inverse = 0,
                                    .rows_per_position = 0,
                                    .position_step = 0})},
             1);
    metal::barrier(e);
    if (comp.rotate) {
        dispatch(e, "hadamard",
                 {entry, param(HadamardParams{.rows = 1,
                                              .row_stride = comp.dim,
                                              .scale = static_cast<float>(
                                                  1.0 / std::sqrt(static_cast<double>(comp.dim))),
                                              .pad = 0})},
                 1);
        metal::barrier(e);
    }
    const std::uint32_t comp_block = comp.rotate ? 32U : kKvBlock;
    const std::uint32_t comp_format = comp.rotate ? 1U : 0U;
    const std::array comp_round_fc = {
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_ROUND_BLOCK, comp_block),
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_ROUND_FORMAT, comp_format)};
    dispatch_specialized(
        e, "round_trip", comp_round_fc,
        {entry, param(RoundTripParams{.rows = 1,
                                      .row_stride = comp.dim,
                                      .count = comp.rotate ? comp.dim : comp.dim - rope,
                                      .block = comp_block,
                                      .format = comp_format,
                                      .pad0 = 0,
                                      .pad1 = 0,
                                      .pad2 = 0})},
        1);
    metal::barrier(e);
    dispatch(e, "v4_store_bf16",
             {entry, comp.entries + std::uint64_t(comp.chunk) * comp.dim * kCacheValueBytes,
              param(CountParams{.count = comp.dim, .pad = 0})},
             groups_of(comp.dim));
    metal::barrier(e);
}

// The experts' input: hc_pre of the ffn mix and ffn_norm, into xf and into xfr, which
// router_and_shared() rounds to FP8.
void GpuRunner::encode_ffn_input(MTL4::ComputeCommandEncoder* e, int layer) {
    const DeepseekV4Config& c = config_;
    const LayerGpu& g = layers_[static_cast<std::size_t>(layer)];
    const std::uint32_t hidden = u32(c.hidden_size);
    encode_hc_pre(e, work("mid"), g.hc_ffn_fn, g.hc_ffn_scale, g.hc_ffn_base, work("mixes"),
                  work("y"), work("post_ffn"), work("comb_ffn"),
                  HcPreParams{.tokens = 1,
                              .hc = u32(c.hc_mult),
                              .dim = hidden,
                              .mixes = u32((2 + c.hc_mult) * c.hc_mult),
                              .sinkhorn_iters = u32(c.hc_sinkhorn_iters),
                              .head = 0,
                              .norm_eps = c.rms_norm_eps,
                              .hc_eps = c.hc_eps});
    const RmsNormParams norm{.cols = hidden, .tokens = 1, .eps = c.rms_norm_eps, .no_weight = 0};
    dispatch(e, "rms_norm", {work("y"), g.ffn_norm, work("xf"), param(norm)}, 1);
    dispatch(e, "rms_norm", {work("y"), g.ffn_norm, work("xfr"), param(norm)}, 1);
    metal::barrier(e);
}

// The router and the shared expert, which needs no routing, from xf and xfr.
void GpuRunner::encode_router_and_shared(MTL4::ComputeCommandEncoder* e, int layer) {
    const DeepseekV4Config& c = config_;
    const LayerGpu& g = layers_[static_cast<std::size_t>(layer)];
    const std::uint32_t hidden = u32(c.hidden_size);
    const std::uint32_t inter = u32(c.moe_intermediate_size);
    const std::array fp8_round_fc = {
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_ROUND_BLOCK, 128U),
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_ROUND_FORMAT, 0U)};
    dispatch_specialized(e, "round_trip", fp8_round_fc,
                         {work("xfr"), param(RoundTripParams{.rows = 1,
                                                             .row_stride = hidden,
                                                             .count = hidden,
                                                             .block = 128,
                                                             .format = 0,
                                                             .pad0 = 0,
                                                             .pad1 = 0,
                                                             .pad2 = 0})},
                         groups_of(hidden / 128, 8));
    dispatch(
        e, "matvec_bf16",
        {g.gate, work("xf"), g.gate, work("router_logits"),
         param(MatvecParams{.rows = u32(c.num_experts), .cols = hidden, .has_bias = 0, .pad = 0})},
        groups_of(u32(c.num_experts), 8), kThreads, "matvec_bf16 router");
    // The guess for the next scored layer: its router on this layer's input.
    if (prefetcher_ && layer + 1 < c.num_layers && !c.hash_routed(layer + 1)) {
        const MTL::GPUAddress next = layers_[static_cast<std::size_t>(layer) + 1].guess;
        dispatch(e, "matvec_bf16",
                 {next, work("xf"), next, work("guess_logits"),
                  param(MatvecParams{
                      .rows = u32(c.num_experts), .cols = hidden, .has_bias = 0, .pad = 0})},
                 groups_of(u32(c.num_experts), 8), kThreads, "matvec_bf16 router guess");
    }
    // A trace also guesses two layers ahead, on the same input.
    if (trace_ && layer + 2 < c.num_layers && !c.hash_routed(layer + 2)) {
        const MTL::GPUAddress after = layers_[static_cast<std::size_t>(layer) + 2].gate;
        dispatch(e, "matvec_bf16",
                 {after, work("xf"), after, work("guess2_logits"),
                  param(MatvecParams{
                      .rows = u32(c.num_experts), .cols = hidden, .has_bias = 0, .pad = 0})},
                 groups_of(u32(c.num_experts), 8), kThreads, "matvec_bf16 router guess 2");
    }
    metal::barrier(e);
    const auto score = c.score_function == ScoreFunction::Softmax   ? 0U
                       : c.score_function == ScoreFunction::Sigmoid ? 1U
                                                                    : 2U;
    const bool has_bonus = !g.hash && token_bonus_ > 0;
    const std::array route_fc = {
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_NUM_EXPERTS, u32(c.num_experts)),
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_EXPERTS_K, u32(c.experts_per_token)),
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_SCORE_FN, score),
        metal::FunctionConstant::from_bool(MACINFER_V4_FC_ROUTE_HASH, g.hash),
        metal::FunctionConstant::from_bool(MACINFER_V4_FC_ROUTE_HAS_BIAS, !g.hash),
        metal::FunctionConstant::from_bool(MACINFER_V4_FC_ROUTE_HAS_BONUS, has_bonus)};
    dispatch_specialized(e, "v4_route", route_fc,
                         {work("router_logits"), g.hash ? work("router_logits") : g.gate_bias,
                          g.hash ? g.tid2eid : work("router_logits"), work("token"), work("ids"),
                          work("weights"),
                          param(V4RouteParams{.tokens = 1,
                                              .experts = u32(c.num_experts),
                                              .k = u32(c.experts_per_token),
                                              .score_function = score,
                                              .hash = g.hash ? 1U : 0U,
                                              .has_bias = g.hash ? 0U : 1U,
                                              .route_scale = c.routed_scaling_factor,
                                              .has_bonus = has_bonus ? 1U : 0U}),
                          work("route_bonus")},
                         1, kThreads);

    // The shared expert: w1 and w3 on xfr, the SwiGLU, the FP8 rounding, w2.
    const auto matvec = [&](const LayerGpu::Fp8& w, MTL::GPUAddress x, MTL::GPUAddress y) {
        dispatch(e, "fp8_matvec",
                 {x, y, w.codes, w.scales,
                  param(Fp8MatvecParams{
                      .rows = w.rows, .cols = w.cols, .rows_per_input = w.rows, .pad = 0})},
                 groups_of(w.rows, 8), kThreads, std::format("fp8_matvec {}x{}", w.rows, w.cols));
    };
    matvec(g.shared_w1, work("xfr"), work("shared_gate_up"));
    matvec(g.shared_w3, work("xfr"), work("shared_gate_up") + std::uint64_t{inter} * 4);
    metal::barrier(e);
    const std::array shared_swiglu_fc = {
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_INTER, inter),
        metal::FunctionConstant::from_bool(MACINFER_V4_FC_SWIGLU_HAS_WEIGHTS, false)};
    dispatch_specialized(
        e, "v4_swiglu", shared_swiglu_fc,
        {work("shared_gate_up"), work("weights"), work("shared_h"),
         param(
             V4SwigluParams{.rows = 1, .inter = inter, .has_weights = 0, .limit = c.swiglu_limit})},
        groups_of(inter));
    metal::barrier(e);
    dispatch_specialized(e, "round_trip", fp8_round_fc,
                         {work("shared_h"), param(RoundTripParams{.rows = 1,
                                                                  .row_stride = inter,
                                                                  .count = inter,
                                                                  .block = 128,
                                                                  .format = 0,
                                                                  .pad0 = 0,
                                                                  .pad1 = 0,
                                                                  .pad2 = 0})},
                         groups_of(inter / 128, 8));
    metal::barrier(e);
    matvec(g.shared_w2, work("shared_h"), work("shared_out"));
}

// The routed experts of a layer, after the hand-off wrote their products: w1 and w3, the
// SwiGLU with the routing weights, the FP8 rounding, w2, and the sum in expert order plus
// the shared expert, into ffn_out.
void GpuRunner::encode_routed(MTL4::ComputeCommandEncoder* e) {
    const DeepseekV4Config& c = config_;
    const std::uint32_t hidden = u32(c.hidden_size);
    const std::uint32_t inter = u32(c.moe_intermediate_size);
    const std::uint32_t k = u32(c.experts_per_token);
    const auto up_groups = static_cast<std::uint32_t>(groups_of(inter, 8));
    const auto down_groups = static_cast<std::uint32_t>(groups_of(hidden, 8));
    dispatch(
        e, "matvec_mxfp4",
        {work("xfr"), work("gate_up"), work("gate_up_products"),
         param(Mxfp4Params{
             .rows = inter, .cols = hidden, .products = 2 * k, .groups_per_product = up_groups})},
        std::size_t{2} * k * up_groups, kThreads, "matvec_mxfp4 experts w1 w3");
    metal::barrier(e);
    const std::array routed_swiglu_fc = {
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_INTER, inter),
        metal::FunctionConstant::from_bool(MACINFER_V4_FC_SWIGLU_HAS_WEIGHTS, true)};
    dispatch_specialized(
        e, "v4_swiglu", routed_swiglu_fc,
        {work("gate_up"), work("weights"), work("h"),
         param(
             V4SwigluParams{.rows = k, .inter = inter, .has_weights = 1, .limit = c.swiglu_limit})},
        groups_of(std::size_t{k} * inter));
    metal::barrier(e);
    const std::array fp8_round_fc = {
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_ROUND_BLOCK, 128U),
        metal::FunctionConstant::from_uint(MACINFER_V4_FC_ROUND_FORMAT, 0U)};
    dispatch_specialized(e, "round_trip", fp8_round_fc,
                         {work("h"), param(RoundTripParams{.rows = k,
                                                           .row_stride = inter,
                                                           .count = inter,
                                                           .block = 128,
                                                           .format = 0,
                                                           .pad0 = 0,
                                                           .pad1 = 0,
                                                           .pad2 = 0})},
                         groups_of(std::size_t{k} * (inter / 128), 8));
    metal::barrier(e);
    dispatch(
        e, "matvec_mxfp4",
        {work("h"), work("routed"), work("down_products"),
         param(Mxfp4Params{
             .rows = hidden, .cols = inter, .products = k, .groups_per_product = down_groups})},
        std::size_t{k} * down_groups, kThreads, "matvec_mxfp4 experts w2");
    metal::barrier(e);
    const std::array sum_fc = {metal::FunctionConstant::from_uint(MACINFER_V4_FC_HIDDEN, hidden),
                               metal::FunctionConstant::from_uint(MACINFER_V4_FC_EXPERTS_K, k)};
    dispatch_specialized(e, "v4_expert_sum", sum_fc,
                         {work("ids"), work("routed"), work("shared_out"), work("ffn_out"),
                          param(V4ExpertSumParams{.k = k, .hidden = hidden, .pad0 = 0, .pad1 = 0})},
                         groups_of(hidden));
    metal::barrier(e);
}

// The end of a layer: hc_post of the experts' output into `out`, the next layer's input.
void GpuRunner::encode_layer_end(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress out) {
    const DeepseekV4Config& c = config_;
    const std::uint32_t hidden = u32(c.hidden_size);
    dispatch(e, "hc_post",
             {work("ffn_out"), work("mid"), work("post_ffn"), work("comb_ffn"), out,
              param(HcPostParams{.tokens = 1, .hc = u32(c.hc_mult), .dim = hidden, .pad = 0})},
             groups_of(std::size_t{u32(c.hc_mult)} * hidden));
    metal::barrier(e);
}

// After the last layer: the head's mix of the streams, the norm, and the BF16 head.
void GpuRunner::encode_head(MTL4::ComputeCommandEncoder* e, MTL::GPUAddress streams) {
    const DeepseekV4Config& c = config_;
    const std::uint32_t hidden = u32(c.hidden_size);
    encode_hc_pre(e, streams, hc_head_fn_, hc_head_scale_, hc_head_base_, work("mixes"),
                  work("head_y"), work("post_ffn"), work("comb_ffn"),
                  HcPreParams{.tokens = 1,
                              .hc = u32(c.hc_mult),
                              .dim = hidden,
                              .mixes = u32(c.hc_mult),
                              .sinkhorn_iters = 0,
                              .head = 1,
                              .norm_eps = c.rms_norm_eps,
                              .hc_eps = c.hc_eps});
    dispatch(
        e, "rms_norm",
        {work("head_y"), final_norm_, work("head_y"),
         param(RmsNormParams{.cols = hidden, .tokens = 1, .eps = c.rms_norm_eps, .no_weight = 0})},
        1);
    metal::barrier(e);
    dispatch(
        e, "matvec_bf16",
        {head_, work("head_y"), head_, work("logits"),
         param(MatvecParams{.rows = u32(c.vocab_size), .cols = hidden, .has_bias = 0, .pad = 0})},
        groups_of(u32(c.vocab_size), 8), kThreads, "matvec_bf16 head");
}

// The CPU's part between two command buffers: the router's choice, the experts' slots
// (the store reads the misses from the SSD and waits), and the products' addresses.
// The hash layers route by token ID, so their experts are known before any GPU work. Their
// reads start now and run while the GPU computes the first layers' attention.
Status GpuRunner::prefetch_hash_layers(std::int32_t token) {
    const DeepseekV4Config& c = config_;
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    std::vector<std::int64_t> row(k);
    std::vector<int> ids(k);
    for (int l = 0; l < c.num_layers && c.hash_routed(l); ++l) {
        const TensorInfo& table = *tid2eid_[static_cast<std::size_t>(l)];
        if (auto read = fixed_->read(table, static_cast<std::uint64_t>(token) * k * 8,
                                     std::as_writable_bytes(std::span(row)));
            !read) {
            return forward_error(read);
        }
        for (std::size_t r = 0; r < k; ++r) {
            if (row[r] < 0 || row[r] >= c.num_experts) {
                return fail(ErrorCode::Format, "layer {}: tid2eid names expert {}", l, row[r]);
            }
            ids[r] = static_cast<int>(row[r]);
        }
        store_->prefetch(l, ids, queue_->completed_value());
    }
    return {};
}

// The `add` kernel with a count of 0 writes nothing. Its count comes from a buffer of zeros,
// not from the parameter arena: the next token resets the arena, maybe before the GPU ran the
// kernel. A ping that cannot start costs only speed, so a failure is ignored.
void GpuRunner::ping_gpu() {
    auto list = awake_queue_->begin("deepseek-v4 keep awake");
    if (!list) {
        return;
    }
    const MTL::GPUAddress zeros = work("zeros");
    auto pipeline = pipelines_->get("add");
    metal::dispatch(list->compute(), table_.get(), pipeline ? *pipeline : nullptr,
                    {zeros, zeros, zeros}, 1, 32);
    awake_queue_->submit(*list);
    profile_.awake_pings += 1;
}

Status GpuRunner::warm_up() {
    auto list = queue_->begin("deepseek-v4 warm up");
    if (!list) {
        return forward_error(list);
    }
    auto pipeline = pipelines_->get("add");
    if (!pipeline) {
        return forward_error(pipeline);
    }
    const MTL::GPUAddress zeros = work("zeros");
    metal::dispatch(list->compute(), table_.get(), *pipeline, {zeros, zeros, zeros}, 1, 32);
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
    // no block qualifies, the watch still says yes at the next token, which tries again.
    const auto freed = store_->shrink(queue_->completed_value(), min_cache_slots_);
    if (!freed) {
        return;
    }
    shrinks_.push_back({.bytes = *freed,
                        .cache_bytes = store_->pool().live_bytes(),
                        .launch_seconds = watch_.launch_seconds_per_token(),
                        .launch_share = watch_.launch_share(),
                        .swapin_bytes = watch_.window_swapin_bytes(),
                        .position = position_});
    watch_.shrank();
}

Status GpuRunner::hand_off(int layer, std::uint64_t use_until, bool keep_awake) {
    const DeepseekV4Config& c = config_;
    const auto k = static_cast<std::size_t>(c.experts_per_token);
    if (options_.keep_ffn_inputs) {
        // The command buffer that routed this layer is done, and the next one waits at its
        // gate, so xf still holds this layer's router input.
        const auto hidden = static_cast<std::size_t>(c.hidden_size);
        std::copy_n(static_cast<const float*>(work_.at("xf")->contents()), hidden,
                    ffn_inputs_.begin() +
                        static_cast<std::ptrdiff_t>(static_cast<std::size_t>(layer) * hidden));
    }
    const auto* ids = static_cast<const std::int32_t*>(work_.at("ids")->contents());
    for (std::size_t r = 0; r < k; ++r) {
        if (ids[r] < 0 || ids[r] >= c.num_experts) {
            return fail(ErrorCode::Format, "layer {}: the router chose expert {}", layer, ids[r]);
        }
        experts_[r] = ids[r];
    }
    // begin_acquire() queues the reads of the misses and returns at once.
    const std::uint64_t completed = queue_->completed_value();
    auto acquisition = store_->begin_acquire(layer, experts_, use_until, completed);
    if (!acquisition) {
        return forward_error(acquisition, std::format("layer {} experts", layer));
    }
    // The guesses for the next scored layer queue behind those reads. They read while this
    // layer waits, and while the GPU runs the next command buffer. A layer after a hash
    // layer has a guess, so its real choice counts for the recall.
    if (prefetcher_ && layer > 0 && !c.hash_routed(layer)) {
        prefetcher_->on_real_choice(layer, experts_);
    }
    if (prefetcher_ && layer + 1 < c.num_layers && !c.hash_routed(layer + 1)) {
        const auto* logits = static_cast<const float*>(work_.at("guess_logits")->contents());
        rank_scores(c.score_function, std::span(logits, guess_scores_.size()),
                    gate_bias_[static_cast<std::size_t>(layer) + 1], guess_scores_);
        int guesses = plain_guesses_;
        if (options_.bonus_guesses && token_bonus_ > 0) {
            // The router of the next layer adds the bonus to the experts in the cache, so the
            // guess does too, and guesses all of the layer's experts. The guesses that this
            // hand-off starts get the bonus as well, once they are in the cache.
            const std::vector<bool> cached = store_->cached(layer + 1);
            for (std::size_t e = 0; e < cached.size(); ++e) {
                guess_scores_[e] += cached[e] ? token_bonus_ : 0.0f;
            }
            guesses =
                options_.prefetch_guesses > 0 ? options_.prefetch_guesses : c.experts_per_token;
        }
        prefetcher_->on_early_scores(layer + 1, guess_scores_, completed, guesses);
        if (trace_) {
            trace_guess(guess_scores_, trace_token_.guess1[static_cast<std::size_t>(layer) + 1],
                        trace_token_.guess1_p[static_cast<std::size_t>(layer) + 1]);
        }
    }
    if (trace_) {
        trace_token_.experts[static_cast<std::size_t>(layer)].assign(experts_.begin(),
                                                                     experts_.end());
        // The real router's candidates. The next command buffer waits at its gate, so the
        // router's logits are still those of this layer.
        if (!c.hash_routed(layer)) {
            const auto* logits = static_cast<const float*>(work_.at("router_logits")->contents());
            rank_scores(c.score_function, std::span(logits, trace_scores_.size()),
                        gate_bias_[static_cast<std::size_t>(layer)], trace_scores_);
            auto& candidates = trace_token_.router[static_cast<std::size_t>(layer)];
            auto& kept = trace_token_.router_s[static_cast<std::size_t>(layer)];
            candidates = experts::top_k(trace_scores_, experts::kTraceRouterCandidates);
            kept.clear();
            for (const int id : candidates) {
                kept.push_back(trace_scores_[static_cast<std::size_t>(id)]);
            }
        }
        if (layer + 2 < c.num_layers && !c.hash_routed(layer + 2)) {
            const auto* logits = static_cast<const float*>(work_.at("guess2_logits")->contents());
            rank_scores(c.score_function, std::span(logits, trace_scores_.size()),
                        gate_bias_[static_cast<std::size_t>(layer) + 2], trace_scores_);
            trace_guess(trace_scores_, trace_token_.guess2[static_cast<std::size_t>(layer) + 2],
                        trace_token_.guess2_p[static_cast<std::size_t>(layer) + 2]);
        }
    }
    while (!acquisition->done()) {
        if (keep_awake) {
            ping_gpu();
        }
        double waited = 0;
        if (auto ready = store_->wait_any(*acquisition, &waited); !ready) {
            return forward_error(ready, std::format("layer {} experts", layer));
        }
        profile_.expert_wait_seconds += waited;
    }
    const auto& slots = acquisition->slots;
    const auto& index = store_->index().layers[static_cast<std::size_t>(layer)];
    const auto* w1 = index.find_part("w1.weight");
    const auto* w1s = index.find_part("w1.scale");
    const auto* w3 = index.find_part("w3.weight");
    const auto* w3s = index.find_part("w3.scale");
    const auto* w2 = index.find_part("w2.weight");
    const auto* w2s = index.find_part("w2.scale");
    if (!w1 || !w1s || !w3 || !w3s || !w2 || !w2s) {
        return fail(ErrorCode::NotFound, "layer {}: an expert part is missing", layer);
    }
    auto* gate_up = static_cast<Mxfp4Product*>(work_.at("gate_up_products")->contents());
    auto* down = static_cast<Mxfp4Product*>(work_.at("down_products")->contents());
    const std::uint32_t inter = u32(c.moe_intermediate_size);
    const std::uint32_t hidden = u32(c.hidden_size);
    for (std::size_t r = 0; r < k; ++r) {
        const std::uint64_t slot = store_->pool().gpu_address(slots[r]);
        const auto rank = static_cast<std::uint32_t>(r);
        // Rank r's gate goes to [r][0] and its up values to [r][1] of gate_up.
        gate_up[2 * r] = {.blocks = slot + w1->offset,
                          .scales = slot + w1s->offset,
                          .bias = 0,
                          .x = 0,
                          .y = rank * 2 * inter};
        gate_up[2 * r + 1] = {.blocks = slot + w3->offset,
                              .scales = slot + w3s->offset,
                              .bias = 0,
                              .x = 0,
                              .y = rank * 2 * inter + inter};
        down[r] = {.blocks = slot + w2->offset,
                   .scales = slot + w2s->offset,
                   .bias = 0,
                   .x = rank * inter,
                   .y = rank * hidden};
    }
    // Cache-aware routing (ADR-057): the next command buffer routes layer + 1, and it starts
    // only after this hand-off, so its bonus can still change. Now the cache holds this
    // layer's experts and the guesses for the next one.
    if (token_bonus_ > 0 && layer + 1 < c.num_layers && !c.hash_routed(layer + 1)) {
        auto* bonus = static_cast<float*>(work_.at("route_bonus")->contents());
        const std::vector<bool> cached = store_->cached(layer + 1);
        for (std::size_t e = 0; e < cached.size(); ++e) {
            bonus[e] = cached[e] ? token_bonus_ : 0.0f;
        }
    }
    return {};
}

Status GpuRunner::run_experts(int layer, std::span<const float> x, std::int32_t token,
                              std::span<float> out) {
    const DeepseekV4Config& c = config_;
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    if (layer < 0 || layer >= c.num_layers || x.size() != hidden || out.size() != hidden ||
        token < 0 || token >= c.vocab_size) {
        return fail(ErrorCode::InvalidArgument, "run_experts: layer {}, {} inputs, token {}", layer,
                    x.size(), token);
    }
    params_->reset();
    stamp_half_ = 0;
    token_bonus_ = 0.0f; // the exact router, the one that the CPU model has
    std::copy(x.begin(), x.end(), static_cast<float*>(work_.at("xf")->contents()));
    std::copy(x.begin(), x.end(), static_cast<float*>(work_.at("xfr")->contents()));
    *static_cast<std::int32_t*>(work_.at("token")->contents()) = token;
    for (int part = 0; part < 2; ++part) {
        auto list = queue_->begin("deepseek-v4 experts", part);
        if (!list) {
            return forward_error(list);
        }
        if (part == 0) {
            encode_router_and_shared(list->compute(), layer);
        } else {
            encode_routed(list->compute());
        }
        const std::uint64_t value = queue_->submit(*list);
        if (!queue_->wait(value, std::chrono::seconds(60))) {
            return fail(ErrorCode::Timeout, "run_experts: the GPU did not finish in time");
        }
        account_kernel_times(0);
        if (part == 0) {
            if (auto handed = hand_off(layer, queue_->last_submitted_value() + 1, false); !handed) {
                return handed;
            }
        }
    }
    const auto* ffn_out = static_cast<const float*>(work_.at("ffn_out")->contents());
    std::copy_n(ffn_out, hidden, out.begin());
    return {};
}

// Command buffer `index` of a token: the experts of layer index - 1 and the end of that
// layer, then the attention and router of layer index, or the head after the last layer.
Result<std::uint64_t> GpuRunner::encode_and_submit(int index, std::uint64_t gate) {
    const DeepseekV4Config& c = config_;
    const double begin = metal::host_time_seconds();
    auto list = queue_->begin("deepseek-v4", index);
    if (!list) {
        return forward_error(list);
    }
    MTL4::ComputeCommandEncoder* e = list->compute();
    stamp_half_ = index % 2;
    stamp(e, ""); // the start of the command buffer, for kernel_times()
    // The layers alternate between two stream buffers: layer L reads streams L % 2, and the
    // end of layer L - 1 writes them.
    const MTL::GPUAddress streams = index % 2 == 0 ? work("streams0") : work("streams1");
    if (index > 0) {
        encode_routed(e);
        encode_layer_end(e, streams);
    }
    if (index < c.num_layers) {
        encode_attention(e, index, streams);
        encode_ffn_input(e, index);
        encode_router_and_shared(e, index);
    } else {
        encode_head(e, streams);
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
    return run_token(token, logits, options_.cache_bonus);
}

Status GpuRunner::run_token(std::int32_t token, std::span<float> logits, float bonus) {
    const DeepseekV4Config& c = config_;
    token_bonus_ = bonus;
    if (position_ >= options_.max_context) {
        return fail(ErrorCode::OutOfMemory, "position {} is past the context of {} positions",
                    position_, options_.max_context);
    }
    if (token < 0 || token >= c.vocab_size ||
        logits.size() != static_cast<std::size_t>(c.vocab_size)) {
        return fail(ErrorCode::InvalidArgument, "token {} or {} logits", token, logits.size());
    }
    const auto start = std::chrono::steady_clock::now();
    // No command buffer runs between tokens, so the parameters can start over.
    params_->reset();
    queue_->drain_timings(); // the timing log holds this token's command buffers only
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    const auto hc = static_cast<std::size_t>(c.hc_mult);
    const std::size_t stream = hc * hidden;

    // The token's embedding row, from the file, into each of its streams.
    std::vector<std::uint16_t> row(hidden);
    if (auto read = fixed_->read(*embed_, static_cast<std::uint64_t>(token) * hidden * 2,
                                 std::as_writable_bytes(std::span(row)));
        !read) {
        return forward_error(read);
    }
    auto* streams = static_cast<float*>(work_.at("streams0")->contents());
    for (std::size_t j = 0; j < hc; ++j) {
        for (std::size_t i = 0; i < hidden; ++i) {
            streams[j * hidden + i] = bf16_to_float(row[i]);
        }
    }
    *static_cast<std::int32_t*>(work_.at("token")->contents()) = token;
    if (trace_) {
        const auto layers = static_cast<std::size_t>(c.num_layers);
        trace_token_ = {.token = position_,
                        .prefill = false,
                        .experts = std::vector<std::vector<int>>(layers),
                        .guess1 = std::vector<std::vector<int>>(layers),
                        .guess1_p = std::vector<std::vector<float>>(layers),
                        .guess2 = std::vector<std::vector<int>>(layers),
                        .guess2_p = std::vector<std::vector<float>>(layers),
                        .router = std::vector<std::vector<int>>(layers),
                        .router_s = std::vector<std::vector<float>>(layers)};
    }
    if (prefetcher_) {
        if (auto started = prefetch_hash_layers(token); !started) {
            return started;
        }
    }

    // Command buffer L + 1 is encoded and submitted while the GPU runs command buffer L,
    // behind a gate that the CPU opens after the hand-off of layer L (ADR-051).
    const bool ahead = options_.encode_ahead;
    const bool keep_awake = ahead && awake_queue_.has_value();
    allowed_.clear();
    resumed_.clear();
    auto first = encode_and_submit(0, 0);
    if (!first) {
        return forward_error(first);
    }
    std::uint64_t current = *first;
    for (int l = 0; l <= c.num_layers; ++l) {
        const bool last = l == c.num_layers;
        std::uint64_t next = 0;
        std::uint64_t gate = 0;
        if (!last && ahead) {
            gate = ++gate_value_;
            auto submitted = encode_and_submit(l + 1, gate);
            if (!submitted) {
                return forward_error(submitted);
            }
            next = *submitted;
        }
        // From here on the gate must open on every path, or the next command buffer never
        // runs. On an error, the CPU also waits for that command buffer, so that nothing runs
        // when the next token resets the parameters.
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
            return fail_open(
                fail(ErrorCode::Timeout, "layer {}: the GPU did not finish in time", l));
        }
        resumed_.emplace_back(current, metal::host_time_seconds());
        account_kernel_times(l);
        if (l > 0 && options_.keep_layer_streams) {
            const auto* out = static_cast<const float*>(
                work_.at(l % 2 == 0 ? "streams0" : "streams1")->contents());
            std::copy_n(out, stream,
                        layer_streams_.begin() +
                            static_cast<std::ptrdiff_t>(static_cast<std::size_t>(l - 1) * stream));
        }
        if (last) {
            break;
        }
        const auto handoff_start = std::chrono::steady_clock::now();
        // Without encode ahead, the next command buffer gets the next timeline value.
        const std::uint64_t use_until = ahead ? next : queue_->last_submitted_value() + 1;
        if (auto handed = hand_off(l, use_until, keep_awake); !handed) {
            return fail_open(forward_error(handed));
        }
        profile_.handoff_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - handoff_start).count();
        if (ahead) {
            open_gate();
        } else {
            auto submitted = encode_and_submit(l + 1, 0);
            if (!submitted) {
                return forward_error(submitted);
            }
            next = *submitted;
        }
        current = next;
    }
    const auto* out = static_cast<const float*>(work_.at("logits")->contents());
    std::copy_n(out, logits.size(), logits.begin());
    store_->end_token();
    if (trace_) {
        // The experts of a hash layer load when the token arrives: a perfect early guess.
        for (int l = 0; l < c.num_layers && c.hash_routed(l); ++l) {
            const auto at = static_cast<std::size_t>(l);
            trace_token_.guess1[at] = trace_token_.experts[at];
            trace_token_.guess1_p[at].assign(trace_token_.experts[at].size(), 1.0f);
            trace_token_.guess2[at] = trace_token_.guess1[at];
            trace_token_.guess2_p[at] = trace_token_.guess1_p[at];
        }
        if (auto written = trace_->write(trace_token_); !written) {
            return written;
        }
    }
    position_ += 1;

    // The GPU's busy time, and its idle time between this token's command buffers. The
    // idle time before the token's first command buffer belongs to the time between tokens.
    // The timing of the last command buffer can arrive after its wait, so wait for it too:
    // otherwise the next token's drain throws it away.
    const auto timings = queue_->drain_timings_through(queue_->last_submitted_value());
    double token_launch = 0;
    for (std::size_t i = 0; i < timings.size(); ++i) {
        const metal::GpuTiming& timing = timings[i];
        profile_.gpu_busy_seconds += timing.gpu_seconds();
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

} // namespace macinfer::deepseek_v4
