// The Gemma 4 forward pass on Metal 4 (model/gemma4/gpu_runner.hpp; design doc: Kernels;
// Expert streaming; ADR-099).
#include "model/gemma4/gpu_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <numeric>

#include "core/memory_stats.hpp"
#include "core/metallib_path.hpp"
#include "core/quant.hpp"
#include "core/safetensors.hpp"
#include "experts/expert_file.hpp"
#include "kernels/gemma4_params.h"
#include "metal/foundation.hpp"
#include "model/gemma4/ops.hpp"
#include "model/gemma4/weights.hpp"

namespace macinfer::gemma4 {
namespace {

constexpr std::size_t kThreads = MACINFER_GEMMA4_THREADS;
constexpr std::size_t kRowsPerGroup = MACINFER_GEMMA4_ROWS_PER_GROUP;
constexpr std::uint64_t kAutoMarginBytes = std::uint64_t{2} << 30;   // 2 GiB headroom for macOS
constexpr std::uint64_t kCacheBlockBytes = std::uint64_t{512} << 20; // 512 MiB shrinkable blocks
constexpr std::size_t kMinCacheBlocks = 2;
constexpr int kDefaultPrefetchGuesses = 2;
constexpr std::uint32_t kSplitMinCount = 128;

std::size_t ceil_div(std::size_t a, std::size_t b) {
    return (a + b - 1) / b;
}

// Loads BF16 or F32 tensor bytes from fixed.safetensors into a Metal buffer (float32 for 1D
// norms/scales, raw BF16 bytes for 2D weight matrices).
class FixedWeightUploader {
public:
    FixedWeightUploader(const metal::Device& device, const SafetensorsFile& file,
                        std::vector<NS::SharedPtr<MTL::Buffer>>& buffers,
                        metal::ResidencySet& residency)
        : device_(device), file_(file), buffers_(buffers), residency_(residency) {}

    Result<MTL::GPUAddress> bf16_matrix(const std::string& name, std::int64_t rows,
                                        std::int64_t cols) {
        const TensorInfo* info = file_.find(name);
        if (info == nullptr) {
            return fail(ErrorCode::NotFound, "gemma4 gpu: missing fixed tensor '{}'", name);
        }
        const std::vector<std::int64_t> expected{rows, cols};
        if (info->dtype != DType::BF16 || info->shape != expected) {
            return fail(ErrorCode::Format, "gemma4 gpu: tensor '{}' has wrong dtype or shape",
                        name);
        }
        auto buf = device_.new_shared_buffer(info->size, name);
        if (!buf) {
            return forward_error(buf);
        }
        auto* dst = static_cast<std::byte*>((*buf)->contents());
        if (auto read = file_.read(*info, 0, {dst, info->size}); !read) {
            return forward_error(read);
        }
        residency_.add(buf->get());
        const MTL::GPUAddress addr = (*buf)->gpuAddress();
        buffers_.push_back(std::move(*buf));
        total_bytes_ += info->size;
        return addr;
    }

    Result<MTL::GPUAddress> f32_vec(const std::string& name, std::int64_t len) {
        const TensorInfo* info = file_.find(name);
        if (info == nullptr) {
            return fail(ErrorCode::NotFound, "gemma4 gpu: missing fixed tensor '{}'", name);
        }
        const std::vector<std::int64_t> expected{len};
        if ((info->dtype != DType::BF16 && info->dtype != DType::F32) || info->shape != expected) {
            return fail(ErrorCode::Format, "gemma4 gpu: tensor '{}' has wrong dtype or shape",
                        name);
        }
        auto bytes = file_.read_all(*info);
        if (!bytes) {
            return forward_error(bytes);
        }
        const auto count = static_cast<std::size_t>(len);
        auto buf = device_.new_shared_buffer(count * sizeof(float), name);
        if (!buf) {
            return forward_error(buf);
        }
        auto* dst = static_cast<float*>((*buf)->contents());
        if (info->dtype == DType::F32) {
            std::memcpy(dst, bytes->data(), count * sizeof(float));
        } else {
            if (auto st = dequant_bf16(*bytes, std::span(dst, count)); !st) {
                return forward_error(st);
            }
        }
        residency_.add(buf->get());
        const MTL::GPUAddress addr = (*buf)->gpuAddress();
        buffers_.push_back(std::move(*buf));
        total_bytes_ += count * sizeof(float);
        return addr;
    }

    Result<float> scalar(const std::string& name) {
        const TensorInfo* info = file_.find(name);
        if (info == nullptr) {
            return fail(ErrorCode::NotFound, "gemma4 gpu: missing scalar '{}'", name);
        }
        auto bytes = file_.read_all(*info);
        if (!bytes) {
            return forward_error(bytes);
        }
        if (info->dtype == DType::F32 && bytes->size() == 4) {
            float v = 1.0f;
            std::memcpy(&v, bytes->data(), 4);
            return v;
        }
        if (info->dtype == DType::BF16 && bytes->size() == 2) {
            float v = 1.0f;
            if (auto st = dequant_bf16(*bytes, std::span(&v, 1)); !st) {
                return forward_error(st);
            }
            return v;
        }
        return fail(ErrorCode::Format, "gemma4 gpu: scalar '{}' has unsupported dtype or size",
                    name);
    }

    std::uint64_t total_bytes() const { return total_bytes_; }

private:
    const metal::Device& device_;
    const SafetensorsFile& file_;
    std::vector<NS::SharedPtr<MTL::Buffer>>& buffers_;
    metal::ResidencySet& residency_;
    std::uint64_t total_bytes_ = 0;
};

} // namespace

GpuRunner::~GpuRunner() = default;

Result<std::unique_ptr<GpuRunner>> GpuRunner::open(const metal::Device& device,
                                                   const std::filesystem::path& model_dir,
                                                   const GpuRunnerOptions& options) {
    auto config = Gemma4Config::load(model_dir / "config.json");
    if (!config) {
        return forward_error(config);
    }
    if (!config->enable_moe_block) {
        return fail(ErrorCode::Unsupported, "gemma4 gpu: dense-only models are not supported");
    }
    if (config->num_experts > static_cast<int>(MACINFER_GEMMA4_MAX_EXPERTS) ||
        config->top_k_experts > static_cast<int>(MACINFER_GEMMA4_MAX_TOP_K) ||
        config->head_dim > static_cast<int>(MACINFER_GEMMA4_MAX_HEAD_DIM) ||
        config->global_head_dim > static_cast<int>(MACINFER_GEMMA4_MAX_HEAD_DIM)) {
        return fail(ErrorCode::Unsupported, "gemma4 gpu: model dimensions exceed kernel limits");
    }
    if (config->hidden_size % 4 != 0 || config->intermediate_size % 4 != 0 ||
        config->moe_intermediate_size % 4 != 0 || (config->num_heads * config->head_dim) % 4 != 0 ||
        (config->num_heads * config->global_head_dim) % 4 != 0) {
        return fail(ErrorCode::Unsupported,
                    "gemma4 gpu: hidden, MLP, MoE, and attention projection widths must be "
                    "multiples of 4");
    }
    if (options.max_context <= 0 || options.max_context > config->max_position_embeddings) {
        return fail(ErrorCode::InvalidArgument, "gemma4 gpu: invalid max_context {}",
                    options.max_context);
    }

    const std::filesystem::path repacked_dir =
        options.repacked.empty() ? (model_dir / "macinfer") : options.repacked;
    auto fixed = SafetensorsFile::open(repacked_dir / "fixed.safetensors");
    if (!fixed) {
        return forward_error(fixed);
    }
    auto expert_index = experts::read_expert_index(repacked_dir / "experts.json");
    if (!expert_index) {
        return forward_error(expert_index);
    }
    if (static_cast<int>(expert_index->layers.size()) != config->num_layers) {
        return fail(ErrorCode::Format, "gemma4 gpu: experts.json has {} layers, expected {}",
                    expert_index->layers.size(), config->num_layers);
    }
    const auto expect_gu_shape =
        std::vector<std::int64_t>{static_cast<std::int64_t>(2 * config->moe_intermediate_size),
                                  static_cast<std::int64_t>(config->hidden_size)};
    const auto expect_dn_shape =
        std::vector<std::int64_t>{static_cast<std::int64_t>(config->hidden_size),
                                  static_cast<std::int64_t>(config->moe_intermediate_size)};
    const std::uint64_t expect_gu_bytes = static_cast<std::uint64_t>(expect_gu_shape[0]) *
                                          static_cast<std::uint64_t>(expect_gu_shape[1]) *
                                          sizeof(std::uint16_t);
    const std::uint64_t expect_dn_bytes = static_cast<std::uint64_t>(expect_dn_shape[0]) *
                                          static_cast<std::uint64_t>(expect_dn_shape[1]) *
                                          sizeof(std::uint16_t);
    std::uint64_t part_offset_gu = 0;
    std::uint64_t part_offset_dn = 0;
    for (int l = 0; l < config->num_layers; ++l) {
        const auto& layout = expert_index->layers[static_cast<std::size_t>(l)];
        if (layout.num_experts != config->num_experts) {
            return fail(ErrorCode::Format, "gemma4 gpu: layer {} has {} experts, expected {}", l,
                        layout.num_experts, config->num_experts);
        }
        const auto* gu = layout.find_part(kExpertParts[0]);
        const auto* dn = layout.find_part(kExpertParts[1]);
        if (gu == nullptr || dn == nullptr) {
            return fail(ErrorCode::Format, "gemma4 gpu: layer {} missing gate_up_proj or down_proj",
                        l);
        }
        if (gu->dtype != DType::BF16 || dn->dtype != DType::BF16 || gu->shape != expect_gu_shape ||
            dn->shape != expect_dn_shape || gu->size != expect_gu_bytes ||
            dn->size != expect_dn_bytes) {
            return fail(ErrorCode::Format,
                        "gemma4 gpu: layer {} expert part dtype/shape/size mismatch", l);
        }
        if (l == 0) {
            part_offset_gu = gu->offset;
            part_offset_dn = dn->offset;
        } else if (gu->offset != part_offset_gu || dn->offset != part_offset_dn) {
            return fail(ErrorCode::Format,
                        "gemma4 gpu: layer {} expert part offsets differ from layer 0", l);
        }
    }

    const std::filesystem::path metallib =
        options.metallib.empty() ? find_metallib() : options.metallib;
    auto pipelines = metal::PipelineCache::load_metallib(device, metallib);
    if (!pipelines) {
        return forward_error(pipelines);
    }
    auto queue = metal::CommandQueue::create(device, "gemma4", 3);
    if (!queue) {
        return forward_error(queue);
    }
    // ADR-051: keep-awake pings on a second queue require a gated command buffer waiting on the
    // main queue, otherwise Metal delays the next launch by ~90 ms.
    std::unique_ptr<metal::CommandQueue> awake_queue;
    if (options.keep_gpu_awake && options.encode_ahead) {
        auto aq = metal::CommandQueue::create(device, "gemma4_awake", 3);
        if (!aq) {
            return forward_error(aq);
        }
        awake_queue = std::make_unique<metal::CommandQueue>(std::move(*aq));
    }
    auto arg_table = metal::new_argument_table(device);
    if (!arg_table) {
        return forward_error(arg_table);
    }
    auto params = metal::ParamArena::create(device, std::size_t{4} << 20, "gemma4_params");
    if (!params) {
        return forward_error(params);
    }
    auto residency = metal::ResidencySet::create(device, "gemma4_residency");
    if (!residency) {
        return forward_error(residency);
    }

    auto runner = std::unique_ptr<GpuRunner>(new GpuRunner());
    runner->config_ = *config;
    runner->max_context_ = options.max_context;
    runner->prefill_chunk_ = std::max<std::int64_t>(1, options.prefill_chunk);
    runner->part_offset_gate_up_ = part_offset_gu;
    runner->part_offset_down_ = part_offset_dn;
    runner->queue_ = std::make_unique<metal::CommandQueue>(std::move(*queue));
    runner->awake_queue_ = std::move(awake_queue);
    runner->encode_ahead_ = options.encode_ahead;
    runner->split_attention_ = options.split_attention;
    runner->shrink_cache_ = options.shrink_cache;
    runner->gate_ = NS::TransferPtr(device.get()->newSharedEvent());
    if (!runner->gate_) {
        return fail(ErrorCode::Metal, "gemma4 gpu: cannot create gate shared event");
    }
    runner->pipelines_cache_ = std::make_unique<metal::PipelineCache>(std::move(*pipelines));
    runner->params_ = std::make_unique<metal::ParamArena>(std::move(*params));
    runner->arg_table_ = std::move(*arg_table);
    runner->residency_ = std::make_unique<metal::ResidencySet>(std::move(*residency));
    runner->residency_->add(runner->params_->buffer());

    // Look up all Metal compute pipelines.
    const auto load_pipe = [&](std::string_view name, MTL::ComputePipelineState*& slot) -> Status {
        auto pipe = runner->pipelines_cache_->get(name);
        if (!pipe) {
            return forward_error(pipe);
        }
        slot = *pipe;
        return {};
    };
    if (auto s = load_pipe("gemma4_embed", runner->p_.embed); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_rms_norm", runner->p_.rms_norm); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_rope", runner->p_.rope); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_matvec_bf16", runner->p_.matvec_bf16); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_matmul_bf16", runner->p_.matmul_bf16); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_geglu_separate", runner->p_.geglu_separate); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_geglu_chunked", runner->p_.geglu_chunked); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_router_prep", runner->p_.router_prep); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_router_topk", runner->p_.router_topk); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_experts_gate_up_geglu", runner->p_.experts_gate_up_geglu); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_experts_down_ranked", runner->p_.experts_down_ranked); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_experts_reduce", runner->p_.experts_reduce); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_experts_down_accum", runner->p_.experts_down_accum); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_gather_rows", runner->p_.gather_rows); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_scatter_weighted_add", runner->p_.scatter_weighted_add); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_zero", runner->p_.zero); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_add_inplace", runner->p_.add_inplace); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_add_scale", runner->p_.add_scale); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_softcap", runner->p_.softcap); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_kv_store", runner->p_.kv_store); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_attention", runner->p_.attention); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_attention_split", runner->p_.attention_split); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_attention_merge", runner->p_.attention_merge); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_matmul2d_bf16_f32", runner->p_.matmul2d_bf16_f32); !s) {
        return forward_error(s);
    }
    if (auto s = load_pipe("gemma4_noop", runner->p_.noop); !s) {
        return forward_error(s);
    }

    // Upload fixed weights into shared Metal buffers.
    FixedWeightUploader upload(device, *fixed, runner->fixed_buffers_, *runner->residency_);
    const std::string text_prefix =
        fixed->find(std::string(kTextPrefix) + "embed_tokens.weight") != nullptr
            ? std::string(kTextPrefix)
            : std::string(kStandalonePrefix);
    const auto h = static_cast<std::int64_t>(config->hidden_size);
    const auto inter = static_cast<std::int64_t>(config->intermediate_size);
    const auto vocab = static_cast<std::int64_t>(config->vocab_size);
    const auto experts = static_cast<std::int64_t>(config->num_experts);

    auto embed = upload.bf16_matrix(text_prefix + "embed_tokens.weight", vocab, h);
    if (!embed) {
        return forward_error(embed);
    }
    auto final_norm = upload.f32_vec(text_prefix + "norm.weight", h);
    if (!final_norm) {
        return forward_error(final_norm);
    }
    runner->embed_addr_ = *embed;
    runner->final_norm_addr_ = *final_norm;
    if (config->tie_word_embeddings) {
        runner->head_addr_ = *embed;
    } else {
        auto head = upload.bf16_matrix("lm_head.weight", vocab, h);
        if (!head) {
            return forward_error(head);
        }
        runner->head_addr_ = *head;
    }

    runner->layers_.resize(static_cast<std::size_t>(config->num_layers));
    for (int i = 0; i < config->num_layers; ++i) {
        const std::string lp = std::format("{}layers.{}.", text_prefix, i);
        LayerGpuWeights& lw = runner->layers_[static_cast<std::size_t>(i)];
        const auto d = static_cast<std::int64_t>(config->head_dim_of(i));
        const auto q_dim = static_cast<std::int64_t>(config->num_heads) * d;
        const auto kv_dim = static_cast<std::int64_t>(config->kv_heads_of(i)) * d;

        const auto load_vec = [&](const std::string& suffix, std::int64_t len,
                                  MTL::GPUAddress& dst) -> Status {
            auto r = upload.f32_vec(lp + suffix, len);
            if (!r) {
                return forward_error(r);
            }
            dst = *r;
            return {};
        };
        const auto load_mat = [&](const std::string& suffix, std::int64_t rows, std::int64_t cols,
                                  MTL::GPUAddress& dst) -> Status {
            auto r = upload.bf16_matrix(lp + suffix, rows, cols);
            if (!r) {
                return forward_error(r);
            }
            dst = *r;
            return {};
        };

        if (auto s = load_vec("input_layernorm.weight", h, lw.input_norm); !s) {
            return forward_error(s);
        }
        if (auto s = load_vec("post_attention_layernorm.weight", h, lw.post_attn_norm); !s) {
            return forward_error(s);
        }
        if (auto s = load_vec("pre_feedforward_layernorm.weight", h, lw.pre_ff_norm); !s) {
            return forward_error(s);
        }
        if (auto s = load_vec("post_feedforward_layernorm.weight", h, lw.post_ff_norm); !s) {
            return forward_error(s);
        }
        if (auto s = load_vec("post_feedforward_layernorm_1.weight", h, lw.post_ff_norm_1); !s) {
            return forward_error(s);
        }
        if (auto s = load_vec("pre_feedforward_layernorm_2.weight", h, lw.pre_ff_norm_2); !s) {
            return forward_error(s);
        }
        if (auto s = load_vec("post_feedforward_layernorm_2.weight", h, lw.post_ff_norm_2); !s) {
            return forward_error(s);
        }
        if (auto s = load_mat("self_attn.q_proj.weight", q_dim, h, lw.wq); !s) {
            return forward_error(s);
        }
        if (auto s = load_mat("self_attn.k_proj.weight", kv_dim, h, lw.wk); !s) {
            return forward_error(s);
        }
        if (!config->k_eq_v_of(i)) {
            if (auto s = load_mat("self_attn.v_proj.weight", kv_dim, h, lw.wv); !s) {
                return forward_error(s);
            }
        }
        if (auto s = load_mat("self_attn.o_proj.weight", h, q_dim, lw.wo); !s) {
            return forward_error(s);
        }
        if (auto s = load_vec("self_attn.q_norm.weight", d, lw.q_norm); !s) {
            return forward_error(s);
        }
        if (auto s = load_vec("self_attn.k_norm.weight", d, lw.k_norm); !s) {
            return forward_error(s);
        }
        if (auto s = load_mat("mlp.gate_proj.weight", inter, h, lw.mlp_gate); !s) {
            return forward_error(s);
        }
        if (auto s = load_mat("mlp.up_proj.weight", inter, h, lw.mlp_up); !s) {
            return forward_error(s);
        }
        if (auto s = load_mat("mlp.down_proj.weight", h, inter, lw.mlp_down); !s) {
            return forward_error(s);
        }
        if (auto s = load_mat("router.proj.weight", experts, h, lw.router_proj); !s) {
            return forward_error(s);
        }
        if (auto s = load_vec("router.scale", h, lw.router_scale); !s) {
            return forward_error(s);
        }
        if (auto s = load_vec("router.per_expert_scale", experts, lw.per_expert_scale); !s) {
            return forward_error(s);
        }
        auto sc = upload.scalar(lp + "layer_scalar");
        if (!sc) {
            return forward_error(sc);
        }
        lw.layer_scalar = *sc;
    }

    // RoPE inverse frequency buffers.
    const auto alloc_buf = [&](std::size_t bytes, std::string_view label,
                               NS::SharedPtr<MTL::Buffer>& dst) -> Status {
        auto b = device.new_shared_buffer(std::max<std::size_t>(bytes, 16), label);
        if (!b) {
            return forward_error(b);
        }
        runner->residency_->add(b->get());
        dst = std::move(*b);
        return {};
    };
    const auto s_freq = make_rope_inv_freq(config->head_dim, config->sliding_rope);
    const auto f_freq = make_rope_inv_freq(config->global_head_dim, config->full_rope);
    runner->sliding_rotated_ = static_cast<std::uint32_t>(s_freq.size());
    runner->full_rotated_ = static_cast<std::uint32_t>(f_freq.size());
    if (auto s = alloc_buf(s_freq.size() * sizeof(float), "g4_sliding_inv_freq",
                           runner->sliding_inv_freq_);
        !s) {
        return forward_error(s);
    }
    std::memcpy(runner->sliding_inv_freq_->contents(), s_freq.data(),
                s_freq.size() * sizeof(float));
    if (auto s =
            alloc_buf(f_freq.size() * sizeof(float), "g4_full_inv_freq", runner->full_inv_freq_);
        !s) {
        return forward_error(s);
    }
    std::memcpy(runner->full_inv_freq_->contents(), f_freq.data(), f_freq.size() * sizeof(float));

    // Allocate bfloat16 KV caches. Sliding layers need window + prefill_chunk - 1 rows so a
    // batched prompt chunk writes all its K/V rows without overwriting any position still
    // inside the sliding window of earlier tokens in the same chunk.
    std::uint64_t kv_bytes = 0;
    runner->kv_.resize(static_cast<std::size_t>(config->num_layers));
    for (int i = 0; i < config->num_layers; ++i) {
        const bool is_full = config->is_full(i);
        const std::int64_t sliding_rows =
            static_cast<std::int64_t>(config->sliding_window) + runner->prefill_chunk_ - 1;
        const auto rows = static_cast<std::size_t>(
            is_full ? options.max_context
                    : std::min<std::int64_t>(options.max_context, sliding_rows));
        const auto kv_dim =
            static_cast<std::size_t>(config->kv_heads_of(i) * config->head_dim_of(i));
        const std::size_t bytes = rows * kv_dim * sizeof(std::uint16_t);
        runner->kv_[static_cast<std::size_t>(i)].ring =
            is_full ? 0u : static_cast<std::uint32_t>(rows);
        if (auto s = alloc_buf(bytes, std::format("g4_k_{}", i),
                               runner->kv_[static_cast<std::size_t>(i)].k);
            !s) {
            return forward_error(s);
        }
        if (auto s = alloc_buf(bytes, std::format("g4_v_{}", i),
                               runner->kv_[static_cast<std::size_t>(i)].v);
            !s) {
            return forward_error(s);
        }
        kv_bytes += 2 * bytes;
    }

    // Allocate work buffers sized for up to prefill_chunk_ tokens.
    const auto chunk = static_cast<std::size_t>(runner->prefill_chunk_);
    const auto hu = static_cast<std::size_t>(config->hidden_size);
    const auto inter_u = static_cast<std::size_t>(config->intermediate_size);
    const auto moe_inter_u = static_cast<std::size_t>(config->moe_intermediate_size);
    const auto max_d =
        static_cast<std::size_t>(std::max(config->head_dim, config->global_head_dim));
    const auto max_q = static_cast<std::size_t>(config->num_heads) * max_d;
    const auto max_kv =
        static_cast<std::size_t>(std::max(config->num_kv_heads * config->head_dim,
                                          config->num_global_kv_heads * config->global_head_dim));
    const auto top_k_u = static_cast<std::size_t>(config->top_k_experts);
    const auto num_exp_u = static_cast<std::size_t>(config->num_experts);
    const auto vocab_u = static_cast<std::size_t>(config->vocab_size);

    std::uint64_t work_bytes = 0;
    const auto alloc_work = [&](std::size_t bytes, std::string_view label,
                                NS::SharedPtr<MTL::Buffer>& dst) -> Status {
        work_bytes += bytes;
        return alloc_buf(bytes, label, dst);
    };
    if (auto s = alloc_work(chunk * sizeof(std::int32_t), "g4_tok_ids", runner->token_ids_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * hu * sizeof(float), "g4_residual", runner->residual_buf_); !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * hu * sizeof(float), "g4_work", runner->work_buf_); !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * max_q * sizeof(float), "g4_q", runner->q_buf_); !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * max_kv * sizeof(float), "g4_k", runner->k_buf_); !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * max_kv * sizeof(float), "g4_v", runner->v_buf_); !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * max_q * sizeof(float), "g4_attn_ctx", runner->attn_ctx_buf_);
        !s) {
        return forward_error(s);
    }
    const std::size_t partials_bytes = static_cast<std::size_t>(config->num_heads) *
                                       MACINFER_GEMMA4_SPLIT_MAX_CHUNKS *
                                       MACINFER_GEMMA4_SPLIT_STRIDE * sizeof(float);
    if (auto s = alloc_work(partials_bytes, "g4_attn_partials", runner->attn_partials_buf_); !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * hu * sizeof(float), "g4_attn_out", runner->attn_out_buf_); !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * inter_u * sizeof(float), "g4_mlp_gate", runner->mlp_gate_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * inter_u * sizeof(float), "g4_mlp_up", runner->mlp_up_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * hu * sizeof(float), "g4_mlp_out", runner->mlp_out_buf_); !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * num_exp_u * sizeof(float), "g4_router_logits",
                            runner->router_logits_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * top_k_u * sizeof(std::int32_t), "g4_router_idx",
                            runner->router_idx_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s =
            alloc_work(chunk * top_k_u * sizeof(float), "g4_router_w", runner->router_weights_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(hu * sizeof(float), "g4_guess_work", runner->guess_work_buf_); !s) {
        return forward_error(s);
    }
    if (auto s =
            alloc_work(num_exp_u * sizeof(float), "g4_guess_logits", runner->guess_logits_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * hu * sizeof(float), "g4_moe_in", runner->moe_in_buf_); !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * hu * sizeof(float), "g4_moe_out", runner->moe_out_buf_); !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(top_k_u * sizeof(Gemma4ExpertSlot), "g4_exp_slots",
                            runner->expert_slots_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(top_k_u * moe_inter_u * sizeof(float), "g4_exp_act",
                            runner->expert_act_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(top_k_u * hu * sizeof(float), "g4_exp_out", runner->expert_out_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * hu * sizeof(float), "g4_exp_bx", runner->exp_batch_x_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * 2 * moe_inter_u * sizeof(float), "g4_exp_bgu",
                            runner->exp_batch_gu_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * moe_inter_u * sizeof(float), "g4_exp_bact",
                            runner->exp_batch_act_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * hu * sizeof(float), "g4_exp_bdn", runner->exp_batch_down_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * top_k_u * sizeof(std::int32_t), "g4_exp_tidx",
                            runner->exp_tok_idx_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(chunk * top_k_u * sizeof(float), "g4_exp_tw", runner->exp_tok_w_buf_);
        !s) {
        return forward_error(s);
    }
    if (auto s = alloc_work(vocab_u * sizeof(float), "g4_logits", runner->logits_buf_); !s) {
        return forward_error(s);
    }

    // Open the expert store with automatic or user-chosen cache size.
    const std::uint64_t slot_size = expert_index->slot_size();
    const std::uint64_t total_expert_bytes = expert_index->total_bytes();
    std::uint64_t max_rolling_bytes = 2 * sizeof(std::int64_t);
    for (int i = 0; i < config->num_layers; ++i) {
        if (!config->is_full(i)) {
            const std::uint64_t row_bytes =
                static_cast<std::uint64_t>(config->kv_heads_of(i) * config->head_dim_of(i)) *
                sizeof(std::uint16_t);
            const auto win_rows = static_cast<std::uint64_t>(
                std::min<std::int64_t>(options.max_context, config->sliding_window));
            max_rolling_bytes += 2 * win_rows * row_bytes;
        }
    }
    std::uint64_t cache_bytes = options.expert_cache_bytes;
    if (cache_bytes == 0) {
        const std::uint64_t budget = device.info().recommended_max_working_set;
        const std::uint64_t host_reserve =
            static_cast<std::uint64_t>(options.rolling_copies) * max_rolling_bytes +
            options.host_bytes;
        const std::uint64_t used =
            upload.total_bytes() + kv_bytes + work_bytes + kAutoMarginBytes + host_reserve;
        const std::uint64_t available = budget > used ? (budget - used) : 0;
        const std::uint64_t min_slots =
            static_cast<std::uint64_t>(std::max(config->num_layers, config->top_k_experts * 2));
        const std::uint64_t min_bytes = std::min(slot_size * min_slots, total_expert_bytes);
        cache_bytes = std::clamp(available, min_bytes, total_expert_bytes);
    }
    const std::uint64_t floor_slots =
        static_cast<std::uint64_t>(std::max(config->num_layers, config->top_k_experts));
    cache_bytes = std::max(cache_bytes, std::min(slot_size * floor_slots, total_expert_bytes));
    runner->fixed_bytes_ = upload.total_bytes();
    runner->expert_cache_bytes_ = cache_bytes;

    experts::StoreConfig store_cfg;
    store_cfg.pool_bytes = cache_bytes;
    const std::uint64_t want_block =
        options.cache_block_bytes > 0 ? options.cache_block_bytes : kCacheBlockBytes;
    if (cache_bytes >= kMinCacheBlocks * want_block) {
        store_cfg.block_bytes = want_block;
    }
    store_cfg.policy = options.cache_policy;
    store_cfg.prefetch_reserve = config->top_k_experts;
    store_cfg.reader = options.reader;
    auto store = experts::ExpertStore::open(device, repacked_dir, store_cfg);
    if (!store) {
        return forward_error(store);
    }
    runner->store_ = std::move(*store);
    runner->min_cache_slots_ = std::min<std::size_t>(
        runner->store_->pool().num_slots(),
        std::max<std::size_t>(kMinCacheBlocks * runner->store_->pool().slots_per_buffer(),
                              static_cast<std::size_t>(floor_slots)));
    if (options.prefetch && config->num_layers > 1) {
        const int guesses = options.prefetch_guesses > 0
                                ? options.prefetch_guesses
                                : std::min(kDefaultPrefetchGuesses, config->top_k_experts);
        runner->prefetcher_ =
            std::make_unique<experts::Prefetcher>(*runner->store_, config->num_layers, guesses);
    }

    // Seed expert_slots_buf_ with valid slot 0 addresses so any error-path gate release on
    // layer 0 of the first token still reads resident memory.
    const std::uint64_t slot0 = runner->store_->pool().gpu_address(0);
    auto* init_slots = static_cast<Gemma4ExpertSlot*>(runner->expert_slots_buf_->contents());
    for (std::size_t k = 0; k < top_k_u; ++k) {
        init_slots[k] = {
            .gate_up_addr = slot0 + runner->part_offset_gate_up_,
            .down_addr = slot0 + runner->part_offset_down_,
            .weight = 0.0f,
            .rank = static_cast<std::uint32_t>(k),
        };
    }

    // Attach fixed residency set and expert store residency sets to the command queue.
    runner->residency_->commit();
    runner->queue_->add_residency_set(*runner->residency_);
    runner->queue_->add_residency_set(runner->store_->pool().residency());
    if (runner->awake_queue_) {
        runner->awake_queue_->add_residency_set(*runner->residency_);
    }
    if (options.warm_up) {
        if (auto warmed = runner->warm_up(); !warmed) {
            return forward_error(warmed);
        }
    }
    runner->cache_watch_ = experts::CacheWatch(options.memory_watch);
    return runner;
}

void GpuRunner::reset() {
    position_ = 0;
}

std::vector<std::byte> GpuRunner::save_rolling() const {
    const std::int64_t win_rows =
        std::min<std::int64_t>(max_context_, static_cast<std::int64_t>(config_.sliding_window));
    const std::int64_t first = std::max<std::int64_t>(0, position_ - win_rows);
    const std::int64_t count = position_ - first;

    // Constant byte size across all positions so StateSlots::save() accepts checkpoints taken
    // at any position below or above sliding_window.
    std::size_t total_bytes = 2 * sizeof(std::int64_t);
    for (int i = 0; i < config_.num_layers; ++i) {
        if (!config_.is_full(i)) {
            const auto row_bytes =
                static_cast<std::size_t>(config_.kv_heads_of(i) * config_.head_dim_of(i)) *
                sizeof(std::uint16_t);
            total_bytes += 2 * static_cast<std::size_t>(win_rows) * row_bytes;
        }
    }

    std::vector<std::byte> out(total_bytes);
    std::byte* dst = out.data();
    std::memcpy(dst, &position_, sizeof(position_));
    dst += sizeof(position_);
    std::memcpy(dst, &count, sizeof(count));
    dst += sizeof(count);

    for (int i = 0; i < config_.num_layers; ++i) {
        if (config_.is_full(i)) {
            continue;
        }
        const KvLayer& kv = kv_[static_cast<std::size_t>(i)];
        const auto row_bytes =
            static_cast<std::size_t>(config_.kv_heads_of(i) * config_.head_dim_of(i)) *
            sizeof(std::uint16_t);
        const std::size_t layer_stride = static_cast<std::size_t>(win_rows) * row_bytes;
        if (count > 0) {
            const auto first_slot = static_cast<std::size_t>(first % kv.ring);
            const auto cnt_u = static_cast<std::size_t>(count);
            const std::size_t seg1 = std::min<std::size_t>(cnt_u, kv.ring - first_slot);
            const std::size_t seg2 = cnt_u - seg1;
            const auto* k_base = static_cast<const std::byte*>(kv.k->contents());
            const auto* v_base = static_cast<const std::byte*>(kv.v->contents());
            std::memcpy(dst, k_base + first_slot * row_bytes, seg1 * row_bytes);
            if (seg2 > 0) {
                std::memcpy(dst + seg1 * row_bytes, k_base, seg2 * row_bytes);
            }
            std::byte* v_dst = dst + layer_stride;
            std::memcpy(v_dst, v_base + first_slot * row_bytes, seg1 * row_bytes);
            if (seg2 > 0) {
                std::memcpy(v_dst + seg1 * row_bytes, v_base, seg2 * row_bytes);
            }
        }
        dst += 2 * layer_stride;
    }
    return out;
}

Status GpuRunner::restore_rolling(std::span<const std::byte> bytes, std::int64_t position) {
    if (position < 0 || position > max_context_) {
        return fail(ErrorCode::InvalidArgument, "gemma4 gpu: invalid restore position {}",
                    position);
    }
    if (bytes.size() < 2 * sizeof(std::int64_t)) {
        return fail(ErrorCode::Format, "gemma4 gpu: rolling state is too short ({} bytes)",
                    bytes.size());
    }
    std::int64_t saved_pos = 0;
    std::int64_t count = 0;
    const std::byte* src = bytes.data();
    std::memcpy(&saved_pos, src, sizeof(saved_pos));
    src += sizeof(saved_pos);
    std::memcpy(&count, src, sizeof(count));
    src += sizeof(count);

    const std::int64_t win_rows =
        std::min<std::int64_t>(max_context_, static_cast<std::int64_t>(config_.sliding_window));
    const std::int64_t first = std::max<std::int64_t>(0, position - win_rows);
    const std::int64_t expected_count = position - first;
    if (saved_pos != position || count != expected_count) {
        return fail(ErrorCode::Format, "gemma4 gpu: rolling state header mismatch (pos {} vs {})",
                    saved_pos, position);
    }

    std::size_t expected_bytes = 2 * sizeof(std::int64_t);
    for (int i = 0; i < config_.num_layers; ++i) {
        if (!config_.is_full(i)) {
            const auto row_bytes =
                static_cast<std::size_t>(config_.kv_heads_of(i) * config_.head_dim_of(i)) *
                sizeof(std::uint16_t);
            expected_bytes += 2 * static_cast<std::size_t>(win_rows) * row_bytes;
        }
    }
    if (bytes.size() != expected_bytes) {
        return fail(ErrorCode::Format, "gemma4 gpu: rolling state size {} != expected {}",
                    bytes.size(), expected_bytes);
    }

    for (int i = 0; i < config_.num_layers; ++i) {
        if (config_.is_full(i)) {
            continue;
        }
        KvLayer& kv = kv_[static_cast<std::size_t>(i)];
        const auto row_bytes =
            static_cast<std::size_t>(config_.kv_heads_of(i) * config_.head_dim_of(i)) *
            sizeof(std::uint16_t);
        const std::size_t layer_stride = static_cast<std::size_t>(win_rows) * row_bytes;
        if (count > 0) {
            const auto first_slot = static_cast<std::size_t>(first % kv.ring);
            const auto cnt_u = static_cast<std::size_t>(count);
            const std::size_t seg1 = std::min<std::size_t>(cnt_u, kv.ring - first_slot);
            const std::size_t seg2 = cnt_u - seg1;
            auto* k_base = static_cast<std::byte*>(kv.k->contents());
            auto* v_base = static_cast<std::byte*>(kv.v->contents());
            std::memcpy(k_base + first_slot * row_bytes, src, seg1 * row_bytes);
            if (seg2 > 0) {
                std::memcpy(k_base, src + seg1 * row_bytes, seg2 * row_bytes);
            }
            const std::byte* v_src = src + layer_stride;
            std::memcpy(v_base + first_slot * row_bytes, v_src, seg1 * row_bytes);
            if (seg2 > 0) {
                std::memcpy(v_base, v_src + seg1 * row_bytes, seg2 * row_bytes);
            }
        }
        src += 2 * layer_stride;
    }
    position_ = position;
    return {};
}

std::uint64_t GpuRunner::entry_bytes(std::int64_t from, std::int64_t to) const {
    if (from < 0 || to < from || to > max_context_) {
        return 0;
    }
    std::uint64_t per_pos = 0;
    for (int i = 0; i < config_.num_layers; ++i) {
        if (config_.is_full(i)) {
            const std::uint64_t row_bytes =
                static_cast<std::uint64_t>(config_.kv_heads_of(i) * config_.head_dim_of(i)) *
                sizeof(std::uint16_t);
            per_pos += 2 * row_bytes;
        }
    }
    return static_cast<std::uint64_t>(to - from) * per_pos;
}

Status GpuRunner::save_entries(std::int64_t from, std::int64_t to, std::span<std::byte> dst) const {
    if (from < 0 || to < from || to > max_context_) {
        return fail(ErrorCode::InvalidArgument, "gemma4 gpu: invalid entry range [{}, {})", from,
                    to);
    }
    const std::uint64_t need = entry_bytes(from, to);
    if (dst.size() != need) {
        return fail(ErrorCode::InvalidArgument, "gemma4 gpu: save_entries buffer {} != {}",
                    dst.size(), need);
    }
    std::byte* out = dst.data();
    const auto count = static_cast<std::size_t>(to - from);
    for (int i = 0; i < config_.num_layers; ++i) {
        if (!config_.is_full(i)) {
            continue;
        }
        const KvLayer& kv = kv_[static_cast<std::size_t>(i)];
        const auto row_bytes =
            static_cast<std::size_t>(config_.kv_heads_of(i) * config_.head_dim_of(i)) *
            sizeof(std::uint16_t);
        const std::size_t offset = static_cast<std::size_t>(from) * row_bytes;
        const std::size_t bytes = count * row_bytes;
        std::memcpy(out, static_cast<const std::byte*>(kv.k->contents()) + offset, bytes);
        out += bytes;
        std::memcpy(out, static_cast<const std::byte*>(kv.v->contents()) + offset, bytes);
        out += bytes;
    }
    return {};
}

Status GpuRunner::restore_entries(std::int64_t from, std::int64_t to,
                                  std::span<const std::byte> src) {
    if (from < 0 || to < from || to > max_context_) {
        return fail(ErrorCode::InvalidArgument, "gemma4 gpu: invalid entry range [{}, {})", from,
                    to);
    }
    const std::uint64_t need = entry_bytes(from, to);
    if (src.size() != need) {
        return fail(ErrorCode::InvalidArgument, "gemma4 gpu: restore_entries buffer {} != {}",
                    src.size(), need);
    }
    const std::byte* in = src.data();
    const auto count = static_cast<std::size_t>(to - from);
    for (int i = 0; i < config_.num_layers; ++i) {
        if (!config_.is_full(i)) {
            continue;
        }
        KvLayer& kv = kv_[static_cast<std::size_t>(i)];
        const auto row_bytes =
            static_cast<std::size_t>(config_.kv_heads_of(i) * config_.head_dim_of(i)) *
            sizeof(std::uint16_t);
        const std::size_t offset = static_cast<std::size_t>(from) * row_bytes;
        const std::size_t bytes = count * row_bytes;
        std::memcpy(static_cast<std::byte*>(kv.k->contents()) + offset, in, bytes);
        in += bytes;
        std::memcpy(static_cast<std::byte*>(kv.v->contents()) + offset, in, bytes);
        in += bytes;
    }
    return {};
}

generate::ModelState GpuRunner::model_state() {
    return {
        .read = [this](std::span<const std::int32_t> tokens) { return step(tokens); },
        .position = [this] { return position(); },
        .save_rolling = [this] { return save_rolling(); },
        .restore_rolling = [this](std::span<const std::byte> bytes,
                                  std::int64_t pos) { return restore_rolling(bytes, pos); },
        .entry_bytes = [this](std::int64_t from, std::int64_t to) { return entry_bytes(from, to); },
        .save_entries = [this](std::int64_t from, std::int64_t to,
                               std::span<std::byte> dst) { return save_entries(from, to, dst); },
        .restore_entries =
            [this](std::int64_t from, std::int64_t to, std::span<const std::byte> src) {
                return restore_entries(from, to, src);
            },
    };
}

void GpuRunner::encode_linear(MTL4::ComputeCommandEncoder* enc, MTL::GPUAddress w,
                              MTL::GPUAddress x, MTL::GPUAddress y, std::uint32_t rows,
                              std::uint32_t cols, std::uint32_t tokens) {
    if (tokens == 1) {
        const Gemma4MatvecParams pm{rows, cols, tokens, 0};
        metal::dispatch(enc, arg_table_.get(), p_.matvec_bf16, {w, x, y, *params_->push(pm)},
                        ceil_div(rows, kRowsPerGroup), kThreads);
    } else if (tokens >= 8) {
        const Gemma4MatmulParams pm{rows, cols, tokens, cols, rows, 0};
        const MTL::Size grid(ceil_div(rows, MACINFER_GEMMA4_MATMUL_TILE_OUTPUTS),
                             ceil_div(tokens, MACINFER_GEMMA4_MATMUL_TILE_TOKENS), 1);
        metal::dispatch(enc, arg_table_.get(), p_.matmul2d_bf16_f32, {x, w, y, *params_->push(pm)},
                        grid, MACINFER_GEMMA4_MATMUL_THREADS);
    } else {
        const Gemma4MatvecParams pm{rows, cols, tokens, 0};
        const MTL::Size grid(ceil_div(rows, kRowsPerGroup), ceil_div(tokens, 4), 1);
        metal::dispatch(enc, arg_table_.get(), p_.matmul_bf16, {w, x, y, *params_->push(pm)}, grid,
                        kThreads);
    }
}

bool GpuRunner::can_split_attention(int layer, std::uint32_t start_pos) const {
    if (!split_attention_) {
        return false;
    }
    const auto head_dim = static_cast<std::uint32_t>(config_.head_dim_of(layer));
    const auto heads = static_cast<std::uint32_t>(config_.num_heads);
    const auto kv_heads = static_cast<std::uint32_t>(config_.kv_heads_of(layer));
    if (head_dim == 0 || head_dim % 128 != 0 || head_dim > MACINFER_GEMMA4_MAX_HEAD_DIM ||
        kv_heads == 0 || heads % kv_heads != 0) {
        return false;
    }
    const std::uint32_t group = heads / kv_heads;
    if (group == 0 || 8 % group != 0) {
        return false;
    }
    const std::uint32_t window =
        config_.is_full(layer) ? 0u : static_cast<std::uint32_t>(config_.sliding_window);
    const std::uint32_t first =
        (window > 0 && start_pos + 1 > window) ? (start_pos + 1 - window) : 0u;
    const std::uint32_t count = start_pos + 1 - first;
    return count >= kSplitMinCount;
}

void GpuRunner::encode_layer_attn_router(MTL4::ComputeCommandEncoder* enc, int layer,
                                         std::uint32_t tokens, std::uint32_t start_pos) {
    const LayerGpuWeights& lw = layers_[static_cast<std::size_t>(layer)];
    const KvLayer& kv = kv_[static_cast<std::size_t>(layer)];
    const auto h = static_cast<std::uint32_t>(config_.hidden_size);
    const auto heads = static_cast<std::uint32_t>(config_.num_heads);
    const auto kv_heads = static_cast<std::uint32_t>(config_.kv_heads_of(layer));
    const auto head_dim = static_cast<std::uint32_t>(config_.head_dim_of(layer));
    const std::uint32_t q_dim = heads * head_dim;
    const std::uint32_t kv_dim = kv_heads * head_dim;
    const bool is_full = config_.is_full(layer);
    const bool k_eq_v = config_.k_eq_v_of(layer);
    const std::uint32_t total_h = tokens * h;

    // 1. input_layernorm -> Q, K, (V) projections.
    {
        const Gemma4NormParams pn{tokens, h, config_.rms_norm_eps, 1};
        metal::dispatch(enc, arg_table_.get(), p_.rms_norm,
                        {residual_buf_->gpuAddress(), lw.input_norm, work_buf_->gpuAddress(),
                         *params_->push(pn)},
                        tokens, kThreads);
        metal::barrier(enc);
    }
    encode_linear(enc, lw.wq, work_buf_->gpuAddress(), q_buf_->gpuAddress(), q_dim, h, tokens);
    encode_linear(enc, lw.wk, work_buf_->gpuAddress(), k_buf_->gpuAddress(), kv_dim, h, tokens);
    if (!k_eq_v) {
        encode_linear(enc, lw.wv, work_buf_->gpuAddress(), v_buf_->gpuAddress(), kv_dim, h, tokens);
    }
    metal::barrier(enc);

    // 2. Q/K/V norms. When k_eq_v is true, v_norm reads raw k_buf_ directly into v_buf_ before
    //    k_norm overwrites k_buf_ in place.
    {
        const Gemma4NormParams pq{tokens * heads, head_dim, config_.rms_norm_eps, 1};
        metal::dispatch(enc, arg_table_.get(), p_.rms_norm,
                        {q_buf_->gpuAddress(), lw.q_norm, q_buf_->gpuAddress(), *params_->push(pq)},
                        tokens * heads, kThreads);
        const Gemma4NormParams pv{tokens * kv_heads, head_dim, config_.rms_norm_eps, 0};
        const MTL::GPUAddress v_src = k_eq_v ? k_buf_->gpuAddress() : v_buf_->gpuAddress();
        metal::dispatch(enc, arg_table_.get(), p_.rms_norm,
                        {v_src, lw.k_norm, v_buf_->gpuAddress(), *params_->push(pv)},
                        tokens * kv_heads, kThreads);
        if (k_eq_v) {
            // Wait for v_norm to finish reading raw k_buf_ before k_norm overwrites k_buf_.
            metal::barrier(enc);
        }
        const Gemma4NormParams pk{tokens * kv_heads, head_dim, config_.rms_norm_eps, 1};
        metal::dispatch(enc, arg_table_.get(), p_.rms_norm,
                        {k_buf_->gpuAddress(), lw.k_norm, k_buf_->gpuAddress(), *params_->push(pk)},
                        tokens * kv_heads, kThreads);
        metal::barrier(enc);
    }

    // 3. RoPE on Q and K.
    {
        const MTL::GPUAddress freq_addr =
            is_full ? full_inv_freq_->gpuAddress() : sliding_inv_freq_->gpuAddress();
        const std::uint32_t rotated = is_full ? full_rotated_ : sliding_rotated_;
        if (rotated > 0) {
            const Gemma4RopeParams rq{tokens, heads, head_dim, rotated, start_pos, 0};
            const Gemma4RopeParams rk{tokens, kv_heads, head_dim, rotated, start_pos, 0};
            enc->setComputePipelineState(p_.rope);
            arg_table_->setAddress(q_buf_->gpuAddress(), 0);
            arg_table_->setAddress(freq_addr, 1);
            arg_table_->setAddress(*params_->push(rq), 2);
            enc->setArgumentTable(arg_table_.get());
            enc->dispatchThreads(MTL::Size(rotated, heads, tokens),
                                 MTL::Size(std::min<std::size_t>(rotated, 64), 1, 1));

            arg_table_->setAddress(k_buf_->gpuAddress(), 0);
            arg_table_->setAddress(freq_addr, 1);
            arg_table_->setAddress(*params_->push(rk), 2);
            enc->setArgumentTable(arg_table_.get());
            enc->dispatchThreads(MTL::Size(rotated, kv_heads, tokens),
                                 MTL::Size(std::min<std::size_t>(rotated, 64), 1, 1));
            metal::barrier(enc);
        }
    }

    // 4. Store K/V into bfloat16 cache, run attention, project through wo, post_attn_norm, add.
    {
        const Gemma4KvStoreParams pk{tokens, kv_dim, start_pos, kv.ring};
        enc->setComputePipelineState(p_.kv_store);
        arg_table_->setAddress(k_buf_->gpuAddress(), 0);
        arg_table_->setAddress(v_buf_->gpuAddress(), 1);
        arg_table_->setAddress(kv.k->gpuAddress(), 2);
        arg_table_->setAddress(kv.v->gpuAddress(), 3);
        arg_table_->setAddress(*params_->push(pk), 4);
        enc->setArgumentTable(arg_table_.get());
        enc->dispatchThreads(MTL::Size(kv_dim, tokens, 1),
                             MTL::Size(std::min<std::size_t>(kv_dim, 256), 1, 1));
        metal::barrier(enc);
    }
    if (tokens == 1 && can_split_attention(layer, start_pos)) {
        const std::uint32_t window =
            is_full ? 0u : static_cast<std::uint32_t>(config_.sliding_window);
        const std::uint32_t first =
            (window > 0 && start_pos + 1 > window) ? (start_pos + 1 - window) : 0u;
        const std::uint32_t count = start_pos + 1 - first;
        // Aim for ~32 threadgroups total (4 chunks x 8 KV heads on sliding, 16 chunks x 2 on
        // global).
        const std::uint32_t max_chunks = static_cast<std::uint32_t>(
            std::clamp<std::size_t>(ceil_div(32, kv_heads), 1, MACINFER_GEMMA4_SPLIT_MAX_CHUNKS));
        const std::uint32_t chunks =
            static_cast<std::uint32_t>(std::min<std::size_t>(max_chunks, ceil_div(count, 64)));
        const std::uint32_t chunk_size = static_cast<std::uint32_t>(ceil_div(count, chunks));
        const Gemma4SplitAttentionParams ps{heads,  kv_heads, head_dim, start_pos,
                                            window, kv.ring,  chunks,   chunk_size};
        const auto ps_addr = *params_->push(ps);
        metal::dispatch(enc, arg_table_.get(), p_.attention_split,
                        {q_buf_->gpuAddress(), kv.k->gpuAddress(), kv.v->gpuAddress(),
                         attn_partials_buf_->gpuAddress(), ps_addr},
                        MTL::Size(kv_heads, chunks, 1), kThreads);
        metal::barrier(enc);
        metal::dispatch(enc, arg_table_.get(), p_.attention_merge,
                        {attn_partials_buf_->gpuAddress(), attn_ctx_buf_->gpuAddress(), ps_addr},
                        heads, kThreads);
        metal::barrier(enc);
    } else {
        const Gemma4AttentionParams pa{
            tokens,   heads,     kv_heads,
            head_dim, start_pos, is_full ? 0u : static_cast<std::uint32_t>(config_.sliding_window),
            kv.ring,  0};
        metal::dispatch(enc, arg_table_.get(), p_.attention,
                        {q_buf_->gpuAddress(), kv.k->gpuAddress(), kv.v->gpuAddress(),
                         attn_ctx_buf_->gpuAddress(), *params_->push(pa)},
                        MTL::Size(heads, tokens, 1), kThreads);
        metal::barrier(enc);
    }
    encode_linear(enc, lw.wo, attn_ctx_buf_->gpuAddress(), attn_out_buf_->gpuAddress(), h, q_dim,
                  tokens);
    metal::barrier(enc);
    {
        const Gemma4NormParams pn{tokens, h, config_.rms_norm_eps, 1};
        metal::dispatch(enc, arg_table_.get(), p_.rms_norm,
                        {attn_out_buf_->gpuAddress(), lw.post_attn_norm,
                         attn_out_buf_->gpuAddress(), *params_->push(pn)},
                        tokens, kThreads);
        metal::barrier(enc);
        const Gemma4CountParams pc{total_h, 1.0f, 0, 0};
        metal::dispatch(
            enc, arg_table_.get(), p_.add_inplace,
            {residual_buf_->gpuAddress(), attn_out_buf_->gpuAddress(), *params_->push(pc)},
            ceil_div(total_h, kThreads), kThreads);
        metal::barrier(enc);
    }

    // 5. Norm inputs for dense MLP and MoE, plus Router (all read updated residual).
    const bool run_guess = tokens == 1 && prefetcher_ != nullptr && layer + 1 < config_.num_layers;
    {
        const Gemma4NormParams pn{tokens, h, config_.rms_norm_eps, 1};
        metal::dispatch(enc, arg_table_.get(), p_.rms_norm,
                        {residual_buf_->gpuAddress(), lw.pre_ff_norm, work_buf_->gpuAddress(),
                         *params_->push(pn)},
                        tokens, kThreads);
        const Gemma4NormParams pn2{tokens, h, config_.rms_norm_eps, 1};
        metal::dispatch(enc, arg_table_.get(), p_.rms_norm,
                        {residual_buf_->gpuAddress(), lw.pre_ff_norm_2, moe_in_buf_->gpuAddress(),
                         *params_->push(pn2)},
                        tokens, kThreads);
        const Gemma4RouterPrepParams pr{tokens, h, config_.rms_norm_eps,
                                        1.0f / std::sqrt(static_cast<float>(h))};
        metal::dispatch(enc, arg_table_.get(), p_.router_prep,
                        {residual_buf_->gpuAddress(), lw.router_scale, attn_out_buf_->gpuAddress(),
                         *params_->push(pr)},
                        tokens, kThreads);
        if (run_guess) {
            const LayerGpuWeights& next_lw = layers_[static_cast<std::size_t>(layer + 1)];
            metal::dispatch(enc, arg_table_.get(), p_.router_prep,
                            {residual_buf_->gpuAddress(), next_lw.router_scale,
                             guess_work_buf_->gpuAddress(), *params_->push(pr)},
                            1, kThreads);
        }
        metal::barrier(enc);
    }
    encode_linear(enc, lw.router_proj, attn_out_buf_->gpuAddress(),
                  router_logits_buf_->gpuAddress(), static_cast<std::uint32_t>(config_.num_experts),
                  h, tokens);
    if (run_guess) {
        const LayerGpuWeights& next_lw = layers_[static_cast<std::size_t>(layer + 1)];
        encode_linear(enc, next_lw.router_proj, guess_work_buf_->gpuAddress(),
                      guess_logits_buf_->gpuAddress(),
                      static_cast<std::uint32_t>(config_.num_experts), h, 1);
    }
    metal::barrier(enc);
    {
        const Gemma4RouterTopKParams pt{tokens, static_cast<std::uint32_t>(config_.num_experts),
                                        static_cast<std::uint32_t>(config_.top_k_experts), 0};
        metal::dispatch(enc, arg_table_.get(), p_.router_topk,
                        {router_logits_buf_->gpuAddress(), lw.per_expert_scale,
                         router_idx_buf_->gpuAddress(), router_weights_buf_->gpuAddress(),
                         *params_->push(pt)},
                        tokens, 32);
    }
}

void GpuRunner::encode_layer_dense_mlp(MTL4::ComputeCommandEncoder* enc, int layer,
                                       std::uint32_t tokens) {
    const LayerGpuWeights& lw = layers_[static_cast<std::size_t>(layer)];
    const auto h = static_cast<std::uint32_t>(config_.hidden_size);
    const auto inter = static_cast<std::uint32_t>(config_.intermediate_size);
    encode_linear(enc, lw.mlp_gate, work_buf_->gpuAddress(), mlp_gate_buf_->gpuAddress(), inter, h,
                  tokens);
    encode_linear(enc, lw.mlp_up, work_buf_->gpuAddress(), mlp_up_buf_->gpuAddress(), inter, h,
                  tokens);
    metal::barrier(enc);
    {
        const Gemma4CountParams pg{tokens * inter, 1.0f, 0, 0};
        metal::dispatch(enc, arg_table_.get(), p_.geglu_separate,
                        {mlp_gate_buf_->gpuAddress(), mlp_up_buf_->gpuAddress(),
                         mlp_gate_buf_->gpuAddress(), *params_->push(pg)},
                        ceil_div(tokens * inter, kThreads), kThreads);
        metal::barrier(enc);
    }
    encode_linear(enc, lw.mlp_down, mlp_gate_buf_->gpuAddress(), mlp_out_buf_->gpuAddress(), h,
                  inter, tokens);
    metal::barrier(enc);
    {
        const Gemma4NormParams p1{tokens, h, config_.rms_norm_eps, 1};
        metal::dispatch(enc, arg_table_.get(), p_.rms_norm,
                        {mlp_out_buf_->gpuAddress(), lw.post_ff_norm_1, mlp_out_buf_->gpuAddress(),
                         *params_->push(p1)},
                        tokens, kThreads);
    }
}

void GpuRunner::encode_layer_pre_moe(MTL4::ComputeCommandEncoder* enc, int layer,
                                     std::uint32_t tokens, std::uint32_t start_pos) {
    encode_layer_attn_router(enc, layer, tokens, start_pos);
    encode_layer_dense_mlp(enc, layer, tokens);
}

void GpuRunner::encode_layer_post_moe(MTL4::ComputeCommandEncoder* enc, int layer,
                                      std::uint32_t tokens) {
    const LayerGpuWeights& lw = layers_[static_cast<std::size_t>(layer)];
    const auto h = static_cast<std::uint32_t>(config_.hidden_size);
    const std::uint32_t total_h = tokens * h;
    {
        const Gemma4NormParams p2{tokens, h, config_.rms_norm_eps, 1};
        metal::dispatch(enc, arg_table_.get(), p_.rms_norm,
                        {moe_out_buf_->gpuAddress(), lw.post_ff_norm_2, moe_out_buf_->gpuAddress(),
                         *params_->push(p2)},
                        tokens, kThreads);
        metal::barrier(enc);
    }
    {
        const Gemma4CountParams pc{total_h, 1.0f, 0, 0};
        metal::dispatch(
            enc, arg_table_.get(), p_.add_inplace,
            {mlp_out_buf_->gpuAddress(), moe_out_buf_->gpuAddress(), *params_->push(pc)},
            ceil_div(total_h, kThreads), kThreads);
        metal::barrier(enc);
    }
    {
        const Gemma4NormParams pf{tokens, h, config_.rms_norm_eps, 1};
        metal::dispatch(enc, arg_table_.get(), p_.rms_norm,
                        {mlp_out_buf_->gpuAddress(), lw.post_ff_norm, mlp_out_buf_->gpuAddress(),
                         *params_->push(pf)},
                        tokens, kThreads);
        metal::barrier(enc);
    }
    {
        const Gemma4CountParams ps{total_h, lw.layer_scalar, 0, 0};
        metal::dispatch(enc, arg_table_.get(), p_.add_scale,
                        {residual_buf_->gpuAddress(), mlp_out_buf_->gpuAddress(),
                         residual_buf_->gpuAddress(), *params_->push(ps)},
                        ceil_div(total_h, kThreads), kThreads);
        metal::barrier(enc);
    }
}

void GpuRunner::encode_final_head(MTL4::ComputeCommandEncoder* enc, std::uint32_t tokens) {
    const auto h = static_cast<std::uint32_t>(config_.hidden_size);
    const auto vocab = static_cast<std::uint32_t>(config_.vocab_size);
    // Only the last token's logits are returned by step().
    const MTL::GPUAddress last_row =
        residual_buf_->gpuAddress() + static_cast<std::uint64_t>(tokens - 1) * h * sizeof(float);
    {
        const Gemma4NormParams pn{1, h, config_.rms_norm_eps, 1};
        metal::dispatch(enc, arg_table_.get(), p_.rms_norm,
                        {last_row, final_norm_addr_, work_buf_->gpuAddress(), *params_->push(pn)},
                        1, kThreads);
        metal::barrier(enc);
    }
    encode_linear(enc, head_addr_, work_buf_->gpuAddress(), logits_buf_->gpuAddress(), vocab, h, 1);
    if (config_.final_logit_softcap > 0.0f) {
        metal::barrier(enc);
        const Gemma4CountParams ps{vocab, config_.final_logit_softcap, 0, 0};
        metal::dispatch(enc, arg_table_.get(), p_.softcap,
                        {logits_buf_->gpuAddress(), *params_->push(ps)}, ceil_div(vocab, kThreads),
                        kThreads);
    }
}

Status GpuRunner::warm_up() {
    auto list = queue_->begin("g4_warm_up");
    if (!list) {
        return forward_error(list);
    }
    auto* enc = list->compute();
    enc->setComputePipelineState(p_.noop);
    enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
    const std::uint64_t val = queue_->submit(*list);
    if (!queue_->wait(val, std::chrono::seconds(120))) {
        return fail(ErrorCode::Timeout, "gemma4 gpu: warm-up did not finish in 120 s");
    }
    (void)queue_->drain_timings_through(val);
    return {};
}

void GpuRunner::observe_memory(double token_seconds, double launch_seconds) {
    if (!shrink_cache_ || !cache_watch_.active()) {
        return;
    }
    cache_watch_.observe(token_seconds, launch_seconds, position_, false,
                         [this]() -> std::optional<experts::CacheWatch::Freed> {
                             auto freed =
                                 store_->shrink(queue_->completed_value(), min_cache_slots_);
                             if (!freed) {
                                 return std::nullopt;
                             }
                             return experts::CacheWatch::Freed{
                                 .bytes = *freed,
                                 .cache_bytes = store_->pool().live_bytes(),
                             };
                         });
}

void GpuRunner::ping_gpu() {
    if (!awake_queue_ || p_.noop == nullptr) {
        return;
    }
    auto list = awake_queue_->begin("g4_keep_awake");
    if (!list) {
        return;
    }
    auto* enc = list->compute();
    enc->setComputePipelineState(p_.noop);
    enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
    awake_queue_->submit(*list);
}

Result<std::uint64_t> GpuRunner::encode_decode_segment(int index, std::uint32_t start_pos,
                                                       std::uint64_t gate) {
    const auto h = static_cast<std::uint32_t>(config_.hidden_size);
    const auto inter = static_cast<std::uint32_t>(config_.moe_intermediate_size);
    const auto top_k = static_cast<std::uint32_t>(config_.top_k_experts);

    auto list = queue_->begin("g4_decode", index);
    if (!list) {
        return forward_error(list);
    }
    auto* enc = list->compute();
    if (index == 0) {
        const Gemma4EmbedParams pe{1, h, std::sqrt(static_cast<float>(h)), 0};
        enc->setComputePipelineState(p_.embed);
        arg_table_->setAddress(embed_addr_, 0);
        arg_table_->setAddress(token_ids_buf_->gpuAddress(), 1);
        arg_table_->setAddress(residual_buf_->gpuAddress(), 2);
        arg_table_->setAddress(*params_->push(pe), 3);
        enc->setArgumentTable(arg_table_.get());
        enc->dispatchThreads(MTL::Size(h, 1, 1), MTL::Size(std::min<std::size_t>(h, 256), 1, 1));
        metal::barrier(enc);
        encode_layer_pre_moe(enc, 0, 1, start_pos);
    } else {
        const int layer = index - 1;
        const auto gu_groups = static_cast<std::uint32_t>(ceil_div(inter, kRowsPerGroup));
        const auto dn_groups = static_cast<std::uint32_t>(ceil_div(h, kRowsPerGroup));
        const Gemma4ExpertDecodeParams pe_gu{h, inter, top_k, gu_groups};
        const Gemma4ExpertDecodeParams pe_dn{h, inter, top_k, dn_groups};
        metal::dispatch(enc, arg_table_.get(), p_.experts_gate_up_geglu,
                        {moe_in_buf_->gpuAddress(), expert_slots_buf_->gpuAddress(),
                         expert_act_buf_->gpuAddress(), *params_->push(pe_gu)},
                        static_cast<std::size_t>(top_k) * gu_groups, kThreads);
        metal::barrier(enc);
        metal::dispatch(enc, arg_table_.get(), p_.experts_down_ranked,
                        {expert_act_buf_->gpuAddress(), expert_slots_buf_->gpuAddress(),
                         expert_out_buf_->gpuAddress(), *params_->push(pe_dn)},
                        static_cast<std::size_t>(top_k) * dn_groups, kThreads);
        metal::barrier(enc);
        metal::dispatch(enc, arg_table_.get(), p_.experts_reduce,
                        {expert_out_buf_->gpuAddress(), router_weights_buf_->gpuAddress(),
                         moe_out_buf_->gpuAddress(), *params_->push(pe_dn)},
                        ceil_div(h, kThreads), kThreads);
        metal::barrier(enc);

        encode_layer_post_moe(enc, layer, 1);

        if (index < config_.num_layers) {
            encode_layer_pre_moe(enc, index, 1, start_pos);
        } else {
            encode_final_head(enc, 1);
        }
    }

    if (gate == 0) {
        const std::uint64_t val = queue_->submit(*list);
        allowed_.emplace_back(val, metal::host_time_seconds());
        return val;
    }
    return queue_->submit_gated(*list, gate_.get(), gate);
}

Result<std::span<const float>> GpuRunner::run_decode_token(std::int32_t token_id) {
    const auto top_k = static_cast<std::uint32_t>(config_.top_k_experts);
    const auto start_pos = static_cast<std::uint32_t>(position_);
    static constexpr auto kSpin = std::chrono::microseconds(250);
    const auto token_start = std::chrono::steady_clock::now();

    static_cast<std::int32_t*>(token_ids_buf_->contents())[0] = token_id;
    // Reset the parameter arena once per token so pre-encoded command buffers never overwrite
    // parameters still read by the running command buffer.
    params_->reset();
    queue_->drain_timings();
    allowed_.clear();

    const bool ahead = encode_ahead_;
    const bool keep_awake = ahead && awake_queue_ != nullptr;
    auto first = encode_decode_segment(0, start_pos, 0);
    if (!first) {
        return forward_error(first);
    }
    std::uint64_t current = *first;
    std::vector<int> chosen(top_k);

    for (int r = 0; r <= config_.num_layers; ++r) {
        const bool last = (r == config_.num_layers);
        std::uint64_t next = 0;
        std::uint64_t gate = 0;
        if (!last && ahead) {
            gate = ++gate_value_;
            auto submitted = encode_decode_segment(r + 1, start_pos, gate);
            if (!submitted) {
                (void)queue_->wait(current, std::chrono::seconds(60));
                return forward_error(submitted);
            }
            next = *submitted;
        }

        // Open the gate on every exit path and drain the gated buffer on errors so no command
        // buffer still reads the parameter arena on the next token.
        const auto open_gate = [&] {
            if (gate != 0) {
                gate_->setSignaledValue(gate);
                allowed_.emplace_back(next, metal::host_time_seconds());
                gate = 0;
            }
        };
        const auto fail_open = [&](std::unexpected<Error> error) -> Result<std::span<const float>> {
            const bool gated = gate != 0;
            open_gate();
            if (gated) {
                (void)queue_->wait(next, std::chrono::seconds(60));
            }
            return error;
        };

        if (!queue_->wait_polling(current, kSpin, std::chrono::seconds(60))) {
            return fail_open(fail(ErrorCode::Timeout, "gemma4 gpu: timeout on segment {}", r));
        }
        if (last) {
            break;
        }

        const auto* idx_ptr = static_cast<const std::int32_t*>(router_idx_buf_->contents());
        const auto* w_ptr = static_cast<const float*>(router_weights_buf_->contents());
        for (std::uint32_t k = 0; k < top_k; ++k) {
            const std::int32_t id = idx_ptr[k];
            if (id < 0 || id >= config_.num_experts) {
                return fail_open(
                    fail(ErrorCode::Format,
                         "gemma4 gpu: router produced out-of-range expert {} on layer {}", id, r));
            }
            chosen[k] = id;
        }

        const std::uint64_t use_until = ahead ? next : (queue_->last_submitted_value() + 1);
        const std::uint64_t completed = queue_->completed_value();
        auto acq = store_->begin_acquire(r, chosen, use_until, completed);
        if (!acq) {
            return fail_open(forward_error(acq));
        }

        if (prefetcher_) {
            if (r > 0) {
                prefetcher_->on_real_choice(r, chosen);
            }
            if (r + 1 < config_.num_layers) {
                const auto* guess_ptr = static_cast<const float*>(guess_logits_buf_->contents());
                prefetcher_->on_early_scores(
                    r + 1, {guess_ptr, static_cast<std::size_t>(config_.num_experts)}, completed);
            }
        }

        if (ahead) {
            while (!acq->done()) {
                if (keep_awake) {
                    ping_gpu();
                }
                auto ready = store_->wait_any(*acq);
                if (!ready) {
                    return fail_open(forward_error(ready));
                }
            }
            auto* slot_table = static_cast<Gemma4ExpertSlot*>(expert_slots_buf_->contents());
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::uint64_t base = store_->pool().gpu_address(acq->slots[k]);
                slot_table[k] = {
                    .gate_up_addr = base + part_offset_gate_up_,
                    .down_addr = base + part_offset_down_,
                    .weight = w_ptr[k],
                    .rank = k,
                };
            }
            open_gate();
        } else {
            auto* slot_table = static_cast<Gemma4ExpertSlot*>(expert_slots_buf_->contents());
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::uint64_t base = store_->pool().gpu_address(acq->slots[k]);
                slot_table[k] = {
                    .gate_up_addr = base + part_offset_gate_up_,
                    .down_addr = base + part_offset_down_,
                    .weight = w_ptr[k],
                    .rank = k,
                };
            }
            if (acq->done()) {
                auto submitted = encode_decode_segment(r + 1, start_pos, 0);
                if (!submitted) {
                    return forward_error(submitted);
                }
                next = *submitted;
            } else {
                const std::uint64_t miss_gate = ++gate_value_;
                auto submitted = encode_decode_segment(r + 1, start_pos, miss_gate);
                if (!submitted) {
                    while (!acq->done()) {
                        if (!store_->wait_any(*acq)) {
                            break;
                        }
                    }
                    return forward_error(submitted);
                }
                next = *submitted;
                Status read_err;
                while (!acq->done()) {
                    auto ready = store_->wait_any(*acq);
                    if (!ready) {
                        read_err = forward_error(ready);
                        break;
                    }
                }
                gate_->setSignaledValue(miss_gate);
                allowed_.emplace_back(next, metal::host_time_seconds());
                if (!read_err) {
                    (void)queue_->wait(next, std::chrono::seconds(60));
                    return forward_error(read_err);
                }
            }
        }
        current = next;
    }

    store_->end_token();
    position_ += 1;

    const auto timings = queue_->drain_timings_through(queue_->last_submitted_value());
    double token_launch = 0.0;
    for (const metal::GpuTiming& t : timings) {
        if (const auto it =
                std::ranges::find(allowed_, t.value, &std::pair<std::uint64_t, double>::first);
            it != allowed_.end() && t.gpu_start_s > it->second) {
            token_launch += t.gpu_start_s - it->second;
        }
    }
    if (awake_queue_) {
        (void)awake_queue_->drain_timings();
    }
    const double token_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - token_start).count();
    observe_memory(token_seconds, token_launch);

    const auto* logits = static_cast<const float*>(logits_buf_->contents());
    return std::span<const float>(logits, static_cast<std::size_t>(config_.vocab_size));
}

Result<std::span<const float>> GpuRunner::run_prompt_chunk(std::span<const std::int32_t> tokens) {
    const auto count = static_cast<std::uint32_t>(tokens.size());
    const auto h = static_cast<std::uint32_t>(config_.hidden_size);
    const auto inter = static_cast<std::uint32_t>(config_.moe_intermediate_size);
    const auto top_k = static_cast<std::uint32_t>(config_.top_k_experts);
    const auto num_experts = static_cast<std::size_t>(config_.num_experts);
    const auto start_pos = static_cast<std::uint32_t>(position_);

    std::memcpy(token_ids_buf_->contents(), tokens.data(), tokens.size() * sizeof(std::int32_t));
    params_->reset();

    struct Hit {
        std::int32_t token;
        float weight;
    };
    std::vector<std::vector<Hit>> by_expert(num_experts);
    std::vector<int> active;
    active.reserve(num_experts);
    const std::size_t live_slots = store_->pool().live_slots();
    const std::size_t batch_limit = std::clamp<std::size_t>(live_slots / 2, 1, 32);

    // Embed all tokens in the chunk and run layer 0 pre-MoE in one command buffer.
    params_->reset();
    {
        auto list = queue_->begin("g4_prompt_l0_pre", 0);
        if (!list) {
            return forward_error(list);
        }
        auto* enc = list->compute();
        const Gemma4EmbedParams pe{count, h, std::sqrt(static_cast<float>(h)), 0};
        enc->setComputePipelineState(p_.embed);
        arg_table_->setAddress(embed_addr_, 0);
        arg_table_->setAddress(token_ids_buf_->gpuAddress(), 1);
        arg_table_->setAddress(residual_buf_->gpuAddress(), 2);
        arg_table_->setAddress(*params_->push(pe), 3);
        enc->setArgumentTable(arg_table_.get());
        enc->dispatchThreads(MTL::Size(h, count, 1),
                             MTL::Size(std::min<std::size_t>(h, 256), 1, 1));
        metal::barrier(enc);
        encode_layer_pre_moe(enc, 0, count, start_pos);
        const Gemma4CountParams pz{count * h, 0.0f, 0, 0};
        metal::dispatch(enc, arg_table_.get(), p_.zero,
                        {moe_out_buf_->gpuAddress(), *params_->push(pz)},
                        ceil_div(count * h, kThreads), kThreads);
        const std::uint64_t val = queue_->submit(*list);
        if (!queue_->wait_polling(val, std::chrono::microseconds(250), std::chrono::seconds(60))) {
            return fail(ErrorCode::Timeout, "gemma4 gpu: timeout on prompt embed/layer 0 pre");
        }
    }

    for (int layer = 0; layer < config_.num_layers; ++layer) {
        // Group prompt tokens by expert index so each expert loads at most once per chunk.
        for (auto& vec : by_expert) {
            vec.clear();
        }
        active.clear();
        const auto* idx_ptr = static_cast<const std::int32_t*>(router_idx_buf_->contents());
        const auto* w_ptr = static_cast<const float*>(router_weights_buf_->contents());
        for (std::uint32_t t = 0; t < count; ++t) {
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::int32_t id = idx_ptr[t * top_k + k];
                if (id < 0 || id >= config_.num_experts) {
                    return fail(ErrorCode::Format,
                                "gemma4 gpu: prompt router produced out-of-range expert {} on "
                                "layer {}",
                                id, layer);
                }
                const auto e = static_cast<std::size_t>(id);
                if (by_expert[e].empty()) {
                    active.push_back(id);
                }
                by_expert[e].push_back({static_cast<std::int32_t>(t), w_ptr[t * top_k + k]});
            }
        }
        // Sort active experts by ascending prompt frequency (tie-breaking by expert ID) so hot
        // prompt experts stay resident at the end of the layer while keeping scatter_weighted_add
        // summation deterministic across cache sizes.
        std::ranges::sort(active, [&](int a, int b) {
            const std::size_t ca = by_expert[static_cast<std::size_t>(a)].size();
            const std::size_t cb = by_expert[static_cast<std::size_t>(b)].size();
            return ca != cb ? ca < cb : a < b;
        });

        // Process active experts in batches so SSD reads run in parallel and one command buffer
        // executes an entire batch while the next batch prefetches in the background.
        for (std::size_t b = 0; b < active.size(); b += batch_limit) {
            const std::size_t b_end = std::min(b + batch_limit, active.size());
            const auto batch = std::span<const int>(active).subspan(b, b_end - b);
            const std::uint64_t next_timeline = queue_->last_submitted_value() + 1;
            auto acq = store_->begin_acquire(layer, batch, next_timeline, queue_->completed_value(),
                                             nullptr, /*cancel_guesses=*/false);
            if (!acq) {
                return forward_error(acq);
            }

            // Pack token indices and weights and encode the batch while SSD reads run.
            auto* tidx = static_cast<std::int32_t*>(exp_tok_idx_buf_->contents());
            auto* tw = static_cast<float*>(exp_tok_w_buf_->contents());
            std::size_t hit_offset = 0;

            params_->reset();
            auto list = queue_->begin("g4_prompt_exp_batch", layer);
            if (!list) {
                while (!acq->done()) {
                    if (!store_->wait_any(*acq)) {
                        break;
                    }
                }
                return forward_error(list);
            }
            auto* enc = list->compute();

            for (std::size_t bi = 0; bi < batch.size(); ++bi) {
                const auto e = static_cast<std::size_t>(batch[bi]);
                const auto& hits = by_expert[e];
                const auto n = static_cast<std::uint32_t>(hits.size());
                const std::uint64_t base = store_->pool().gpu_address(acq->slots[bi]);
                const MTL::GPUAddress gu_addr = base + part_offset_gate_up_;
                const MTL::GPUAddress dn_addr = base + part_offset_down_;
                const MTL::GPUAddress tidx_addr =
                    exp_tok_idx_buf_->gpuAddress() + hit_offset * sizeof(std::int32_t);
                const MTL::GPUAddress tw_addr =
                    exp_tok_w_buf_->gpuAddress() + hit_offset * sizeof(float);

                for (std::uint32_t i = 0; i < n; ++i) {
                    tidx[hit_offset + i] = hits[i].token;
                    tw[hit_offset + i] = hits[i].weight;
                }
                hit_offset += n;

                const Gemma4ScatterParams ps{n, h, 0, 0};
                const auto ps_addr = *params_->push(ps);
                enc->setComputePipelineState(p_.gather_rows);
                arg_table_->setAddress(moe_in_buf_->gpuAddress(), 0);
                arg_table_->setAddress(tidx_addr, 1);
                arg_table_->setAddress(exp_batch_x_buf_->gpuAddress(), 2);
                arg_table_->setAddress(ps_addr, 3);
                enc->setArgumentTable(arg_table_.get());
                enc->dispatchThreads(MTL::Size(h, n, 1),
                                     MTL::Size(std::min<std::size_t>(h, 256), 1, 1));
                metal::barrier(enc);

                encode_linear(enc, gu_addr, exp_batch_x_buf_->gpuAddress(),
                              exp_batch_gu_buf_->gpuAddress(), 2 * inter, h, n);
                metal::barrier(enc);

                const Gemma4ChunkedGeGluParams pg{n, inter, 0, 0};
                enc->setComputePipelineState(p_.geglu_chunked);
                arg_table_->setAddress(exp_batch_gu_buf_->gpuAddress(), 0);
                arg_table_->setAddress(exp_batch_act_buf_->gpuAddress(), 1);
                arg_table_->setAddress(*params_->push(pg), 2);
                enc->setArgumentTable(arg_table_.get());
                enc->dispatchThreads(MTL::Size(inter, n, 1),
                                     MTL::Size(std::min<std::size_t>(inter, 256), 1, 1));
                metal::barrier(enc);

                encode_linear(enc, dn_addr, exp_batch_act_buf_->gpuAddress(),
                              exp_batch_down_buf_->gpuAddress(), h, inter, n);
                metal::barrier(enc);

                enc->setComputePipelineState(p_.scatter_weighted_add);
                arg_table_->setAddress(exp_batch_down_buf_->gpuAddress(), 0);
                arg_table_->setAddress(tidx_addr, 1);
                arg_table_->setAddress(tw_addr, 2);
                arg_table_->setAddress(moe_out_buf_->gpuAddress(), 3);
                arg_table_->setAddress(ps_addr, 4);
                enc->setArgumentTable(arg_table_.get());
                enc->dispatchThreads(MTL::Size(h, n, 1),
                                     MTL::Size(std::min<std::size_t>(h, 256), 1, 1));
                metal::barrier(enc);
            }

            // Fuse layer post-MoE + next layer pre-MoE (or final head) onto the last batch.
            const bool last_batch = (b_end == active.size());
            if (last_batch) {
                encode_layer_post_moe(enc, layer, count);
                if (layer + 1 < config_.num_layers) {
                    encode_layer_pre_moe(enc, layer + 1, count, start_pos);
                    const Gemma4CountParams pz{count * h, 0.0f, 0, 0};
                    metal::dispatch(enc, arg_table_.get(), p_.zero,
                                    {moe_out_buf_->gpuAddress(), *params_->push(pz)},
                                    ceil_div(count * h, kThreads), kThreads);
                } else {
                    encode_final_head(enc, count);
                }
            }

            std::uint64_t val = 0;
            if (acq->done()) {
                val = queue_->submit(*list);
            } else {
                const std::uint64_t gate = ++gate_value_;
                val = queue_->submit_gated(*list, gate_.get(), gate);
                Status read_err;
                while (!acq->done()) {
                    auto ready = store_->wait_any(*acq);
                    if (!ready) {
                        read_err = forward_error(ready);
                        break;
                    }
                }
                gate_->setSignaledValue(gate);
                if (!read_err) {
                    (void)queue_->wait_polling(val, std::chrono::microseconds(250),
                                               std::chrono::seconds(60));
                    return forward_error(read_err);
                }
            }
            // Overlap SSD reads for the next batch with GPU execution of this batch.
            if (!last_batch) {
                const std::size_t next_end = std::min(b_end + batch_limit, active.size());
                const auto next_batch =
                    std::span<const int>(active).subspan(b_end, next_end - b_end);
                store_->prefetch(layer, next_batch, queue_->completed_value());
            }
            if (!queue_->wait_polling(val, std::chrono::microseconds(250),
                                      std::chrono::seconds(60))) {
                return fail(ErrorCode::Timeout, "gemma4 gpu: timeout on prompt batch layer {}",
                            layer);
            }
        }
    }

    store_->end_token();
    position_ += static_cast<std::int64_t>(count);
    const auto* logits = static_cast<const float*>(logits_buf_->contents());
    return std::span<const float>(logits, static_cast<std::size_t>(config_.vocab_size));
}

Result<std::span<const float>> GpuRunner::step(std::span<const std::int32_t> tokens) {
    if (tokens.empty()) {
        return fail(ErrorCode::InvalidArgument, "gemma4 gpu: empty token span");
    }
    if (position_ + static_cast<std::int64_t>(tokens.size()) > max_context_) {
        return fail(ErrorCode::InvalidArgument, "gemma4 gpu: sequence {} exceeds max_context {}",
                    position_ + static_cast<std::int64_t>(tokens.size()), max_context_);
    }
    for (const std::int32_t id : tokens) {
        if (id < 0 || id >= config_.vocab_size) {
            return fail(ErrorCode::InvalidArgument, "gemma4 gpu: token ID {} out of range", id);
        }
    }
    if (tokens.size() == 1) {
        return run_decode_token(tokens[0]);
    }
    std::span<const float> logits;
    std::size_t offset = 0;
    while (offset < tokens.size()) {
        const std::size_t take =
            std::min<std::size_t>(static_cast<std::size_t>(prefill_chunk_), tokens.size() - offset);
        const auto chunk = tokens.subspan(offset, take);
        auto res = take == 1 ? run_decode_token(chunk[0]) : run_prompt_chunk(chunk);
        if (!res) {
            return forward_error(res);
        }
        logits = *res;
        offset += take;
    }
    return logits;
}

} // namespace macinfer::gemma4
