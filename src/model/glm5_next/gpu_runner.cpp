// GLM-5.3-Flash decode on the GPU (model/glm5_next/gpu_runner.hpp; design doc: Expert streaming,
// Kernels).
#include "model/glm5_next/gpu_runner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/metallib_path.hpp"
#include "core/quant.hpp"
#include "core/safetensors.hpp"
#include "experts/token_groups.hpp"
#include "kernels/glm5_next_params.h"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/dispatch.hpp"
#include "metal/foundation.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"
#include "metal/timestamps.hpp"
#include "model/glm5_next/weights.hpp"
#include "model/tensor_store.hpp"

namespace macinfer::glm5_next {
namespace {

using namespace kernels;
using Address = MTL::GPUAddress;
using Encoder = MTL4::ComputeCommandEncoder;
using Table = MTL4::ArgumentTable;

constexpr std::size_t kThreads = MACINFER_GLM5_NEXT_THREADS;
constexpr std::size_t kRowsPerGroup = MACINFER_GLM5_NEXT_ROWS_PER_GROUP;
constexpr std::uint64_t kArenaChunk = std::uint64_t{1} << 30;
constexpr std::uint64_t kMargin = std::uint64_t{2} << 30;
constexpr std::size_t kWideRows = 1024;
constexpr std::size_t kFp8Block = 128;
constexpr int kDefaultPromptPassTokens = 128;
constexpr std::size_t kMinPassScratchRows = 512;
// glm5_next_router scores the expert groups in thread arrays of 64 (glm5_next_ops.h).
constexpr int kMaxRouterGroups = 64;
constexpr std::chrono::seconds kWaitTimeout{30};

std::uint32_t u32(std::size_t v) {
    return static_cast<std::uint32_t>(v);
}

std::uint32_t u32(int v) {
    return static_cast<std::uint32_t>(v);
}

std::size_t sz(int v) {
    return static_cast<std::size_t>(v);
}

std::size_t groups_of(std::size_t count, std::size_t size) {
    return (count + size - 1) / size;
}

struct GpuMatrix {
    Address address = 0;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

struct GpuFp8Matrix {
    Address codes = 0;
    Address scales = 0;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t scale_rows = 0;
    std::size_t scale_cols = 0;
};

// Shared Metal buffer paired with its cached GPU address to avoid repeated gpuAddress() calls.
struct GpuBuf {
    MTL::Buffer* buffer = nullptr;
    Address address = 0;

    GpuBuf() = default;
    GpuBuf(MTL::Buffer* b) : buffer(b), address(b != nullptr ? b->gpuAddress() : 0) {}

    operator MTL::Buffer*() const { return buffer; }
    MTL::Buffer* operator->() const { return buffer; }
    explicit operator bool() const { return buffer != nullptr; }
};

template <std::size_t N>
consteval std::uint8_t find_table_index(const std::array<std::string_view, N>& names,
                                        std::string_view name) {
    for (std::size_t i = 0; i < N; ++i) {
        if (names[i] == name) {
            return static_cast<std::uint8_t>(i);
        }
    }
    throw "unknown compile-time name";
}

// Model-constant kernels resolved to flat array indices at compile time.
constexpr std::array<std::string_view, 24> kKernelNames{{
    "glm5_next_clamped_swiglu_pass",
    "glm5_next_conv_step",
    "glm5_next_dsa_attention",
    "glm5_next_expert_down_pass",
    "glm5_next_expert_gate_up_pass",
    "glm5_next_expert_sum_pass",
    "glm5_next_experts_down",
    "glm5_next_experts_gate_up",
    "glm5_next_gather_rows_pass",
    "glm5_next_hc_head",
    "glm5_next_hc_mixes",
    "glm5_next_hc_post",
    "glm5_next_hc_pre",
    "glm5_next_indexer_compress",
    "glm5_next_indexer_scores",
    "glm5_next_indexer_store_open",
    "glm5_next_kda_step",
    "glm5_next_matmul_bf16_f32",
    "glm5_next_matmul_fp8_f32",
    "glm5_next_mla_absorb_q",
    "glm5_next_mla_expand_v",
    "glm5_next_router",
    "glm5_next_store_latent",
    "glm5_next_topk",
}};

struct KernelId {
    std::uint8_t index;
    consteval KernelId(const char* name) : index(find_table_index(kKernelNames, name)) {}
};

struct GpuHc {
    GpuMatrix fn;
    Address base = 0;
    Address scale = 0;
};

struct GpuLayer {
    GpuHc attn_hc;
    GpuHc ffn_hc;
    Address input_layernorm = 0;
    Address post_attention_layernorm = 0;

    // KDA
    GpuMatrix q_proj, k_proj, v_proj, o_proj, b_proj;
    GpuMatrix f_a_proj, f_b_proj, g_a_proj, g_b_proj;
    Address conv = 0, a_log = 0, dt_bias = 0, o_norm = 0;
    GpuBuf conv_state;
    GpuBuf kda_state;

    // DSA
    GpuFp8Matrix dsa_q_a, dsa_q_b, dsa_kv_a, dsa_o;
    GpuMatrix dsa_kv_b, idx_wq_b, idx_wk, idx_weights_proj, idx_compress_gate;
    Address q_a_layernorm = 0, kv_a_layernorm = 0;
    Address idx_k_norm_weight = 0, idx_k_norm_bias = 0, idx_compress_ape = 0;
    GpuBuf c_cache;
    GpuBuf open_k;
    GpuBuf open_gate;
    GpuBuf group_keys;
    GpuBuf scores;
    GpuBuf positions;

    // Dense MLP
    GpuFp8Matrix dense_gate, dense_up, dense_down;

    // MoE
    GpuMatrix router;
    Address router_bias = 0;
    GpuFp8Matrix shared_gate, shared_up, shared_down;
    int expert_layer_idx = -1;
};

struct EntryRange {
    std::size_t c_first = 0;
    std::size_t c_size = 0;
    std::size_t g_first = 0;
    std::size_t g_size = 0;
};

} // namespace

struct GpuRunner::Impl {
    Glm5NextConfig config;
    GpuRunnerOptions options;
    std::optional<metal::Device> device;
    std::optional<metal::PipelineCache> pipelines;
    std::vector<metal::FunctionConstant> model_constants;
    struct MatvecPipe {
        std::uint32_t cols = 0;
        bool wide = false;
        bool fp8 = false;
        MTL::ComputePipelineState* state = nullptr;
    };
    struct NormPipe {
        std::uint32_t size = 0;
        bool layer = false;
        MTL::ComputePipelineState* state = nullptr;
    };
    struct GateUpPipe {
        std::uint32_t cols = 0;
        MTL::ComputePipelineState* state = nullptr;
    };
    std::array<MTL::ComputePipelineState*, kKernelNames.size()> kernel_pipes{};
    std::vector<MatvecPipe> matvec_pipe_cache;
    std::vector<NormPipe> norm_pipe_cache;
    std::vector<GateUpPipe> gate_up_pipe_cache;
    std::optional<metal::CommandQueue> queue;
    std::optional<metal::ResidencySet> residency;
    std::optional<metal::ParamArena> params;
    NS::SharedPtr<Table> table;
    std::vector<NS::SharedPtr<MTL::Buffer>> buffers;
    std::vector<NS::SharedPtr<MTL::Buffer>> arena_chunks;
    std::uint64_t arena_used = 0;
    std::uint64_t fixed = 0;

    FileMaps maps;
    std::optional<SafetensorsFile> fixed_file;
    std::optional<RepackedExperts> repacked;
    std::vector<LayerWeightStore> layer_stores;
    std::optional<ModelWeightStore> model_store;

    std::vector<GpuLayer> layers;
    Address final_norm = 0;
    GpuMatrix lm_head;
    std::unique_ptr<experts::ExpertStore> store;
    std::array<std::uint64_t, kExpertParts.size()> expert_offsets{};
    std::optional<experts::CacheWatch> cache_watch;
    std::size_t min_cache_slots = 0;
    bool use_prefetch = false;
    std::size_t max_pass_tokens = 1;
    std::size_t pass_scratch_rows = 0;

    // Scratch buffers for one token.
    GpuBuf streams_a;
    GpuBuf streams_b;
    GpuBuf hc_mixes;
    GpuBuf hc_post_buf;
    GpuBuf hc_comb_buf;
    GpuBuf collapsed;
    GpuBuf normed;
    GpuBuf block_out;
    GpuBuf shared_y;
    std::array<GpuBuf, 7> scratch{};
    GpuBuf experts_picked;
    GpuBuf expert_weights;
    GpuBuf guessed_picked;
    GpuBuf guessed_weights;
    GpuBuf products_buf;
    GpuBuf logits;
    GpuBuf zeros;

    // Scratch buffers for batched prompt prefill (allocated when max_pass_tokens > 1).
    GpuBuf pass_streams_a;
    GpuBuf pass_streams_b;
    GpuBuf pass_normed;
    GpuBuf pass_shared_y;
    GpuBuf pass_block_out;
    GpuBuf pass_hc_post;
    GpuBuf pass_hc_comb;
    GpuBuf pass_ids;
    GpuBuf pass_weights;
    GpuBuf pass_erow;
    GpuBuf pass_rows;
    GpuBuf pass_products;
    GpuBuf pass_eh;
    GpuBuf pass_ed;
    GpuBuf pass_mlp_gate;
    GpuBuf pass_mlp_up;
    GpuBuf pass_router_logits;
    GpuBuf pass_ex;

    std::vector<int> picked;
    std::vector<int> guesses;
    std::vector<std::pair<std::uint64_t, double>> allowed_submits;
    std::int64_t position = 0;
    DecodeProfile profile;
    metal::QueueStats profile_start;

    static Address addr(const GpuBuf& b, std::size_t floats = 0) {
        return b.address + floats * sizeof(float);
    }
    static Address addr(MTL::Buffer* b, std::size_t floats = 0) {
        return b->gpuAddress() + floats * sizeof(float);
    }

    Result<MTL::Buffer*> new_buffer(std::size_t bytes, const char* label) {
        auto made = device->new_shared_buffer(std::max<std::size_t>(bytes, 16), label);
        if (!made) {
            return forward_error(made);
        }
        std::memset((*made)->contents(), 0, (*made)->length());
        residency->add(made->get());
        buffers.push_back(std::move(*made));
        fixed += buffers.back()->length();
        return buffers.back().get();
    }

    Result<Address> place(std::span<const std::uint8_t> bytes) {
        const std::uint64_t size = (bytes.size() + 255) / 256 * 256;
        if (arena_chunks.empty() || arena_used + size > arena_chunks.back()->length()) {
            const std::uint64_t chunk = std::max(kArenaChunk, size);
            auto made =
                device->new_shared_buffer(static_cast<std::size_t>(chunk), "glm5_next weights");
            if (!made) {
                return forward_error(made);
            }
            residency->add(made->get());
            arena_chunks.push_back(std::move(*made));
            arena_used = 0;
        }
        MTL::Buffer* chunk = arena_chunks.back().get();
        std::memcpy(static_cast<std::uint8_t*>(chunk->contents()) + arena_used, bytes.data(),
                    bytes.size());
        const Address address = chunk->gpuAddress() + arena_used;
        arena_used += size;
        fixed += size;
        return address;
    }

    Result<Address> place(std::span<const float> values) {
        return place(
            std::span(reinterpret_cast<const std::uint8_t*>(values.data()), values.size_bytes()));
    }

    Result<GpuMatrix> place(const Bf16Matrix& m) {
        auto address = place(m.bytes);
        if (!address) {
            return forward_error(address);
        }
        return GpuMatrix{.address = *address, .rows = m.rows, .cols = m.cols};
    }

    Result<GpuFp8Matrix> place(const Fp8Matrix& m) {
        auto codes = place(m.codes);
        if (!codes) {
            return forward_error(codes);
        }
        auto scales = place(m.scales);
        if (!scales) {
            return forward_error(scales);
        }
        return GpuFp8Matrix{.codes = *codes,
                            .scales = *scales,
                            .rows = m.rows,
                            .cols = m.cols,
                            .scale_rows = m.scale_rows,
                            .scale_cols = m.scale_cols};
    }

    Result<GpuHc> place(const HcWeights& hc) {
        auto fn = place(hc.fn);
        auto base = place(hc.base);
        auto scale = place(hc.scale);
        if (!fn || !base || !scale) {
            return fail(ErrorCode::OutOfMemory, "cannot place hyper-connection weights");
        }
        return GpuHc{.fn = *fn, .base = *base, .scale = *scale};
    }

    void init_function_constants() {
        using FC = metal::FunctionConstant;
        const Glm5NextConfig& c = config;
        model_constants = {
            FC::from_uint(MACINFER_GLM5_NEXT_FC_HIDDEN, u32(c.hidden_size)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_HC, u32(c.hc_mult)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_SINKHORN_ITERS, u32(c.hc_sinkhorn_iters)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_KDA_HEADS, u32(c.linear_num_heads)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_KDA_DIM, u32(c.linear_head_dim)),
            FC::from_bool(MACINFER_GLM5_NEXT_FC_KDA_HAS_LOWER_BOUND,
                          c.linear_lower_bound.has_value()),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_CONV_TAPS, u32(c.linear_conv_kernel)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_CONV_STATE_ROWS,
                          u32(std::max(1, c.linear_conv_kernel - 1))),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_ATTN_HEADS, u32(c.num_heads)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_QK_DIM, u32(c.qk_nope_head_dim)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_V_DIM, u32(c.v_head_dim)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_KV_LORA_RANK, u32(c.kv_lora_rank)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_INDEX_HEADS, u32(c.index_heads)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_INDEX_DIM, u32(c.index_head_dim)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_INDEX_KPOOL, u32(c.index_kpool)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_INDEX_PICK, u32(c.index_groups())),
            FC::from_bool(MACINFER_GLM5_NEXT_FC_INDEX_TAIL, c.index_kpool_always_select_tail),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_MOE_INTER, u32(c.moe_intermediate_size)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_EXPERTS_K, u32(c.experts_per_token)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_NUM_EXPERTS, u32(c.num_experts)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_N_GROUP, u32(c.n_group)),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_TOPK_GROUP, u32(c.topk_group)),
            FC::from_bool(MACINFER_GLM5_NEXT_FC_NORM_TOPK, c.norm_topk_prob),
            FC::from_uint(MACINFER_GLM5_NEXT_FC_FP8_BLOCK, u32(kFp8Block)),
        };
    }

    MTL::ComputePipelineState* pipeline(KernelId id) {
        if (MTL::ComputePipelineState* state = kernel_pipes[id.index]; state != nullptr) {
            return state;
        }
        auto found = pipelines->get(kKernelNames[id.index], model_constants);
        if (!found) {
            return nullptr;
        }
        kernel_pipes[id.index] = *found;
        return *found;
    }

    MTL::ComputePipelineState* pipeline(const char* name,
                                        std::span<const metal::FunctionConstant> constants) {
        auto found = pipelines->get(name, constants);
        return found ? *found : nullptr;
    }

    MTL::ComputePipelineState* matvec_pipeline(std::uint32_t cols, bool wide, bool fp8) {
        for (const MatvecPipe& entry : matvec_pipe_cache) {
            if (entry.cols == cols && entry.wide == wide && entry.fp8 == fp8) {
                return entry.state;
            }
        }
        MTL::ComputePipelineState* state = nullptr;
        if (fp8) {
            const std::array fc = {
                metal::FunctionConstant::from_uint(MACINFER_GLM5_NEXT_FC_MATVEC_COLS, cols),
                metal::FunctionConstant::from_uint(MACINFER_GLM5_NEXT_FC_FP8_BLOCK,
                                                   u32(kFp8Block))};
            state = pipeline(wide ? "glm5_next_matvec_fp8_wide" : "glm5_next_matvec_fp8", fc);
        } else {
            const std::array fc = {
                metal::FunctionConstant::from_uint(MACINFER_GLM5_NEXT_FC_MATVEC_COLS, cols)};
            state = pipeline(wide ? "glm5_next_matvec_bf16_wide" : "glm5_next_matvec_bf16", fc);
        }
        if (state != nullptr) {
            matvec_pipe_cache.push_back({.cols = cols, .wide = wide, .fp8 = fp8, .state = state});
        }
        return state;
    }

    MTL::ComputePipelineState* norm_pipeline(std::uint32_t size, bool layer) {
        for (const NormPipe& entry : norm_pipe_cache) {
            if (entry.size == size && entry.layer == layer) {
                return entry.state;
            }
        }
        const std::array fc = {
            metal::FunctionConstant::from_uint(MACINFER_GLM5_NEXT_FC_NORM_SIZE, size)};
        MTL::ComputePipelineState* state =
            pipeline(layer ? "glm5_next_layer_norm" : "glm5_next_rms_norm", fc);
        if (state != nullptr) {
            norm_pipe_cache.push_back({.size = size, .layer = layer, .state = state});
        }
        return state;
    }

    template <class T> Address param(const T& value) {
        auto address = params->push(value);
        return address ? *address : 0;
    }

    void step(Encoder* e, KernelId id, std::initializer_list<Address> args, std::size_t groups,
              std::size_t threads, bool barrier = true) {
        metal::dispatch(e, table.get(), pipeline(id), args, groups, threads);
        if (barrier) {
            metal::barrier(e);
        }
    }

    void step_2d(Encoder* e, KernelId id, std::initializer_list<Address> args, MTL::Size grid,
                 std::size_t threads, bool barrier = true) {
        metal::dispatch(e, table.get(), pipeline(id), args, grid, threads);
        if (barrier) {
            metal::barrier(e);
        }
    }

    void matmul_bf16(Encoder* e, const GpuMatrix& w, Address x, Address y, std::size_t tokens,
                     bool barrier = true) {
        const Glm5NextMatmulParams p{
            .rows = u32(w.rows),
            .cols = u32(w.cols),
            .tokens = u32(tokens),
            .x_stride = u32(w.cols),
            .y_stride = u32(w.rows),
            .pad = 0,
        };
        const MTL::Size grid =
            MTL::Size::Make(groups_of(w.rows, MACINFER_GLM5_NEXT_MATMUL_TILE_OUTPUTS),
                            groups_of(tokens, MACINFER_GLM5_NEXT_MATMUL_TILE_TOKENS), 1);
        step_2d(e, "glm5_next_matmul_bf16_f32", {x, w.address, y, param(p)}, grid,
                MACINFER_GLM5_NEXT_MATMUL_THREADS, barrier);
    }

    void matmul_fp8(Encoder* e, Address codes, Address scales, std::size_t rows, std::size_t cols,
                    std::size_t scale_cols, Address x, Address y, std::size_t tokens,
                    bool barrier = true) {
        const Glm5NextFp8MatmulParams p{
            .rows = u32(rows),
            .cols = u32(cols),
            .tokens = u32(tokens),
            .x_stride = u32(cols),
            .y_stride = u32(rows),
            .scale_cols = u32(scale_cols),
        };
        const MTL::Size grid =
            MTL::Size::Make(groups_of(rows, MACINFER_GLM5_NEXT_MATMUL_TILE_OUTPUTS),
                            groups_of(tokens, MACINFER_GLM5_NEXT_MATMUL_TILE_TOKENS), 1);
        step_2d(e, "glm5_next_matmul_fp8_f32", {x, codes, scales, y, param(p)}, grid,
                MACINFER_GLM5_NEXT_MATMUL_THREADS, barrier);
    }

    void matmul_fp8(Encoder* e, const GpuFp8Matrix& w, Address x, Address y, std::size_t tokens,
                    bool barrier = true) {
        matmul_fp8(e, w.codes, w.scales, w.rows, w.cols, w.scale_cols, x, y, tokens, barrier);
    }

    void elementwise(Encoder* e, KernelId id, std::initializer_list<Address> args,
                     std::size_t count, bool barrier = true) {
        step(e, id, args, groups_of(count, kThreads), kThreads, barrier);
    }

    void matvec(Encoder* e, const GpuMatrix& w, Address x, Address y, bool barrier = true) {
        const Glm5NextMatvecParams p{.rows = u32(w.rows), .cols = u32(w.cols)};
        const bool wide = w.rows < kWideRows;
        metal::dispatch(e, table.get(), matvec_pipeline(p.cols, wide, false),
                        {w.address, x, y, param(p)},
                        wide ? w.rows : groups_of(w.rows, kRowsPerGroup), kThreads);
        if (barrier) {
            metal::barrier(e);
        }
    }

    void matvec_fp8(Encoder* e, const GpuFp8Matrix& w, Address x, Address y, bool barrier = true) {
        const Glm5NextFp8MatvecParams p{
            .rows = u32(w.rows),
            .cols = u32(w.cols),
            .block_rows = u32(kFp8Block),
            .block_cols = u32(kFp8Block),
            .scale_cols = u32(w.scale_cols),
            .pad = 0,
        };
        const bool wide = w.rows < kWideRows;
        metal::dispatch(e, table.get(), matvec_pipeline(p.cols, wide, true),
                        {w.codes, w.scales, x, y, param(p)},
                        wide ? w.rows : groups_of(w.rows, kRowsPerGroup), kThreads);
        if (barrier) {
            metal::barrier(e);
        }
    }

    void rms_norm(Encoder* e, Address x, Address weight, Address out, std::size_t size, float eps) {
        const Glm5NextRmsNormParams p{.size = u32(size), .eps = eps};
        metal::dispatch(e, table.get(), norm_pipeline(p.size, false), {x, weight, out, param(p)}, 1,
                        kThreads);
        metal::barrier(e);
    }

    void layer_norm(Encoder* e, Address x, Address weight, Address bias, Address out,
                    std::size_t size, float eps) {
        const Glm5NextLayerNormParams p{.size = u32(size), .eps = eps};
        metal::dispatch(e, table.get(), norm_pipeline(p.size, true),
                        {x, weight, bias, out, param(p)}, 1, kThreads);
        metal::barrier(e);
    }

    void encode_hc_pre(Encoder* e, const GpuHc& hc, Address cur_streams, Address collapsed_out,
                       Address post_out, Address comb_out) {
        const std::size_t mixes = hc.fn.rows;
        const Glm5NextHcPreParams p{
            .dim = u32(config.hidden_size),
            .hc = u32(config.hc_mult),
            .mixes = u32(mixes),
            .sinkhorn_iters = u32(config.hc_sinkhorn_iters),
            .norm_eps = config.rms_norm_eps,
            .hc_eps = config.hc_eps,
        };
        step(e, "glm5_next_hc_mixes", {cur_streams, hc.fn.address, addr(hc_mixes), param(p)}, mixes,
             kThreads);
        step(e, "glm5_next_hc_pre",
             {cur_streams, addr(hc_mixes), hc.scale, hc.base, collapsed_out, post_out, comb_out,
              param(p)},
             1, kThreads);
    }

    void encode_hc_post(Encoder* e, Address layer_out, Address cur_streams, Address post_in,
                        Address comb_in, Address next_streams) {
        const Glm5NextHcPostParams p{.dim = u32(config.hidden_size), .hc = u32(config.hc_mult)};
        elementwise(e, "glm5_next_hc_post",
                    {layer_out, cur_streams, post_in, comb_in, next_streams, param(p)},
                    sz(config.stream_size()));
    }

    void encode_kda(Encoder* e, const GpuLayer& g, std::int64_t pos, Address normed_in,
                    Address out_addr) {
        const auto& c = config;
        const std::size_t qkv = sz(c.qkv_dim());
        const std::size_t channels = 3 * qkv;
        matvec(e, g.q_proj, normed_in, addr(scratch[0]), false);
        matvec(e, g.k_proj, normed_in, addr(scratch[1]), false);
        matvec(e, g.v_proj, normed_in, addr(scratch[2]), false);
        matvec(e, g.f_a_proj, normed_in, addr(scratch[3]), false);
        matvec(e, g.b_proj, normed_in, addr(scratch[4]), false);
        matvec(e, g.g_a_proj, normed_in, addr(scratch[5]), true);

        const std::size_t rows = sz(c.linear_conv_kernel - 1);
        const Glm5NextConvParams cp{
            .qkv_dim = u32(qkv),
            .taps = u32(c.linear_conv_kernel),
            .state_rows = u32(rows),
            .head = u32(static_cast<std::size_t>(pos) % rows),
        };
        elementwise(e, "glm5_next_conv_step",
                    {addr(scratch[0]), addr(scratch[1]), addr(scratch[2]), addr(g.conv_state),
                     g.conv, addr(scratch[6]), param(cp)},
                    channels, true);
        matvec(e, g.f_b_proj, addr(scratch[3]), addr(scratch[0]), false);
        matvec(e, g.g_b_proj, addr(scratch[5]), addr(scratch[1]), true);

        const Glm5NextKdaParams kp{
            .heads = u32(c.linear_num_heads),
            .dim = u32(c.linear_head_dim),
            .has_lower_bound = c.linear_lower_bound.has_value() ? 1u : 0u,
            .lower_bound = c.linear_lower_bound.value_or(0.0f),
            .eps = c.rms_norm_eps,
            .pad = 0,
        };
        step(e, "glm5_next_kda_step",
             {addr(scratch[6]), addr(scratch[0]), addr(scratch[4]), addr(scratch[1]), g.a_log,
              g.dt_bias, g.o_norm, addr(g.kda_state), addr(scratch[2]), param(kp)},
             sz(c.linear_num_heads), sz(c.linear_head_dim) * MACINFER_GLM5_NEXT_KDA_PARTS);
        matvec(e, g.o_proj, addr(scratch[2]), out_addr);
    }

    void encode_dsa(Encoder* e, const GpuLayer& g, std::int64_t pos, Address normed_in,
                    Address out_addr) {
        const auto& c = config;
        const std::size_t q_lora = sz(c.q_lora_rank);
        const std::size_t kv_lora = sz(c.kv_lora_rank);
        const std::size_t heads = sz(c.num_heads);
        const std::size_t qk_dim = sz(c.qk_nope_head_dim);
        const std::size_t v_dim = sz(c.v_head_dim);
        const std::size_t idx_heads = sz(c.index_heads);
        const std::size_t idx_dim = sz(c.index_head_dim);
        const std::size_t kpool = sz(c.index_kpool);

        // q_resid -> scratch[0], kv_latent -> scratch[1]
        matvec_fp8(e, g.dsa_q_a, normed_in, addr(scratch[0]), false);
        matvec_fp8(e, g.dsa_kv_a, normed_in, addr(scratch[1]), true);
        rms_norm(e, addr(scratch[0]), g.q_a_layernorm, addr(scratch[0]), q_lora, c.rms_norm_eps);
        rms_norm(e, addr(scratch[1]), g.kv_a_layernorm, addr(scratch[1]), kv_lora, c.rms_norm_eps);

        const Glm5NextStoreLatentParams slp{
            .kv_lora_rank = u32(kv_lora),
            .position = u32(static_cast<std::size_t>(pos)),
        };
        elementwise(e, "glm5_next_store_latent", {addr(scratch[1]), addr(g.c_cache), param(slp)},
                    kv_lora);

        // q -> scratch[2], indexer projections -> scratch[4], scratch[5], scratch[6], scratch[1]
        matvec_fp8(e, g.dsa_q_b, addr(scratch[0]), addr(scratch[2]), false);
        matvec(e, g.idx_wq_b, addr(scratch[0]), addr(scratch[4]), false);
        matvec(e, g.idx_wk, normed_in, addr(scratch[5]), false);
        matvec(e, g.idx_weights_proj, normed_in, addr(scratch[6]), false);
        matvec(e, g.idx_compress_gate, normed_in, addr(scratch[1]), true);

        // Absorb W_k into q -> scratch[3]
        const Glm5NextMlaParams mp{
            .heads = u32(heads),
            .qk_dim = u32(qk_dim),
            .v_dim = u32(v_dim),
            .kv_lora_rank = u32(kv_lora),
        };
        step(e, "glm5_next_mla_absorb_q",
             {addr(scratch[2]), g.dsa_kv_b.address, addr(scratch[3]), param(mp)}, heads, kThreads);

        // Indexer key LayerNorm (eps 1e-6) + open group store + compress if group finished
        layer_norm(e, addr(scratch[5]), g.idx_k_norm_weight, g.idx_k_norm_bias, addr(scratch[5]),
                   idx_dim, 1e-6f);
        const Glm5NextStoreOpenParams sop{
            .dim = u32(idx_dim),
            .slot = u32(static_cast<std::size_t>(pos) % kpool),
        };
        elementwise(
            e, "glm5_next_indexer_store_open",
            {addr(scratch[5]), addr(scratch[1]), addr(g.open_k), addr(g.open_gate), param(sop)},
            idx_dim);
        const std::size_t len = static_cast<std::size_t>(pos) + 1;
        const std::size_t finished_groups = len / kpool;
        if (len % kpool == 0) {
            const Glm5NextCompressGroupParams cgp{
                .dim = u32(idx_dim),
                .kpool = u32(kpool),
                .group = u32(finished_groups - 1),
                .pad = 0,
            };
            elementwise(e, "glm5_next_indexer_compress",
                        {addr(g.open_k), addr(g.open_gate), g.idx_compress_ape, addr(g.group_keys),
                         param(cgp)},
                        idx_dim);
        }

        const std::size_t pick = std::min(sz(c.index_groups()), finished_groups);
        const std::size_t tail = c.index_kpool_always_select_tail ? (len % kpool) : 0;
        const std::size_t count = pick * kpool + tail;
        if (finished_groups > 0) {
            const Glm5NextIndexScoreParams isp{
                .groups = u32(finished_groups),
                .heads = u32(idx_heads),
                .dim = u32(idx_dim),
                .pad = 0,
            };
            step(e, "glm5_next_indexer_scores",
                 {addr(scratch[4]), addr(scratch[6]), addr(g.group_keys), addr(g.scores),
                  param(isp)},
                 groups_of(finished_groups, kThreads / 32), kThreads);
        }
        const Glm5NextTopkParams tp{
            .groups = u32(finished_groups),
            .pick = u32(sz(c.index_groups())),
            .kpool = u32(kpool),
            .position = u32(static_cast<std::size_t>(pos)),
            .always_select_tail = c.index_kpool_always_select_tail ? 1u : 0u,
            .pad = 0,
        };
        step(e, "glm5_next_topk", {addr(g.scores), addr(g.positions), param(tp)}, 1,
             MACINFER_GLM5_NEXT_TOPK_THREADS);

        // Absorbed NoPE sparse attention over c_cache -> o_latent in scratch[0]
        const Glm5NextDsaAttentionParams ap{
            .heads = u32(heads),
            .kv_lora_rank = u32(kv_lora),
            .count = u32(count),
            .scale = 1.0f / std::sqrt(static_cast<float>(qk_dim)),
        };
        step(e, "glm5_next_dsa_attention",
             {addr(scratch[3]), addr(g.c_cache), addr(g.positions), addr(scratch[0]), param(ap)},
             heads, MACINFER_GLM5_NEXT_ATTN_SIMDGROUPS * 32);

        // Expand V -> scratch[2], then o_proj -> out_addr
        step(e, "glm5_next_mla_expand_v",
             {g.dsa_kv_b.address, addr(scratch[0]), addr(scratch[2]), param(mp)},
             groups_of(heads * v_dim, kRowsPerGroup), kThreads);
        matvec_fp8(e, g.dsa_o, addr(scratch[2]), out_addr);
    }

    MTL::ComputePipelineState* gate_up_fp8_pipeline(std::uint32_t cols) {
        for (const GateUpPipe& entry : gate_up_pipe_cache) {
            if (entry.cols == cols) {
                return entry.state;
            }
        }
        const std::array fc = {
            metal::FunctionConstant::from_uint(MACINFER_GLM5_NEXT_FC_MATVEC_COLS, cols),
            metal::FunctionConstant::from_uint(MACINFER_GLM5_NEXT_FC_FP8_BLOCK, u32(kFp8Block))};
        MTL::ComputePipelineState* state = pipeline("glm5_next_gate_up_fp8", fc);
        if (state != nullptr) {
            gate_up_pipe_cache.push_back({.cols = cols, .state = state});
        }
        return state;
    }

    void encode_fp8_mlp(Encoder* e, const GpuFp8Matrix& gate, const GpuFp8Matrix& up,
                        const GpuFp8Matrix& down, Address x, Address out) {
        const Glm5NextGateUpFp8Params gp{
            .rows = u32(gate.rows),
            .cols = u32(gate.cols),
            .block_rows = u32(kFp8Block),
            .block_cols = u32(kFp8Block),
            .scale_cols = u32(gate.scale_cols),
            .limit = config.swiglu_limit,
        };
        metal::dispatch(
            e, table.get(), gate_up_fp8_pipeline(u32(gate.cols)),
            {gate.codes, gate.scales, up.codes, up.scales, x, addr(scratch[0]), param(gp)},
            groups_of(gate.rows, kRowsPerGroup), kThreads);
        metal::barrier(e);
        matvec_fp8(e, down, addr(scratch[0]), out);
    }

    Status load(const std::filesystem::path& model_dir) {
        auto made_device = metal::Device::create_default();
        if (!made_device) {
            return forward_error(made_device);
        }
        device.emplace(std::move(*made_device));
        auto made_pipelines =
            metal::PipelineCache::load_metallib(*device, find_metallib(options.metallib));
        if (!made_pipelines) {
            return forward_error(made_pipelines);
        }
        pipelines.emplace(std::move(*made_pipelines));
        init_function_constants();
        auto made_queue = metal::CommandQueue::create(*device, "glm5_next");
        if (!made_queue) {
            return forward_error(made_queue);
        }
        queue.emplace(std::move(*made_queue));
        auto made_residency = metal::ResidencySet::create(*device, "glm5_next");
        if (!made_residency) {
            return forward_error(made_residency);
        }
        residency.emplace(std::move(*made_residency));
        const int configured_pass =
            options.prompt_pass_tokens > 0 ? options.prompt_pass_tokens : kDefaultPromptPassTokens;
        max_pass_tokens = static_cast<std::size_t>(
            std::min<std::int64_t>(options.max_context, std::max(1, configured_pass)));
        pass_scratch_rows = std::max(kMinPassScratchRows, max_pass_tokens);
        const std::size_t param_bytes = std::max<std::size_t>(4u << 20, max_pass_tokens * 32768u);
        auto made_params = metal::ParamArena::create(*device, param_bytes, "glm5_next params");
        if (!made_params) {
            return forward_error(made_params);
        }
        params.emplace(std::move(*made_params));
        residency->add(params->buffer());
        auto made_table = metal::new_argument_table(*device);
        if (!made_table) {
            return forward_error(made_table);
        }
        table = std::move(*made_table);

        const auto repack = model_dir / "macinfer";
        auto fixed_open = SafetensorsFile::open(repack / "fixed.safetensors");
        if (!fixed_open) {
            return forward_error(fixed_open);
        }
        fixed_file.emplace(std::move(*fixed_open));
        auto experts_open = RepackedExperts::open(repack, config);
        if (!experts_open) {
            return forward_error(experts_open);
        }
        repacked.emplace(std::move(*experts_open));
        const auto lookup = lookup_in(*fixed_file);
        for (int l = 0; l < config.num_layers; ++l) {
            auto loaded = LayerWeightStore::load(lookup, config, l, &maps, &*repacked);
            if (!loaded) {
                return forward_error(loaded);
            }
            layer_stores.push_back(std::move(*loaded));
        }
        auto model_load = ModelWeightStore::load(lookup, config, &maps);
        if (!model_load) {
            return forward_error(model_load);
        }
        model_store.emplace(std::move(*model_load));

        if (auto placed = place_weights(); !placed) {
            return placed;
        }
        if (auto made = make_state(); !made) {
            return made;
        }
        if (auto opened = open_store(repack); !opened) {
            return opened;
        }
        residency->commit();
        queue->add_residency_set(*residency);
        queue->add_residency_set(store->pool().residency());
        clear_entries();
        reset();
        if (options.warm_up) {
            if (auto warmed = warm_up(); !warmed) {
                return warmed;
            }
        }
        if (options.shrink_cache) {
            cache_watch.emplace(options.memory_watch);
        }
        profile_start = queue->stats();
        return {};
    }

    Status warm_up() {
        auto list = queue->begin("glm5_next warm up");
        if (!list) {
            return forward_error(list);
        }
        const Glm5NextHcPostParams p{.dim = 0, .hc = 1};
        const Address z = zeros.address;
        metal::dispatch(list->compute(), table.get(), pipeline("glm5_next_hc_head"),
                        {z, z, param(p)}, 1, 32);
        const std::uint64_t value = queue->submit(*list);
        if (!queue->wait(value, std::chrono::seconds(120))) {
            return fail(ErrorCode::Timeout, "warm-up command buffer did not finish in 120 s");
        }
        (void)queue->drain_timings_through(value);
        params->reset();
        return {};
    }

    Status place_weights() {
        for (int l = 0; l < config.num_layers; ++l) {
            const LayerWeights& w = layer_stores[sz(l)].weights();
            GpuLayer g;
            bool ok = true;
            const auto put_hc = [&](GpuHc& to, const HcWeights& from) {
                auto p = place(from);
                ok = ok && p.has_value();
                if (p) {
                    to = *p;
                }
            };
            const auto put_bf16 = [&](GpuMatrix& to, const Bf16Matrix& from) {
                auto p = place(from);
                ok = ok && p.has_value();
                if (p) {
                    to = *p;
                }
            };
            const auto put_fp8 = [&](GpuFp8Matrix& to, const Fp8Matrix& from) {
                auto p = place(from);
                ok = ok && p.has_value();
                if (p) {
                    to = *p;
                }
            };
            const auto put_f32 = [&](Address& to, std::span<const float> from) {
                auto p = place(from);
                ok = ok && p.has_value();
                if (p) {
                    to = *p;
                }
            };

            put_hc(g.attn_hc, w.attn_hc);
            put_hc(g.ffn_hc, w.ffn_hc);
            put_f32(g.input_layernorm, w.input_layernorm);
            put_f32(g.post_attention_layernorm, w.post_attention_layernorm);

            if (config.attention_kind(l) == AttentionKind::Kda) {
                const KdaWeights& k = w.kda;
                put_bf16(g.q_proj, k.q_proj);
                put_bf16(g.k_proj, k.k_proj);
                put_bf16(g.v_proj, k.v_proj);
                put_bf16(g.o_proj, k.o_proj);
                put_bf16(g.b_proj, k.b_proj);
                put_bf16(g.f_a_proj, k.f_a_proj);
                put_bf16(g.f_b_proj, k.f_b_proj);
                put_bf16(g.g_a_proj, k.g_a_proj);
                put_bf16(g.g_b_proj, k.g_b_proj);
                put_f32(g.conv, k.conv);
                put_f32(g.a_log, k.a_log);
                put_f32(g.dt_bias, k.dt_bias);
                put_f32(g.o_norm, k.o_norm);
            } else {
                const DsaWeights& d = w.dsa;
                put_fp8(g.dsa_q_a, d.q_a_proj);
                put_f32(g.q_a_layernorm, d.q_a_layernorm);
                put_fp8(g.dsa_q_b, d.q_b_proj);
                put_fp8(g.dsa_kv_a, d.kv_a_proj);
                put_f32(g.kv_a_layernorm, d.kv_a_layernorm);
                put_bf16(g.dsa_kv_b, d.kv_b_proj);
                put_fp8(g.dsa_o, d.o_proj);
                put_bf16(g.idx_wq_b, d.indexer_wq_b);
                put_bf16(g.idx_wk, d.indexer_wk);
                put_f32(g.idx_k_norm_weight, d.indexer_k_norm_weight);
                put_f32(g.idx_k_norm_bias, d.indexer_k_norm_bias);
                put_bf16(g.idx_weights_proj, d.indexer_weights_proj);
                put_bf16(g.idx_compress_gate, d.indexer_compress_gate);
                put_f32(g.idx_compress_ape, d.indexer_compress_ape);
            }

            if (config.is_moe(l)) {
                const MoeWeights& m = w.moe;
                put_bf16(g.router, m.router);
                put_f32(g.router_bias, m.router_bias);
                put_fp8(g.shared_gate, m.shared_expert.gate);
                put_fp8(g.shared_up, m.shared_expert.up);
                put_fp8(g.shared_down, m.shared_expert.down);
                g.expert_layer_idx = repacked->expert_layer_index(l);
            } else {
                put_fp8(g.dense_gate, w.dense_mlp.gate);
                put_fp8(g.dense_up, w.dense_mlp.up);
                put_fp8(g.dense_down, w.dense_mlp.down);
            }

            if (!ok) {
                return fail(ErrorCode::OutOfMemory, "cannot place weights of layer {}", l);
            }
            layers.push_back(g);
        }
        auto norm_addr = place(model_store->weights().norm);
        auto head_mat = place(model_store->weights().head);
        if (!norm_addr || !head_mat) {
            return fail(ErrorCode::OutOfMemory, "cannot place output norm or lm_head");
        }
        final_norm = *norm_addr;
        lm_head = *head_mat;
        return {};
    }

    Status make_state() {
        const auto& c = config;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t width = sz(c.stream_size());
        const std::size_t hc = sz(c.hc_mult);
        const std::size_t mixes = (2 + hc) * hc;
        const std::size_t qkv = sz(c.qkv_dim());
        const std::size_t ctx = static_cast<std::size_t>(options.max_context);
        const std::size_t kpool = sz(c.index_kpool);
        const std::size_t max_groups = std::max<std::size_t>(1, ctx / kpool);
        const std::size_t max_pos = sz(c.index_topk) + kpool;

        const auto alloc = [&](GpuBuf& dst, std::size_t bytes, const char* label) -> Status {
            auto b = new_buffer(bytes, label);
            if (!b) {
                return forward_error(b);
            }
            dst = GpuBuf(*b);
            return {};
        };

        for (int l = 0; l < c.num_layers; ++l) {
            GpuLayer& g = layers[sz(l)];
            if (c.attention_kind(l) == AttentionKind::Kda) {
                const std::size_t conv_bytes =
                    sz(c.linear_conv_kernel - 1) * sz(c.conv_channels()) * sizeof(float);
                const std::size_t state_bytes = sz(c.linear_num_heads) * sz(c.linear_head_dim) *
                                                sz(c.linear_head_dim) * sizeof(float);
                if (auto s = alloc(g.conv_state, conv_bytes, "glm5_next conv_state"); !s) {
                    return s;
                }
                if (auto s = alloc(g.kda_state, state_bytes, "glm5_next kda_state"); !s) {
                    return s;
                }
            } else {
                const std::size_t c_bytes = ctx * sz(c.kv_lora_rank) * sizeof(float);
                const std::size_t open_bytes = kpool * sz(c.index_head_dim) * sizeof(float);
                const std::size_t group_bytes = max_groups * sz(c.index_head_dim) * sizeof(float);
                if (auto s = alloc(g.c_cache, c_bytes, "glm5_next c_cache"); !s) {
                    return s;
                }
                if (auto s = alloc(g.open_k, open_bytes, "glm5_next open_k"); !s) {
                    return s;
                }
                if (auto s = alloc(g.open_gate, open_bytes, "glm5_next open_gate"); !s) {
                    return s;
                }
                if (auto s = alloc(g.group_keys, group_bytes, "glm5_next group_keys"); !s) {
                    return s;
                }
                if (auto s = alloc(g.scores, max_groups * sizeof(float), "glm5_next scores"); !s) {
                    return s;
                }
                if (auto s = alloc(g.positions, max_pos * sizeof(std::int32_t), "glm5_next pos");
                    !s) {
                    return s;
                }
            }
        }

        const std::size_t big = std::max<std::size_t>({
            3 * qkv,
            sz(c.num_heads) * sz(c.kv_lora_rank),
            sz(c.num_heads) * sz(c.qk_nope_head_dim),
            sz(c.num_heads) * sz(c.v_head_dim),
            sz(c.index_heads) * sz(c.index_head_dim),
            sz(c.intermediate_size),
            sz(c.shared_intermediate_size()),
            sz(c.experts_per_token) * sz(c.moe_intermediate_size),
            sz(c.num_experts),
            hidden,
        });
        if (auto s = alloc(streams_a, width * sizeof(float), "glm5_next streams_a"); !s) {
            return s;
        }
        if (auto s = alloc(streams_b, width * sizeof(float), "glm5_next streams_b"); !s) {
            return s;
        }
        if (auto s = alloc(hc_mixes, mixes * sizeof(float), "glm5_next hc_mixes"); !s) {
            return s;
        }
        if (auto s = alloc(hc_post_buf, hc * sizeof(float), "glm5_next hc_post"); !s) {
            return s;
        }
        if (auto s = alloc(hc_comb_buf, hc * hc * sizeof(float), "glm5_next hc_comb"); !s) {
            return s;
        }
        if (auto s = alloc(collapsed, hidden * sizeof(float), "glm5_next collapsed"); !s) {
            return s;
        }
        if (auto s = alloc(normed, hidden * sizeof(float), "glm5_next normed"); !s) {
            return s;
        }
        if (auto s = alloc(block_out, hidden * sizeof(float), "glm5_next block_out"); !s) {
            return s;
        }
        if (auto s = alloc(shared_y, hidden * sizeof(float), "glm5_next shared_y"); !s) {
            return s;
        }
        for (GpuBuf& buf : scratch) {
            if (auto s = alloc(buf, big * sizeof(float), "glm5_next scratch"); !s) {
                return s;
            }
        }
        if (auto s = alloc(experts_picked, sz(c.experts_per_token) * sizeof(std::uint32_t),
                           "glm5_next experts_picked");
            !s) {
            return s;
        }
        if (auto s = alloc(expert_weights, sz(c.experts_per_token) * sizeof(float),
                           "glm5_next expert_weights");
            !s) {
            return s;
        }
        if (auto s = alloc(guessed_picked, sz(c.experts_per_token) * sizeof(std::uint32_t),
                           "glm5_next guessed_picked");
            !s) {
            return s;
        }
        if (auto s = alloc(guessed_weights, sz(c.experts_per_token) * sizeof(float),
                           "glm5_next guessed_weights");
            !s) {
            return s;
        }
        if (auto s = alloc(products_buf, sz(c.experts_per_token) * sizeof(Glm5NextExpertProduct),
                           "glm5_next products");
            !s) {
            return s;
        }
        if (auto s = alloc(logits, sz(c.vocab_size) * sizeof(float), "glm5_next logits"); !s) {
            return s;
        }
        if (auto s = alloc(zeros, 64, "glm5_next zeros"); !s) {
            return s;
        }
        if (max_pass_tokens > 1) {
            const std::size_t T = max_pass_tokens;
            const std::size_t k = sz(c.experts_per_token);
            const std::size_t inter = sz(c.moe_intermediate_size);
            if (auto s = alloc(pass_streams_a, T * width * sizeof(float), "glm5_next pass_a"); !s) {
                return s;
            }
            if (auto s = alloc(pass_streams_b, T * width * sizeof(float), "glm5_next pass_b"); !s) {
                return s;
            }
            if (auto s = alloc(pass_normed, T * hidden * sizeof(float), "glm5_next pass_normed");
                !s) {
                return s;
            }
            if (auto s = alloc(pass_shared_y, T * hidden * sizeof(float), "glm5_next pass_shared");
                !s) {
                return s;
            }
            if (auto s = alloc(pass_block_out, T * hidden * sizeof(float), "glm5_next pass_out");
                !s) {
                return s;
            }
            if (auto s = alloc(pass_hc_post, T * hc * sizeof(float), "glm5_next pass_hc_post");
                !s) {
                return s;
            }
            if (auto s = alloc(pass_hc_comb, T * hc * hc * sizeof(float), "glm5_next pass_hc_comb");
                !s) {
                return s;
            }
            if (auto s = alloc(pass_ids, T * k * sizeof(std::uint32_t), "glm5_next pass_ids"); !s) {
                return s;
            }
            if (auto s = alloc(pass_weights, T * k * sizeof(float), "glm5_next pass_weights"); !s) {
                return s;
            }
            if (auto s = alloc(pass_erow, T * k * sizeof(std::uint32_t), "glm5_next pass_erow");
                !s) {
                return s;
            }
            if (auto s = alloc(pass_rows, pass_scratch_rows * sizeof(Glm5NextPassRow),
                               "glm5_next pass_rows");
                !s) {
                return s;
            }
            if (auto s = alloc(pass_products, sz(c.num_experts) * sizeof(Glm5NextExpertProduct),
                               "glm5_next pass_products");
                !s) {
                return s;
            }
            if (auto s =
                    alloc(pass_eh, pass_scratch_rows * inter * sizeof(float), "glm5_next pass_eh");
                !s) {
                return s;
            }
            if (auto s =
                    alloc(pass_ed, pass_scratch_rows * hidden * sizeof(float), "glm5_next pass_ed");
                !s) {
                return s;
            }
            const std::size_t shared_inter =
                inter * std::max<std::size_t>(sz(c.num_shared_experts), 1);
            const std::size_t max_mlp_elems = std::max<std::size_t>({
                T * sz(c.intermediate_size),
                T * shared_inter,
                pass_scratch_rows * inter,
                1,
            });
            if (auto s =
                    alloc(pass_mlp_gate, max_mlp_elems * sizeof(float), "glm5_next pass_mlp_gate");
                !s) {
                return s;
            }
            if (auto s = alloc(pass_mlp_up, max_mlp_elems * sizeof(float), "glm5_next pass_mlp_up");
                !s) {
                return s;
            }
            if (auto s = alloc(pass_router_logits, T * sz(c.num_experts) * sizeof(float),
                               "glm5_next pass_router_logits");
                !s) {
                return s;
            }
            if (auto s =
                    alloc(pass_ex, pass_scratch_rows * hidden * sizeof(float), "glm5_next pass_ex");
                !s) {
                return s;
            }
        }
        picked.resize(sz(c.experts_per_token));
        return {};
    }

    Status open_store(const std::filesystem::path& repack) {
        auto index = experts::read_expert_index(repack / "experts.json");
        if (!index) {
            return forward_error(index);
        }
        std::uint64_t all = 0;
        for (const experts::ExpertLayer& layer : index->layers) {
            all += layer.record_size * static_cast<std::uint64_t>(layer.num_experts);
        }
        for (std::size_t p = 0; p < kExpertParts.size(); ++p) {
            const experts::ExpertPart* part = index->layers.front().find_part(kExpertParts[p]);
            if (part == nullptr) {
                return fail(ErrorCode::Format, "experts.json has no part {}", kExpertParts[p]);
            }
            expert_offsets[p] = part->offset;
        }
        std::uint64_t budget = options.cache_bytes;
        if (budget == 0) {
            const std::uint64_t set = device->info().recommended_max_working_set;
            const std::uint64_t used =
                fixed + kMargin + options.rolling_copies * rolling_bytes() + options.host_bytes;
            budget = set > used ? set - used : 0;
        }
        budget = std::min(budget, all);
        const std::size_t step_slots = sz(config.experts_per_token);
        const std::uint64_t slot_size = index->slot_size();
        const std::size_t est_slots =
            slot_size > 0 ? static_cast<std::size_t>(budget / slot_size) : 0;
        use_prefetch = options.prefetch && est_slots >= 3 * step_slots;

        experts::StoreConfig store_config;
        store_config.pool_bytes = budget;
        store_config.prefetch_reserve = use_prefetch ? config.experts_per_token : 0;
        store_config.max_buffer_bytes = device->info().max_buffer_length / 2;
        store_config.block_bytes =
            options.cache_block_bytes > 0 ? options.cache_block_bytes : kCacheBlockBytes;
        auto opened = experts::ExpertStore::open(*device, repack, store_config);
        if (!opened) {
            return forward_error(opened);
        }
        store = std::move(*opened);
        if (store->pool().num_slots() < 2 * step_slots) {
            return fail(ErrorCode::OutOfMemory, "{} expert slots cannot hold two steps' experts",
                        store->pool().num_slots());
        }
        min_cache_slots =
            std::max(kMinCacheBlocks * store->pool().slots_per_buffer(), 2 * step_slots);
        return {};
    }

    int next_moe_layer(int after) const {
        for (int l = after + 1; l < config.num_layers; ++l) {
            if (config.is_moe(l)) {
                return l;
            }
        }
        return -1;
    }

    Glm5NextExpertProduct expert_product(int slot) const {
        const Address base = store->pool().gpu_address(slot);
        return {
            .gate = base + expert_offsets[0],
            .gate_scales = base + expert_offsets[1],
            .up = base + expert_offsets[2],
            .up_scales = base + expert_offsets[3],
            .down = base + expert_offsets[4],
            .down_scales = base + expert_offsets[5],
        };
    }

    double take_launch_seconds(const std::vector<metal::GpuTiming>& timings) {
        double launch = 0;
        for (const metal::GpuTiming& timing : timings) {
            const auto it = std::ranges::find(allowed_submits, timing.value,
                                              &std::pair<std::uint64_t, double>::first);
            if (it != allowed_submits.end()) {
                launch += std::max(0.0, timing.gpu_start_s - it->second);
            }
        }
        if (!timings.empty()) {
            std::erase_if(allowed_submits, [&](const auto& allowed) {
                return allowed.first <= timings.back().value;
            });
        }
        return launch;
    }

    void observe_memory(double seconds, double launch, bool in_prompt) {
        if (!cache_watch) {
            return;
        }
        cache_watch->observe(seconds, launch, position, in_prompt,
                             [&]() -> std::optional<experts::CacheWatch::Freed> {
                                 auto freed =
                                     store->shrink(queue->completed_value(), min_cache_slots);
                                 if (!freed) {
                                     return std::nullopt;
                                 }
                                 return experts::CacheWatch::Freed{
                                     .bytes = *freed, .cache_bytes = store->pool().live_bytes()};
                             });
    }

    void embed_tokens(std::span<const std::int32_t> tokens, float* dst) const {
        const std::size_t hidden = sz(config.hidden_size);
        const std::size_t hc = sz(config.hc_mult);
        const std::size_t width = sz(config.stream_size());
        const auto& embed = model_store->weights().embed;
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            const std::uint8_t* src =
                embed.bytes.data() + static_cast<std::size_t>(tokens[t]) * hidden * 2;
            float* row = dst + t * width;
            for (std::size_t i = 0; i < hidden; ++i) {
                std::uint16_t raw = 0;
                std::memcpy(&raw, src + i * 2, 2);
                const float value = bf16_to_float(raw);
                for (std::size_t s = 0; s < hc; ++s) {
                    row[s * hidden + i] = value;
                }
            }
        }
    }

    Result<std::span<const float>> decode(std::int32_t token) {
        if (token < 0 || token >= config.vocab_size) {
            return fail(ErrorCode::InvalidArgument, "token {} is out of range [0, {})", token,
                        config.vocab_size);
        }
        if (position >= options.max_context) {
            return fail(ErrorCode::InvalidArgument, "position {} reached max_context {}", position,
                        options.max_context);
        }

        const auto wall_start = std::chrono::steady_clock::now();
        const std::size_t hidden = sz(config.hidden_size);
        const std::size_t hc = sz(config.hc_mult);
        embed_tokens(std::span(&token, 1), static_cast<float*>(streams_a->contents()));

        GpuBuf cur = streams_a;
        GpuBuf next = streams_b;
        params->reset();

        auto list = queue->begin("glm5_next decode");
        if (!list) {
            return forward_error(list);
        }
        Encoder* enc = list->compute();
        double launch_seconds = 0;

        for (int l = 0; l < config.num_layers; ++l) {
            const GpuLayer& g = layers[sz(l)];

            // Attention block
            encode_hc_pre(enc, g.attn_hc, addr(cur), addr(collapsed), addr(hc_post_buf),
                          addr(hc_comb_buf));
            rms_norm(enc, addr(collapsed), g.input_layernorm, addr(normed), hidden,
                     config.rms_norm_eps);
            if (config.attention_kind(l) == AttentionKind::Kda) {
                encode_kda(enc, g, position, addr(normed), addr(block_out));
            } else {
                encode_dsa(enc, g, position, addr(normed), addr(block_out));
            }
            encode_hc_post(enc, addr(block_out), addr(cur), addr(hc_post_buf), addr(hc_comb_buf),
                           addr(next));
            std::swap(cur, next);

            // Feed-forward block
            encode_hc_pre(enc, g.ffn_hc, addr(cur), addr(collapsed), addr(hc_post_buf),
                          addr(hc_comb_buf));
            rms_norm(enc, addr(collapsed), g.post_attention_layernorm, addr(normed), hidden,
                     config.rms_norm_eps);

            if (!config.is_moe(l)) {
                encode_fp8_mlp(enc, g.dense_gate, g.dense_up, g.dense_down, addr(normed),
                               addr(block_out));
                encode_hc_post(enc, addr(block_out), addr(cur), addr(hc_post_buf),
                               addr(hc_comb_buf), addr(next));
                std::swap(cur, next);
                continue;
            }

            // MoE: shared expert + router (+ optional guess router for the next MoE layer).
            encode_fp8_mlp(enc, g.shared_gate, g.shared_up, g.shared_down, addr(normed),
                           addr(shared_y));
            matvec(enc, g.router, addr(normed), addr(scratch[1]));
            const Glm5NextRouterParams rp{
                .experts = u32(config.num_experts),
                .top_k = u32(config.experts_per_token),
                .n_group = u32(config.n_group),
                .topk_group = u32(config.topk_group),
                .norm_topk_prob = config.norm_topk_prob ? 1u : 0u,
                .routed_scaling_factor = config.routed_scaling_factor,
            };
            step(enc, "glm5_next_router",
                 {addr(scratch[1]), g.router_bias, addr(experts_picked), addr(expert_weights),
                  param(rp)},
                 1, MACINFER_GLM5_NEXT_ROUTER_THREADS);

            const int next_moe = use_prefetch ? next_moe_layer(l) : -1;
            if (next_moe >= 0) {
                const GpuLayer& ng = layers[sz(next_moe)];
                matvec(enc, ng.router, addr(normed), addr(scratch[1]));
                step(enc, "glm5_next_router",
                     {addr(scratch[1]), ng.router_bias, addr(guessed_picked), addr(guessed_weights),
                      param(rp)},
                     1, MACINFER_GLM5_NEXT_ROUTER_THREADS);
            }

            // Submit up to router and wait for picked experts.
            const std::uint64_t router_val = queue->submit(*list);
            allowed_submits.emplace_back(router_val, metal::host_time_seconds());
            profile.submits += 1;
            const auto wait_start = std::chrono::steady_clock::now();
            if (!queue->wait(router_val, kWaitTimeout)) {
                return fail(ErrorCode::Timeout, "GPU timed out at layer {} router", l);
            }
            profile.gpu_wait_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start)
                    .count();
            launch_seconds += take_launch_seconds(queue->drain_timings_through(router_val));

            const auto* picked_u32 = static_cast<const std::uint32_t*>(experts_picked->contents());
            for (std::size_t k = 0; k < picked.size(); ++k) {
                picked[k] = static_cast<int>(picked_u32[k]);
            }
            guesses.clear();
            if (next_moe >= 0) {
                const auto* g_u32 = static_cast<const std::uint32_t*>(guessed_picked->contents());
                const int gcount = options.prefetch_guesses > 0 ? std::min(options.prefetch_guesses,
                                                                           config.experts_per_token)
                                                                : config.experts_per_token;
                guesses.assign(g_u32, g_u32 + gcount);
            }

            const std::uint64_t next_submit = queue->last_submitted_value() + 1;
            experts::AcquireInfo acq_info;
            auto acquisition = store->begin_acquire(g.expert_layer_idx, picked, next_submit,
                                                    queue->completed_value(), &acq_info);
            if (!acquisition) {
                return forward_error(acquisition);
            }
            // Start reading next MoE layer's guesses behind this layer's real reads.
            if (next_moe >= 0 && !guesses.empty()) {
                store->prefetch(layers[sz(next_moe)].expert_layer_idx, guesses,
                                queue->completed_value());
            }
            while (!acquisition->done()) {
                double waited = 0;
                if (auto ready = store->wait_any(*acquisition, &waited); !ready) {
                    return forward_error(ready);
                }
                profile.expert_wait_seconds += waited;
            }
            profile.expert_hits += static_cast<std::uint64_t>(acq_info.hits);
            profile.expert_misses += static_cast<std::uint64_t>(acq_info.misses);

            auto* prods = static_cast<Glm5NextExpertProduct*>(products_buf->contents());
            for (std::size_t k = 0; k < acquisition->slots.size(); ++k) {
                prods[k] = expert_product(acquisition->slots[k]);
            }

            params->reset();
            list = queue->begin("glm5_next experts");
            if (!list) {
                return forward_error(list);
            }
            enc = list->compute();

            const std::size_t inter = sz(config.moe_intermediate_size);
            const std::size_t k_count = sz(config.experts_per_token);
            const std::size_t gpp = groups_of(inter, kRowsPerGroup);
            const Glm5NextExpertParams ep{
                .hidden = u32(hidden),
                .inter = u32(inter),
                .products = u32(k_count),
                .groups_per_product = u32(gpp),
                .block_rows = u32(kFp8Block),
                .block_cols = u32(kFp8Block),
                .limit = config.swiglu_limit,
                .pad = 0,
            };
            step(enc, "glm5_next_experts_gate_up",
                 {addr(normed), addr(scratch[0]), addr(products_buf), param(ep)}, k_count * gpp,
                 kThreads);
            step(enc, "glm5_next_experts_down",
                 {addr(scratch[0]), addr(expert_weights), addr(shared_y), addr(block_out),
                  addr(products_buf), param(ep)},
                 groups_of(hidden, kRowsPerGroup), kThreads);
            encode_hc_post(enc, addr(block_out), addr(cur), addr(hc_post_buf), addr(hc_comb_buf),
                           addr(next));
            std::swap(cur, next);
        }

        // Final head: unweighted stream mean, final RMSNorm, lm_head.
        const Glm5NextHcPostParams hp{.dim = u32(hidden), .hc = u32(hc)};
        elementwise(enc, "glm5_next_hc_head", {addr(cur), addr(collapsed), param(hp)}, hidden);
        rms_norm(enc, addr(collapsed), final_norm, addr(normed), hidden, config.rms_norm_eps);
        matvec(enc, lm_head, addr(normed), addr(logits));

        const std::uint64_t done_val = queue->submit(*list);
        allowed_submits.emplace_back(done_val, metal::host_time_seconds());
        profile.submits += 1;
        const auto wait_start = std::chrono::steady_clock::now();
        if (!queue->wait(done_val, kWaitTimeout)) {
            return fail(ErrorCode::Timeout, "GPU timed out at output head");
        }
        profile.gpu_wait_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start).count();
        launch_seconds += take_launch_seconds(queue->drain_timings_through(done_val));

        store->end_token();
        position += 1;
        profile.tokens += 1;
        const double token_wall =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        profile.wall_seconds += token_wall;
        observe_memory(token_wall, launch_seconds, false);
        return std::span<const float>(static_cast<const float*>(logits->contents()),
                                      sz(config.vocab_size));
    }

    Result<std::span<const float>> run_pass(std::span<const std::int32_t> tokens) {
        const std::size_t T = tokens.size();
        for (const std::int32_t token : tokens) {
            if (token < 0 || token >= config.vocab_size) {
                return fail(ErrorCode::InvalidArgument, "token {} is out of range [0, {})", token,
                            config.vocab_size);
            }
        }
        if (position + static_cast<std::int64_t>(T) > options.max_context) {
            return fail(ErrorCode::InvalidArgument, "positions {} to {} reach past max_context {}",
                        position, position + static_cast<std::int64_t>(T) - 1, options.max_context);
        }

        const auto wall_start = std::chrono::steady_clock::now();
        const std::int64_t base_pos = position;
        const std::size_t hidden = sz(config.hidden_size);
        const std::size_t hc = sz(config.hc_mult);
        const std::size_t width = sz(config.stream_size());
        const std::size_t k_count = sz(config.experts_per_token);
        const std::size_t inter = sz(config.moe_intermediate_size);

        embed_tokens(tokens, static_cast<float*>(pass_streams_a->contents()));

        GpuBuf cur = pass_streams_a;
        GpuBuf next = pass_streams_b;
        std::vector<std::int32_t> ids_i32(T * k_count);
        std::vector<int> wanted;
        std::vector<int> next_wanted;

        const Glm5NextRouterParams rp{
            .experts = u32(config.num_experts),
            .top_k = u32(config.experts_per_token),
            .n_group = u32(config.n_group),
            .topk_group = u32(config.topk_group),
            .norm_topk_prob = config.norm_topk_prob ? 1u : 0u,
            .routed_scaling_factor = config.routed_scaling_factor,
        };
        const Glm5NextHcPostParams hp{.dim = u32(hidden), .hc = u32(hc)};

        for (int l = 0; l < config.num_layers; ++l) {
            const auto layer_start = std::chrono::steady_clock::now();
            double layer_launch = 0;
            const GpuLayer& g = layers[sz(l)];
            const bool last_layer = l + 1 == config.num_layers;

            params->reset();
            auto list = queue->begin("glm5_next prompt layer");
            if (!list) {
                return forward_error(list);
            }
            Encoder* enc = list->compute();

            for (std::size_t t = 0; t < T; ++t) {
                const std::int64_t pos = base_pos + static_cast<std::int64_t>(t);
                const Address cur_t = addr(cur, t * width);
                const Address next_t = addr(next, t * width);
                const Address normed_t = addr(pass_normed, t * hidden);
                const Address post_t = addr(pass_hc_post, t * hc);
                const Address comb_t = addr(pass_hc_comb, t * hc * hc);

                // Attention block: cur_t -> next_t
                encode_hc_pre(enc, g.attn_hc, cur_t, addr(collapsed), addr(hc_post_buf),
                              addr(hc_comb_buf));
                rms_norm(enc, addr(collapsed), g.input_layernorm, normed_t, hidden,
                         config.rms_norm_eps);
                if (config.attention_kind(l) == AttentionKind::Kda) {
                    encode_kda(enc, g, pos, normed_t, addr(block_out));
                } else {
                    encode_dsa(enc, g, pos, normed_t, addr(block_out));
                }
                encode_hc_post(enc, addr(block_out), cur_t, addr(hc_post_buf), addr(hc_comb_buf),
                               next_t);

                // FFN pre-step: next_t -> normed_t, saving hc_post and hc_comb for this token.
                encode_hc_pre(enc, g.ffn_hc, next_t, addr(collapsed), post_t, comb_t);
                rms_norm(enc, addr(collapsed), g.post_attention_layernorm, normed_t, hidden,
                         config.rms_norm_eps);
            }

            if (!config.is_moe(l)) {
                if (T >= 8 && (g.dense_gate.cols % 32) == 0 && (g.dense_down.cols % 32) == 0) {
                    matmul_fp8(enc, g.dense_gate, addr(pass_normed), addr(pass_mlp_gate), T, false);
                    matmul_fp8(enc, g.dense_up, addr(pass_normed), addr(pass_mlp_up), T, true);
                    const Glm5NextSwigluParams sp{
                        .count = u32(T * g.dense_gate.rows),
                        .limit = config.swiglu_limit,
                    };
                    elementwise(
                        enc, "glm5_next_clamped_swiglu_pass",
                        {addr(pass_mlp_gate), addr(pass_mlp_up), addr(pass_mlp_gate), param(sp)},
                        T * g.dense_gate.rows, true);
                    matmul_fp8(enc, g.dense_down, addr(pass_mlp_gate), addr(pass_block_out), T,
                               true);
                } else {
                    for (std::size_t t = 0; t < T; ++t) {
                        encode_fp8_mlp(enc, g.dense_gate, g.dense_up, g.dense_down,
                                       addr(pass_normed, t * hidden),
                                       addr(pass_block_out, t * hidden));
                    }
                }
                for (std::size_t t = 0; t < T; ++t) {
                    encode_hc_post(enc, addr(pass_block_out, t * hidden), addr(next, t * width),
                                   addr(pass_hc_post, t * hc), addr(pass_hc_comb, t * hc * hc),
                                   addr(cur, t * width));
                }
            } else {
                if (T >= 8 && (g.shared_gate.cols % 32) == 0 && (g.shared_down.cols % 32) == 0) {
                    matmul_fp8(enc, g.shared_gate, addr(pass_normed), addr(pass_mlp_gate), T,
                               false);
                    matmul_fp8(enc, g.shared_up, addr(pass_normed), addr(pass_mlp_up), T, false);
                    matmul_bf16(enc, g.router, addr(pass_normed), addr(pass_router_logits), T,
                                true);
                    const Glm5NextSwigluParams sp{
                        .count = u32(T * g.shared_gate.rows),
                        .limit = config.swiglu_limit,
                    };
                    elementwise(
                        enc, "glm5_next_clamped_swiglu_pass",
                        {addr(pass_mlp_gate), addr(pass_mlp_up), addr(pass_mlp_gate), param(sp)},
                        T * g.shared_gate.rows, true);
                    matmul_fp8(enc, g.shared_down, addr(pass_mlp_gate), addr(pass_shared_y), T,
                               false);
                    for (std::size_t t = 0; t < T; ++t) {
                        const Address ids_t =
                            pass_ids.address + t * k_count * sizeof(std::uint32_t);
                        const Address wts_t = addr(pass_weights, t * k_count);
                        step(enc, "glm5_next_router",
                             {addr(pass_router_logits, t * sz(config.num_experts)), g.router_bias,
                              ids_t, wts_t, param(rp)},
                             1, MACINFER_GLM5_NEXT_ROUTER_THREADS, t + 1 == T);
                    }
                } else {
                    for (std::size_t t = 0; t < T; ++t) {
                        const Address normed_t = addr(pass_normed, t * hidden);
                        encode_fp8_mlp(enc, g.shared_gate, g.shared_up, g.shared_down, normed_t,
                                       addr(pass_shared_y, t * hidden));
                        matvec(enc, g.router, normed_t, addr(scratch[1]));
                        const Address ids_t =
                            pass_ids.address + t * k_count * sizeof(std::uint32_t);
                        const Address wts_t = addr(pass_weights, t * k_count);
                        step(enc, "glm5_next_router",
                             {addr(scratch[1]), g.router_bias, ids_t, wts_t, param(rp)}, 1,
                             MACINFER_GLM5_NEXT_ROUTER_THREADS);
                    }
                }
            }

            if (last_layer && !config.is_moe(l)) {
                const Address last_cur = addr(cur, (T - 1) * width);
                elementwise(enc, "glm5_next_hc_head", {last_cur, addr(collapsed), param(hp)},
                            hidden);
                rms_norm(enc, addr(collapsed), final_norm, addr(normed), hidden,
                         config.rms_norm_eps);
                matvec(enc, lm_head, addr(normed), addr(logits));
            }

            const std::uint64_t layer_val = queue->submit(*list);
            allowed_submits.emplace_back(layer_val, metal::host_time_seconds());
            profile.submits += 1;
            const auto wait_start = std::chrono::steady_clock::now();
            if (!queue->wait(layer_val, kWaitTimeout)) {
                return fail(ErrorCode::Timeout, "GPU timed out at prompt layer {}", l);
            }
            profile.gpu_wait_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start)
                    .count();
            layer_launch += take_launch_seconds(queue->drain_timings_through(layer_val));

            if (!config.is_moe(l)) {
                continue;
            }

            // Group all T * k routed expert assignments by unique expert ID.
            const auto* raw_ids = static_cast<const std::uint32_t*>(pass_ids->contents());
            for (std::size_t i = 0; i < T * k_count; ++i) {
                ids_i32[i] = static_cast<std::int32_t>(raw_ids[i]);
            }
            auto grouped = experts::group_tokens(ids_i32, k_count, config.num_experts);
            if (!grouped) {
                return forward_error(grouped, std::format("prompt layer {} experts", l));
            }
            auto* erow_dst = static_cast<std::uint32_t*>(pass_erow->contents());
            std::ranges::copy(grouped->rows, erow_dst);

            const auto& groups = grouped->groups;
            const std::size_t live = store->pool().live_slots();
            const std::size_t per_chunk = std::max<std::size_t>(1, live / 3);
            const auto chunk_end = [&](std::size_t first) {
                std::size_t end = first + 1;
                while (end < groups.size() && end - first < per_chunk &&
                       groups[end].first + groups[end].count - groups[first].first <=
                           pass_scratch_rows) {
                    ++end;
                }
                return end;
            };

            for (std::size_t first = 0, end = 0; first < groups.size(); first = end) {
                end = chunk_end(first);
                const bool last_chunk = end == groups.size();
                wanted.clear();
                for (std::size_t i = first; i < end; ++i) {
                    wanted.push_back(groups[i].expert);
                }

                const std::uint64_t next_submit = queue->last_submitted_value() + 1;
                experts::AcquireInfo acq_info;
                auto acquisition = store->begin_acquire(g.expert_layer_idx, wanted, next_submit,
                                                        queue->completed_value(), &acq_info, false);
                if (!acquisition) {
                    return forward_error(acquisition, std::format("prompt layer {} experts", l));
                }

                // Queue the next chunk's reads behind this chunk while we wait.
                if (!last_chunk) {
                    const std::size_t next_end = chunk_end(end);
                    next_wanted.clear();
                    for (std::size_t i = end; i < next_end; ++i) {
                        next_wanted.push_back(groups[i].expert);
                    }
                    store->prefetch(g.expert_layer_idx, next_wanted, queue->completed_value());
                }

                while (!acquisition->done()) {
                    double waited = 0;
                    if (auto ready = store->wait_any(*acquisition, &waited); !ready) {
                        return forward_error(ready);
                    }
                    profile.expert_wait_seconds += waited;
                }
                profile.expert_hits += static_cast<std::uint64_t>(acq_info.hits);
                profile.expert_misses += static_cast<std::uint64_t>(acq_info.misses);

                auto* prods = static_cast<Glm5NextExpertProduct*>(pass_products->contents());
                for (std::size_t i = 0; i < acquisition->slots.size(); ++i) {
                    prods[i] = expert_product(acquisition->slots[i]);
                }

                const std::size_t row0 = groups[first].first;
                const std::size_t chunk_rows = groups[end - 1].first + groups[end - 1].count - row0;
                auto* rows_dst = static_cast<Glm5NextPassRow*>(pass_rows->contents());
                for (std::size_t i = first; i < end; ++i) {
                    const std::uint32_t prod_idx = u32(i - first);
                    for (std::size_t r = 0; r < groups[i].count; ++r) {
                        const std::size_t global_r = groups[i].first + r;
                        rows_dst[global_r - row0] = {
                            .token = grouped->tokens[global_r],
                            .product = prod_idx,
                        };
                    }
                }

                params->reset();
                auto chunk_list = queue->begin("glm5_next prompt experts");
                if (!chunk_list) {
                    return forward_error(chunk_list);
                }
                Encoder* cenc = chunk_list->compute();

                const bool use_matmul = (hidden % 32) == 0 && (inter % 32) == 0 && chunk_rows >= 8;
                if (use_matmul) {
                    const Glm5NextGatherParams gp{.rows = u32(chunk_rows), .cols = u32(hidden)};
                    step_2d(cenc, "glm5_next_gather_rows_pass",
                            {addr(pass_normed), pass_rows.address, addr(pass_ex), param(gp)},
                            MTL::Size::Make(groups_of(hidden, 64), chunk_rows, 1), 64, true);

                    const std::size_t hidden_sc = groups_of(hidden, kFp8Block);
                    const std::size_t inter_sc = groups_of(inter, kFp8Block);
                    for (std::size_t i = first; i < end; ++i) {
                        const Glm5NextExpertProduct& prod = prods[i - first];
                        const std::size_t off = groups[i].first - row0;
                        const std::size_t cnt = groups[i].count;
                        matmul_fp8(cenc, prod.gate, prod.gate_scales, inter, hidden, hidden_sc,
                                   addr(pass_ex, off * hidden), addr(pass_mlp_gate, off * inter),
                                   cnt, false);
                        matmul_fp8(cenc, prod.up, prod.up_scales, inter, hidden, hidden_sc,
                                   addr(pass_ex, off * hidden), addr(pass_mlp_up, off * inter), cnt,
                                   false);
                    }
                    metal::barrier(cenc);

                    const Glm5NextSwigluParams sp{
                        .count = u32(chunk_rows * inter),
                        .limit = config.swiglu_limit,
                    };
                    elementwise(cenc, "glm5_next_clamped_swiglu_pass",
                                {addr(pass_mlp_gate), addr(pass_mlp_up), addr(pass_eh), param(sp)},
                                chunk_rows * inter, true);

                    for (std::size_t i = first; i < end; ++i) {
                        const Glm5NextExpertProduct& prod = prods[i - first];
                        const std::size_t off = groups[i].first - row0;
                        const std::size_t cnt = groups[i].count;
                        matmul_fp8(cenc, prod.down, prod.down_scales, hidden, inter, inter_sc,
                                   addr(pass_eh, off * inter), addr(pass_ed, off * hidden), cnt,
                                   false);
                    }
                    metal::barrier(cenc);
                } else {
                    const std::size_t gu_groups = groups_of(inter, kRowsPerGroup);
                    const Glm5NextPassExpertParams gu_p{
                        .hidden = u32(hidden),
                        .inter = u32(inter),
                        .rows = u32(chunk_rows),
                        .groups_per_row = u32(gu_groups),
                        .block_rows = u32(kFp8Block),
                        .block_cols = u32(kFp8Block),
                        .limit = config.swiglu_limit,
                        .pad = 0,
                    };
                    step(cenc, "glm5_next_expert_gate_up_pass",
                         {addr(pass_normed), addr(pass_eh), pass_products.address,
                          pass_rows.address, param(gu_p)},
                         chunk_rows * gu_groups, kThreads);

                    const std::size_t dn_groups = groups_of(hidden, kRowsPerGroup);
                    const Glm5NextPassExpertParams dn_p{
                        .hidden = u32(hidden),
                        .inter = u32(inter),
                        .rows = u32(chunk_rows),
                        .groups_per_row = u32(dn_groups),
                        .block_rows = u32(kFp8Block),
                        .block_cols = u32(kFp8Block),
                        .limit = config.swiglu_limit,
                        .pad = 0,
                    };
                    step(cenc, "glm5_next_expert_down_pass",
                         {addr(pass_eh), addr(pass_ed), pass_products.address, pass_rows.address,
                          param(dn_p)},
                         chunk_rows * dn_groups, kThreads);
                }

                const Glm5NextPassSumParams sum_p{
                    .tokens = u32(T),
                    .hidden = u32(hidden),
                    .k = u32(k_count),
                    .row0 = u32(row0),
                    .rows = u32(chunk_rows),
                    .pad = 0,
                };
                elementwise(cenc, "glm5_next_expert_sum_pass",
                            {pass_erow.address, addr(pass_weights), addr(pass_ed),
                             addr(pass_shared_y), addr(pass_block_out), param(sum_p)},
                            T * hidden);

                if (last_chunk) {
                    for (std::size_t t = 0; t < T; ++t) {
                        encode_hc_post(cenc, addr(pass_block_out, t * hidden),
                                       addr(next, t * width), addr(pass_hc_post, t * hc),
                                       addr(pass_hc_comb, t * hc * hc), addr(cur, t * width));
                    }
                    if (last_layer) {
                        const Address last_cur = addr(cur, (T - 1) * width);
                        elementwise(cenc, "glm5_next_hc_head",
                                    {last_cur, addr(collapsed), param(hp)}, hidden);
                        rms_norm(cenc, addr(collapsed), final_norm, addr(normed), hidden,
                                 config.rms_norm_eps);
                        matvec(cenc, lm_head, addr(normed), addr(logits));
                    }
                }

                const std::uint64_t chunk_val = queue->submit(*chunk_list);
                allowed_submits.emplace_back(chunk_val, metal::host_time_seconds());
                profile.submits += 1;
                const auto cwait = std::chrono::steady_clock::now();
                if (!queue->wait(chunk_val, kWaitTimeout)) {
                    return fail(ErrorCode::Timeout, "GPU timed out at prompt layer {} experts", l);
                }
                profile.gpu_wait_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - cwait).count();
                layer_launch += take_launch_seconds(queue->drain_timings_through(chunk_val));
            }

            const double layer_wall =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - layer_start)
                    .count();
            observe_memory(layer_wall, layer_launch, true);
        }

        store->end_token();
        position = base_pos + static_cast<std::int64_t>(T);
        profile.tokens += T;
        profile.wall_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        return std::span<const float>(static_cast<const float*>(logits->contents()),
                                      sz(config.vocab_size));
    }

    Result<std::span<const float>> prompt(std::span<const std::int32_t> tokens) {
        if (tokens.empty()) {
            return fail(ErrorCode::InvalidArgument, "prompt requires at least one token");
        }
        if (tokens.size() == 1 || max_pass_tokens <= 1) {
            std::span<const float> last;
            for (const std::int32_t token : tokens) {
                auto step_out = decode(token);
                if (!step_out) {
                    return forward_error(step_out);
                }
                last = *step_out;
            }
            return last;
        }
        std::span<const float> last;
        for (std::size_t off = 0; off < tokens.size(); off += max_pass_tokens) {
            const std::size_t chunk_len = std::min(max_pass_tokens, tokens.size() - off);
            auto chunk = tokens.subspan(off, chunk_len);
            auto step_out = chunk_len == 1 ? decode(chunk[0]) : run_pass(chunk);
            if (!step_out) {
                return forward_error(step_out);
            }
            last = *step_out;
        }
        return last;
    }

    // --- Rolling state and append-only entries -----------------------------------------

    std::vector<std::span<std::byte>> rolling_parts() const {
        std::vector<std::span<std::byte>> parts;
        for (int l = 0; l < config.num_layers; ++l) {
            const GpuLayer& g = layers[sz(l)];
            if (config.attention_kind(l) == AttentionKind::Kda) {
                const std::size_t conv_bytes =
                    sz(config.linear_conv_kernel - 1) * sz(config.conv_channels()) * sizeof(float);
                const std::size_t state_bytes = sz(config.linear_num_heads) *
                                                sz(config.linear_head_dim) *
                                                sz(config.linear_head_dim) * sizeof(float);
                parts.emplace_back(static_cast<std::byte*>(g.conv_state->contents()), conv_bytes);
                parts.emplace_back(static_cast<std::byte*>(g.kda_state->contents()), state_bytes);
            } else {
                const std::size_t open_bytes =
                    sz(config.index_kpool) * sz(config.index_head_dim) * sizeof(float);
                parts.emplace_back(static_cast<std::byte*>(g.open_k->contents()), open_bytes);
                parts.emplace_back(static_cast<std::byte*>(g.open_gate->contents()), open_bytes);
            }
        }
        return parts;
    }

    std::size_t rolling_bytes() const {
        std::size_t total = 0;
        for (const auto& part : rolling_parts()) {
            total += part.size();
        }
        return total;
    }

    std::vector<std::byte> save_rolling() const {
        std::vector<std::byte> out(rolling_bytes());
        std::size_t offset = 0;
        for (const auto& part : rolling_parts()) {
            std::copy(part.begin(), part.end(), out.begin() + static_cast<std::ptrdiff_t>(offset));
            offset += part.size();
        }
        return out;
    }

    Status restore_rolling(std::span<const std::byte> bytes, std::int64_t pos) {
        if (pos < 0 || pos > options.max_context) {
            return fail(ErrorCode::InvalidArgument, "restore_rolling: position {} out of range",
                        pos);
        }
        if (bytes.size() != rolling_bytes()) {
            return fail(ErrorCode::InvalidArgument, "restore_rolling: got {} bytes, expected {}",
                        bytes.size(), rolling_bytes());
        }
        std::size_t offset = 0;
        for (const auto& part : rolling_parts()) {
            std::copy_n(bytes.begin() + static_cast<std::ptrdiff_t>(offset), part.size(),
                        part.begin());
            offset += part.size();
        }
        position = pos;
        return {};
    }

    EntryRange entry_range(std::int64_t from, std::int64_t to) const {
        const std::size_t c_row = sz(config.kv_lora_rank) * sizeof(float);
        const std::size_t kpool = sz(config.index_kpool);
        const std::size_t g_row = sz(config.index_head_dim) * sizeof(float);
        const auto f = static_cast<std::size_t>(from);
        const auto t = static_cast<std::size_t>(to);
        const std::size_t g_from = f / kpool;
        const std::size_t g_to = t / kpool;
        return {
            .c_first = f * c_row,
            .c_size = (t - f) * c_row,
            .g_first = g_from * g_row,
            .g_size = (g_to - g_from) * g_row,
        };
    }

    std::uint64_t entry_bytes(std::int64_t from, std::int64_t to) const {
        if (from < 0 || from > to || to > options.max_context) {
            return 0;
        }
        const EntryRange r = entry_range(from, to);
        std::uint64_t dsa_layers = 0;
        for (int l = 0; l < config.num_layers; ++l) {
            if (config.attention_kind(l) == AttentionKind::Dsa) {
                dsa_layers += 1;
            }
        }
        return dsa_layers * (r.c_size + r.g_size);
    }

    Status check_entries(std::int64_t from, std::int64_t to, std::size_t bytes,
                         const char* what) const {
        if (from < 0 || from > to || to > options.max_context || bytes != entry_bytes(from, to)) {
            return fail(ErrorCode::InvalidArgument, "{}: positions {} to {}, {} bytes", what, from,
                        to, bytes);
        }
        return {};
    }

    Status save_entries(std::int64_t from, std::int64_t to, std::span<std::byte> dest) const {
        if (auto ok = check_entries(from, to, dest.size(), "save_entries"); !ok) {
            return ok;
        }
        const EntryRange r = entry_range(from, to);
        const auto copy = [&](MTL::Buffer* b, std::size_t first, std::size_t size) {
            std::copy_n(static_cast<const std::byte*>(b->contents()) + first, size, dest.begin());
            dest = dest.subspan(size);
        };
        for (int l = 0; l < config.num_layers; ++l) {
            if (config.attention_kind(l) != AttentionKind::Dsa) {
                continue;
            }
            const GpuLayer& g = layers[sz(l)];
            copy(g.c_cache, r.c_first, r.c_size);
            copy(g.group_keys, r.g_first, r.g_size);
        }
        return {};
    }

    Status restore_entries(std::int64_t from, std::int64_t to, std::span<const std::byte> in) {
        if (auto ok = check_entries(from, to, in.size(), "restore_entries"); !ok) {
            return ok;
        }
        const EntryRange r = entry_range(from, to);
        const auto copy = [&](MTL::Buffer* b, std::size_t first, std::size_t size) {
            std::copy_n(in.begin(), size, static_cast<std::byte*>(b->contents()) + first);
            in = in.subspan(size);
        };
        for (int l = 0; l < config.num_layers; ++l) {
            if (config.attention_kind(l) != AttentionKind::Dsa) {
                continue;
            }
            const GpuLayer& g = layers[sz(l)];
            copy(g.c_cache, r.c_first, r.c_size);
            copy(g.group_keys, r.g_first, r.g_size);
        }
        return {};
    }

    void reset() {
        for (const auto& part : rolling_parts()) {
            std::ranges::fill(part, std::byte{0});
        }
        position = 0;
    }

    void clear_entries() {
        for (GpuLayer& g : layers) {
            for (MTL::Buffer* b : {g.c_cache, g.group_keys, g.scores, g.positions}) {
                if (b != nullptr) {
                    std::memset(b->contents(), 0, b->length());
                }
            }
        }
    }
};

GpuRunner::GpuRunner(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuRunner::~GpuRunner() = default;

Result<std::unique_ptr<GpuRunner>> GpuRunner::open(const std::filesystem::path& model_dir,
                                                   const GpuRunnerOptions& options) {
    auto config = Glm5NextConfig::load(model_dir / "config.json");
    if (!config) {
        return forward_error(config);
    }
    if (options.max_context <= 0) {
        return fail(ErrorCode::InvalidArgument, "max_context {} is not positive",
                    options.max_context);
    }
    const auto& c = *config;
    if (c.hc_mult != MACINFER_GLM5_NEXT_HC_STREAMS ||
        c.linear_head_dim > MACINFER_GLM5_NEXT_MAX_KDA_DIM ||
        c.linear_head_dim % MACINFER_GLM5_NEXT_KDA_PARTS != 0 ||
        c.kv_lora_rank > MACINFER_GLM5_NEXT_MAX_KV_LORA || c.kv_lora_rank % 4 != 0 ||
        c.qk_nope_head_dim > MACINFER_GLM5_NEXT_MAX_QK_DIM || c.q_lora_rank % 4 != 0 ||
        c.hidden_size % 4 != 0 || c.intermediate_size % 4 != 0 ||
        c.moe_intermediate_size % 4 != 0 || c.index_kpool > MACINFER_GLM5_NEXT_MAX_KPOOL ||
        c.num_experts > MACINFER_GLM5_NEXT_ROUTER_THREADS ||
        c.experts_per_token > MACINFER_GLM5_NEXT_MAX_TOP_K || c.n_group > kMaxRouterGroups ||
        // The conv state keeps linear_conv_kernel - 1 rows, and encode_kda divides by that.
        c.linear_conv_kernel < 2) {
        return fail(ErrorCode::Unsupported,
                    "GLM-5.3-Flash kernels cannot run this config (hc_mult={}, kda_dim={}, "
                    "kv_lora={}, experts={}/{}, n_group={}, conv_kernel={})",
                    c.hc_mult, c.linear_head_dim, c.kv_lora_rank, c.experts_per_token,
                    c.num_experts, c.n_group, c.linear_conv_kernel);
    }
    auto impl = std::make_unique<Impl>();
    impl->config = *config;
    impl->options = options;
    impl->options.max_context =
        std::min<std::int64_t>(options.max_context, config->max_position_embeddings);
    if (auto loaded = impl->load(model_dir); !loaded) {
        return std::unexpected(loaded.error());
    }
    return std::unique_ptr<GpuRunner>(new GpuRunner(std::move(impl)));
}

Result<std::span<const float>> GpuRunner::decode(std::int32_t token) {
    return impl_->decode(token);
}

Result<std::span<const float>> GpuRunner::prompt(std::span<const std::int32_t> tokens) {
    return impl_->prompt(tokens);
}

void GpuRunner::reset() {
    impl_->reset();
}

std::vector<std::byte> GpuRunner::save_rolling() const {
    return impl_->save_rolling();
}

Status GpuRunner::restore_rolling(std::span<const std::byte> bytes, std::int64_t position) {
    return impl_->restore_rolling(bytes, position);
}

std::uint64_t GpuRunner::entry_bytes(std::int64_t from, std::int64_t to) const {
    return impl_->entry_bytes(from, to);
}

Status GpuRunner::save_entries(std::int64_t from, std::int64_t to, std::span<std::byte> out) const {
    return impl_->save_entries(from, to, out);
}

Status GpuRunner::restore_entries(std::int64_t from, std::int64_t to,
                                  std::span<const std::byte> in) {
    return impl_->restore_entries(from, to, in);
}

std::int64_t GpuRunner::position() const {
    return impl_->position;
}

std::int64_t GpuRunner::max_context() const {
    return impl_->options.max_context;
}

const Glm5NextConfig& GpuRunner::config() const {
    return impl_->config;
}

std::uint64_t GpuRunner::fixed_bytes() const {
    return impl_->fixed;
}

std::uint64_t GpuRunner::cache_bytes() const {
    return impl_->store->pool().live_bytes();
}

std::vector<experts::CacheShrink> GpuRunner::take_cache_shrinks() {
    return impl_->cache_watch ? impl_->cache_watch->take_shrinks()
                              : std::vector<experts::CacheShrink>{};
}

experts::StoreStats GpuRunner::store_stats() const {
    return impl_->store->stats();
}

DecodeProfile GpuRunner::profile() const {
    DecodeProfile p = impl_->profile;
    const metal::QueueStats now = impl_->queue->stats();
    p.gpu_busy_seconds = now.gpu_busy_s - impl_->profile_start.gpu_busy_s;
    return p;
}

void GpuRunner::reset_profile() {
    impl_->profile = {};
    impl_->profile_start = impl_->queue->stats();
}

} // namespace macinfer::glm5_next
