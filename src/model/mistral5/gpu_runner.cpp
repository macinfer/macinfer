// Mistral 5 decode and prompt passes on the GPU (model/mistral5/gpu_runner.hpp; design doc:
// Expert streaming, Kernels).
#include "model/mistral5/gpu_runner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/metallib_path.hpp"
#include "core/quant.hpp"
#include "core/safetensors.hpp"
#include "kernels/mistral5_params.h"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/dispatch.hpp"
#include "metal/foundation.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"
#include "metal/timestamps.hpp"
#include "model/mistral5/weights.hpp"
#include "model/tensor_store.hpp"

namespace macinfer::mistral5 {
namespace {

using namespace kernels;
using Address = MTL::GPUAddress;
using Encoder = MTL4::ComputeCommandEncoder;
using Table = MTL4::ArgumentTable;

constexpr std::size_t kThreads = MACINFER_MISTRAL5_THREADS;
constexpr std::size_t kRowsPerGroup = MACINFER_MISTRAL5_ROWS_PER_GROUP;
constexpr std::size_t kMatmulTileTokens = MACINFER_MISTRAL5_MATMUL_TILE_TOKENS;
constexpr std::size_t kMatmulTileOutputs = MACINFER_MISTRAL5_MATMUL_TILE_OUTPUTS;
constexpr std::size_t kMatmulThreads = MACINFER_MISTRAL5_MATMUL_THREADS;
constexpr std::uint64_t kArenaChunk = std::uint64_t{1} << 30;
constexpr std::uint64_t kMargin = std::uint64_t{2} << 30;
constexpr std::size_t kWideRows = 256;
constexpr std::size_t kCachedWordsPerLayer =
    (MACINFER_MISTRAL5_MAX_EXPERTS + 31) / 32; // 32 uint32 words = 1024 bits
constexpr std::chrono::microseconds kPollSpin{200};
constexpr std::chrono::seconds kWaitTimeout{30};
constexpr std::chrono::seconds kSettleTimeout{30};
constexpr int kDefaultPrefetchGuesses = 6;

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

std::size_t align256(std::size_t bytes) {
    return (bytes + 255) / 256 * 256;
}

struct GpuMatrix {
    Address address = 0;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

struct GpuWideConn {
    Address read_logit = 0;
    Address write_logit = 0;
    Address retention_logit = 0;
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
    throw "unknown compile-time kernel name";
}

constexpr std::array<std::string_view, 37> kKernelNames{{
    "mistral5_accum_experts_norm_f16",
    "mistral5_add",
    "mistral5_clamped_relu2",
    "mistral5_clamped_relu2_f16_pass",
    "mistral5_conv_pass",
    "mistral5_conv_step",
    "mistral5_embed_pass",
    "mistral5_experts_reduce_norm",
    "mistral5_experts_w1_relu2",
    "mistral5_experts_w2_ranked",
    "mistral5_gather_to_f16",
    "mistral5_gdp_pass",
    "mistral5_gdp_step",
    "mistral5_indexer_scores",
    "mistral5_indexer_scores_pass",
    "mistral5_layer_norm",
    "mistral5_layer_norm_pass",
    "mistral5_matmul_bf16",
    "mistral5_matmul_bf16_f32",
    "mistral5_matmul_mxfp4",
    "mistral5_matvec_bf16",
    "mistral5_matvec_bf16_4row",
    "mistral5_matvec_bf16_wide",
    "mistral5_rms_norm",
    "mistral5_router",
    "mistral5_sparse_mqa_attention",
    "mistral5_sparse_mqa_merge",
    "mistral5_sparse_mqa_pass_dense",
    "mistral5_sparse_mqa_pass_sparse",
    "mistral5_sparse_mqa_split",
    "mistral5_store_kv_idx",
    "mistral5_topk",
    "mistral5_topk_pass",
    "mistral5_wide_read_norm",
    "mistral5_wide_read_norm_pass",
    "mistral5_wide_write",
    "mistral5_wide_write_pass",
}};

struct KernelId {
    std::uint8_t index;
    consteval KernelId(const char* name) : index(find_table_index(kKernelNames, name)) {}
};

struct GpuBlock {
    GpuWideConn attn_conn;
    Address attention_norm = 0;

    // GDP
    GpuMatrix gdp_wq, gdp_wk, gdp_wv, gdp_wo_gate, gdp_w_decay, gdp_w_beta, gdp_wo;
    Address gdp_conv = 0, gdp_a_log = 0, gdp_dt_bias = 0, gdp_o_norm = 0;
    GpuBuf conv_state;
    GpuBuf gdp_state;

    // Sparse MQA + DSA indexer (bfloat16 caches)
    GpuMatrix attn_wq, attn_wk, attn_wv, attn_wo;
    Address idx_q_norm_w = 0, idx_q_norm_b = 0;
    GpuMatrix idx_wq_b, idx_wk, idx_weights_proj;
    Address idx_k_norm_w = 0, idx_k_norm_b = 0;
    GpuBuf k_cache;
    GpuBuf v_cache;
    GpuBuf idx_k_cache;

    // Optional FFN
    GpuWideConn ffn_conn;
    Address ffn_norm = 0;

    // Dense FFN
    GpuMatrix dense_w1, dense_w2;

    // Latent shortcut MoE
    Address shortcut_read_logit = 0;
    Address shortcut_pre_norm = 0;
    GpuMatrix router;
    Address router_bias = 0;
    std::vector<float> router_bias_cpu;
    GpuMatrix down_proj;
    Address latent_norm = 0;
    GpuMatrix up_proj;
    GpuMatrix shared_w1, shared_w2;
    int expert_layer_idx = -1;
};

struct PromptWorkspace {
    std::uint8_t* cpu_base = nullptr;
    Address gpu_base = 0;
    std::size_t total_bytes = 0;

    std::uint8_t* embed_rows_cpu = nullptr;
    Address embed_rows = 0;
    Address streams_a = 0;
    Address streams_b = 0;
    Address normed_f32 = 0;
    Address normed_f16 = 0;
    Address shortcut_f32 = 0;
    Address shortcut_f16 = 0;
    Address block_out = 0;
    Address shared_y = 0;
    Address routed_latent = 0;
    Address router_logits = 0;
    float* guess_logits_cpu = nullptr;
    Address guess_logits = 0;
    std::int32_t* picked_cpu = nullptr;
    Address picked = 0;
    Address weights = 0;
    std::int32_t* gather_tok_cpu = nullptr;
    Address gather_tok = 0;
    std::int32_t* tok_slot_cpu = nullptr;
    Address tok_slot = 0;

    // Phase-reused scratch base (GDP, Sparse MQA, Dense/Shared FFN, or Grouped MoE).
    Address phase_base = 0;
};

} // namespace

struct GpuRunner::Impl {
    Mistral5Config config;
    GpuRunnerOptions options;
    std::optional<metal::Device> device;
    std::optional<metal::PipelineCache> pipelines;
    std::array<MTL::ComputePipelineState*, kKernelNames.size()> kernel_pipes{};
    std::optional<metal::CommandQueue> queue;
    std::optional<metal::CommandQueue> awake_queue;
    std::optional<metal::ResidencySet> residency;
    std::array<std::optional<metal::ParamArena>, 2> arenas;
    metal::ParamArena* cur_params = nullptr;
    NS::SharedPtr<MTL::SharedEvent> gate_event;
    std::uint64_t gate_value = 0;
    NS::SharedPtr<Table> table;
    NS::SharedPtr<Table> awake_table;
    std::vector<NS::SharedPtr<MTL::Buffer>> buffers;
    std::vector<NS::SharedPtr<MTL::Buffer>> arena_chunks;
    std::uint64_t arena_used = 0;
    std::uint64_t remaining_arena_bytes = 0;
    std::uint64_t fixed = 0;

    FileMaps maps;
    std::optional<SafetensorsFile> fixed_file;
    std::vector<BlockWeightStore> block_stores;
    std::optional<ModelWeightStore> model_store;

    std::vector<GpuBlock> blocks;
    std::vector<int> moe_blocks;
    const std::uint8_t* embed_ptr = nullptr;
    std::optional<File> embed_file;
    std::uint64_t embed_file_offset = 0;
    std::vector<std::uint8_t> embed_fallback;
    Address readout_logit = 0;
    Address final_norm = 0;
    GpuMatrix lm_head;
    std::unique_ptr<experts::ExpertStore> store;
    std::array<std::uint64_t, kExpertParts.size()> expert_offsets{};
    std::optional<experts::CacheWatch> cache_watch;
    std::optional<experts::SlotLoan> held_loan;
    NS::SharedPtr<MTL::Buffer> temp_ws_buffer;
    std::size_t min_cache_slots = 0;
    bool use_prefetch = false;
    bool unsettled = false;

    // Shared indexer top-k and split-KV attention scratch buffers across Sparse MQA blocks.
    GpuBuf shared_scores;
    GpuBuf shared_positions;
    GpuBuf shared_partials;

    // Scratch buffers for single-token decode (disjoint between shortcut MoE and mixer branches).
    GpuBuf embed_row_buf;
    GpuBuf streams_a;
    GpuBuf streams_b;
    GpuBuf normed;
    GpuBuf shortcut_normed;
    GpuBuf guess_normed;
    GpuBuf routed_latent;
    GpuBuf router_logits;
    GpuBuf guess_logits;
    GpuBuf expert_mid;
    GpuBuf expert_ranked;
    GpuBuf block_out;
    GpuBuf shared_y;
    std::array<GpuBuf, 7> scratch{};
    GpuBuf experts_picked;
    GpuBuf expert_weights;
    GpuBuf guessed_picked;
    GpuBuf guessed_weights;
    GpuBuf cached_bits_buf;
    std::array<GpuBuf, 2> products_buf{};
    GpuBuf logits;
    GpuBuf zeros;

    std::vector<int> picked;
    std::vector<int> guesses;
    std::vector<std::pair<std::uint64_t, double>> allowed_submits;
    std::int64_t position = 0;
    DecodeProfile profile;
    metal::QueueStats profile_start;

    ~Impl() { (void)settle(); }

    static Address addr(const GpuBuf& b, std::size_t floats = 0) {
        return b.address + floats * sizeof(float);
    }

    // new_shared_buffer returns zeroed memory from Metal; avoid redundant host memset on large
    // write-before-read KV and scratch allocations.
    Result<MTL::Buffer*> new_buffer(std::size_t bytes, const char* label) {
        auto made = device->new_shared_buffer(std::max<std::size_t>(bytes, 16), label);
        if (!made) {
            return forward_error(made);
        }
        residency->add(made->get());
        buffers.push_back(std::move(*made));
        fixed += buffers.back()->length();
        return buffers.back().get();
    }

    Result<Address> place(std::span<const std::uint8_t> bytes, std::uint8_t** host_out = nullptr) {
        const std::uint64_t size = (bytes.size() + 255) / 256 * 256;
        if (arena_chunks.empty() || arena_used + size > arena_chunks.back()->length()) {
            const std::uint64_t want = remaining_arena_bytes >= size ? remaining_arena_bytes : size;
            const std::uint64_t chunk = std::max(std::min(kArenaChunk, want), size);
            auto made =
                device->new_shared_buffer(static_cast<std::size_t>(chunk), "mistral5 weights");
            if (!made) {
                return forward_error(made);
            }
            residency->add(made->get());
            fixed += (*made)->length();
            arena_chunks.push_back(std::move(*made));
            arena_used = 0;
        }
        MTL::Buffer* chunk = arena_chunks.back().get();
        auto* dst = static_cast<std::uint8_t*>(chunk->contents()) + arena_used;
        std::memcpy(dst, bytes.data(), bytes.size());
        if (host_out != nullptr) {
            *host_out = dst;
        }
        const Address address = chunk->gpuAddress() + arena_used;
        arena_used += size;
        remaining_arena_bytes = remaining_arena_bytes > size ? (remaining_arena_bytes - size) : 0;
        return address;
    }

    Result<GpuMatrix> place_dedicated(const Bf16Matrix& m, const char* label,
                                      std::uint8_t** host_out = nullptr) {
        const std::size_t size = std::max<std::size_t>((m.bytes.size() + 255) / 256 * 256, 16);
        auto made = device->new_shared_buffer(size, label);
        if (!made) {
            return forward_error(made);
        }
        auto* dst = static_cast<std::uint8_t*>((*made)->contents());
        std::memcpy(dst, m.bytes.data(), m.bytes.size());
        if (host_out != nullptr) {
            *host_out = dst;
        }
        const Address address = (*made)->gpuAddress();
        residency->add(made->get());
        fixed += (*made)->length();
        arena_chunks.push_back(std::move(*made));
        return GpuMatrix{.address = address, .rows = m.rows, .cols = m.cols};
    }

    Result<Address> place(std::span<const float> values) {
        if (values.empty()) {
            return Address{0};
        }
        return place(
            std::span(reinterpret_cast<const std::uint8_t*>(values.data()), values.size_bytes()));
    }

    Result<GpuMatrix> place(const Bf16Matrix& m, std::uint8_t** host_out = nullptr) {
        auto address = place(m.bytes, host_out);
        if (!address) {
            return forward_error(address);
        }
        return GpuMatrix{.address = *address, .rows = m.rows, .cols = m.cols};
    }

    Result<GpuWideConn> place(const WideConnectionWeights& c) {
        auto r = place(c.read_logit);
        auto w = place(c.write_logit);
        auto ret = place(c.retention_logit);
        if (!r || !w || !ret) {
            return fail(ErrorCode::OutOfMemory, "cannot place wide residual weights");
        }
        return GpuWideConn{.read_logit = *r, .write_logit = *w, .retention_logit = *ret};
    }

    template <class T> Address param(const T& value) {
        auto address = cur_params->push(value);
        return address ? *address : 0;
    }

    void reset_arena0_if_idle() {
        cur_params = &*arenas[0];
        if (queue->completed_value() == queue->last_submitted_value()) {
            cur_params->reset();
        }
    }

    void step(Encoder* e, KernelId id, std::initializer_list<Address> args, std::size_t groups,
              std::size_t threads, bool barrier = true) {
        metal::dispatch(e, table.get(), kernel_pipes[id.index], args, groups, threads);
        if (barrier) {
            metal::barrier(e);
        }
    }

    void step_2d(Encoder* e, KernelId id, std::initializer_list<Address> args, MTL::Size groups,
                 std::size_t threads, bool barrier = true) {
        metal::dispatch(e, table.get(), kernel_pipes[id.index], args, groups, threads);
        if (barrier) {
            metal::barrier(e);
        }
    }

    void matvec(Encoder* e, const GpuMatrix& m, Address x, Address y, bool barrier = true) {
        const Mistral5MatvecParams p{.rows = u32(m.rows), .cols = u32(m.cols)};
        if (m.rows <= kWideRows) {
            step(e, "mistral5_matvec_bf16_wide", {m.address, x, y, param(p)}, m.rows, kThreads,
                 barrier);
        } else if (m.rows >= 1024 && (m.cols % 4) == 0) {
            step(e, "mistral5_matvec_bf16_4row", {m.address, x, y, param(p)},
                 groups_of(m.rows, kRowsPerGroup * 4), kThreads, barrier);
        } else {
            step(e, "mistral5_matvec_bf16", {m.address, x, y, param(p)},
                 groups_of(m.rows, kRowsPerGroup), kThreads, barrier);
        }
    }

    void matmul_bf16(Encoder* e, const GpuMatrix& m, Address x_f16, Address y_f32,
                     std::size_t tokens, bool barrier = true) {
        const Mistral5MatmulParams p{
            .rows = u32(m.rows),
            .cols = u32(m.cols),
            .tokens = u32(tokens),
            .x_stride = u32(m.cols),
            .y_stride = u32(m.rows),
            .pad = 0,
        };
        const MTL::Size grid = MTL::Size::Make(groups_of(m.rows, kMatmulTileOutputs),
                                               groups_of(tokens, kMatmulTileTokens), 1);
        step_2d(e, "mistral5_matmul_bf16", {x_f16, m.address, y_f32, param(p)}, grid,
                kMatmulThreads, barrier);
    }

    void matmul_bf16_f32(Encoder* e, const GpuMatrix& m, Address x_f32, Address y_f32,
                         std::size_t tokens, bool barrier = true) {
        const Mistral5MatmulParams p{
            .rows = u32(m.rows),
            .cols = u32(m.cols),
            .tokens = u32(tokens),
            .x_stride = u32(m.cols),
            .y_stride = u32(m.rows),
            .pad = 0,
        };
        const MTL::Size grid = MTL::Size::Make(groups_of(m.rows, kMatmulTileOutputs),
                                               groups_of(tokens, kMatmulTileTokens), 1);
        step_2d(e, "mistral5_matmul_bf16_f32", {x_f32, m.address, y_f32, param(p)}, grid,
                kMatmulThreads, barrier);
    }

    void matmul_mxfp4(Encoder* e, Address codes, Address scales, std::size_t rows, std::size_t cols,
                      Address x_f16, Address y_f32, std::size_t tokens, bool barrier = true) {
        const Mistral5MatmulParams p{
            .rows = u32(rows),
            .cols = u32(cols),
            .tokens = u32(tokens),
            .x_stride = u32(cols),
            .y_stride = u32(rows),
            .pad = 0,
        };
        const MTL::Size grid = MTL::Size::Make(groups_of(rows, kMatmulTileOutputs),
                                               groups_of(tokens, kMatmulTileTokens), 1);
        step_2d(e, "mistral5_matmul_mxfp4", {x_f16, codes, scales, y_f32, param(p)}, grid,
                kMatmulThreads, barrier);
    }

    void layer_norm(Encoder* e, Address x, Address weight, Address bias, Address out,
                    std::size_t size, float eps, bool barrier = true) {
        const Mistral5NormParams p{.size = u32(size), .eps = eps};
        step(e, "mistral5_layer_norm", {x, weight, bias, out, param(p)}, 1, kThreads, barrier);
    }

    void wide_read_norm(Encoder* e, Address streams, Address read_logit, Address norm_weight,
                        Address out, bool barrier = true) {
        const Mistral5WideReadNormParams p{
            .hidden = u32(config.hidden_size),
            .num_streams = u32(config.num_residual_streams),
            .eps = config.rms_norm_eps,
            .pad = 0,
        };
        step(e, "mistral5_wide_read_norm", {streams, read_logit, norm_weight, out, param(p)}, 1,
             kThreads, barrier);
    }

    void wide_write(Encoder* e, Address cur_streams, Address update, Address extra_update,
                    const GpuWideConn& conn, Address next_streams, bool has_extra,
                    bool barrier = true) {
        const Mistral5WideWriteParams p{
            .hidden = u32(config.hidden_size),
            .num_streams = u32(config.num_residual_streams),
            .max_forget = config.wide_residual_max_forget,
            .has_extra = has_extra ? 1u : 0u,
        };
        step(e, "mistral5_wide_write",
             {cur_streams, update, extra_update, conn.write_logit, conn.retention_logit,
              next_streams, param(p)},
             groups_of(sz(config.hidden_size), kThreads), kThreads, barrier);
    }

    Status copy_embed_rows(std::span<const std::int32_t> tokens, std::uint8_t* dst) const {
        const std::size_t row_bytes = sz(config.hidden_size) * sizeof(std::uint16_t);
        if (embed_ptr != nullptr) {
            for (std::size_t t = 0; t < tokens.size(); ++t) {
                const auto id = static_cast<std::size_t>(tokens[t]);
                std::memcpy(dst + t * row_bytes, embed_ptr + id * row_bytes, row_bytes);
            }
            return {};
        }
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            const auto off = embed_file_offset + static_cast<std::uint64_t>(tokens[t]) * row_bytes;
            auto out = std::span(reinterpret_cast<std::byte*>(dst + t * row_bytes), row_bytes);
            if (auto s = embed_file->read_exact(off, out); !s) {
                return s;
            }
        }
        return {};
    }

    void encode_embed(Encoder* e, Address embed_rows_addr, Address dst_streams, std::size_t tokens,
                      bool barrier = true) {
        const std::size_t hidden = sz(config.hidden_size);
        const std::size_t width = (hidden % 4 == 0) ? (hidden / 4) : hidden;
        const Mistral5EmbedPassParams p{
            .hidden = u32(hidden),
            .num_streams = u32(config.num_residual_streams),
            .tokens = u32(tokens),
            .pad = 0,
        };
        const MTL::Size grid = MTL::Size::Make(groups_of(width, 64), tokens, 1);
        step_2d(e, "mistral5_embed_pass", {embed_rows_addr, dst_streams, param(p)}, grid, 64,
                barrier);
    }

    void encode_dense_ffn(Encoder* e, const GpuMatrix& w1, const GpuMatrix& w2, Address x,
                          Address out, bool barrier = true) {
        matvec(e, w1, x, addr(scratch[0]));
        const Mistral5ClampedRelu2Params rp{
            .count = u32(w1.rows),
            .clamp_scale = config.clamp_scale,
        };
        step(e, "mistral5_clamped_relu2", {addr(scratch[0]), param(rp)},
             groups_of(w1.rows, kThreads), kThreads);
        matvec(e, w2, addr(scratch[0]), out, barrier);
    }

    void encode_gdp(Encoder* e, const GpuBlock& g, std::int64_t pos, Address x, Address out) {
        // Project all six x-dependent inputs in one wave to keep x hot in L2 cache.
        matvec(e, g.gdp_wq, x, addr(scratch[0]), false);
        matvec(e, g.gdp_wk, x, addr(scratch[1]), false);
        matvec(e, g.gdp_wv, x, addr(scratch[2]), false);
        matvec(e, g.gdp_wo_gate, x, addr(scratch[3]), false);
        matvec(e, g.gdp_w_decay, x, addr(scratch[4]), false);
        matvec(e, g.gdp_w_beta, x, addr(scratch[5]), true);

        const std::uint32_t state_rows = u32(config.gdp_conv_kernel - 1);
        const std::uint32_t head = static_cast<std::uint32_t>(pos % state_rows);
        const Mistral5ConvParams cp{
            .q_width = u32(config.gdp_q_dim()),
            .k_width = u32(config.gdp_k_dim()),
            .v_width = u32(config.gdp_v_dim()),
            .taps = u32(config.gdp_conv_kernel),
            .state_rows = state_rows,
            .head = head,
        };
        const std::size_t channels = sz(config.gdp_conv_channels());
        step(e, "mistral5_conv_step",
             {addr(scratch[0]), addr(scratch[1]), addr(scratch[2]), addr(g.conv_state), g.gdp_conv,
              addr(scratch[6]), param(cp)},
             groups_of(channels, kThreads), kThreads, true);

        const Mistral5GdpParams gp{
            .heads = u32(config.gdp_num_v_heads),
            .k_dim = u32(config.gdp_qk_head_dim),
            .v_dim = u32(config.gdp_v_head_dim),
            .num_householder = u32(config.gdp_num_householder),
            .has_lower_bound = config.gdp_decay_lower_bound.has_value() ? 1u : 0u,
            .lower_bound = config.gdp_decay_lower_bound.value_or(0.0f),
            .eps = config.rms_norm_eps,
            .pad = 0,
        };
        step(e, "mistral5_gdp_step",
             {addr(scratch[6]), addr(scratch[3]), addr(scratch[4]), addr(scratch[5]), g.gdp_a_log,
              g.gdp_dt_bias, g.gdp_o_norm, addr(g.gdp_state), addr(scratch[0]), param(gp)},
             sz(config.gdp_num_v_heads), MACINFER_MISTRAL5_GDP_THREADS);

        matvec(e, g.gdp_wo, addr(scratch[0]), out);
    }

    void encode_sparse_mqa(Encoder* e, const GpuBlock& g, bool has_indexer, std::int64_t pos,
                           Address x, Address out) {
        const std::size_t positions = static_cast<std::size_t>(pos + 1);
        const std::size_t head_dim = sz(config.head_dim);
        const std::size_t idx_dim = sz(config.index_head_dim);
        const bool need_sparse = has_indexer && positions > sz(config.index_topk);

        matvec(e, g.attn_wq, x, addr(scratch[0]), false);
        matvec(e, g.attn_wk, x, addr(scratch[1]), false);
        matvec(e, g.attn_wv, x, addr(scratch[2]), !has_indexer);

        if (has_indexer) {
            if (need_sparse) {
                layer_norm(e, x, g.idx_q_norm_w, g.idx_q_norm_b, addr(scratch[3]),
                           sz(config.hidden_size), config.indexer_norm_eps, false);
                matvec(e, g.idx_wk, x, addr(scratch[4]), false);
                matvec(e, g.idx_weights_proj, x, addr(scratch[5]), true);

                matvec(e, g.idx_wq_b, addr(scratch[3]), addr(scratch[6]), true);
                layer_norm(e, addr(scratch[4]), g.idx_k_norm_w, g.idx_k_norm_b, addr(scratch[3]),
                           idx_dim, config.indexer_norm_eps, true);
            } else {
                matvec(e, g.idx_wk, x, addr(scratch[4]), true);
                layer_norm(e, addr(scratch[4]), g.idx_k_norm_w, g.idx_k_norm_b, addr(scratch[3]),
                           idx_dim, config.indexer_norm_eps, true);
            }
        }

        const Mistral5StoreKvParams sp{
            .head_dim = u32(head_dim),
            .index_dim = u32(idx_dim),
            .position = static_cast<std::uint32_t>(pos),
            .has_indexer = has_indexer ? 1u : 0u,
            .tokens = 1u,
            .pad = 0,
        };
        const std::size_t store_n = has_indexer ? std::max(head_dim, idx_dim) : head_dim;
        step(e, "mistral5_store_kv_idx",
             {addr(scratch[1]), addr(scratch[2]), has_indexer ? addr(scratch[3]) : zeros.address,
              addr(g.k_cache), addr(g.v_cache), has_indexer ? addr(g.idx_k_cache) : zeros.address,
              param(sp)},
             groups_of(store_n, kThreads), kThreads);

        std::size_t count = positions;
        std::uint32_t use_picked = 0;
        if (need_sparse) {
            count = sz(config.index_topk);
            use_picked = 1u;
            const Mistral5IndexScoreParams ip{
                .positions = u32(positions),
                .index_heads = u32(config.index_heads),
                .index_dim = u32(idx_dim),
                .pad = 0,
            };
            step(e, "mistral5_indexer_scores",
                 {addr(scratch[6]), addr(scratch[5]), addr(g.idx_k_cache), addr(shared_scores),
                  param(ip)},
                 groups_of(positions, kThreads / 32), kThreads);

            const Mistral5TopkParams tp{
                .positions = u32(positions),
                .topk = u32(config.index_topk),
            };
            step(e, "mistral5_topk", {addr(shared_scores), addr(shared_positions), param(tp)}, 1,
                 MACINFER_MISTRAL5_TOPK_THREADS);
        }

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        if (head_dim == MACINFER_MISTRAL5_SPLIT_DIM &&
            (sz(config.num_heads) % MACINFER_MISTRAL5_SPLIT_HEAD_GROUP) == 0 && count > 0) {
            constexpr std::size_t kMaxChunks = MACINFER_MISTRAL5_SPLIT_MAX_CHUNKS;
            const std::size_t chunk_size = std::max<std::size_t>(
                MACINFER_MISTRAL5_SPLIT_CHUNK, (count + kMaxChunks - 1) / kMaxChunks);
            const std::size_t chunks = (count + chunk_size - 1) / chunk_size;
            const Mistral5AttnSplitParams sp_split{
                .heads = u32(config.num_heads),
                .count = u32(count),
                .chunks = u32(chunks),
                .chunk = u32(chunk_size),
                .scale = attn_scale,
                .use_picked = use_picked,
            };
            const MTL::Size split_grid = MTL::Size::Make(
                sz(config.num_heads) / MACINFER_MISTRAL5_SPLIT_HEAD_GROUP, chunks, 1);
            step_2d(e, "mistral5_sparse_mqa_split",
                    {addr(scratch[0]), addr(g.k_cache), addr(g.v_cache),
                     use_picked != 0 ? addr(shared_positions) : zeros.address,
                     addr(shared_partials), param(sp_split)},
                    split_grid, kThreads, true);

            const Mistral5AttnMergeParams mp{
                .heads = u32(config.num_heads),
                .chunks = u32(chunks),
            };
            step(e, "mistral5_sparse_mqa_merge",
                 {addr(shared_partials), addr(scratch[1]), param(mp)}, sz(config.num_heads), 32,
                 true);
        } else {
            const Mistral5AttnParams ap{
                .heads = u32(config.num_heads),
                .head_dim = u32(head_dim),
                .count = u32(count),
                .scale = attn_scale,
                .use_picked = use_picked,
                .pad = 0,
            };
            step(e, "mistral5_sparse_mqa_attention",
                 {addr(scratch[0]), addr(g.k_cache), addr(g.v_cache),
                  use_picked != 0 ? addr(shared_positions) : zeros.address, addr(scratch[1]),
                  param(ap)},
                 sz(config.num_heads), kThreads);
        }

        matvec(e, g.attn_wo, addr(scratch[1]), out);
    }

    Address cached_bits_addr(int expert_layer_idx) const {
        if (options.cache_bonus <= 0.0f || !store || expert_layer_idx < 0) {
            return zeros.address;
        }
        const std::size_t layer_off =
            static_cast<std::size_t>(expert_layer_idx) * kCachedWordsPerLayer;
        return cached_bits_buf.address + layer_off * sizeof(std::uint32_t);
    }

    Address write_cached_bits(int expert_layer_idx) {
        if (options.cache_bonus <= 0.0f || !store || expert_layer_idx < 0) {
            return zeros.address;
        }
        const std::vector<bool> resident = store->cached(expert_layer_idx);
        const std::size_t layer_off =
            static_cast<std::size_t>(expert_layer_idx) * kCachedWordsPerLayer;
        auto* words = static_cast<std::uint32_t*>(cached_bits_buf->contents()) + layer_off;
        std::memset(words, 0, kCachedWordsPerLayer * sizeof(std::uint32_t));
        for (std::size_t e = 0; e < resident.size(); ++e) {
            if (resident[e]) {
                words[e >> 5] |= (std::uint32_t{1} << (e & 31u));
            }
        }
        return cached_bits_buf.address + layer_off * sizeof(std::uint32_t);
    }

    // Encodes the post-mixer shared expert, shortcut down_proj, router, and next-MoE prefetch
    // guess in parallel waves across disjoint buffers inside the block's single command buffer.
    void encode_moe_pre_acquire(Encoder* enc, int b, int next_moe, Address cur_streams) {
        const GpuBlock& g = blocks[sz(b)];

        wide_read_norm(enc, cur_streams, g.ffn_conn.read_logit, g.ffn_norm, addr(normed),
                       next_moe < 0);
        if (next_moe >= 0) {
            const GpuBlock& ng = blocks[sz(next_moe)];
            wide_read_norm(enc, cur_streams, ng.shortcut_read_logit, ng.shortcut_pre_norm,
                           addr(guess_normed), true);
        }

        matvec(enc, g.shared_w1, addr(normed), addr(scratch[0]), false);
        matvec(enc, g.down_proj, addr(shortcut_normed), addr(routed_latent), false);
        matvec(enc, g.router, addr(shortcut_normed), addr(router_logits), next_moe < 0);
        if (next_moe >= 0) {
            const GpuBlock& ng = blocks[sz(next_moe)];
            matvec(enc, ng.router, addr(guess_normed), addr(guess_logits), true);
        }

        const Mistral5ClampedRelu2Params srp{
            .count = u32(g.shared_w1.rows),
            .clamp_scale = config.clamp_scale,
        };
        step(enc, "mistral5_clamped_relu2", {addr(scratch[0]), param(srp)},
             groups_of(g.shared_w1.rows, kThreads), kThreads, false);

        const bool use_bonus = options.cache_bonus > 0.0f && store != nullptr;
        const bool gpu_guess_router = (next_moe >= 0) && !use_bonus;
        const Address bits_addr = cached_bits_addr(g.expert_layer_idx);
        const Mistral5RouterParams rp{
            .num_experts = u32(config.num_experts),
            .topk = u32(config.experts_per_token),
            .has_bias = g.router_bias != 0 ? 1u : 0u,
            .bias_on_logits = config.router_bias_space == RouterBiasSpace::Logit ? 1u : 0u,
            .routed_scale = config.routed_scaling_factor,
            .cache_bonus = use_bonus ? options.cache_bonus : 0.0f,
            .has_cached_bits = use_bonus ? 1u : 0u,
            .tokens = 1u,
        };
        step(enc, "mistral5_router",
             {addr(router_logits), g.router_bias != 0 ? g.router_bias : zeros.address,
              addr(experts_picked), addr(expert_weights), bits_addr, param(rp)},
             1, 32, !gpu_guess_router);

        if (gpu_guess_router) {
            const GpuBlock& ng = blocks[sz(next_moe)];
            const Mistral5RouterParams nrp{
                .num_experts = u32(config.num_experts),
                .topk = u32(config.experts_per_token),
                .has_bias = ng.router_bias != 0 ? 1u : 0u,
                .bias_on_logits = config.router_bias_space == RouterBiasSpace::Logit ? 1u : 0u,
                .routed_scale = config.routed_scaling_factor,
                .cache_bonus = 0.0f,
                .has_cached_bits = 0u,
                .tokens = 1u,
            };
            step(enc, "mistral5_router",
                 {addr(guess_logits), ng.router_bias != 0 ? ng.router_bias : zeros.address,
                  addr(guessed_picked), addr(guessed_weights), zeros.address, param(nrp)},
                 1, 32, true);
        }

        matvec(enc, g.shared_w2, addr(scratch[0]), addr(shared_y), false);
    }

    // Sends a zero-count kernel on awake_queue only while a gated command buffer waits on the main
    // queue, avoiding the 90 ms ungated dual-queue launch delay (ADR-051).
    void ping_gpu() {
        if (!awake_queue || !awake_table) {
            return;
        }
        auto ping = awake_queue->begin("mistral5 keep awake");
        if (!ping) {
            return;
        }
        const Address z = zeros.address;
        metal::dispatch(ping->compute(), awake_table.get(),
                        kernel_pipes[KernelId("mistral5_add").index], {z, z, z, z}, 1, 32);
        (void)awake_queue->submit(*ping);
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
        for (std::size_t i = 0; i < kKernelNames.size(); ++i) {
            auto p = pipelines->get(kKernelNames[i]);
            if (!p) {
                return forward_error(p, std::format("pipeline {}", kKernelNames[i]));
            }
            kernel_pipes[i] = *p;
        }
        auto made_queue = metal::CommandQueue::create(*device, "mistral5");
        if (!made_queue) {
            return forward_error(made_queue);
        }
        queue.emplace(std::move(*made_queue));
        if (auto made_awake = metal::CommandQueue::create(*device, "mistral5 awake")) {
            awake_queue.emplace(std::move(*made_awake));
        }
        auto made_residency = metal::ResidencySet::create(*device, "mistral5");
        if (!made_residency) {
            return forward_error(made_residency);
        }
        residency.emplace(std::move(*made_residency));

        for (auto& arena : arenas) {
            auto made_params = metal::ParamArena::create(*device, 4u << 20, "mistral5 params");
            if (!made_params) {
                return forward_error(made_params);
            }
            arena.emplace(std::move(*made_params));
            residency->add(arena->buffer());
        }
        cur_params = &*arenas[0];
        gate_event = NS::TransferPtr(device->get()->newSharedEvent());
        if (!gate_event) {
            return fail(ErrorCode::Metal, "cannot create mistral5 gate event");
        }
        gate_event->setSignaledValue(0);
        auto made_table = metal::new_argument_table(*device);
        if (!made_table) {
            return forward_error(made_table);
        }
        table = std::move(*made_table);
        if (awake_queue) {
            if (auto made_awake_table = metal::new_argument_table(*device)) {
                awake_table = std::move(*made_awake_table);
            }
        }

        const auto repack = model_dir / "macinfer";
        const auto fixed_path = repack / "fixed.safetensors";
        auto fixed_open = SafetensorsFile::open(fixed_path);
        if (!fixed_open) {
            return forward_error(fixed_open);
        }
        fixed_file.emplace(std::move(*fixed_open));

        const auto lookup = lookup_in(*fixed_file);
        for (int b = 0; b < config.num_blocks; ++b) {
            auto loaded = BlockWeightStore::load(lookup, config, b, &maps, nullptr,
                                                 /*load_experts=*/false);
            if (!loaded) {
                return forward_error(loaded);
            }
            block_stores.push_back(std::move(*loaded));
        }
        auto model_load = ModelWeightStore::load(lookup, config, &maps);
        if (!model_load) {
            return forward_error(model_load);
        }
        model_store.emplace(std::move(*model_load));

        if (auto placed = place_weights(fixed_path); !placed) {
            return placed;
        }
        // Release host-side F32 weight copies, safetensors headers, and the fixed.safetensors
        // file mapping now that GPU tensors sit in wired Metal buffers and untied embeddings
        // read rows by offset through embed_file.
        block_stores.clear();
        block_stores.shrink_to_fit();
        model_store.reset();
        fixed_file.reset();
        maps = FileMaps{};

        if (auto made = make_state(); !made) {
            return made;
        }
        if (config.num_moe_blocks() > 0) {
            if (auto opened = open_store(repack); !opened) {
                return opened;
            }
        }
        residency->commit();
        queue->add_residency_set(*residency);
        if (awake_queue) {
            awake_queue->add_residency_set(*residency);
        }
        if (store) {
            queue->add_residency_set(store->pool().residency());
        }
        if (options.warm_up) {
            if (auto warmed = warm_up(); !warmed) {
                return warmed;
            }
        }
        if (options.shrink_cache && store) {
            cache_watch.emplace(options.memory_watch);
        }
        profile_start = queue->stats();
        return {};
    }

    Status warm_up() {
        cur_params = &*arenas[0];
        auto list = queue->begin("mistral5 warm up");
        if (!list) {
            return forward_error(list);
        }
        const Mistral5AddParams p{.count = 0};
        const Address z = zeros.address;
        step(list->compute(), "mistral5_add", {z, z, z, param(p)}, 1, 32, false);
        const std::uint64_t value = queue->submit(*list);
        if (!queue->wait(value, std::chrono::seconds(120))) {
            return fail(ErrorCode::Timeout, "warm-up command buffer did not finish in 120 s");
        }
        (void)queue->drain_timings_through(value);
        cur_params->reset();
        return {};
    }

    std::uint64_t measure_arena_bytes() const {
        const auto pad = [](std::size_t n) -> std::uint64_t {
            return n == 0 ? 0 : static_cast<std::uint64_t>((n + 255) / 256 * 256);
        };
        const auto f32 = [&](std::span<const float> s) { return pad(s.size_bytes()); };
        const auto bf16 = [&](const Bf16Matrix& m) { return pad(m.bytes.size()); };
        const auto conn = [&](const WideConnectionWeights& c) {
            return f32(c.read_logit) + f32(c.write_logit) + f32(c.retention_logit);
        };

        std::uint64_t total = 0;
        for (int b = 0; b < config.num_blocks; ++b) {
            const BlockSpec& spec = config.blocks[sz(b)];
            const BlockWeights& w = block_stores[sz(b)].weights();
            total += conn(w.attn_conn) + f32(w.attention_norm);
            if (spec.mixer == MixerKind::Gdp) {
                total += bf16(w.gdp.wq) + bf16(w.gdp.wk) + bf16(w.gdp.wv) + bf16(w.gdp.wo_gate) +
                         bf16(w.gdp.w_decay) + bf16(w.gdp.w_beta) + bf16(w.gdp.wo) +
                         f32(w.gdp.conv) + f32(w.gdp.a_log) + f32(w.gdp.dt_bias) +
                         f32(w.gdp.o_norm);
            } else {
                total += bf16(w.attn.wq) + bf16(w.attn.wk) + bf16(w.attn.wv) + bf16(w.attn.wo);
                if (spec.has_indexer) {
                    total += f32(w.attn.indexer_q_norm_weight) + f32(w.attn.indexer_q_norm_bias) +
                             bf16(w.attn.indexer_wq_b) + bf16(w.attn.indexer_wk) +
                             f32(w.attn.indexer_k_norm_weight) + f32(w.attn.indexer_k_norm_bias) +
                             bf16(w.attn.indexer_weights_proj);
                }
            }
            if (spec.ffn != FfnKind::None) {
                total += conn(w.ffn_conn) + f32(w.ffn_norm);
            }
            if (spec.ffn == FfnKind::Dense) {
                total += bf16(w.dense_ffn.w1) + bf16(w.dense_ffn.w2);
            } else if (spec.ffn == FfnKind::Moe) {
                total += f32(w.moe.shortcut_read_logit) + f32(w.moe.shortcut_pre_norm) +
                         bf16(w.moe.router) + f32(w.moe.router_bias) + bf16(w.moe.down_proj) +
                         f32(w.moe.latent_norm) + bf16(w.moe.up_proj) +
                         bf16(w.moe.shared_expert.w1) + bf16(w.moe.shared_expert.w2);
            }
        }
        total += f32(model_store->weights().readout_logit) + f32(model_store->weights().norm);
        return total;
    }

    Status place_weights(const std::filesystem::path& fixed_path) {
        remaining_arena_bytes = measure_arena_bytes();
        for (int b = 0; b < config.num_blocks; ++b) {
            const BlockSpec& spec = config.blocks[sz(b)];
            const BlockWeights& w = block_stores[sz(b)].weights();
            GpuBlock g;
            bool ok = true;
            const auto put_conn = [&](GpuWideConn& to, const WideConnectionWeights& from) {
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
            const auto put_f32 = [&](Address& to, std::span<const float> from) {
                auto p = place(from);
                ok = ok && p.has_value();
                if (p) {
                    to = *p;
                }
            };

            put_conn(g.attn_conn, w.attn_conn);
            put_f32(g.attention_norm, w.attention_norm);

            if (spec.mixer == MixerKind::Gdp) {
                put_bf16(g.gdp_wq, w.gdp.wq);
                put_bf16(g.gdp_wk, w.gdp.wk);
                put_bf16(g.gdp_wv, w.gdp.wv);
                put_bf16(g.gdp_wo_gate, w.gdp.wo_gate);
                put_bf16(g.gdp_w_decay, w.gdp.w_decay);
                put_bf16(g.gdp_w_beta, w.gdp.w_beta);
                put_bf16(g.gdp_wo, w.gdp.wo);
                put_f32(g.gdp_conv, w.gdp.conv);
                put_f32(g.gdp_a_log, w.gdp.a_log);
                put_f32(g.gdp_dt_bias, w.gdp.dt_bias);
                put_f32(g.gdp_o_norm, w.gdp.o_norm);
            } else {
                put_bf16(g.attn_wq, w.attn.wq);
                put_bf16(g.attn_wk, w.attn.wk);
                put_bf16(g.attn_wv, w.attn.wv);
                put_bf16(g.attn_wo, w.attn.wo);
                if (spec.has_indexer) {
                    put_f32(g.idx_q_norm_w, w.attn.indexer_q_norm_weight);
                    put_f32(g.idx_q_norm_b, w.attn.indexer_q_norm_bias);
                    put_bf16(g.idx_wq_b, w.attn.indexer_wq_b);
                    put_bf16(g.idx_wk, w.attn.indexer_wk);
                    put_f32(g.idx_k_norm_w, w.attn.indexer_k_norm_weight);
                    put_f32(g.idx_k_norm_b, w.attn.indexer_k_norm_bias);
                    put_bf16(g.idx_weights_proj, w.attn.indexer_weights_proj);
                }
            }

            if (spec.ffn != FfnKind::None) {
                put_conn(g.ffn_conn, w.ffn_conn);
                put_f32(g.ffn_norm, w.ffn_norm);
            }
            if (spec.ffn == FfnKind::Dense) {
                put_bf16(g.dense_w1, w.dense_ffn.w1);
                put_bf16(g.dense_w2, w.dense_ffn.w2);
            } else if (spec.ffn == FfnKind::Moe) {
                put_f32(g.shortcut_read_logit, w.moe.shortcut_read_logit);
                put_f32(g.shortcut_pre_norm, w.moe.shortcut_pre_norm);
                put_bf16(g.router, w.moe.router);
                put_f32(g.router_bias, w.moe.router_bias);
                g.router_bias_cpu.assign(w.moe.router_bias.begin(), w.moe.router_bias.end());
                put_bf16(g.down_proj, w.moe.down_proj);
                put_f32(g.latent_norm, w.moe.latent_norm);
                put_bf16(g.up_proj, w.moe.up_proj);
                put_bf16(g.shared_w1, w.moe.shared_expert.w1);
                put_bf16(g.shared_w2, w.moe.shared_expert.w2);
                g.expert_layer_idx = spec.moe_index;
            }

            if (!ok) {
                return fail(ErrorCode::OutOfMemory, "cannot place weights of block {}", b);
            }
            if (spec.ffn == FfnKind::Moe) {
                moe_blocks.push_back(b);
            }
            blocks.push_back(g);
        }

        const auto emb = model_store->weights().embed.bytes;
        auto r_addr = place(model_store->weights().readout_logit);
        auto n_addr = place(model_store->weights().norm);
        std::uint8_t* head_host = nullptr;
        auto h_mat = place_dedicated(model_store->weights().head, "mistral5 lm_head", &head_host);
        if (emb.empty() || !r_addr || !n_addr || !h_mat) {
            return fail(ErrorCode::OutOfMemory, "cannot place readout, norm, or lm_head");
        }
        readout_logit = *r_addr;
        final_norm = *n_addr;
        lm_head = *h_mat;

        if (config.tied_embeddings && head_host != nullptr &&
            emb.size() == model_store->weights().head.bytes.size()) {
            embed_ptr = head_host;
        } else {
            const auto mapped = maps.mapped_bytes(fixed_path);
            const auto* base = reinterpret_cast<const std::uint8_t*>(mapped.data());
            if (!mapped.empty() && emb.data() >= base &&
                emb.data() + emb.size() <= base + mapped.size()) {
                auto opened = File::open_read(fixed_path);
                if (!opened) {
                    return forward_error(opened);
                }
                embed_file.emplace(std::move(*opened));
                embed_file_offset = static_cast<std::uint64_t>(emb.data() - base);
            } else {
                embed_fallback.assign(emb.begin(), emb.end());
                embed_ptr = embed_fallback.data();
            }
        }
        return {};
    }

    Status make_state() {
        const auto& c = config;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t width = sz(c.stream_size());
        const std::size_t ctx = static_cast<std::size_t>(options.max_context);

        const auto alloc = [&](GpuBuf& dst, std::size_t bytes, const char* label) -> Status {
            auto b = new_buffer(bytes, label);
            if (!b) {
                return forward_error(b);
            }
            dst = GpuBuf(*b);
            return {};
        };

        bool any_sparse_indexer = false;
        for (int b = 0; b < c.num_blocks; ++b) {
            const BlockSpec& spec = c.blocks[sz(b)];
            GpuBlock& g = blocks[sz(b)];
            if (spec.mixer == MixerKind::Gdp) {
                const std::size_t conv_bytes =
                    sz(c.gdp_conv_kernel - 1) * sz(c.gdp_conv_channels()) * sizeof(float);
                const std::size_t state_bytes = sz(c.gdp_num_v_heads) * sz(c.gdp_v_head_dim) *
                                                sz(c.gdp_qk_head_dim) * sizeof(float);
                if (auto s = alloc(g.conv_state, conv_bytes, "mistral5 conv_state"); !s) {
                    return s;
                }
                if (auto s = alloc(g.gdp_state, state_bytes, "mistral5 gdp_state"); !s) {
                    return s;
                }
            } else {
                const std::size_t kv_bytes = ctx * sz(c.head_dim) * sizeof(std::uint16_t);
                if (auto s = alloc(g.k_cache, kv_bytes, "mistral5 k_cache"); !s) {
                    return s;
                }
                if (auto s = alloc(g.v_cache, kv_bytes, "mistral5 v_cache"); !s) {
                    return s;
                }
                if (spec.has_indexer) {
                    any_sparse_indexer = true;
                    const std::size_t idx_bytes =
                        ctx * sz(c.index_head_dim) * sizeof(std::uint16_t);
                    if (auto s = alloc(g.idx_k_cache, idx_bytes, "mistral5 idx_k_cache"); !s) {
                        return s;
                    }
                }
            }
        }

        if (any_sparse_indexer) {
            if (auto s = alloc(shared_scores, ctx * sizeof(float), "mistral5 idx_scores"); !s) {
                return s;
            }
            const std::size_t pos_count = std::min(ctx, sz(c.index_topk));
            if (auto s = alloc(shared_positions, pos_count * sizeof(std::int32_t), "mistral5 pos");
                !s) {
                return s;
            }
        }
        if (sz(c.head_dim) == MACINFER_MISTRAL5_SPLIT_DIM &&
            (sz(c.num_heads) % MACINFER_MISTRAL5_SPLIT_HEAD_GROUP) == 0) {
            const std::size_t partials_bytes = sz(c.num_heads) *
                                               MACINFER_MISTRAL5_SPLIT_MAX_CHUNKS *
                                               MACINFER_MISTRAL5_SPLIT_STRIDE * sizeof(float);
            if (auto s = alloc(shared_partials, partials_bytes, "mistral5 split_partials"); !s) {
                return s;
            }
        }

        const std::size_t big = std::max<std::size_t>({
            sz(c.gdp_conv_channels()),
            sz(c.gdp_out_dim()),
            sz(c.num_heads) * sz(c.head_dim),
            sz(c.index_heads) * sz(c.index_head_dim),
            sz(c.intermediate_size),
            sz(c.shared_intermediate_size()),
            hidden,
            1,
        });

        if (auto s = alloc(embed_row_buf, hidden * sizeof(std::uint16_t), "mistral5 embed_row");
            !s) {
            return s;
        }
        if (auto s = alloc(streams_a, width * sizeof(float), "mistral5 streams_a"); !s) {
            return s;
        }
        if (auto s = alloc(streams_b, width * sizeof(float), "mistral5 streams_b"); !s) {
            return s;
        }
        if (auto s = alloc(normed, hidden * sizeof(float), "mistral5 normed"); !s) {
            return s;
        }
        if (auto s = alloc(shortcut_normed, hidden * sizeof(float), "mistral5 shortcut_normed");
            !s) {
            return s;
        }
        if (auto s = alloc(guess_normed, hidden * sizeof(float), "mistral5 guess_normed"); !s) {
            return s;
        }
        const std::size_t latent = std::max<std::size_t>(sz(c.moe_latent_size), 1);
        const std::size_t inter = std::max<std::size_t>(sz(c.moe_intermediate_size), 1);
        const std::size_t num_exp = std::max<std::size_t>(sz(c.num_experts), 1);
        const std::size_t topk = std::max<std::size_t>(sz(c.experts_per_token), 1);

        if (auto s = alloc(routed_latent, latent * sizeof(float), "mistral5 routed_latent"); !s) {
            return s;
        }
        if (auto s = alloc(router_logits, num_exp * sizeof(float), "mistral5 router_logits"); !s) {
            return s;
        }
        if (auto s = alloc(guess_logits, num_exp * sizeof(float), "mistral5 guess_logits"); !s) {
            return s;
        }
        if (auto s = alloc(expert_mid, topk * inter * sizeof(float), "mistral5 expert_mid"); !s) {
            return s;
        }
        if (auto s = alloc(expert_ranked, topk * latent * sizeof(float), "mistral5 expert_ranked");
            !s) {
            return s;
        }
        if (auto s = alloc(block_out, hidden * sizeof(float), "mistral5 block_out"); !s) {
            return s;
        }
        if (auto s = alloc(shared_y, hidden * sizeof(float), "mistral5 shared_y"); !s) {
            return s;
        }
        for (GpuBuf& buf : scratch) {
            if (auto s = alloc(buf, big * sizeof(float), "mistral5 scratch"); !s) {
                return s;
            }
        }
        if (auto s = alloc(experts_picked, topk * sizeof(std::int32_t), "mistral5 picked"); !s) {
            return s;
        }
        if (auto s = alloc(expert_weights, topk * sizeof(float), "mistral5 weights"); !s) {
            return s;
        }
        if (auto s = alloc(guessed_picked, topk * sizeof(std::int32_t), "mistral5 guess_picked");
            !s) {
            return s;
        }
        if (auto s = alloc(guessed_weights, topk * sizeof(float), "mistral5 guess_weights"); !s) {
            return s;
        }
        const std::size_t moe_layers = std::max<std::size_t>(sz(c.num_moe_blocks()), 1);
        if (auto s =
                alloc(cached_bits_buf, moe_layers * kCachedWordsPerLayer * sizeof(std::uint32_t),
                      "mistral5 cached_bits");
            !s) {
            return s;
        }
        for (GpuBuf& pb : products_buf) {
            if (auto s = alloc(pb, topk * sizeof(Mistral5ExpertProduct), "mistral5 prods"); !s) {
                return s;
            }
        }
        if (auto s = alloc(logits, sz(c.vocab_size) * sizeof(float), "mistral5 logits"); !s) {
            return s;
        }
        if (auto s = alloc(zeros, 64, "mistral5 zeros"); !s) {
            return s;
        }
        picked.resize(sz(c.experts_per_token));
        return {};
    }

    Status open_store(const std::filesystem::path& repack) {
        auto index = experts::read_expert_index(repack / "experts.json");
        if (!index) {
            return forward_error(index);
        }
        const std::vector<int> expected_layers = config.moe_sublayers();
        if (index->layers.size() != expected_layers.size()) {
            return fail(ErrorCode::Format, "experts.json has {} MoE layers, params.json has {}",
                        index->layers.size(), expected_layers.size());
        }
        std::uint64_t all = 0;
        for (std::size_t i = 0; i < index->layers.size(); ++i) {
            const experts::ExpertLayer& layer = index->layers[i];
            if (layer.layer != expected_layers[i] || layer.num_experts != config.num_experts) {
                return fail(ErrorCode::Format,
                            "experts.json layer {} does not match params.json MoE sublayers", i);
            }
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

    Mistral5ExpertProduct expert_product(int slot) const {
        const Address base = store->pool().gpu_address(slot);
        return {
            .w1_codes = base + expert_offsets[0],
            .w1_scales = base + expert_offsets[1],
            .w2_codes = base + expert_offsets[2],
            .w2_scales = base + expert_offsets[3],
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
        if (!cache_watch || !store) {
            return;
        }
        const std::size_t keep_slots = min_cache_slots + (held_loan ? held_loan->count : 0);
        cache_watch->observe(seconds, launch, position, in_prompt,
                             [&]() -> std::optional<experts::CacheWatch::Freed> {
                                 auto freed = store->shrink(queue->completed_value(), keep_slots);
                                 if (!freed) {
                                     return std::nullopt;
                                 }
                                 return experts::CacheWatch::Freed{
                                     .bytes = *freed, .cache_bytes = store->pool().live_bytes()};
                             });
    }

    void encode_decode_segment(Encoder* enc, std::size_t seg, GpuBuf& cur, GpuBuf& next,
                               bool compute_logits) {
        if (seg > 0) {
            const int prev_b = moe_blocks[seg - 1];
            const GpuBlock& prev_g = blocks[sz(prev_b)];
            const Address prod_addr = addr(products_buf[(seg - 1) % 2]);
            const std::size_t inter = sz(config.moe_intermediate_size);
            const std::size_t latent = sz(config.moe_latent_size);
            const std::size_t k_count = sz(config.experts_per_token);

            const Mistral5ExpertW1Params w1p{
                .rows = u32(inter),
                .cols = u32(latent),
                .k = u32(k_count),
                .clamp_scale = config.clamp_scale,
            };
            step(enc, "mistral5_experts_w1_relu2",
                 {addr(routed_latent), prod_addr, addr(expert_mid), param(w1p)},
                 k_count * groups_of(inter, kRowsPerGroup * 2), kThreads);

            const Mistral5ExpertW2Params w2p{
                .rows = u32(latent),
                .cols = u32(inter),
                .k = u32(k_count),
                .pad = 0,
            };
            step(enc, "mistral5_experts_w2_ranked",
                 {addr(expert_mid), prod_addr, addr(expert_weights), addr(expert_ranked),
                  param(w2p)},
                 k_count * groups_of(latent, kRowsPerGroup * 2), kThreads);

            const Mistral5ExpertReduceNormParams rnp{
                .rows = u32(latent),
                .k = u32(k_count),
                .eps = config.rms_norm_eps,
                .pad = 0,
            };
            step(enc, "mistral5_experts_reduce_norm",
                 {addr(expert_ranked), prev_g.latent_norm, addr(routed_latent), param(rnp)}, 1,
                 kThreads);

            matvec(enc, prev_g.up_proj, addr(routed_latent), addr(block_out));
            const bool more_work = (prev_b + 1 < config.num_blocks) || compute_logits;
            wide_write(enc, addr(cur), addr(block_out), addr(shared_y), prev_g.ffn_conn, addr(next),
                       true, more_work);
            std::swap(cur, next);
        } else {
            encode_embed(enc, embed_row_buf.address, addr(cur), 1, true);
        }

        const int start_b = (seg == 0) ? 0 : (moe_blocks[seg - 1] + 1);
        const int end_b = (seg < moe_blocks.size()) ? moe_blocks[seg] : config.num_blocks;
        for (int b = start_b; b < end_b; ++b) {
            const BlockSpec& spec = config.blocks[sz(b)];
            const GpuBlock& g = blocks[sz(b)];
            wide_read_norm(enc, addr(cur), g.attn_conn.read_logit, g.attention_norm, addr(normed));
            if (spec.mixer == MixerKind::Gdp) {
                encode_gdp(enc, g, position, addr(normed), addr(block_out));
            } else {
                encode_sparse_mqa(enc, g, spec.has_indexer, position, addr(normed),
                                  addr(block_out));
            }
            wide_write(enc, addr(cur), addr(block_out), zeros.address, g.attn_conn, addr(next),
                       false);
            std::swap(cur, next);

            if (spec.ffn == FfnKind::Dense) {
                wide_read_norm(enc, addr(cur), g.ffn_conn.read_logit, g.ffn_norm, addr(normed));
                encode_dense_ffn(enc, g.dense_w1, g.dense_w2, addr(normed), addr(block_out));
                wide_write(enc, addr(cur), addr(block_out), zeros.address, g.ffn_conn, addr(next),
                           false);
                std::swap(cur, next);
            }
        }

        if (seg < moe_blocks.size()) {
            const int b = moe_blocks[seg];
            const BlockSpec& spec = config.blocks[sz(b)];
            const GpuBlock& g = blocks[sz(b)];
            wide_read_norm(enc, addr(cur), g.attn_conn.read_logit, g.attention_norm, addr(normed),
                           false);
            wide_read_norm(enc, addr(cur), g.shortcut_read_logit, g.shortcut_pre_norm,
                           addr(shortcut_normed), true);
            if (spec.mixer == MixerKind::Gdp) {
                encode_gdp(enc, g, position, addr(normed), addr(block_out));
            } else {
                encode_sparse_mqa(enc, g, spec.has_indexer, position, addr(normed),
                                  addr(block_out));
            }
            wide_write(enc, addr(cur), addr(block_out), zeros.address, g.attn_conn, addr(next),
                       false);
            std::swap(cur, next);

            const int next_moe =
                (use_prefetch && seg + 1 < moe_blocks.size()) ? moe_blocks[seg + 1] : -1;
            encode_moe_pre_acquire(enc, b, next_moe, addr(cur));
        } else if (compute_logits) {
            wide_read_norm(enc, addr(cur), readout_logit, final_norm, addr(normed));
            matvec(enc, lm_head, addr(normed), addr(logits), false);
        }
    }

    Result<std::span<const float>> decode_one(std::int32_t token, bool compute_logits) {
        if (unsettled) {
            if (auto settled = settle(); !settled) {
                return std::unexpected(settled.error());
            }
        }
        if (token < 0 || token >= config.vocab_size) {
            return fail(ErrorCode::InvalidArgument, "token {} is out of range [0, {})", token,
                        config.vocab_size);
        }
        if (position >= options.max_context) {
            return fail(ErrorCode::InvalidArgument, "position {} reached max_context {}", position,
                        options.max_context);
        }

        const auto wall_start = std::chrono::steady_clock::now();
        if (auto s = copy_embed_rows(std::span(&token, 1),
                                     static_cast<std::uint8_t*>(embed_row_buf->contents()));
            !s) {
            return std::unexpected(s.error());
        }

        GpuBuf cur = streams_a;
        GpuBuf next = streams_b;
        if (options.cache_bonus > 0.0f && !moe_blocks.empty()) {
            (void)write_cached_bits(blocks[sz(moe_blocks[0])].expert_layer_idx);
        }

        cur_params = &*arenas[0];
        cur_params->reset();
        auto first_list = queue->begin("mistral5 decode", 0);
        if (!first_list) {
            return forward_error(first_list);
        }
        encode_decode_segment(first_list->compute(), 0, cur, next, compute_logits);
        unsettled = true;
        std::uint64_t running = queue->submit(*first_list);
        allowed_submits.emplace_back(running, metal::host_time_seconds());
        profile.submits += 1;

        for (std::size_t seg = 0; seg < moe_blocks.size(); ++seg) {
            // Encode and submit the next segment ahead behind gate_event while the GPU runs
            // `running`, keeping a gated command buffer on the main queue during SSD waits
            // (ADR-051).
            cur_params = &*arenas[(seg + 1) % 2];
            cur_params->reset();
            auto next_list = queue->begin("mistral5 decode", static_cast<std::int64_t>(seg + 1));
            if (!next_list) {
                return forward_error(next_list);
            }
            encode_decode_segment(next_list->compute(), seg + 1, cur, next, compute_logits);
            const std::uint64_t gate_at = ++gate_value;
            const std::uint64_t next_val =
                queue->submit_gated(*next_list, gate_event.get(), gate_at);
            profile.submits += 1;

            const auto wait_start = std::chrono::steady_clock::now();
            if (!queue->wait_polling(running, kPollSpin, kWaitTimeout)) {
                gate_event->setSignaledValue(gate_at);
                return fail(ErrorCode::Timeout, "GPU timed out at block {} router",
                            moe_blocks[seg]);
            }
            profile.gpu_wait_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start)
                    .count();

            const int b = moe_blocks[seg];
            const GpuBlock& g = blocks[sz(b)];
            const auto* picked_i32 = static_cast<const std::int32_t*>(experts_picked->contents());
            for (std::size_t k = 0; k < picked.size(); ++k) {
                picked[k] = static_cast<int>(picked_i32[k]);
            }
            const int next_moe =
                (use_prefetch && seg + 1 < moe_blocks.size()) ? moe_blocks[seg + 1] : -1;
            guesses.clear();
            if (next_moe >= 0) {
                if (options.cache_bonus > 0.0f && store != nullptr) {
                    const GpuBlock& ng = blocks[sz(next_moe)];
                    const std::size_t num_exp = sz(config.num_experts);
                    const std::size_t pick_n =
                        sz(options.prefetch_guesses > 0
                               ? std::min(options.prefetch_guesses, config.experts_per_token)
                               : config.experts_per_token);
                    const auto* logits_ptr = static_cast<const float*>(guess_logits->contents());
                    const std::vector<bool> resident = store->cached(ng.expert_layer_idx);
                    const bool has_bias = ng.router_bias_cpu.size() == num_exp;
                    const bool logit_space = config.router_bias_space == RouterBiasSpace::Logit;

                    constexpr std::size_t kStackMax = MACINFER_MISTRAL5_MAX_TOPK_EXPERTS;
                    const std::size_t k = std::min({pick_n, num_exp, kStackMax});
                    std::array<float, kStackMax> top_val{};
                    std::array<int, kStackMax> top_id{};
                    const auto key_of = [&](std::size_t e) {
                        const float l = logits_ptr[e];
                        float v = logit_space ? l : (1.0f / (1.0f + std::exp(-l)));
                        if (has_bias) {
                            v += ng.router_bias_cpu[e];
                        }
                        if (e < resident.size() && resident[e]) {
                            v += options.cache_bonus;
                        }
                        return v;
                    };

                    std::size_t min_pos = 0;
                    for (std::size_t r = 0; r < k; ++r) {
                        top_val[r] = key_of(r);
                        top_id[r] = static_cast<int>(r);
                        if (top_val[r] < top_val[min_pos] ||
                            (top_val[r] == top_val[min_pos] && top_id[r] > top_id[min_pos])) {
                            min_pos = r;
                        }
                    }
                    float min_val = top_val[min_pos];
                    int min_id = top_id[min_pos];
                    for (std::size_t e = k; e < num_exp; ++e) {
                        const float v = key_of(e);
                        if (v > min_val || (v == min_val && static_cast<int>(e) < min_id)) {
                            top_val[min_pos] = v;
                            top_id[min_pos] = static_cast<int>(e);
                            min_pos = 0;
                            for (std::size_t r = 1; r < k; ++r) {
                                if (top_val[r] < top_val[min_pos] ||
                                    (top_val[r] == top_val[min_pos] &&
                                     top_id[r] > top_id[min_pos])) {
                                    min_pos = r;
                                }
                            }
                            min_val = top_val[min_pos];
                            min_id = top_id[min_pos];
                        }
                    }
                    guesses.assign(top_id.begin(), top_id.begin() + static_cast<std::ptrdiff_t>(k));
                } else {
                    const auto* g_i32 =
                        static_cast<const std::int32_t*>(guessed_picked->contents());
                    const int gcount =
                        options.prefetch_guesses > 0
                            ? std::min(options.prefetch_guesses, config.experts_per_token)
                            : std::min(kDefaultPrefetchGuesses, config.experts_per_token);
                    guesses.assign(g_i32, g_i32 + gcount);
                }
            }

            experts::AcquireInfo acq_info;
            auto acquisition = store->begin_acquire(g.expert_layer_idx, picked, next_val,
                                                    queue->completed_value(), &acq_info);
            if (!acquisition) {
                gate_event->setSignaledValue(gate_at);
                return forward_error(acquisition);
            }
            while (!acquisition->done()) {
                ping_gpu();
                double waited = 0;
                if (auto ready = store->wait_any(*acquisition, &waited); !ready) {
                    gate_event->setSignaledValue(gate_at);
                    return forward_error(ready);
                }
                profile.expert_wait_seconds += waited;
            }
            if (awake_queue) {
                (void)awake_queue->drain_timings();
            }
            profile.expert_hits += static_cast<std::uint64_t>(acq_info.hits);
            profile.expert_misses += static_cast<std::uint64_t>(acq_info.misses);

            auto* prods = static_cast<Mistral5ExpertProduct*>(products_buf[seg % 2]->contents());
            for (std::size_t k = 0; k < acquisition->slots.size(); ++k) {
                prods[k] = expert_product(acquisition->slots[k]);
            }

            const int next_layer = next_moe >= 0 ? blocks[sz(next_moe)].expert_layer_idx : -1;
            if (options.cache_bonus > 0.0f) {
                if (next_layer >= 0 && !guesses.empty()) {
                    store->prefetch(next_layer, guesses, queue->completed_value());
                }
                if (seg + 1 < moe_blocks.size()) {
                    (void)write_cached_bits(blocks[sz(moe_blocks[seg + 1])].expert_layer_idx);
                }
                gate_event->setSignaledValue(gate_at);
                allowed_submits.emplace_back(next_val, metal::host_time_seconds());
            } else {
                gate_event->setSignaledValue(gate_at);
                allowed_submits.emplace_back(next_val, metal::host_time_seconds());
                if (next_layer >= 0 && !guesses.empty()) {
                    store->prefetch(next_layer, guesses, queue->completed_value());
                }
            }
            running = next_val;
        }

        const auto wait_start = std::chrono::steady_clock::now();
        if (!queue->wait_polling(running, kPollSpin, kWaitTimeout)) {
            return fail(ErrorCode::Timeout, "GPU timed out at output head");
        }
        profile.gpu_wait_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start).count();
        const double launch_seconds = take_launch_seconds(queue->drain_timings());

        if (store) {
            store->end_token();
        }
        position += 1;
        profile.tokens += 1;
        unsettled = false;
        const double token_wall =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        profile.wall_seconds += token_wall;
        observe_memory(token_wall, launch_seconds, !compute_logits);
        return std::span<const float>(static_cast<const float*>(logits->contents()),
                                      sz(config.vocab_size));
    }

    Result<std::span<const float>> decode(std::int32_t token) {
        return decode_one(token, /*compute_logits=*/true);
    }

    // --- Batched prompt prefill passes (Metal 4 matmul2d) --------------------------------

    PromptWorkspace plan_prompt_workspace(std::size_t max_m) const {
        const auto& c = config;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t width = sz(c.stream_size());
        const std::size_t latent = std::max<std::size_t>(sz(c.moe_latent_size), 1);
        const std::size_t inter = std::max<std::size_t>(sz(c.moe_intermediate_size), 1);
        const std::size_t num_exp = std::max<std::size_t>(sz(c.num_experts), 1);
        const std::size_t topk = std::max<std::size_t>(sz(c.experts_per_token), 1);

        PromptWorkspace ws;
        std::size_t off = 0;
        const auto take = [&](std::size_t bytes) {
            const std::size_t cur_off = off;
            off += align256(std::max<std::size_t>(bytes, 16));
            return cur_off;
        };

        const std::size_t o_emb = take(max_m * hidden * sizeof(std::uint16_t));
        const std::size_t o_sa = take(max_m * width * sizeof(float));
        const std::size_t o_sb = take(max_m * width * sizeof(float));
        const std::size_t o_nf32 = take(max_m * hidden * sizeof(float));
        const std::size_t o_nf16 = take(max_m * hidden * sizeof(std::uint16_t));
        const std::size_t o_sf32 = take(max_m * hidden * sizeof(float));
        const std::size_t o_sf16 = take(max_m * hidden * sizeof(std::uint16_t));
        const std::size_t o_out = take(max_m * hidden * sizeof(float));
        const std::size_t o_shared = take(max_m * hidden * sizeof(float));
        const std::size_t o_rlat = take(max_m * latent * sizeof(float));
        const std::size_t o_rlog = take(max_m * num_exp * sizeof(float));
        const std::size_t o_glog = take(max_m * num_exp * sizeof(float));
        const std::size_t o_pick = take(max_m * topk * sizeof(std::int32_t));
        const std::size_t o_w = take(max_m * topk * sizeof(float));
        const std::size_t o_gtok = take(max_m * topk * sizeof(std::int32_t));
        const std::size_t o_tslot = take(max_m * topk * sizeof(std::int32_t));
        const std::size_t o_phase = off;

        const std::size_t gdp_bytes =
            align256(max_m * sz(c.gdp_q_dim()) * sizeof(float)) +
            align256(max_m * sz(c.gdp_k_dim()) * sizeof(float)) +
            align256(max_m * sz(c.gdp_v_dim()) * sizeof(float)) +
            align256(max_m * sz(c.gdp_out_dim()) * sizeof(float)) +
            align256(max_m * sz(c.gdp_num_v_heads) * sizeof(float)) +
            align256(max_m * sz(c.gdp_num_v_heads) * sz(c.gdp_num_householder) * sizeof(float)) +
            align256(max_m * sz(c.gdp_conv_channels()) * sizeof(float)) +
            align256(max_m * sz(c.gdp_out_dim()) * sizeof(std::uint16_t));

        const std::size_t attn_dim = sz(c.num_heads) * sz(c.head_dim);
        const std::size_t idx_q_dim = sz(c.index_heads) * sz(c.index_head_dim);
        const std::size_t scores_pass_bytes = prompt_scores_pass_bytes(max_m);
        const std::size_t picked_pass_bytes =
            align256(max_m * std::max<std::size_t>(sz(c.index_topk), 1) * sizeof(std::int32_t));
        const std::size_t mqa_bytes =
            align256(max_m * attn_dim * sizeof(float)) +
            align256(max_m * sz(c.head_dim) * sizeof(float)) +
            align256(max_m * sz(c.head_dim) * sizeof(float)) +
            align256(max_m * sz(c.index_head_dim) * sizeof(float)) +
            align256(max_m * sz(c.index_head_dim) * sizeof(float)) +
            align256(max_m * hidden * sizeof(std::uint16_t)) +
            align256(max_m * std::max<std::size_t>(idx_q_dim, 1) * sizeof(float)) +
            align256(max_m * std::max<std::size_t>(sz(c.index_heads), 1) * sizeof(float)) +
            align256(max_m * attn_dim * sizeof(std::uint16_t)) + scores_pass_bytes +
            picked_pass_bytes;

        const std::size_t max_ffn_inter =
            std::max<std::size_t>({sz(c.intermediate_size), sz(c.shared_intermediate_size()), 1});
        const std::size_t ffn_bytes = align256(max_m * max_ffn_inter * sizeof(float)) +
                                      align256(max_m * max_ffn_inter * sizeof(std::uint16_t));

        const std::size_t moe_bytes =
            align256(max_m * topk * latent * sizeof(std::uint16_t)) +
            align256(max_m * topk * inter * sizeof(float)) +
            align256(max_m * topk * inter * sizeof(std::uint16_t)) +
            align256(max_m * topk * latent * sizeof(float)) +
            align256(max_m * latent * sizeof(std::uint16_t)) +
            (latent > 4096 ? align256(max_m * latent * sizeof(float)) : 0);

        ws.total_bytes = o_phase + std::max({gdp_bytes, mqa_bytes, ffn_bytes, moe_bytes, sz(256)});

        // Temporary store of relative offsets in GPU addresses; bind_workspace adds base pointers.
        ws.embed_rows = o_emb;
        ws.streams_a = o_sa;
        ws.streams_b = o_sb;
        ws.normed_f32 = o_nf32;
        ws.normed_f16 = o_nf16;
        ws.shortcut_f32 = o_sf32;
        ws.shortcut_f16 = o_sf16;
        ws.block_out = o_out;
        ws.shared_y = o_shared;
        ws.routed_latent = o_rlat;
        ws.router_logits = o_rlog;
        ws.guess_logits = o_glog;
        ws.picked = o_pick;
        ws.weights = o_w;
        ws.gather_tok = o_gtok;
        ws.tok_slot = o_tslot;
        ws.phase_base = o_phase;
        return ws;
    }

    void bind_workspace(PromptWorkspace& ws, std::uint8_t* cpu, Address gpu) const {
        const auto rel = [&](Address off) { return gpu + off; };
        const auto ptr_i32 = [&](Address off) {
            return reinterpret_cast<std::int32_t*>(cpu + static_cast<std::size_t>(off));
        };
        ws.cpu_base = cpu;
        ws.gpu_base = gpu;
        ws.embed_rows_cpu = cpu + static_cast<std::size_t>(ws.embed_rows);
        ws.guess_logits_cpu =
            reinterpret_cast<float*>(cpu + static_cast<std::size_t>(ws.guess_logits));
        ws.picked_cpu = ptr_i32(ws.picked);
        ws.gather_tok_cpu = ptr_i32(ws.gather_tok);
        ws.tok_slot_cpu = ptr_i32(ws.tok_slot);

        ws.embed_rows = rel(ws.embed_rows);
        ws.streams_a = rel(ws.streams_a);
        ws.streams_b = rel(ws.streams_b);
        ws.normed_f32 = rel(ws.normed_f32);
        ws.normed_f16 = rel(ws.normed_f16);
        ws.shortcut_f32 = rel(ws.shortcut_f32);
        ws.shortcut_f16 = rel(ws.shortcut_f16);
        ws.block_out = rel(ws.block_out);
        ws.shared_y = rel(ws.shared_y);
        ws.routed_latent = rel(ws.routed_latent);
        ws.router_logits = rel(ws.router_logits);
        ws.guess_logits = rel(ws.guess_logits);
        ws.picked = rel(ws.picked);
        ws.weights = rel(ws.weights);
        ws.gather_tok = rel(ws.gather_tok);
        ws.tok_slot = rel(ws.tok_slot);
        ws.phase_base = rel(ws.phase_base);
    }

    void release_prompt_workspace() {
        if (held_loan && store) {
            store->take_back(*held_loan);
            held_loan.reset();
        }
        if (temp_ws_buffer) {
            residency->remove(temp_ws_buffer.get());
            residency->commit();
            temp_ws_buffer.reset();
        }
    }

    void encode_pass_wide_read_norm(Encoder* e, Address streams, Address read_logit,
                                    Address norm_weight, Address out_f32, Address out_f16,
                                    std::size_t m, bool write_f32, bool write_f16,
                                    bool barrier = true) {
        const Mistral5WideReadNormPassParams p{
            .hidden = u32(config.hidden_size),
            .num_streams = u32(config.num_residual_streams),
            .tokens = u32(m),
            .eps = config.rms_norm_eps,
            .write_f32 = write_f32 ? 1u : 0u,
            .write_f16 = write_f16 ? 1u : 0u,
        };
        step(e, "mistral5_wide_read_norm_pass",
             {streams, read_logit, norm_weight, write_f32 ? out_f32 : zeros.address,
              write_f16 ? out_f16 : zeros.address, param(p)},
             m, kThreads, barrier);
    }

    void encode_pass_wide_write(Encoder* e, Address cur_streams, Address update,
                                Address extra_update, const GpuWideConn& conn, Address next_streams,
                                std::size_t m, bool has_extra, bool barrier = true) {
        const std::size_t hidden = sz(config.hidden_size);
        const std::size_t width = (hidden % 4 == 0) ? (hidden / 4) : hidden;
        const Mistral5WideWritePassParams p{
            .hidden = u32(hidden),
            .num_streams = u32(config.num_residual_streams),
            .tokens = u32(m),
            .max_forget = config.wide_residual_max_forget,
            .has_extra = has_extra ? 1u : 0u,
            .pad = 0,
        };
        const MTL::Size grid = MTL::Size::Make(groups_of(width, 64), m, 1);
        step_2d(e, "mistral5_wide_write_pass",
                {cur_streams, update, extra_update, conn.write_logit, conn.retention_logit,
                 next_streams, param(p)},
                grid, 64, barrier);
    }

    void encode_pass_dense_ffn(Encoder* e, const GpuMatrix& w1, const GpuMatrix& w2, Address x_f16,
                               Address phase_base, Address out_f32, std::size_t m,
                               bool barrier = true) {
        const Address mid_f32 = phase_base;
        const Address mid_f16 = mid_f32 + align256(m * w1.rows * sizeof(float));
        matmul_bf16(e, w1, x_f16, mid_f32, m, true);
        const std::size_t relu_n = m * w1.rows;
        const Mistral5ClampedRelu2Params rp{
            .count = u32(relu_n),
            .clamp_scale = config.clamp_scale,
        };
        step(e, "mistral5_clamped_relu2_f16_pass", {mid_f32, mid_f16, param(rp)},
             groups_of((relu_n + 3) / 4, kThreads), kThreads, true);
        matmul_bf16(e, w2, mid_f16, out_f32, m, barrier);
    }

    void encode_pass_gdp(Encoder* e, const GpuBlock& g, std::int64_t start_pos, Address x_f32,
                         Address x_f16, Address phase_base, Address out_f32, std::size_t m) {
        Address cur_off = phase_base;
        const auto slice = [&](std::size_t bytes) {
            const Address a = cur_off;
            cur_off += align256(std::max<std::size_t>(bytes, 16));
            return a;
        };
        const Address q_raw = slice(m * sz(config.gdp_q_dim()) * sizeof(float));
        const Address k_raw = slice(m * sz(config.gdp_k_dim()) * sizeof(float));
        const Address v_raw = slice(m * sz(config.gdp_v_dim()) * sizeof(float));
        const Address gate = slice(m * sz(config.gdp_out_dim()) * sizeof(float));
        const Address decay = slice(m * sz(config.gdp_num_v_heads) * sizeof(float));
        const Address beta =
            slice(m * sz(config.gdp_num_v_heads) * sz(config.gdp_num_householder) * sizeof(float));
        const Address conv_out = slice(m * sz(config.gdp_conv_channels()) * sizeof(float));
        const Address gdp_out_f16 = slice(m * sz(config.gdp_out_dim()) * sizeof(std::uint16_t));

        matmul_bf16(e, g.gdp_wq, x_f16, q_raw, m, false);
        matmul_bf16(e, g.gdp_wk, x_f16, k_raw, m, false);
        matmul_bf16(e, g.gdp_wv, x_f16, v_raw, m, false);
        matmul_bf16(e, g.gdp_wo_gate, x_f16, gate, m, false);
        matmul_bf16_f32(e, g.gdp_w_decay, x_f32, decay, m, false);
        matmul_bf16_f32(e, g.gdp_w_beta, x_f32, beta, m, true);

        const Mistral5ConvPassParams cp{
            .q_width = u32(config.gdp_q_dim()),
            .k_width = u32(config.gdp_k_dim()),
            .v_width = u32(config.gdp_v_dim()),
            .taps = u32(config.gdp_conv_kernel),
            .state_rows = u32(config.gdp_conv_kernel - 1),
            .start_pos = static_cast<std::uint32_t>(start_pos),
            .tokens = u32(m),
            .pad = 0,
        };
        const std::size_t channels = sz(config.gdp_conv_channels());
        step(e, "mistral5_conv_pass",
             {q_raw, k_raw, v_raw, addr(g.conv_state), g.gdp_conv, conv_out, param(cp)},
             groups_of(channels, kThreads), kThreads, true);

        const Mistral5GdpPassParams gp{
            .heads = u32(config.gdp_num_v_heads),
            .k_dim = u32(config.gdp_qk_head_dim),
            .v_dim = u32(config.gdp_v_head_dim),
            .num_householder = u32(config.gdp_num_householder),
            .tokens = u32(m),
            .has_lower_bound = config.gdp_decay_lower_bound.has_value() ? 1u : 0u,
            .lower_bound = config.gdp_decay_lower_bound.value_or(0.0f),
            .eps = config.rms_norm_eps,
        };
        step(e, "mistral5_gdp_pass",
             {conv_out, gate, decay, beta, g.gdp_a_log, g.gdp_dt_bias, g.gdp_o_norm,
              addr(g.gdp_state), gdp_out_f16, param(gp)},
             sz(config.gdp_num_v_heads), MACINFER_MISTRAL5_GDP_THREADS, true);

        matmul_bf16(e, g.gdp_wo, gdp_out_f16, out_f32, m, true);
    }

    static constexpr std::size_t kMaxScorePassBytes = std::size_t{32} << 20;

    std::size_t prompt_scores_pass_bytes(std::size_t max_m) const {
        const std::size_t max_stride =
            (static_cast<std::size_t>(options.max_context) + 63) / 64 * 64;
        const std::size_t one_row = align256(std::max<std::size_t>(max_stride, 1) * sizeof(float));
        const std::size_t full =
            align256(max_m * std::max<std::size_t>(max_stride, 1) * sizeof(float));
        return std::max(one_row, std::min(kMaxScorePassBytes, full));
    }

    void encode_pass_sparse_mqa(Encoder* e, const GpuBlock& g, bool has_indexer,
                                std::int64_t start_pos, Address x_f32, Address x_f16,
                                Address phase_base, Address out_f32, std::size_t m) {
        const std::size_t hidden = sz(config.hidden_size);
        const std::size_t head_dim = sz(config.head_dim);
        const std::size_t attn_dim = sz(config.num_heads) * head_dim;
        const std::size_t idx_dim = sz(config.index_head_dim);
        const std::size_t idx_heads = sz(config.index_heads);
        const std::size_t idx_q_dim = idx_heads * idx_dim;
        const std::size_t topk = sz(config.index_topk);
        const auto pos0 = static_cast<std::size_t>(start_pos);

        std::size_t dense_m = m;
        if (has_indexer) {
            dense_m = pos0 >= topk ? 0 : std::min<std::size_t>(m, topk - pos0);
        }
        const std::size_t sparse_m = m - dense_m;
        const std::size_t scores_pass_bytes = prompt_scores_pass_bytes(m);

        Address cur_off = phase_base;
        const auto slice = [&](std::size_t bytes) {
            const Address a = cur_off;
            cur_off += align256(std::max<std::size_t>(bytes, 16));
            return a;
        };
        const Address mqa_q = slice(m * attn_dim * sizeof(float));
        const Address mqa_k = slice(m * head_dim * sizeof(float));
        const Address mqa_v = slice(m * head_dim * sizeof(float));
        const Address idx_k_raw = slice(m * idx_dim * sizeof(float));
        const Address idx_k = slice(m * idx_dim * sizeof(float));
        const Address idx_q_in_f16 = slice(m * hidden * sizeof(std::uint16_t));
        const Address idx_q = slice(m * std::max<std::size_t>(idx_q_dim, 1) * sizeof(float));
        const Address idx_w = slice(m * std::max<std::size_t>(idx_heads, 1) * sizeof(float));
        const Address mqa_out_f16 = slice(m * attn_dim * sizeof(std::uint16_t));
        const Address scores_pass = slice(scores_pass_bytes);
        const Address picked_pass =
            slice(m * std::max<std::size_t>(topk, 1) * sizeof(std::int32_t));

        matmul_bf16(e, g.attn_wq, x_f16, mqa_q, m, false);
        matmul_bf16(e, g.attn_wk, x_f16, mqa_k, m, false);
        matmul_bf16(e, g.attn_wv, x_f16, mqa_v, m, !has_indexer);

        if (has_indexer) {
            matmul_bf16(e, g.idx_wk, x_f16, idx_k_raw, m, sparse_m == 0);
            if (sparse_m > 0) {
                const Address tail_x_f32 = x_f32 + dense_m * hidden * sizeof(float);
                const Mistral5NormPassParams qnp{
                    .size = u32(hidden),
                    .tokens = u32(sparse_m),
                    .eps = config.indexer_norm_eps,
                    .write_f32 = 0u,
                    .write_f16 = 1u,
                    .pad = 0,
                };
                step(e, "mistral5_layer_norm_pass",
                     {tail_x_f32, g.idx_q_norm_w, g.idx_q_norm_b, zeros.address, idx_q_in_f16,
                      param(qnp)},
                     sparse_m, kThreads, false);
                matmul_bf16_f32(e, g.idx_weights_proj, tail_x_f32, idx_w, sparse_m, true);

                matmul_bf16(e, g.idx_wq_b, idx_q_in_f16, idx_q, sparse_m, false);
            }
            const Mistral5NormPassParams knp{
                .size = u32(idx_dim),
                .tokens = u32(m),
                .eps = config.indexer_norm_eps,
                .write_f32 = 1u,
                .write_f16 = 0u,
                .pad = 0,
            };
            step(e, "mistral5_layer_norm_pass",
                 {idx_k_raw, g.idx_k_norm_w, g.idx_k_norm_b, idx_k, zeros.address, param(knp)}, m,
                 kThreads, true);
        }

        const Mistral5StoreKvParams sp{
            .head_dim = u32(head_dim),
            .index_dim = u32(idx_dim),
            .position = u32(pos0),
            .has_indexer = has_indexer ? 1u : 0u,
            .tokens = u32(m),
            .pad = 0,
        };
        const std::size_t stride_n = has_indexer ? std::max(head_dim, idx_dim) : head_dim;
        step(e, "mistral5_store_kv_idx",
             {mqa_k, mqa_v, has_indexer ? idx_k : zeros.address, addr(g.k_cache), addr(g.v_cache),
              has_indexer ? addr(g.idx_k_cache) : zeros.address, param(sp)},
             groups_of(m * stride_n, kThreads), kThreads, true);

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        if (dense_m > 0) {
            const Mistral5MqaPassParams mp{
                .heads = u32(config.num_heads),
                .head_dim = u32(head_dim),
                .start_pos = u32(pos0),
                .tokens = u32(dense_m),
                .scale = attn_scale,
                .pad = 0,
            };
            const MTL::Size grid = MTL::Size::Make(sz(config.num_heads), dense_m, 1);
            step_2d(e, "mistral5_sparse_mqa_pass_dense",
                    {mqa_q, addr(g.k_cache), addr(g.v_cache), mqa_out_f16, param(mp)}, grid,
                    kThreads, sparse_m == 0);
        }

        if (sparse_m > 0) {
            const std::size_t max_pos = pos0 + m;
            const std::size_t scores_stride = (max_pos + 63) / 64 * 64;
            const std::size_t max_step = std::clamp<std::size_t>(
                scores_pass_bytes / (scores_stride * sizeof(float)), 1, sparse_m);

            for (std::size_t s0 = 0; s0 < sparse_m; s0 += max_step) {
                const std::size_t step_m = std::min(max_step, sparse_m - s0);
                const std::size_t t0 = dense_m + s0;
                const std::size_t step_start_pos = pos0 + t0;
                const std::size_t step_max_pos = step_start_pos + step_m;

                const Mistral5IndexScorePassParams ip{
                    .start_pos = u32(step_start_pos),
                    .max_positions = u32(step_max_pos),
                    .tokens = u32(step_m),
                    .scores_stride = u32(scores_stride),
                    .index_heads = u32(idx_heads),
                    .index_dim = u32(idx_dim),
                };
                const MTL::Size score_grid =
                    MTL::Size::Make(groups_of(step_max_pos, kThreads / 32), step_m, 1);
                step_2d(e, "mistral5_indexer_scores_pass",
                        {idx_q + s0 * idx_q_dim * sizeof(float),
                         idx_w + s0 * idx_heads * sizeof(float), addr(g.idx_k_cache), scores_pass,
                         param(ip)},
                        score_grid, kThreads, true);

                const Mistral5TopkPassParams tp{
                    .start_pos = u32(step_start_pos),
                    .tokens = u32(step_m),
                    .scores_stride = u32(scores_stride),
                    .topk = u32(topk),
                };
                step(e, "mistral5_topk_pass", {scores_pass, picked_pass, param(tp)}, step_m,
                     MACINFER_MISTRAL5_TOPK_THREADS, true);

                const Mistral5AttnSparsePassParams ap{
                    .heads = u32(config.num_heads),
                    .head_dim = u32(head_dim),
                    .tokens = u32(step_m),
                    .topk = u32(topk),
                    .scale = attn_scale,
                    .pad = 0,
                };
                const MTL::Size attn_grid = MTL::Size::Make(sz(config.num_heads), step_m, 1);
                step_2d(e, "mistral5_sparse_mqa_pass_sparse",
                        {mqa_q + t0 * attn_dim * sizeof(float), addr(g.k_cache), addr(g.v_cache),
                         picked_pass, mqa_out_f16 + t0 * attn_dim * sizeof(std::uint16_t),
                         param(ap)},
                        attn_grid, kThreads, true);
            }
        }

        matmul_bf16(e, g.attn_wo, mqa_out_f16, out_f32, m, true);
    }

    void pass_prefetch(int next_moe_block, std::size_t m, const float* guess_logits_cpu,
                       std::size_t max_likely) {
        const GpuBlock& ng = blocks[sz(next_moe_block)];
        if (ng.expert_layer_idx < 0 || !store || max_likely == 0) {
            return;
        }
        const std::size_t num_exp = sz(config.num_experts);
        const bool has_bias = ng.router_bias_cpu.size() == num_exp;
        const bool logit_space = config.router_bias_space == RouterBiasSpace::Logit;
        const auto score_of = [&](float l, std::size_t e) {
            float s = logit_space ? l : (1.0f / (1.0f + std::exp(-l)));
            if (has_bias) {
                s += ng.router_bias_cpu[e];
            }
            return s;
        };

        std::vector<std::uint32_t> hits(num_exp, 0u);
        for (std::size_t t = 0; t < m; ++t) {
            const float* row = guess_logits_cpu + t * num_exp;
            int best0 = -1;
            int best1 = -1;
            float val0 = -std::numeric_limits<float>::infinity();
            float val1 = -std::numeric_limits<float>::infinity();
            for (std::size_t e = 0; e < num_exp; ++e) {
                const float v = score_of(row[e], e);
                if (v > val0) {
                    val1 = val0;
                    best1 = best0;
                    val0 = v;
                    best0 = static_cast<int>(e);
                } else if (v > val1) {
                    val1 = v;
                    best1 = static_cast<int>(e);
                }
            }
            if (best0 >= 0) {
                hits[static_cast<std::size_t>(best0)] += 1u;
            }
            if (best1 >= 0) {
                hits[static_cast<std::size_t>(best1)] += 1u;
            }
        }

        std::vector<int> ids;
        ids.reserve(num_exp);
        for (std::size_t e = 0; e < num_exp; ++e) {
            if (hits[e] > 0) {
                ids.push_back(static_cast<int>(e));
            }
        }
        if (ids.empty()) {
            return;
        }
        const std::size_t take = std::min(ids.size(), max_likely);
        std::partial_sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(take), ids.end(),
                          [&](int a, int b) {
                              const std::uint32_t ha = hits[static_cast<std::size_t>(a)];
                              const std::uint32_t hb = hits[static_cast<std::size_t>(b)];
                              return ha != hb ? ha > hb : a < b;
                          });
        ids.resize(take);
        store->prefetch(ng.expert_layer_idx, ids, queue->completed_value());
    }

    Result<std::span<const float>> run_prompt_pass(std::span<const std::int32_t> chunk,
                                                   PromptWorkspace& ws, bool compute_logits) {
        const std::size_t m = chunk.size();
        if (m == 1) {
            return decode_one(chunk[0], compute_logits);
        }

        const auto wall_start = std::chrono::steady_clock::now();
        if (auto s = copy_embed_rows(chunk, ws.embed_rows_cpu); !s) {
            return std::unexpected(s.error());
        }

        Address cur_ws = ws.streams_a;
        Address next_ws = ws.streams_b;
        reset_arena0_if_idle();

        auto list = queue->begin("mistral5 prompt pass");
        if (!list) {
            return forward_error(list);
        }
        Encoder* enc = list->compute();
        encode_embed(enc, ws.embed_rows, cur_ws, m, true);

        unsettled = true;

        const std::size_t topk = sz(config.experts_per_token);
        const std::size_t num_exp = sz(config.num_experts);
        const std::size_t latent = sz(config.moe_latent_size);
        const std::size_t inter = sz(config.moe_intermediate_size);

        std::vector<std::uint32_t> exp_counts;
        std::vector<std::uint32_t> exp_offsets;
        std::vector<std::uint32_t> exp_cursor;
        std::vector<int> unique_experts;
        std::vector<std::uint32_t> unique_offsets;
        std::vector<std::uint32_t> unique_counts;
        if (config.num_moe_blocks() > 0) {
            exp_counts.resize(num_exp);
            exp_offsets.resize(num_exp);
            exp_cursor.resize(num_exp);
            unique_experts.reserve(num_exp);
            unique_offsets.reserve(num_exp);
            unique_counts.reserve(num_exp);
        }

        auto sample_start = wall_start;
        bool seen_moe_block = false;
        std::size_t moe_pos = 0;
        for (int b = 0; b < config.num_blocks; ++b) {
            const BlockSpec& spec = config.blocks[sz(b)];
            const GpuBlock& g = blocks[sz(b)];
            const bool need_mixer_f32 =
                spec.mixer == MixerKind::Gdp ||
                (spec.has_indexer &&
                 static_cast<std::size_t>(position) + m > sz(config.index_topk));

            if (spec.ffn == FfnKind::Moe) {
                // Pre-mixer shortcut read + down_proj + router for all M tokens.
                encode_pass_wide_read_norm(enc, cur_ws, g.shortcut_read_logit, g.shortcut_pre_norm,
                                           ws.shortcut_f32, ws.shortcut_f16, m,
                                           /*write_f32=*/true, /*write_f16=*/true, true);
                matmul_bf16(enc, g.down_proj, ws.shortcut_f16, ws.routed_latent, m, false);
                matmul_bf16_f32(enc, g.router, ws.shortcut_f32, ws.router_logits, m, true);

                const bool use_bonus = options.cache_bonus > 0.0f && store != nullptr;
                const Address bits_addr = write_cached_bits(g.expert_layer_idx);
                const Mistral5RouterParams rp{
                    .num_experts = u32(num_exp),
                    .topk = u32(topk),
                    .has_bias = g.router_bias != 0 ? 1u : 0u,
                    .bias_on_logits = config.router_bias_space == RouterBiasSpace::Logit ? 1u : 0u,
                    .routed_scale = config.routed_scaling_factor,
                    .cache_bonus = use_bonus ? options.cache_bonus : 0.0f,
                    .has_cached_bits = use_bonus ? 1u : 0u,
                    .tokens = u32(m),
                };
                step(enc, "mistral5_router",
                     {ws.router_logits, g.router_bias != 0 ? g.router_bias : zeros.address,
                      ws.picked, ws.weights, bits_addr, param(rp)},
                     m, 32, false);
            }

            // Mixer sublayer for all M tokens.
            encode_pass_wide_read_norm(enc, cur_ws, g.attn_conn.read_logit, g.attention_norm,
                                       ws.normed_f32, ws.normed_f16, m, need_mixer_f32,
                                       /*write_f16=*/true, true);
            if (spec.mixer == MixerKind::Gdp) {
                encode_pass_gdp(enc, g, position, ws.normed_f32, ws.normed_f16, ws.phase_base,
                                ws.block_out, m);
            } else {
                encode_pass_sparse_mqa(enc, g, spec.has_indexer, position, ws.normed_f32,
                                       ws.normed_f16, ws.phase_base, ws.block_out, m);
            }
            encode_pass_wide_write(enc, cur_ws, ws.block_out, zeros.address, g.attn_conn, next_ws,
                                   m, false, true);
            std::swap(cur_ws, next_ws);

            if (spec.ffn == FfnKind::None) {
                continue;
            }

            encode_pass_wide_read_norm(enc, cur_ws, g.ffn_conn.read_logit, g.ffn_norm,
                                       ws.normed_f32, ws.normed_f16, m, /*write_f32=*/false,
                                       /*write_f16=*/true, true);

            if (spec.ffn == FfnKind::Dense) {
                encode_pass_dense_ffn(enc, g.dense_w1, g.dense_w2, ws.normed_f16, ws.phase_base,
                                      ws.block_out, m, true);
                encode_pass_wide_write(enc, cur_ws, ws.block_out, zeros.address, g.ffn_conn,
                                       next_ws, m, false, true);
                std::swap(cur_ws, next_ws);
                continue;
            }

            // Shared expert runs in the same command buffer before we wait on the router picks.
            encode_pass_dense_ffn(enc, g.shared_w1, g.shared_w2, ws.normed_f16, ws.phase_base,
                                  ws.shared_y, m, false);

            const int next_moe = (moe_pos + 1 < moe_blocks.size()) ? moe_blocks[moe_pos + 1] : -1;
            ++moe_pos;
            if (use_prefetch && next_moe >= 0) {
                // ws.shortcut_f32 was already consumed by this block's router at block start.
                const GpuBlock& ng = blocks[sz(next_moe)];
                encode_pass_wide_read_norm(enc, cur_ws, ng.shortcut_read_logit,
                                           ng.shortcut_pre_norm, ws.shortcut_f32, ws.shortcut_f16,
                                           m, /*write_f32=*/true, /*write_f16=*/false, true);
                matmul_bf16_f32(enc, ng.router, ws.shortcut_f32, ws.guess_logits, m, false);
            }

            const std::uint64_t router_val = queue->submit(*list);
            allowed_submits.emplace_back(router_val, metal::host_time_seconds());
            profile.submits += 1;
            const auto wait_start = std::chrono::steady_clock::now();
            if (!queue->wait(router_val, kWaitTimeout)) {
                return fail(ErrorCode::Timeout, "GPU timed out at prompt block {} router", b);
            }
            const auto now = std::chrono::steady_clock::now();
            profile.gpu_wait_seconds += std::chrono::duration<double>(now - wait_start).count();
            reset_arena0_if_idle();

            if (seen_moe_block) {
                const double step_launch = take_launch_seconds(queue->drain_timings());
                const double step_wall = std::chrono::duration<double>(now - sample_start).count();
                observe_memory(step_wall, step_launch, /*in_prompt=*/true);
                sample_start = std::chrono::steady_clock::now();
            }
            seen_moe_block = true;

            // Group M * topk token-expert assignments by expert id, ordered from rarest to most
            // frequent so the layer's hottest prompt experts stay resident in its quota slots.
            std::ranges::fill(exp_counts, 0u);
            const std::size_t total_assign = m * topk;
            for (std::size_t idx = 0; idx < total_assign; ++idx) {
                const auto e = static_cast<std::size_t>(ws.picked_cpu[idx]);
                exp_counts[e] += 1u;
            }
            unique_experts.clear();
            for (std::size_t e = 0; e < num_exp; ++e) {
                if (exp_counts[e] > 0) {
                    unique_experts.push_back(static_cast<int>(e));
                }
            }
            std::ranges::sort(unique_experts, [&](int a, int b) {
                const std::uint32_t ca = exp_counts[static_cast<std::size_t>(a)];
                const std::uint32_t cb = exp_counts[static_cast<std::size_t>(b)];
                return ca != cb ? ca < cb : a < b;
            });
            unique_offsets.clear();
            unique_counts.clear();
            std::uint32_t running = 0;
            for (const int e_id : unique_experts) {
                const auto e = static_cast<std::size_t>(e_id);
                const std::uint32_t cnt = exp_counts[e];
                exp_offsets[e] = running;
                exp_cursor[e] = running;
                unique_offsets.push_back(running);
                unique_counts.push_back(cnt);
                running += cnt;
            }
            for (std::size_t t = 0; t < m; ++t) {
                for (std::size_t r = 0; r < topk; ++r) {
                    const std::size_t idx = t * topk + r;
                    const auto e = static_cast<std::size_t>(ws.picked_cpu[idx]);
                    const std::uint32_t slot = exp_cursor[e]++;
                    ws.gather_tok_cpu[slot] = static_cast<std::int32_t>(t);
                    ws.tok_slot_cpu[idx] = static_cast<std::int32_t>(slot);
                }
            }

            Address p_off = ws.phase_base;
            const auto p_slice = [&](std::size_t bytes) {
                const Address a = p_off;
                p_off += align256(std::max<std::size_t>(bytes, 16));
                return a;
            };
            const Address gather_x_f16 = p_slice(total_assign * latent * sizeof(std::uint16_t));
            const Address moe_mid_f32 = p_slice(total_assign * inter * sizeof(float));
            const Address moe_mid_f16 = p_slice(total_assign * inter * sizeof(std::uint16_t));
            const Address gather_y = p_slice(total_assign * latent * sizeof(float));
            const Address latent_f16 = p_slice(m * latent * sizeof(std::uint16_t));
            const Address accum_tmp =
                latent > 4096 ? p_slice(m * latent * sizeof(float)) : zeros.address;

            const std::size_t avail_slots = store->pool().live_slots() > store->lent_count()
                                                ? (store->pool().live_slots() - store->lent_count())
                                                : 1;
            const std::size_t num_moe_layers =
                std::max<std::size_t>(1, sz(config.num_moe_blocks()));
            const std::size_t policy_quota =
                static_cast<std::size_t>(std::max(1, store->policy().quota(g.expert_layer_idx)));
            const std::size_t eff_quota =
                std::min(policy_quota, std::max<std::size_t>(1, avail_slots / num_moe_layers));
            const std::size_t half_pool = std::max<std::size_t>(1, avail_slots / 2);
            const std::size_t streaming_batch = std::max<std::size_t>(topk, eff_quota / 2);
            const std::size_t max_batch = (avail_slots >= num_moe_layers * num_exp)
                                              ? half_pool
                                              : std::min(half_pool, streaming_batch);

            std::uint64_t last_sub_val = 0;
            for (std::size_t u0 = 0, chunk_idx = 0; u0 < unique_experts.size();
                 u0 += max_batch, ++chunk_idx) {
                const std::size_t u1 = std::min(unique_experts.size(), u0 + max_batch);
                const bool is_last = (u1 == unique_experts.size());
                const auto sub_experts = std::span<const int>(unique_experts).subspan(u0, u1 - u0);
                const std::uint64_t next_submit = queue->last_submitted_value() + 1;
                experts::AcquireInfo acq_info;
                auto acquisition =
                    store->begin_acquire(g.expert_layer_idx, sub_experts, next_submit,
                                         queue->completed_value(), &acq_info,
                                         /*cancel_guesses=*/false);
                if (!acquisition) {
                    return forward_error(acquisition);
                }

                cur_params = &*arenas[chunk_idx % 2];
                cur_params->reset();
                list = queue->begin("mistral5 prompt experts");
                if (!list) {
                    while (!acquisition->done() && store->wait_any(*acquisition)) {
                    }
                    return forward_error(list);
                }
                enc = list->compute();

                if (u0 == 0) {
                    const std::size_t gather_width = (latent % 4 == 0) ? (latent / 4) : latent;
                    const Mistral5GatherParams gp{
                        .cols = u32(latent),
                        .count = u32(total_assign),
                    };
                    const MTL::Size g_grid =
                        MTL::Size::Make(groups_of(gather_width, 64), total_assign, 1);
                    step_2d(enc, "mistral5_gather_to_f16",
                            {ws.routed_latent, ws.gather_tok, gather_x_f16, param(gp)}, g_grid, 64,
                            true);
                }

                const std::size_t row_begin = unique_offsets[u0];
                const std::size_t row_end =
                    unique_offsets[u1 - 1] + static_cast<std::size_t>(unique_counts[u1 - 1]);
                const std::size_t sub_rows = row_end - row_begin;

                for (std::size_t u = u0; u < u1; ++u) {
                    const Mistral5ExpertProduct prod = expert_product(acquisition->slots[u - u0]);
                    const std::size_t off = unique_offsets[u];
                    const std::size_t cnt = unique_counts[u];
                    matmul_mxfp4(enc, prod.w1_codes, prod.w1_scales, inter, latent,
                                 gather_x_f16 + off * latent * sizeof(std::uint16_t),
                                 moe_mid_f32 + off * inter * sizeof(float), cnt, false);
                }
                metal::barrier(enc);

                const std::size_t relu_n = sub_rows * inter;
                const Mistral5ClampedRelu2Params rp{
                    .count = u32(relu_n),
                    .clamp_scale = config.clamp_scale,
                };
                step(enc, "mistral5_clamped_relu2_f16_pass",
                     {moe_mid_f32 + row_begin * inter * sizeof(float),
                      moe_mid_f16 + row_begin * inter * sizeof(std::uint16_t), param(rp)},
                     groups_of((relu_n + 3) / 4, kThreads), kThreads, true);

                for (std::size_t u = u0; u < u1; ++u) {
                    const Mistral5ExpertProduct prod = expert_product(acquisition->slots[u - u0]);
                    const std::size_t off = unique_offsets[u];
                    const std::size_t cnt = unique_counts[u];
                    matmul_mxfp4(enc, prod.w2_codes, prod.w2_scales, latent, inter,
                                 moe_mid_f16 + off * inter * sizeof(std::uint16_t),
                                 gather_y + off * latent * sizeof(float), cnt, false);
                }
                metal::barrier(enc);

                if (is_last) {
                    const Mistral5AccumExpertsParams ap{
                        .cols = u32(latent),
                        .tokens = u32(m),
                        .topk = u32(topk),
                        .eps = config.rms_norm_eps,
                    };
                    step(enc, "mistral5_accum_experts_norm_f16",
                         {gather_y, ws.tok_slot, ws.weights, g.latent_norm, latent_f16, accum_tmp,
                          param(ap)},
                         m, kThreads, true);

                    matmul_bf16(enc, g.up_proj, latent_f16, ws.block_out, m, true);
                    encode_pass_wide_write(enc, cur_ws, ws.block_out, ws.shared_y, g.ffn_conn,
                                           next_ws, m, true, false);
                }

                const std::uint64_t gate_at = ++gate_value;
                const std::uint64_t sub_val = queue->submit_gated(*list, gate_event.get(), gate_at);
                profile.submits += 1;
                const auto fail_open = [&](Error error) -> Result<std::span<const float>> {
                    gate_event->setSignaledValue(gate_at);
                    (void)queue->wait(sub_val, kWaitTimeout);
                    return std::unexpected(std::move(error));
                };

                if (use_prefetch && !is_last) {
                    const std::size_t u2 = std::min(unique_experts.size(), u1 + max_batch);
                    const auto next_sub = std::span<const int>(unique_experts).subspan(u1, u2 - u1);
                    store->prefetch(g.expert_layer_idx, next_sub, queue->completed_value());
                }

                while (!acquisition->done()) {
                    double waited = 0;
                    if (auto ready = store->wait_any(*acquisition, &waited); !ready) {
                        return fail_open(ready.error());
                    }
                    profile.expert_wait_seconds += waited;
                }
                profile.expert_hits += static_cast<std::uint64_t>(acq_info.hits);
                profile.expert_misses += static_cast<std::uint64_t>(acq_info.misses);

                if (last_sub_val != 0) {
                    const auto sw = std::chrono::steady_clock::now();
                    if (!queue->wait(last_sub_val, kWaitTimeout)) {
                        return fail_open(
                            Error{ErrorCode::Timeout, "GPU timed out at prompt MoE sub-batch"});
                    }
                    profile.gpu_wait_seconds +=
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - sw)
                            .count();
                }

                gate_event->setSignaledValue(gate_at);
                allowed_submits.emplace_back(sub_val, metal::host_time_seconds());
                last_sub_val = sub_val;
            }

            if (use_prefetch && next_moe >= 0) {
                pass_prefetch(next_moe, m, ws.guess_logits_cpu, streaming_batch);
            }
            if (last_sub_val != 0) {
                const auto sw = std::chrono::steady_clock::now();
                if (!queue->wait(last_sub_val, kWaitTimeout)) {
                    return fail(ErrorCode::Timeout, "GPU timed out at prompt MoE final sub-batch");
                }
                profile.gpu_wait_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - sw).count();
            }
            std::swap(cur_ws, next_ws);
            reset_arena0_if_idle();
            list = queue->begin("mistral5 prompt pass");
            if (!list) {
                return forward_error(list);
            }
            enc = list->compute();
        }

        if (compute_logits) {
            const Address last_streams =
                cur_ws + (m - 1) * sz(config.stream_size()) * sizeof(float);
            wide_read_norm(enc, last_streams, readout_logit, final_norm, addr(normed));
            matvec(enc, lm_head, addr(normed), addr(logits), false);
        }

        const std::uint64_t done_val = queue->submit(*list);
        allowed_submits.emplace_back(done_val, metal::host_time_seconds());
        profile.submits += 1;
        const auto wait_start = std::chrono::steady_clock::now();
        if (!queue->wait(done_val, kWaitTimeout)) {
            return fail(ErrorCode::Timeout, "GPU timed out at prompt pass end");
        }
        const auto end_now = std::chrono::steady_clock::now();
        profile.gpu_wait_seconds += std::chrono::duration<double>(end_now - wait_start).count();
        const double launch_seconds = take_launch_seconds(queue->drain_timings());
        reset_arena0_if_idle();

        if (store) {
            // The cache policy counts one prompt pass as one token (ADR-016).
            store->end_token();
        }
        position += static_cast<std::int64_t>(m);
        profile.tokens += m;
        unsettled = false;
        const double tail_wall = std::chrono::duration<double>(end_now - sample_start).count();
        const double pass_wall = std::chrono::duration<double>(end_now - wall_start).count();
        profile.wall_seconds += pass_wall;
        observe_memory(tail_wall, launch_seconds, /*in_prompt=*/true);
        return std::span<const float>(static_cast<const float*>(logits->contents()),
                                      sz(config.vocab_size));
    }

    Result<std::span<const float>> prompt(std::span<const std::int32_t> tokens) {
        if (unsettled) {
            if (auto settled = settle(); !settled) {
                return std::unexpected(settled.error());
            }
        }
        if (tokens.empty()) {
            return fail(ErrorCode::InvalidArgument, "prompt requires at least one token");
        }
        if (static_cast<std::int64_t>(tokens.size()) > options.max_context - position) {
            return fail(ErrorCode::InvalidArgument,
                        "prompt of {} tokens at position {} exceeds max_context {}", tokens.size(),
                        position, options.max_context);
        }
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || tokens[i] >= config.vocab_size) {
                return fail(ErrorCode::InvalidArgument,
                            "prompt token {} at index {} is out of range [0, {})", tokens[i], i,
                            config.vocab_size);
            }
        }

        if (tokens.size() == 1) {
            return decode_one(tokens[0], /*compute_logits=*/true);
        }
        if (options.prompt_pass_tokens == 1) {
            std::span<const float> last;
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                auto step_out = decode_one(tokens[i], /*compute_logits=*/i + 1 == tokens.size());
                if (!step_out) {
                    return forward_error(step_out);
                }
                last = *step_out;
            }
            return last;
        }

        const std::size_t pass_cap = static_cast<std::size_t>(
            options.prompt_pass_tokens > 0 ? options.prompt_pass_tokens : kDefaultPromptPassTokens);
        const std::size_t max_m = std::min(tokens.size(), pass_cap);
        PromptWorkspace ws = plan_prompt_workspace(max_m);

        // Borrow workspace from the expert slot pool when at least half of the pool stays free for
        // expert streaming; otherwise allocate a temporary shared buffer for the prompt call.
        if (store && store->pool().slot_size() > 0) {
            const std::size_t slot_bytes = static_cast<std::size_t>(store->pool().slot_size());
            const std::size_t needed_slots = (ws.total_bytes + slot_bytes - 1) / slot_bytes;
            const std::size_t min_free = std::max<std::size_t>(2 * sz(config.experts_per_token),
                                                               store->pool().live_slots() / 2);
            if (needed_slots + min_free <= store->pool().live_slots()) {
                held_loan = store->lend(needed_slots, queue->completed_value());
            }
        }
        if (held_loan) {
            bind_workspace(ws, reinterpret_cast<std::uint8_t*>(held_loan->data),
                           held_loan->gpu_address);
        } else {
            auto made = device->new_shared_buffer(ws.total_bytes, "mistral5 prompt workspace");
            if (!made) {
                return forward_error(made);
            }
            temp_ws_buffer = std::move(*made);
            residency->add(temp_ws_buffer.get());
            residency->commit();
            bind_workspace(ws, static_cast<std::uint8_t*>(temp_ws_buffer->contents()),
                           temp_ws_buffer->gpuAddress());
        }

        struct Guard {
            Impl* self;
            ~Guard() {
                if (!self->unsettled) {
                    self->release_prompt_workspace();
                }
            }
        } guard{this};

        std::span<const float> last;
        for (std::size_t off = 0; off < tokens.size(); off += pass_cap) {
            const std::size_t m = std::min(pass_cap, tokens.size() - off);
            const bool is_last = (off + m == tokens.size());
            auto out = run_prompt_pass(tokens.subspan(off, m), ws, is_last);
            if (!out) {
                return forward_error(out);
            }
            last = *out;
        }
        return last;
    }

    // --- Rolling state, append-only entries, and error settlement ------------------------

    std::vector<std::span<std::byte>> rolling_parts() const {
        std::vector<std::span<std::byte>> parts;
        const std::size_t conv_bytes =
            sz(config.gdp_conv_kernel - 1) * sz(config.gdp_conv_channels()) * sizeof(float);
        const std::size_t state_bytes = sz(config.gdp_num_v_heads) * sz(config.gdp_v_head_dim) *
                                        sz(config.gdp_qk_head_dim) * sizeof(float);
        for (int b = 0; b < config.num_blocks; ++b) {
            if (config.blocks[sz(b)].mixer == MixerKind::Gdp) {
                const GpuBlock& g = blocks[sz(b)];
                parts.emplace_back(static_cast<std::byte*>(g.conv_state->contents()), conv_bytes);
                parts.emplace_back(static_cast<std::byte*>(g.gdp_state->contents()), state_bytes);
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
        if (unsettled) {
            if (auto settled = settle(); !settled) {
                return settled;
            }
        }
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

    std::uint64_t entry_bytes(std::int64_t from, std::int64_t to) const {
        if (from < 0 || from > to || to > options.max_context) {
            return 0;
        }
        const auto count = static_cast<std::uint64_t>(to - from);
        const std::uint64_t kv_row =
            static_cast<std::uint64_t>(config.head_dim) * sizeof(std::uint16_t);
        const std::uint64_t idx_row =
            static_cast<std::uint64_t>(config.index_head_dim) * sizeof(std::uint16_t);
        std::uint64_t total = 0;
        for (const BlockSpec& spec : config.blocks) {
            if (spec.mixer != MixerKind::SparseMqa) {
                continue;
            }
            total += count * (2 * kv_row + (spec.has_indexer ? idx_row : 0));
        }
        return total;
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
        const auto f = static_cast<std::size_t>(from);
        const auto count = static_cast<std::size_t>(to - from);
        const std::size_t kv_row = sz(config.head_dim) * sizeof(std::uint16_t);
        const std::size_t idx_row = sz(config.index_head_dim) * sizeof(std::uint16_t);
        const auto copy = [&](MTL::Buffer* b, std::size_t first, std::size_t size) {
            std::copy_n(static_cast<const std::byte*>(b->contents()) + first, size, dest.begin());
            dest = dest.subspan(size);
        };
        for (int b = 0; b < config.num_blocks; ++b) {
            const BlockSpec& spec = config.blocks[sz(b)];
            if (spec.mixer != MixerKind::SparseMqa) {
                continue;
            }
            const GpuBlock& g = blocks[sz(b)];
            copy(g.k_cache, f * kv_row, count * kv_row);
            copy(g.v_cache, f * kv_row, count * kv_row);
            if (spec.has_indexer) {
                copy(g.idx_k_cache, f * idx_row, count * idx_row);
            }
        }
        return {};
    }

    Status restore_entries(std::int64_t from, std::int64_t to, std::span<const std::byte> in) {
        if (unsettled) {
            if (auto settled = settle(); !settled) {
                return settled;
            }
        }
        if (auto ok = check_entries(from, to, in.size(), "restore_entries"); !ok) {
            return ok;
        }
        const auto f = static_cast<std::size_t>(from);
        const auto count = static_cast<std::size_t>(to - from);
        const std::size_t kv_row = sz(config.head_dim) * sizeof(std::uint16_t);
        const std::size_t idx_row = sz(config.index_head_dim) * sizeof(std::uint16_t);
        const auto copy = [&](MTL::Buffer* b, std::size_t first, std::size_t size) {
            std::copy_n(in.begin(), size, static_cast<std::byte*>(b->contents()) + first);
            in = in.subspan(size);
        };
        for (int b = 0; b < config.num_blocks; ++b) {
            const BlockSpec& spec = config.blocks[sz(b)];
            if (spec.mixer != MixerKind::SparseMqa) {
                continue;
            }
            const GpuBlock& g = blocks[sz(b)];
            copy(g.k_cache, f * kv_row, count * kv_row);
            copy(g.v_cache, f * kv_row, count * kv_row);
            if (spec.has_indexer) {
                copy(g.idx_k_cache, f * idx_row, count * idx_row);
            }
        }
        return {};
    }

    void reset() {
        (void)settle();
        for (const auto& part : rolling_parts()) {
            std::ranges::fill(part, std::byte{0});
        }
        position = 0;
    }

    void clear_entries() {
        for (GpuBlock& g : blocks) {
            for (MTL::Buffer* b : {g.k_cache.buffer, g.v_cache.buffer, g.idx_k_cache.buffer}) {
                if (b != nullptr) {
                    std::memset(b->contents(), 0, b->length());
                }
            }
        }
    }

    Status settle() {
        if (!unsettled) {
            return {};
        }
        if (gate_event) {
            gate_event->setSignaledValue(gate_value);
        }
        if (queue) {
            const std::uint64_t last = queue->last_submitted_value();
            if (!queue->wait(last, kSettleTimeout)) {
                return fail(ErrorCode::Timeout,
                            "the GPU did not finish the work of a failed step in {} s ({} of {} "
                            "command buffers done); try again, or load the model again",
                            kSettleTimeout.count(), queue->completed_value(), last);
            }
            (void)queue->drain_timings_through(last);
        }
        if (awake_queue) {
            (void)awake_queue->wait(awake_queue->last_submitted_value(), kSettleTimeout);
            (void)awake_queue->drain_timings();
        }
        release_prompt_workspace();
        allowed_submits.clear();
        for (auto& arena : arenas) {
            if (arena) {
                arena->reset();
            }
        }
        unsettled = false;
        clear_entries();
        for (const auto& part : rolling_parts()) {
            std::ranges::fill(part, std::byte{0});
        }
        position = 0;
        return {};
    }
};

GpuRunner::GpuRunner(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuRunner::~GpuRunner() = default;

Result<std::unique_ptr<GpuRunner>> GpuRunner::open(const std::filesystem::path& model_dir,
                                                   const GpuRunnerOptions& options) {
    auto config = Mistral5Config::load_dir(model_dir);
    if (!config) {
        return forward_error(config);
    }
    if (options.max_context <= 0) {
        return fail(ErrorCode::InvalidArgument, "max_context {} is not positive",
                    options.max_context);
    }
    const auto& c = *config;
    const bool bad_moe =
        c.num_moe_blocks() > 0 &&
        (c.num_experts > static_cast<int>(MACINFER_MISTRAL5_MAX_EXPERTS) ||
         c.experts_per_token > static_cast<int>(MACINFER_MISTRAL5_MAX_TOPK_EXPERTS) ||
         c.moe_latent_size % 32 != 0 || c.moe_intermediate_size % 32 != 0);
    if (c.num_residual_streams > static_cast<int>(MACINFER_MISTRAL5_MAX_STREAMS) ||
        c.gdp_qk_head_dim > static_cast<int>(MACINFER_MISTRAL5_MAX_GDP_KDIM) ||
        c.gdp_v_head_dim > static_cast<int>(MACINFER_MISTRAL5_MAX_GDP_VDIM) ||
        c.gdp_num_householder > static_cast<int>(MACINFER_MISTRAL5_MAX_HOUSEHOLDER) ||
        c.gdp_conv_kernel < 2 || c.head_dim > static_cast<int>(MACINFER_MISTRAL5_MAX_HEAD_DIM) ||
        bad_moe) {
        return fail(ErrorCode::Unsupported,
                    "Mistral 5 kernels cannot run this config (streams={}, gdp={}x{} hh={}, "
                    "head_dim={}, experts={}/{})",
                    c.num_residual_streams, c.gdp_qk_head_dim, c.gdp_v_head_dim,
                    c.gdp_num_householder, c.head_dim, c.experts_per_token, c.num_experts);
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

const Mistral5Config& GpuRunner::config() const {
    return impl_->config;
}

std::uint64_t GpuRunner::fixed_bytes() const {
    return impl_->fixed;
}

std::uint64_t GpuRunner::cache_bytes() const {
    return impl_->store ? impl_->store->pool().live_bytes() : 0;
}

std::vector<experts::CacheShrink> GpuRunner::take_cache_shrinks() {
    return impl_->cache_watch ? impl_->cache_watch->take_shrinks()
                              : std::vector<experts::CacheShrink>{};
}

experts::StoreStats GpuRunner::store_stats() const {
    return impl_->store ? impl_->store->stats() : experts::StoreStats{};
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

} // namespace macinfer::mistral5
