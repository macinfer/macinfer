// Mistral 5 decode on the GPU (model/mistral5/gpu_runner.hpp; design doc: Expert streaming,
// Kernels).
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
constexpr std::uint64_t kArenaChunk = std::uint64_t{1} << 30;
constexpr std::uint64_t kMargin = std::uint64_t{2} << 30;
constexpr std::size_t kWideRows = 1024;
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

constexpr std::array<std::string_view, 17> kKernelNames{{
    "mistral5_add",
    "mistral5_clamped_relu2",
    "mistral5_conv_step",
    "mistral5_experts_w1_relu2",
    "mistral5_experts_w2_sum",
    "mistral5_gdp_step",
    "mistral5_indexer_scores",
    "mistral5_layer_norm",
    "mistral5_matvec_bf16",
    "mistral5_matvec_bf16_wide",
    "mistral5_rms_norm",
    "mistral5_router",
    "mistral5_sparse_mqa_attention",
    "mistral5_store_kv_idx",
    "mistral5_topk",
    "mistral5_wide_read_norm",
    "mistral5_wide_write",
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

    // Sparse MQA + DSA indexer
    GpuMatrix attn_wq, attn_wk, attn_wv, attn_wo;
    Address idx_q_norm_w = 0, idx_q_norm_b = 0;
    GpuMatrix idx_wq_b, idx_wk, idx_weights_proj;
    Address idx_k_norm_w = 0, idx_k_norm_b = 0;
    GpuBuf k_cache;
    GpuBuf v_cache;
    GpuBuf idx_k_cache;
    GpuBuf scores;
    GpuBuf positions;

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
    GpuMatrix down_proj;
    Address latent_norm = 0;
    GpuMatrix up_proj;
    GpuMatrix shared_w1, shared_w2;
    int expert_layer_idx = -1;
};

} // namespace

struct GpuRunner::Impl {
    Mistral5Config config;
    GpuRunnerOptions options;
    std::optional<metal::Device> device;
    std::optional<metal::PipelineCache> pipelines;
    std::array<MTL::ComputePipelineState*, kKernelNames.size()> kernel_pipes{};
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
    std::vector<BlockWeightStore> block_stores;
    std::optional<ModelWeightStore> model_store;

    std::vector<GpuBlock> blocks;
    Address readout_logit = 0;
    Address final_norm = 0;
    GpuMatrix lm_head;
    std::unique_ptr<experts::ExpertStore> store;
    std::array<std::uint64_t, kExpertParts.size()> expert_offsets{};
    std::optional<experts::CacheWatch> cache_watch;
    std::size_t min_cache_slots = 0;
    bool use_prefetch = false;

    // Scratch buffers for one token.
    GpuBuf streams_a;
    GpuBuf streams_b;
    GpuBuf normed;
    GpuBuf shortcut_normed;
    GpuBuf routed_latent;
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

    std::vector<int> picked;
    std::vector<int> guesses;
    std::vector<std::pair<std::uint64_t, double>> allowed_submits;
    std::int64_t position = 0;
    DecodeProfile profile;
    metal::QueueStats profile_start;

    static Address addr(const GpuBuf& b, std::size_t floats = 0) {
        return b.address + floats * sizeof(float);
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
                device->new_shared_buffer(static_cast<std::size_t>(chunk), "mistral5 weights");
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
        if (values.empty()) {
            return Address{0};
        }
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
        auto address = params->push(value);
        return address ? *address : 0;
    }

    void step(Encoder* e, KernelId id, std::initializer_list<Address> args, std::size_t groups,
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
        } else {
            step(e, "mistral5_matvec_bf16", {m.address, x, y, param(p)},
                 groups_of(m.rows, kRowsPerGroup), kThreads, barrier);
        }
    }

    void rms_norm(Encoder* e, Address x, Address weight, Address out, std::size_t size, float eps,
                  bool barrier = true) {
        const Mistral5NormParams p{.size = u32(size), .eps = eps};
        step(e, "mistral5_rms_norm", {x, weight, out, param(p)}, 1, kThreads, barrier);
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
        const std::size_t total = sz(config.stream_size());
        step(e, "mistral5_wide_write",
             {cur_streams, update, extra_update, conn.write_logit, conn.retention_logit,
              next_streams, param(p)},
             groups_of(total, kThreads), kThreads, barrier);
    }

    void encode_dense_ffn(Encoder* e, const GpuMatrix& w1, const GpuMatrix& w2, Address x,
                          Address out) {
        matvec(e, w1, x, addr(scratch[0]));
        const Mistral5ClampedRelu2Params rp{
            .count = u32(w1.rows),
            .clamp_scale = config.clamp_scale,
        };
        step(e, "mistral5_clamped_relu2", {addr(scratch[0]), param(rp)},
             groups_of(w1.rows, kThreads), kThreads);
        matvec(e, w2, addr(scratch[0]), out);
    }

    void encode_gdp(Encoder* e, const GpuBlock& g, std::int64_t pos, Address x, Address out) {
        // Project q, k, v, gate, decay, and beta in parallel before the barrier.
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
             groups_of(channels, kThreads), kThreads);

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

        matvec(e, g.attn_wq, x, addr(scratch[0]), false);
        matvec(e, g.attn_wk, x, addr(scratch[1]), false);
        matvec(e, g.attn_wv, x, addr(scratch[2]), !has_indexer);

        if (has_indexer) {
            layer_norm(e, x, g.idx_q_norm_w, g.idx_q_norm_b, addr(scratch[3]),
                       sz(config.hidden_size), config.indexer_norm_eps, false);
            matvec(e, g.idx_wk, x, addr(scratch[4]), false);
            matvec(e, g.idx_weights_proj, x, addr(scratch[5]), true);

            matvec(e, g.idx_wq_b, addr(scratch[3]), addr(scratch[6]), false);
            layer_norm(e, addr(scratch[4]), g.idx_k_norm_w, g.idx_k_norm_b, addr(scratch[3]),
                       idx_dim, config.indexer_norm_eps, true);
        }

        const Mistral5StoreKvParams sp{
            .head_dim = u32(head_dim),
            .index_dim = u32(idx_dim),
            .position = static_cast<std::uint32_t>(pos),
            .has_indexer = has_indexer ? 1u : 0u,
        };
        const std::size_t store_n = has_indexer ? std::max(head_dim, idx_dim) : head_dim;
        step(e, "mistral5_store_kv_idx",
             {addr(scratch[1]), addr(scratch[2]), has_indexer ? addr(scratch[3]) : zeros.address,
              addr(g.k_cache), addr(g.v_cache), has_indexer ? addr(g.idx_k_cache) : zeros.address,
              param(sp)},
             groups_of(store_n, kThreads), kThreads);

        std::size_t count = positions;
        if (has_indexer) {
            count = std::min(positions, sz(config.index_topk));
            if (positions > sz(config.index_topk)) {
                const Mistral5IndexScoreParams ip{
                    .positions = u32(positions),
                    .index_heads = u32(config.index_heads),
                    .index_dim = u32(idx_dim),
                    .pad = 0,
                };
                step(e, "mistral5_indexer_scores",
                     {addr(scratch[6]), addr(scratch[5]), addr(g.idx_k_cache), addr(g.scores),
                      param(ip)},
                     groups_of(positions, kThreads / 32), kThreads);
            }
            const Mistral5TopkParams tp{
                .positions = u32(positions),
                .topk = u32(config.index_topk),
            };
            step(e, "mistral5_topk", {addr(g.scores), addr(g.positions), param(tp)}, 1,
                 MACINFER_MISTRAL5_TOPK_THREADS);
        } else {
            const Mistral5TopkParams tp{
                .positions = u32(positions),
                .topk = u32(positions),
            };
            step(e, "mistral5_topk", {zeros.address, addr(g.positions), param(tp)}, 1,
                 MACINFER_MISTRAL5_TOPK_THREADS);
        }

        const Mistral5AttnParams ap{
            .heads = u32(config.num_heads),
            .head_dim = u32(head_dim),
            .count = u32(count),
            .scale = 1.0f / std::sqrt(static_cast<float>(head_dim)),
        };
        step(e, "mistral5_sparse_mqa_attention",
             {addr(scratch[0]), addr(g.k_cache), addr(g.v_cache), addr(g.positions),
              addr(scratch[1]), param(ap)},
             sz(config.num_heads), kThreads);

        matvec(e, g.attn_wo, addr(scratch[1]), out);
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
        auto made_residency = metal::ResidencySet::create(*device, "mistral5");
        if (!made_residency) {
            return forward_error(made_residency);
        }
        residency.emplace(std::move(*made_residency));

        auto made_params = metal::ParamArena::create(*device, 4u << 20, "mistral5 params");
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
        if (config.num_moe_blocks() > 0) {
            auto experts_open = RepackedExperts::open(repack, config);
            if (!experts_open) {
                return forward_error(experts_open);
            }
            repacked.emplace(std::move(*experts_open));
        }

        const auto lookup = lookup_in(*fixed_file);
        for (int b = 0; b < config.num_blocks; ++b) {
            auto loaded =
                BlockWeightStore::load(lookup, config, b, &maps, repacked ? &*repacked : nullptr);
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

        if (auto placed = place_weights(); !placed) {
            return placed;
        }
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
        if (store) {
            queue->add_residency_set(store->pool().residency());
        }
        clear_entries();
        reset();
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
        params->reset();
        return {};
    }

    Status place_weights() {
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
                put_bf16(g.down_proj, w.moe.down_proj);
                put_f32(g.latent_norm, w.moe.latent_norm);
                put_bf16(g.up_proj, w.moe.up_proj);
                put_bf16(g.shared_w1, w.moe.shared_expert.w1);
                put_bf16(g.shared_w2, w.moe.shared_expert.w2);
                g.expert_layer_idx = repacked->expert_layer_index(spec.ffn_sublayer);
            }

            if (!ok) {
                return fail(ErrorCode::OutOfMemory, "cannot place weights of block {}", b);
            }
            blocks.push_back(g);
        }

        auto r_addr = place(model_store->weights().readout_logit);
        auto n_addr = place(model_store->weights().norm);
        auto h_mat = place(model_store->weights().head);
        if (!r_addr || !n_addr || !h_mat) {
            return fail(ErrorCode::OutOfMemory, "cannot place readout, norm, or lm_head");
        }
        readout_logit = *r_addr;
        final_norm = *n_addr;
        lm_head = *h_mat;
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
                const std::size_t kv_bytes = ctx * sz(c.head_dim) * sizeof(float);
                if (auto s = alloc(g.k_cache, kv_bytes, "mistral5 k_cache"); !s) {
                    return s;
                }
                if (auto s = alloc(g.v_cache, kv_bytes, "mistral5 v_cache"); !s) {
                    return s;
                }
                const std::size_t pos_count =
                    spec.has_indexer ? std::min(ctx, sz(c.index_topk)) : ctx;
                if (auto s = alloc(g.positions, pos_count * sizeof(std::int32_t), "mistral5 pos");
                    !s) {
                    return s;
                }
                if (spec.has_indexer) {
                    const std::size_t idx_bytes = ctx * sz(c.index_head_dim) * sizeof(float);
                    if (auto s = alloc(g.idx_k_cache, idx_bytes, "mistral5 idx_k_cache"); !s) {
                        return s;
                    }
                    if (auto s = alloc(g.scores, ctx * sizeof(float), "mistral5 idx_scores"); !s) {
                        return s;
                    }
                }
            }
        }

        const std::size_t big = std::max<std::size_t>({
            sz(c.gdp_conv_channels()),
            sz(c.gdp_out_dim()),
            sz(c.num_heads) * sz(c.head_dim),
            sz(c.index_heads) * sz(c.index_head_dim),
            sz(c.intermediate_size),
            sz(c.shared_intermediate_size()),
            sz(c.experts_per_token) * sz(c.moe_intermediate_size),
            sz(c.num_experts),
            sz(c.moe_latent_size),
            hidden,
        });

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
        if (auto s = alloc(routed_latent,
                           std::max<std::size_t>(sz(c.moe_latent_size), 1) * sizeof(float),
                           "mistral5 routed_latent");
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
        const std::size_t topk = std::max<std::size_t>(sz(c.experts_per_token), 1);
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
        if (auto s = alloc(products_buf, topk * sizeof(Mistral5ExpertProduct), "mistral5 prods");
            !s) {
            return s;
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

    int next_moe_block(int after) const {
        for (int b = after + 1; b < config.num_blocks; ++b) {
            if (config.blocks[sz(b)].ffn == FfnKind::Moe) {
                return b;
            }
        }
        return -1;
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

    void embed_token(std::int32_t token, float* dst) const {
        const std::size_t hidden = sz(config.hidden_size);
        const std::size_t streams = sz(config.num_residual_streams);
        const auto& embed = model_store->weights().embed;
        const std::uint8_t* src = embed.bytes.data() + static_cast<std::size_t>(token) * hidden * 2;
        for (std::size_t i = 0; i < hidden; ++i) {
            std::uint16_t raw = 0;
            std::memcpy(&raw, src + i * 2, 2);
            const float value = bf16_to_float(raw);
            for (std::size_t s = 0; s < streams; ++s) {
                dst[s * hidden + i] = value;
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
        embed_token(token, static_cast<float*>(streams_a->contents()));

        GpuBuf cur = streams_a;
        GpuBuf next = streams_b;
        params->reset();

        auto list = queue->begin("mistral5 decode");
        if (!list) {
            return forward_error(list);
        }
        Encoder* enc = list->compute();
        double launch_seconds = 0;

        for (int b = 0; b < config.num_blocks; ++b) {
            const BlockSpec& spec = config.blocks[sz(b)];
            const GpuBlock& g = blocks[sz(b)];

            // Pre-mixer read for the mixer and, on MoE blocks, for the shortcut routed path.
            wide_read_norm(enc, addr(cur), g.attn_conn.read_logit, g.attention_norm, addr(normed),
                           spec.ffn != FfnKind::Moe);
            if (spec.ffn == FfnKind::Moe) {
                wide_read_norm(enc, addr(cur), g.shortcut_read_logit, g.shortcut_pre_norm,
                               addr(shortcut_normed), true);
            }

            // Mixer sublayer.
            if (spec.mixer == MixerKind::Gdp) {
                encode_gdp(enc, g, position, addr(normed), addr(block_out));
            } else {
                encode_sparse_mqa(enc, g, spec.has_indexer, position, addr(normed),
                                  addr(block_out));
            }
            wide_write(enc, addr(cur), addr(block_out), zeros.address, g.attn_conn, addr(next),
                       false);
            std::swap(cur, next);

            if (spec.ffn == FfnKind::None) {
                continue;
            }

            // Post-mixer read for the FFN / shared expert.
            wide_read_norm(enc, addr(cur), g.ffn_conn.read_logit, g.ffn_norm, addr(normed));

            if (spec.ffn == FfnKind::Dense) {
                encode_dense_ffn(enc, g.dense_w1, g.dense_w2, addr(normed), addr(block_out));
                wide_write(enc, addr(cur), addr(block_out), zeros.address, g.ffn_conn, addr(next),
                           false);
                std::swap(cur, next);
                continue;
            }

            // Latent shortcut MoE: shared expert + routed down_proj + router (+ prefetch guess).
            encode_dense_ffn(enc, g.shared_w1, g.shared_w2, addr(normed), addr(shared_y));
            matvec(enc, g.down_proj, addr(shortcut_normed), addr(routed_latent), false);
            matvec(enc, g.router, addr(shortcut_normed), addr(scratch[0]), true);

            const Mistral5RouterParams rp{
                .num_experts = u32(config.num_experts),
                .topk = u32(config.experts_per_token),
                .has_bias = g.router_bias != 0 ? 1u : 0u,
                .bias_on_logits = config.router_bias_space == RouterBiasSpace::Logit ? 1u : 0u,
                .routed_scale = config.routed_scaling_factor,
                .pad = 0,
            };
            step(enc, "mistral5_router",
                 {addr(scratch[0]), g.router_bias != 0 ? g.router_bias : zeros.address,
                  addr(experts_picked), addr(expert_weights), param(rp)},
                 1, 32);

            const int next_moe = use_prefetch ? next_moe_block(b) : -1;
            if (next_moe >= 0) {
                const GpuBlock& ng = blocks[sz(next_moe)];
                matvec(enc, ng.router, addr(normed), addr(scratch[0]));
                const Mistral5RouterParams nrp{
                    .num_experts = u32(config.num_experts),
                    .topk = u32(config.experts_per_token),
                    .has_bias = ng.router_bias != 0 ? 1u : 0u,
                    .bias_on_logits = config.router_bias_space == RouterBiasSpace::Logit ? 1u : 0u,
                    .routed_scale = config.routed_scaling_factor,
                    .pad = 0,
                };
                step(enc, "mistral5_router",
                     {addr(scratch[0]), ng.router_bias != 0 ? ng.router_bias : zeros.address,
                      addr(guessed_picked), addr(guessed_weights), param(nrp)},
                     1, 32);
            }

            // Submit up to the router and wait for picked experts.
            const std::uint64_t router_val = queue->submit(*list);
            allowed_submits.emplace_back(router_val, metal::host_time_seconds());
            profile.submits += 1;
            const auto wait_start = std::chrono::steady_clock::now();
            if (!queue->wait(router_val, kWaitTimeout)) {
                return fail(ErrorCode::Timeout, "GPU timed out at block {} router", b);
            }
            profile.gpu_wait_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start)
                    .count();
            launch_seconds += take_launch_seconds(queue->drain_timings_through(router_val));

            const auto* picked_i32 = static_cast<const std::int32_t*>(experts_picked->contents());
            for (std::size_t k = 0; k < picked.size(); ++k) {
                picked[k] = static_cast<int>(picked_i32[k]);
            }
            guesses.clear();
            if (next_moe >= 0) {
                const auto* g_i32 = static_cast<const std::int32_t*>(guessed_picked->contents());
                const int gcount = options.prefetch_guesses > 0 ? std::min(options.prefetch_guesses,
                                                                           config.experts_per_token)
                                                                : config.experts_per_token;
                guesses.assign(g_i32, g_i32 + gcount);
            }

            const std::uint64_t next_submit = queue->last_submitted_value() + 1;
            experts::AcquireInfo acq_info;
            auto acquisition = store->begin_acquire(g.expert_layer_idx, picked, next_submit,
                                                    queue->completed_value(), &acq_info);
            if (!acquisition) {
                return forward_error(acquisition);
            }
            if (next_moe >= 0 && !guesses.empty()) {
                store->prefetch(blocks[sz(next_moe)].expert_layer_idx, guesses,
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

            auto* prods = static_cast<Mistral5ExpertProduct*>(products_buf->contents());
            for (std::size_t k = 0; k < acquisition->slots.size(); ++k) {
                prods[k] = expert_product(acquisition->slots[k]);
            }

            params->reset();
            list = queue->begin("mistral5 experts");
            if (!list) {
                return forward_error(list);
            }
            enc = list->compute();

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
                 {addr(routed_latent), addr(products_buf), addr(scratch[0]), param(w1p)},
                 k_count * groups_of(inter, kRowsPerGroup), kThreads);

            const Mistral5ExpertW2Params w2p{
                .rows = u32(latent),
                .cols = u32(inter),
                .k = u32(k_count),
                .pad = 0,
            };
            step(enc, "mistral5_experts_w2_sum",
                 {addr(scratch[0]), addr(products_buf), addr(expert_weights), addr(scratch[1]),
                  param(w2p)},
                 groups_of(latent, kRowsPerGroup), kThreads);

            rms_norm(enc, addr(scratch[1]), g.latent_norm, addr(scratch[2]), latent,
                     config.rms_norm_eps);
            matvec(enc, g.up_proj, addr(scratch[2]), addr(block_out));
            wide_write(enc, addr(cur), addr(block_out), addr(shared_y), g.ffn_conn, addr(next),
                       true);
            std::swap(cur, next);
        }

        // Final readout: wide_residual_readout -> final RMSNorm -> lm_head.
        wide_read_norm(enc, addr(cur), readout_logit, final_norm, addr(normed));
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

        if (store) {
            store->end_token();
        }
        position += 1;
        profile.tokens += 1;
        const double token_wall =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        profile.wall_seconds += token_wall;
        observe_memory(token_wall, launch_seconds, false);
        return std::span<const float>(static_cast<const float*>(logits->contents()),
                                      sz(config.vocab_size));
    }

    Result<std::span<const float>> prompt(std::span<const std::int32_t> tokens) {
        if (tokens.empty()) {
            return fail(ErrorCode::InvalidArgument, "prompt requires at least one token");
        }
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

    // --- Rolling state and append-only entries -----------------------------------------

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
        const std::uint64_t kv_row = static_cast<std::uint64_t>(config.head_dim) * sizeof(float);
        const std::uint64_t idx_row =
            static_cast<std::uint64_t>(config.index_head_dim) * sizeof(float);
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
        const std::size_t kv_row = sz(config.head_dim) * sizeof(float);
        const std::size_t idx_row = sz(config.index_head_dim) * sizeof(float);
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
        if (auto ok = check_entries(from, to, in.size(), "restore_entries"); !ok) {
            return ok;
        }
        const auto f = static_cast<std::size_t>(from);
        const auto count = static_cast<std::size_t>(to - from);
        const std::size_t kv_row = sz(config.head_dim) * sizeof(float);
        const std::size_t idx_row = sz(config.index_head_dim) * sizeof(float);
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
        for (const auto& part : rolling_parts()) {
            std::ranges::fill(part, std::byte{0});
        }
        position = 0;
    }

    void clear_entries() {
        for (GpuBlock& g : blocks) {
            for (MTL::Buffer* b : {g.k_cache, g.v_cache, g.idx_k_cache, g.scores, g.positions}) {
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
