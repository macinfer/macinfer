// Qwen 4 decode on the GPU (model/qwen4/gpu_runner.hpp; design doc: Expert streaming,
// Kernels).
#include "model/qwen4/gpu_runner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/metallib_path.hpp"
#include "core/quant.hpp"
#include "core/safetensors.hpp"
#include "kernels/qwen4_params.h"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/dispatch.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"
#include "model/qwen4/layer.hpp"
#include "model/qwen4/weights.hpp"
#include "model/tensor_store.hpp"

namespace macinfer::qwen4 {
namespace {

using namespace kernels;
using Address = MTL::GPUAddress;
using Encoder = MTL4::ComputeCommandEncoder;
using Table = MTL4::ArgumentTable;

constexpr std::size_t kThreads = MACINFER_QWEN4_THREADS;
constexpr std::size_t kRowsPerGroup = MACINFER_QWEN4_ROWS_PER_GROUP;
constexpr std::uint64_t kArenaChunk = std::uint64_t{1} << 30;
constexpr std::uint64_t kMargin = std::uint64_t{2} << 30;
constexpr std::size_t kScratch = 8;

std::uint32_t u32(std::size_t value) {
    return static_cast<std::uint32_t>(value);
}

std::uint32_t u32(int value) {
    return static_cast<std::uint32_t>(value);
}

std::size_t sz(int value) {
    return static_cast<std::size_t>(value);
}

std::size_t groups_of(std::size_t count, std::size_t size) {
    return (count + size - 1) / size;
}

// A matrix in GPU memory, with its shape.
struct GpuMatrix {
    Address address = 0;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

struct GpuResidual {
    Address norm = 0;
    GpuMatrix down;
    GpuMatrix up;
    GpuMatrix inject;
};

// The weights and the state of one layer in GPU memory.
struct GpuLayer {
    GpuResidual attn_residual;
    GpuResidual mlp_residual;
    // Gated DeltaNet
    GpuMatrix in_qkv, in_z, in_b, in_a, out_proj;
    Address conv = 0, a_log = 0, dt_bias = 0, gnorm = 0;
    MTL::Buffer* conv_state = nullptr;
    MTL::Buffer* state = nullptr;
    // Sparse attention
    GpuMatrix q, k, v, o, index_qk;
    Address q_norm = 0, k_norm = 0, iq_norm = 0, ik_norm = 0;
    MTL::Buffer* keys = nullptr;
    MTL::Buffer* values = nullptr;
    MTL::Buffer* open = nullptr;
    MTL::Buffer* group_keys = nullptr;
    MTL::Buffer* scores = nullptr;
    MTL::Buffer* positions = nullptr;
    // Experts
    GpuMatrix router, shared_gate, shared_up, shared_down, shared_expert_gate;
    // The n-gram layer
    bool has_ple = false;
    GpuMatrix ple_key, ple_value;
    Address ple_norm_key = 0, ple_norm_query = 0, ple_norm_conv = 0, ple_conv = 0;
    MTL::Buffer* ple_state = nullptr;
};

// The place of each expert part inside a record of experts.bin.
struct ExpertLayout {
    std::array<std::uint64_t, kExpertParts.size()> offsets{};
};

} // namespace

struct GpuRunner::Impl {
    Qwen4Config config;
    GpuRunnerOptions options;
    std::optional<metal::Device> device;
    std::optional<metal::PipelineCache> pipelines;
    std::optional<metal::CommandQueue> queue;
    std::optional<metal::ResidencySet> residency;
    std::optional<metal::ParamArena> params;
    NS::SharedPtr<Table> table;
    std::vector<NS::SharedPtr<MTL::Buffer>> buffers;
    std::uint64_t arena_used = 0;
    std::uint64_t fixed = 0;

    // The CPU side: the mapped repack and the weights that the CPU reads.
    FileMaps maps;
    std::optional<SafetensorsFile> fixed_file;
    std::optional<SafetensorsFile> ngram_file;
    std::optional<RepackedExperts> repacked;
    std::vector<LayerWeightStore> layer_stores;
    std::optional<ModelWeightStore> model_store;

    std::vector<GpuLayer> layers;
    GpuResidual final_mix;
    GpuMatrix head;
    std::unique_ptr<experts::ExpertStore> store;
    ExpertLayout layout;

    // Scratch values of one token.
    MTL::Buffer* streams = nullptr;
    MTL::Buffer* normed = nullptr;
    MTL::Buffer* low = nullptr;
    MTL::Buffer* gate = nullptr;
    MTL::Buffer* mixed = nullptr;
    MTL::Buffer* inject = nullptr;
    MTL::Buffer* out = nullptr;
    MTL::Buffer* attn_out = nullptr;
    MTL::Buffer* experts_picked = nullptr;
    MTL::Buffer* expert_weights = nullptr;
    MTL::Buffer* ngram = nullptr;
    MTL::Buffer* logits = nullptr;
    MTL::Buffer* inv_freq = nullptr;
    std::array<MTL::Buffer*, kScratch> scratch{};

    std::vector<std::int32_t> ple_context;
    std::vector<int> picked;
    std::int64_t position = 0;

    // --- Memory ------------------------------------------------------------------------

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

    // Copies bytes into the weight arena and returns their GPU address.
    Result<Address> place(std::span<const std::uint8_t> bytes) {
        const std::uint64_t size = (bytes.size() + 255) / 256 * 256;
        if (arena_chunks.empty() || arena_used + size > arena_chunks.back()->length()) {
            const std::uint64_t chunk = std::max(kArenaChunk, size);
            auto made = device->new_shared_buffer(static_cast<std::size_t>(chunk), "qwen4 weights");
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
    std::vector<NS::SharedPtr<MTL::Buffer>> arena_chunks;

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
    Result<GpuResidual> place(const GatedResidualWeights& w) {
        GpuResidual r;
        auto norm = place(w.norm);
        auto down = place(w.down);
        auto up = place(w.up);
        if (!norm || !down || !up) {
            return fail(ErrorCode::OutOfMemory, "cannot place a gated residual");
        }
        r.norm = *norm;
        r.down = *down;
        r.up = *up;
        if (w.inject.rows > 0) {
            auto placed = place(w.inject);
            if (!placed) {
                return forward_error(placed);
            }
            r.inject = *placed;
        }
        return r;
    }

    // --- Loading -----------------------------------------------------------------------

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
        auto made_queue = metal::CommandQueue::create(*device, "qwen4");
        if (!made_queue) {
            return forward_error(made_queue);
        }
        queue.emplace(std::move(*made_queue));
        auto made_residency = metal::ResidencySet::create(*device, "qwen4");
        if (!made_residency) {
            return forward_error(made_residency);
        }
        residency.emplace(std::move(*made_residency));
        auto made_params = metal::ParamArena::create(*device, 1 << 20, "qwen4 params");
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
        auto ngram_open = SafetensorsFile::open(repack / kNgramFile);
        if (!ngram_open) {
            return forward_error(ngram_open);
        }
        ngram_file.emplace(std::move(*ngram_open));
        auto experts_open = RepackedExperts::open(repack, config);
        if (!experts_open) {
            return forward_error(experts_open);
        }
        repacked.emplace(std::move(*experts_open));
        const auto lookup = repack_lookup(*fixed_file, *ngram_file);
        for (int l = 0; l < config.num_layers; ++l) {
            auto store_load = LayerWeightStore::load(lookup, config, l, &maps, &*repacked);
            if (!store_load) {
                return forward_error(store_load);
            }
            layer_stores.push_back(std::move(*store_load));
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
        reset();
        return {};
    }

    Status place_weights() {
        for (int l = 0; l < config.num_layers; ++l) {
            const LayerWeights& w = layer_stores[sz(l)].weights();
            GpuLayer g;
            auto attn = place(w.attn_residual);
            auto mlp = place(w.mlp_residual);
            if (!attn || !mlp) {
                return fail(ErrorCode::OutOfMemory, "cannot place layer {}", l);
            }
            g.attn_residual = *attn;
            g.mlp_residual = *mlp;
            bool ok = true;
            const auto put = [&](GpuMatrix& to, const Bf16Matrix& from) {
                auto placed = place(from);
                ok = ok && placed.has_value();
                if (placed) {
                    to = *placed;
                }
            };
            const auto put_floats = [&](Address& to, std::span<const float> from) {
                auto placed = place(from);
                ok = ok && placed.has_value();
                if (placed) {
                    to = *placed;
                }
            };
            if (config.kind(l) == LayerKind::DeltaNet) {
                const DeltaNetWeights& d = w.deltanet;
                put(g.in_qkv, d.in_qkv);
                put(g.in_z, d.in_z);
                put(g.in_b, d.in_b);
                put(g.in_a, d.in_a);
                put(g.out_proj, d.out);
                put_floats(g.conv, d.conv);
                put_floats(g.a_log, d.a_log);
                put_floats(g.dt_bias, d.dt_bias);
                put_floats(g.gnorm, d.norm);
            } else {
                const AttentionWeights& a = w.attention;
                put(g.q, a.q);
                put(g.k, a.k);
                put(g.v, a.v);
                put(g.o, a.o);
                put(g.index_qk, a.index_qk);
                put_floats(g.q_norm, a.q_norm);
                put_floats(g.k_norm, a.k_norm);
                put_floats(g.iq_norm, a.index_q_norm);
                put_floats(g.ik_norm, a.index_k_norm);
            }
            const MoeWeights& m = w.moe;
            put(g.router, m.router);
            put(g.shared_gate, m.shared_gate);
            put(g.shared_up, m.shared_up);
            put(g.shared_down, m.shared_down);
            put(g.shared_expert_gate, m.shared_expert_gate);
            if (w.ple) {
                g.has_ple = true;
                put(g.ple_key, w.ple->key);
                put(g.ple_value, w.ple->value);
                put_floats(g.ple_norm_key, w.ple->norm_key);
                put_floats(g.ple_norm_query, w.ple->norm_query);
                put_floats(g.ple_norm_conv, w.ple->norm_conv);
                put_floats(g.ple_conv, w.ple->conv);
            }
            if (!ok) {
                return fail(ErrorCode::OutOfMemory, "cannot place the weights of layer {}", l);
            }
            layers.push_back(g);
        }
        const ModelWeights& mw = model_store->weights();
        auto final_placed = place(mw.final_mix);
        auto head_placed = place(mw.head);
        if (!final_placed || !head_placed) {
            return fail(ErrorCode::OutOfMemory, "cannot place the output head");
        }
        final_mix = *final_placed;
        head = *head_placed;
        return {};
    }

    Status make_state() {
        const auto& c = config;
        const std::size_t max_context = static_cast<std::size_t>(options.max_context);
        const std::size_t ratio = sz(c.compress_ratio);
        const std::size_t wide = std::max(
            {sz(c.stream_size()), sz(c.linear_conv_channels()), sz(c.num_heads * 2 * c.head_dim),
             sz(c.moe_intermediate_size), sz(c.shared_intermediate_size), sz(c.num_experts),
             sz((c.index_heads + 1) * c.index_head_dim)});
        const auto make = [&](MTL::Buffer*& to, std::size_t bytes, const char* label) -> Status {
            auto made = new_buffer(bytes, label);
            if (!made) {
                return forward_error(made);
            }
            to = *made;
            return {};
        };
        const std::size_t f = sizeof(float);
        Status status;
        for (auto* to : {&streams, &normed, &low, &gate, &mixed, &inject, &out, &attn_out}) {
            if (!(status = make(*to, wide * f, "qwen4 scratch"))) {
                return status;
            }
        }
        for (auto& to : scratch) {
            if (!(status = make(to, wide * f, "qwen4 scratch"))) {
                return status;
            }
        }
        if (!(status = make(experts_picked, MACINFER_QWEN4_MAX_TOP_K * 4, "qwen4 picks")) ||
            !(status = make(expert_weights, MACINFER_QWEN4_MAX_TOP_K * f, "qwen4 weights")) ||
            !(status = make(ngram, sz(c.ple_embed_dim) * f, "qwen4 ngram")) ||
            !(status = make(logits, sz(c.vocab_size) * f, "qwen4 logits"))) {
            return status;
        }
        const Rope rope(c.rotary_dim, c.rope_theta);
        if (!(status = make(inv_freq, rope.inv_freq().size_bytes(), "qwen4 rope"))) {
            return status;
        }
        std::memcpy(inv_freq->contents(), rope.inv_freq().data(), rope.inv_freq().size_bytes());
        for (int l = 0; l < c.num_layers; ++l) {
            GpuLayer& g = layers[sz(l)];
            if (c.kind(l) == LayerKind::DeltaNet) {
                if (!(status = make(g.conv_state,
                                    sz(c.linear_conv_kernel - 1) * sz(c.linear_conv_channels()) * f,
                                    "qwen4 conv")) ||
                    !(status = make(g.state,
                                    sz(c.linear_value_heads) * sz(c.linear_key_dim) *
                                        sz(c.linear_value_dim) * f,
                                    "qwen4 deltanet"))) {
                    return status;
                }
            } else {
                const std::size_t kv = sz(c.num_kv_heads * c.head_dim);
                const std::size_t groups = groups_of(max_context, ratio);
                if (!(status = make(g.keys, max_context * kv * 2, "qwen4 keys")) ||
                    !(status = make(g.values, max_context * kv * 2, "qwen4 values")) ||
                    !(status = make(g.open, ratio * sz(c.index_head_dim) * f, "qwen4 open")) ||
                    !(status = make(g.group_keys, groups * sz(c.index_head_dim) * f,
                                    "qwen4 group keys")) ||
                    !(status = make(g.scores, groups * f, "qwen4 scores")) ||
                    !(status =
                          make(g.positions, (sz(c.index_budget) + ratio) * 4, "qwen4 positions"))) {
                    return status;
                }
            }
            if (g.has_ple) {
                if (!(status =
                          make(g.ple_state,
                               sz((c.ple_conv_kernel - 1) * c.ngram_size) * sz(c.stream_size()) * f,
                               "qwen4 ple"))) {
                    return status;
                }
            }
        }
        return {};
    }

    Status open_store(const std::filesystem::path& repack) {
        const auto& index = repacked_index(repack);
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
            layout.offsets[p] = part->offset;
        }
        std::uint64_t budget = options.cache_bytes;
        if (budget == 0) {
            const std::uint64_t set = device->info().recommended_max_working_set;
            budget = set > fixed + kMargin ? set - fixed - kMargin : 0;
        }
        budget = std::min(budget, all);
        experts::StoreConfig store_config;
        store_config.pool_bytes = budget;
        store_config.max_buffer_bytes = device->info().max_buffer_length / 2;
        auto opened = experts::ExpertStore::open(*device, repack, store_config);
        if (!opened) {
            return forward_error(opened);
        }
        store = std::move(*opened);
        if (store->pool().num_slots() < 2 * sz(config.experts_per_token)) {
            return fail(ErrorCode::OutOfMemory, "{} expert slots cannot hold two steps' experts",
                        store->pool().num_slots());
        }
        return {};
    }

    static Result<experts::ExpertIndex> repacked_index(const std::filesystem::path& repack) {
        return experts::read_expert_index(repack / "experts.json");
    }

    // --- Encoding ----------------------------------------------------------------------

    MTL::ComputePipelineState* pipeline(const char* name) {
        auto found = pipelines->get(name);
        return found ? *found : nullptr;
    }
    template <class T> Address param(const T& value) {
        auto address = params->push(value);
        return address ? *address : 0;
    }
    void step(Encoder* e, const char* name, std::initializer_list<Address> args, std::size_t groups,
              std::size_t threads) {
        metal::dispatch(e, table.get(), pipeline(name), args, groups, threads);
        metal::barrier(e);
    }
    void elementwise(Encoder* e, const char* name, std::initializer_list<Address> args,
                     std::size_t count) {
        step(e, name, args, groups_of(count, kThreads), kThreads);
    }
    void matvec(Encoder* e, const GpuMatrix& w, Address x, Address y) {
        const Qwen4MatvecParams p{.rows = u32(w.rows), .cols = u32(w.cols)};
        step(e, "qwen4_matvec_bf16", {w.address, x, y, param(p)}, groups_of(w.rows, kRowsPerGroup),
             kThreads);
    }
    void matvec8(Encoder* e, Address codes, Address scales, std::size_t rows, std::size_t cols,
                 Address x, Address y) {
        const std::size_t scale_rows = groups_of(rows, 128);
        const std::size_t scale_cols = groups_of(cols, 128);
        const Qwen4Fp8MatvecParams p{.rows = u32(rows),
                                     .cols = u32(cols),
                                     .block_rows = u32(rows / scale_rows),
                                     .block_cols = u32(cols / scale_cols),
                                     .scale_cols = u32(scale_cols),
                                     .pad = 0};
        step(e, "qwen4_matvec_fp8", {codes, scales, x, y, param(p)}, groups_of(rows, kRowsPerGroup),
             kThreads);
    }
    void norm(Encoder* e, Address x, Address w, Address y, std::size_t group, std::size_t rows,
              std::size_t weight_size) {
        const Qwen4RmsNormParams p{.group = u32(group),
                                   .rows = u32(rows),
                                   .weight_size = u32(weight_size),
                                   .eps = config.rms_norm_eps};
        step(e, "qwen4_rms_norm", {x, w, y, param(p)}, rows, kThreads);
    }
    void rope(Encoder* e, Address x, std::size_t heads, std::size_t head_dim, std::uint32_t at) {
        const Qwen4RopeParams p{.heads = u32(heads),
                                .head_dim = u32(head_dim),
                                .rotary_dim = u32(config.rotary_dim),
                                .position = at};
        elementwise(e, "qwen4_rope", {x, inv_freq->gpuAddress(), param(p)},
                    heads * sz(config.rotary_dim) / 2);
    }
    static Address addr(MTL::Buffer* b, std::size_t floats = 0) {
        return b->gpuAddress() + floats * sizeof(float);
    }

    void mix(Encoder* e, const GpuResidual& r, bool with_inject) {
        const std::size_t hidden = sz(config.hidden_size);
        const std::size_t hc = sz(config.hc_count);
        norm(e, addr(streams), r.norm, addr(normed), hidden, hc, hidden * hc);
        matvec(e, r.down, addr(normed), addr(low));
        const Qwen4SiluScaleParams s{.count = u32(r.down.rows),
                                     .scale = 1.0f / static_cast<float>(hc)};
        elementwise(e, "qwen4_silu_scale", {addr(low), param(s)}, r.down.rows);
        matvec(e, r.up, addr(low), addr(gate));
        const Qwen4StreamMixParams m{.hidden = u32(hidden), .streams = u32(hc)};
        elementwise(e, "qwen4_stream_mix", {addr(normed), addr(gate), addr(mixed), param(m)},
                    hidden);
        if (with_inject) {
            matvec(e, r.inject, addr(normed), addr(inject));
        }
    }
    void add_block(Encoder* e, MTL::Buffer* block_out) {
        const std::size_t hidden = sz(config.hidden_size);
        const std::size_t hc = sz(config.hc_count);
        const Qwen4InjectParams p{.hidden = u32(hidden), .streams = u32(hc)};
        elementwise(e, "qwen4_inject", {addr(streams), addr(block_out), addr(inject), param(p)},
                    hidden * hc);
    }

    void ple(Encoder* e, const GpuLayer& g) {
        const auto& c = config;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t hc = sz(c.hc_count);
        const std::size_t width = hidden * hc;
        matvec(e, g.ple_key, addr(ngram), addr(scratch[0]));
        norm(e, addr(scratch[0]), g.ple_norm_key, addr(scratch[0]), hidden, hc, width);
        matvec(e, g.ple_value, addr(ngram), addr(scratch[1]));
        norm(e, addr(streams), g.ple_norm_query, addr(scratch[2]), hidden, hc, width);
        const Qwen4PleGateParams gp{.hidden = u32(hidden), .streams = u32(hc)};
        step(e, "qwen4_ple_gate",
             {addr(scratch[0]), addr(scratch[2]), addr(scratch[1]), addr(scratch[3]), param(gp)},
             hc, kThreads);
        norm(e, addr(scratch[3]), g.ple_norm_conv, addr(scratch[4]), hidden, hc, width);
        const std::size_t rows = sz((c.ple_conv_kernel - 1) * c.ngram_size);
        const Qwen4ConvParams cp{.channels = u32(width),
                                 .taps = u32(c.ple_conv_kernel),
                                 .dilation = u32(c.ngram_size),
                                 .state_rows = u32(rows),
                                 .head = u32(static_cast<std::size_t>(position) % rows),
                                 .pad = 0};
        elementwise(e, "qwen4_conv_step",
                    {addr(scratch[4]), addr(g.ple_state), g.ple_conv, addr(scratch[5]), param(cp)},
                    width);
        const Qwen4CountParams n{.count = u32(width), .pad = 0};
        elementwise(e, "qwen4_add",
                    {addr(scratch[3]), addr(scratch[5]), addr(scratch[3]), param(n)}, width);
        elementwise(e, "qwen4_add", {addr(streams), addr(scratch[3]), addr(streams), param(n)},
                    width);
    }

    void deltanet(Encoder* e, const GpuLayer& g) {
        const auto& c = config;
        matvec(e, g.in_qkv, addr(mixed), addr(scratch[0]));
        matvec(e, g.in_z, addr(mixed), addr(scratch[1]));
        matvec(e, g.in_b, addr(mixed), addr(scratch[2]));
        matvec(e, g.in_a, addr(mixed), addr(scratch[3]));
        const std::size_t channels = sz(c.linear_conv_channels());
        const std::size_t rows = sz(c.linear_conv_kernel - 1);
        const Qwen4ConvParams cp{.channels = u32(channels),
                                 .taps = u32(c.linear_conv_kernel),
                                 .dilation = 1,
                                 .state_rows = u32(rows),
                                 .head = u32(static_cast<std::size_t>(position) % rows),
                                 .pad = 0};
        elementwise(e, "qwen4_conv_step",
                    {addr(scratch[0]), addr(g.conv_state), g.conv, addr(scratch[4]), param(cp)},
                    channels);
        const Qwen4DeltaNetParams dp{.key_heads = u32(c.linear_key_heads),
                                     .value_heads = u32(c.linear_value_heads),
                                     .key_dim = u32(c.linear_key_dim),
                                     .value_dim = u32(c.linear_value_dim),
                                     .eps = c.rms_norm_eps,
                                     .pad = 0};
        step(e, "qwen4_deltanet_step",
             {addr(scratch[4]), addr(scratch[3]), addr(scratch[2]), addr(scratch[1]), g.a_log,
              g.dt_bias, g.gnorm, addr(g.state), addr(scratch[5]), param(dp)},
             sz(c.linear_value_heads),
             std::max<std::size_t>(32, groups_of(sz(c.linear_value_dim), 32) * 32));
        matvec(e, g.out_proj, addr(scratch[5]), addr(attn_out));
    }

    void attention(Encoder* e, const GpuLayer& g) {
        const auto& c = config;
        const std::size_t heads = sz(c.num_heads);
        const std::size_t kv_heads = sz(c.num_kv_heads);
        const std::size_t hd = sz(c.head_dim);
        const std::size_t iheads = sz(c.index_heads);
        const std::size_t idim = sz(c.index_head_dim);
        const std::size_t ratio = sz(c.compress_ratio);
        const auto at = static_cast<std::size_t>(position);
        const std::uint32_t pos = u32(at);
        matvec(e, g.q, addr(mixed), addr(scratch[0]));
        matvec(e, g.k, addr(mixed), addr(scratch[1]));
        matvec(e, g.v, addr(mixed), addr(scratch[2]));
        matvec(e, g.index_qk, addr(mixed), addr(scratch[3]));
        const Qwen4SplitQueryParams sp{.heads = u32(heads), .head_dim = u32(hd)};
        elementwise(e, "qwen4_split_query",
                    {addr(scratch[0]), addr(scratch[4]), addr(scratch[5]), param(sp)}, heads * hd);
        norm(e, addr(scratch[4]), g.q_norm, addr(scratch[4]), hd, heads, hd);
        rope(e, addr(scratch[4]), heads, hd, pos);
        norm(e, addr(scratch[1]), g.k_norm, addr(scratch[1]), hd, kv_heads, hd);
        rope(e, addr(scratch[1]), kv_heads, hd, pos);
        const Qwen4StoreKvParams kp{.size = u32(kv_heads * hd), .position = pos};
        elementwise(e, "qwen4_store_kv",
                    {addr(scratch[1]), addr(scratch[2]), addr(g.keys), addr(g.values), param(kp)},
                    kv_heads * hd);
        norm(e, addr(scratch[3]), g.iq_norm, addr(scratch[3]), idim, iheads, idim);
        rope(e, addr(scratch[3]), iheads, idim, pos);
        const Qwen4StoreRowParams rp{
            .size = u32(idim), .row = u32(at % ratio), .round_bf16 = 1, .pad = 0};
        elementwise(e, "qwen4_store_row",
                    {addr(scratch[3], iheads * idim), addr(g.open), param(rp)}, idim);
        const std::size_t finished = (at + 1) / ratio;
        if ((at + 1) % ratio == 0) {
            const Qwen4GroupKeyParams gp{.dim = u32(idim),
                                         .ratio = u32(ratio),
                                         .rotary_dim = u32(c.rotary_dim),
                                         .group = u32(finished - 1),
                                         .eps = c.rms_norm_eps,
                                         .round_bf16 = 1,
                                         .first_position = u32(at + 1 - ratio),
                                         .pad = 0};
            step(e, "qwen4_group_key",
                 {addr(g.open), g.ik_norm, addr(inv_freq), addr(g.group_keys), param(gp)}, 1,
                 kThreads);
        }
        if (finished > 0) {
            const Qwen4IndexScoreParams ip{
                .groups = u32(finished), .heads = u32(iheads), .dim = u32(idim), .pad = 0};
            step(e, "qwen4_index_scores",
                 {addr(scratch[3]), addr(g.group_keys), addr(g.scores), param(ip)},
                 groups_of(finished, kThreads / 32), kThreads);
        }
        const Qwen4TopkParams tp{.groups = u32(finished),
                                 .pick = u32(c.index_groups()),
                                 .ratio = u32(ratio),
                                 .position = pos};
        step(e, "qwen4_topk", {addr(g.scores), addr(g.positions), param(tp)}, 1,
             MACINFER_QWEN4_TOPK_THREADS);
        const Qwen4AttentionParams ap{.heads = u32(heads),
                                      .kv_heads = u32(kv_heads),
                                      .head_dim = u32(hd),
                                      .count = u32(sz(c.index_budget) + ratio - 1),
                                      .scale = 1.0f / std::sqrt(static_cast<float>(hd)),
                                      .pad = 0};
        step(e, "qwen4_sparse_attention",
             {addr(scratch[4]), addr(g.keys), addr(g.values), addr(g.positions), addr(scratch[5]),
              addr(scratch[6]), param(ap)},
             heads, 32);
        matvec(e, g.o, addr(scratch[6]), addr(attn_out));
    }

    // The layer's experts, from their slots, and the block's output into the streams.
    void run_experts(Encoder* e, const GpuLayer& g, std::span<const int> slots) {
        const auto& c = config;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t shared = g.shared_gate.rows;
        matvec(e, g.shared_gate, addr(mixed), addr(scratch[1]));
        matvec(e, g.shared_up, addr(mixed), addr(scratch[2]));
        const Qwen4SwigluParams sw{.count = u32(shared), .pad = 0};
        elementwise(e, "qwen4_swiglu",
                    {addr(scratch[1]), addr(scratch[2]), addr(scratch[3]), param(sw)}, shared);
        matvec(e, g.shared_down, addr(scratch[3]), addr(scratch[4]));
        matvec(e, g.shared_expert_gate, addr(mixed), addr(scratch[5]));
        const Qwen4AccumulateParams first{
            .count = u32(hidden), .index = 0, .use_gate = 1, .pad = 0};
        elementwise(e, "qwen4_accumulate",
                    {addr(scratch[4]), addr(scratch[5]), addr(out), param(first)}, hidden);
        const std::size_t inter = sz(c.moe_intermediate_size);
        for (std::size_t k = 0; k < slots.size(); ++k) {
            const Address base = store->pool().gpu_address(slots[k]);
            const auto& o = layout.offsets;
            matvec8(e, base + o[0], base + o[1], inter, hidden, addr(mixed), addr(scratch[1]));
            matvec8(e, base + o[2], base + o[3], inter, hidden, addr(mixed), addr(scratch[2]));
            const Qwen4SwigluParams s{.count = u32(inter), .pad = 0};
            elementwise(e, "qwen4_swiglu",
                        {addr(scratch[1]), addr(scratch[2]), addr(scratch[3]), param(s)}, inter);
            matvec8(e, base + o[4], base + o[5], hidden, inter, addr(scratch[3]), addr(scratch[4]));
            const Qwen4AccumulateParams a{
                .count = u32(hidden), .index = u32(k), .use_gate = 0, .pad = 0};
            elementwise(e, "qwen4_accumulate",
                        {addr(scratch[4]), addr(expert_weights), addr(out), param(a)}, hidden);
        }
        add_block(e, out);
    }

    // --- Decode ------------------------------------------------------------------------

    Result<std::span<const float>> decode(std::int32_t token) {
        const auto& c = config;
        if (token < 0 || token >= c.vocab_size) {
            return fail(ErrorCode::InvalidArgument, "token {} is outside the vocabulary of {}",
                        token, c.vocab_size);
        }
        if (position >= options.max_context) {
            return fail(ErrorCode::InvalidArgument, "the context of {} positions is full",
                        options.max_context);
        }
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t hc = sz(c.hc_count);
        // The embedding row into every stream, and the n-gram rows, from the mapped files.
        std::vector<float> row(hidden);
        decode_rows(model_store->weights().embed, static_cast<std::size_t>(token), 1, row);
        auto* s = static_cast<float*>(streams->contents());
        for (std::size_t i = 0; i < hc; ++i) {
            std::copy(row.begin(), row.end(), s + i * hidden);
        }
        if (c.ple_layer >= 0) {
            const PleWeights& pw = *layer_stores[sz(c.ple_layer)].weights().ple;
            const auto rows = ngram_rows(pw, c, ple_context, std::span(&token, 1));
            auto* e = static_cast<float*>(ngram->contents());
            for (std::size_t h = 0; h < rows.size(); ++h) {
                pw.table.row(rows[h], std::span(e + h * pw.table.head_dim, pw.table.head_dim));
            }
            ple_context.erase(ple_context.begin());
            ple_context.push_back(token);
        }

        const auto submit_and_wait = [&](const std::function<void(Encoder*)>& encode) -> Status {
            auto list = queue->begin("qwen4 decode");
            if (!list) {
                return forward_error(list);
            }
            encode(list->compute());
            if (!queue->wait(queue->submit(*list))) {
                return fail(ErrorCode::Io, "the GPU did not finish a decode step in time");
            }
            params->reset();
            return {};
        };
        std::vector<int> slots;
        for (int l = 0; l <= c.num_layers; ++l) {
            Status done = submit_and_wait([&](Encoder* e) {
                if (l > 0) {
                    run_experts(e, layers[sz(l - 1)], slots);
                }
                if (l == c.num_layers) {
                    mix(e, final_mix, false);
                    matvec(e, head, addr(mixed), addr(logits));
                    return;
                }
                const GpuLayer& g = layers[sz(l)];
                if (g.has_ple) {
                    ple(e, g);
                }
                mix(e, g.attn_residual, true);
                if (c.kind(l) == LayerKind::DeltaNet) {
                    deltanet(e, g);
                } else {
                    attention(e, g);
                }
                add_block(e, attn_out);
                mix(e, g.mlp_residual, true);
                matvec(e, g.router, addr(mixed), addr(scratch[0]));
                const Qwen4RouterParams rp{.experts = u32(c.num_experts),
                                           .top_k = u32(c.experts_per_token),
                                           .normalize = c.norm_topk_prob ? 1u : 0u,
                                           .pad = 0};
                step(e, "qwen4_router",
                     {addr(scratch[0]), addr(experts_picked), addr(expert_weights), param(rp)}, 1,
                     MACINFER_QWEN4_ROUTER_THREADS);
            });
            if (!done) {
                return std::unexpected(done.error());
            }
            if (l == c.num_layers) {
                break;
            }
            const auto* chosen = static_cast<const std::uint32_t*>(experts_picked->contents());
            picked.assign(chosen, chosen + c.experts_per_token);
            auto acquired = store->acquire(l, picked, queue->last_submitted_value() + 1,
                                           queue->completed_value());
            if (!acquired) {
                return forward_error(acquired);
            }
            slots = std::move(*acquired);
        }
        store->end_token();
        ++position;
        return std::span(static_cast<const float*>(logits->contents()), sz(c.vocab_size));
    }

    void reset() {
        for (GpuLayer& g : layers) {
            for (MTL::Buffer* b : {g.conv_state, g.state, g.keys, g.values, g.open, g.group_keys,
                                   g.scores, g.positions, g.ple_state}) {
                if (b != nullptr) {
                    std::memset(b->contents(), 0, b->length());
                }
            }
        }
        ple_context.assign(sz(std::max(config.ngram_size - 1, 0)), config.eos_token_id);
        position = 0;
    }
};

GpuRunner::GpuRunner(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuRunner::~GpuRunner() = default;

Result<std::unique_ptr<GpuRunner>> GpuRunner::open(const std::filesystem::path& model_dir,
                                                   const GpuRunnerOptions& options) {
    auto config = Qwen4Config::load(model_dir / "config.json");
    if (!config) {
        return forward_error(config);
    }
    if (options.max_context <= 0) {
        return fail(ErrorCode::InvalidArgument, "max_context {} is not positive",
                    options.max_context);
    }
    auto impl = std::make_unique<Impl>();
    impl->config = *config;
    impl->config.bf16_kv_cache = true;
    impl->options = options;
    // The model's own limit caps the caches.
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

void GpuRunner::reset() {
    impl_->reset();
}

std::int64_t GpuRunner::position() const {
    return impl_->position;
}

const Qwen4Config& GpuRunner::config() const {
    return impl_->config;
}

std::uint64_t GpuRunner::fixed_bytes() const {
    return impl_->fixed;
}

std::uint64_t GpuRunner::cache_bytes() const {
    return impl_->store->pool().total_bytes();
}

experts::StoreStats GpuRunner::store_stats() const {
    return impl_->store->stats();
}

} // namespace macinfer::qwen4
