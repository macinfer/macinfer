// Qwen 4 decode on the GPU (model/qwen4/gpu_runner.hpp; design doc: Expert streaming,
// Kernels).
#include "model/qwen4/gpu_runner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <unistd.h>
#include <vector>

#include "core/metallib_path.hpp"
#include "core/quant.hpp"
#include "core/safetensors.hpp"
#include "experts/token_groups.hpp"
#include "kernels/qwen4_params.h"
#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/dispatch.hpp"
#include "metal/foundation.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"
#include "metal/timestamps.hpp"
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
// How long settle() waits for the work of a failed step.
constexpr std::chrono::seconds kSettleTimeout{60};
constexpr std::size_t kScratch = 8;
// Below this many rows, a matrix product spreads each row over a threadgroup.
constexpr std::size_t kWideRows = 1024;
// The threads of a matrix-unit product of a prompt pass.
constexpr std::size_t kMatmulThreads = std::size_t{32} * MACINFER_QWEN4_MATMUL_SIMDGROUPS;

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
constexpr std::array<std::string_view, 47> kKernelNames{{
    "qwen4_add",
    "qwen4_copy",
    "qwen4_deltanet_pass",
    "qwen4_deltanet_step",
    "qwen4_expert_start_pass",
    "qwen4_expert_sum_pass",
    "qwen4_experts_down",
    "qwen4_experts_gate_up",
    "qwen4_gate_up_bf16",
    "qwen4_gather_rows",
    "qwen4_gather_rows_half",
    "qwen4_group_key",
    "qwen4_group_key_pass",
    "qwen4_index_scores",
    "qwen4_index_scores_pass",
    "qwen4_inject",
    "qwen4_inject_pass",
    "qwen4_matmul_bf16",
    "qwen4_matmul_bf16_f32",
    "qwen4_matmul_fp8",
    "qwen4_matmul_fp8_32",
    "qwen4_matmul_fp8_f32",
    "qwen4_matvec_fp8",
    "qwen4_mix_down",
    "qwen4_mix_up",
    "qwen4_open_pass",
    "qwen4_ple_gate",
    "qwen4_ple_gate_pass",
    "qwen4_rope",
    "qwen4_rope_pass",
    "qwen4_router",
    "qwen4_router_bonus",
    "qwen4_router_pass",
    "qwen4_silu_scale",
    "qwen4_sparse_attention",
    "qwen4_sparse_attention_gqa_pass",
    "qwen4_sparse_attention_gqa_reduce",
    "qwen4_sparse_attention_gqa_split",
    "qwen4_sparse_attention_pass",
    "qwen4_split_query",
    "qwen4_store_kv",
    "qwen4_store_row",
    "qwen4_stream_mix_pass",
    "qwen4_swiglu",
    "qwen4_to_half",
    "qwen4_topk",
    "qwen4_topk_pass",
}};

struct KernelId {
    std::uint8_t index;
    consteval KernelId(const char* name) : index(find_table_index(kKernelNames, name)) {}
};

// Prompt-pass scratch buffer names resolved to flat array indices at compile time.
constexpr std::array<std::string_view, 31> kPassBufNames{{
    "s",   "n",      "g",   "e",  "xh", "low", "inj_a", "inj_m", "x",    "c",  "d",
    "ab",  "o",      "mo",  "rl", "gl", "ids", "wts",   "etok",  "erow", "sg", "su",
    "sgl", "scores", "pos", "ng", "ex", "eg",  "eu",    "eh",    "ed",
}};

struct PassBufId {
    std::uint8_t index;
    consteval PassBufId(const char* name) : index(find_table_index(kPassBufNames, name)) {}
};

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
    GpuBuf conv_state;
    GpuBuf state;
    // Sparse attention
    GpuMatrix q, k, v, o, index_qk;
    Address q_norm = 0, k_norm = 0, iq_norm = 0, ik_norm = 0;
    GpuBuf keys;
    GpuBuf values;
    GpuBuf open;
    GpuBuf group_keys;
    GpuBuf scores;
    GpuBuf positions;
    // Experts
    GpuMatrix router, guess_router, shared_gate, shared_up, shared_down, shared_expert_gate;
    // The n-gram layer
    bool has_ple = false;
    GpuMatrix ple_key, ple_value;
    Address ple_norm_key = 0, ple_norm_query = 0, ple_norm_conv = 0, ple_conv = 0;
    GpuBuf ple_state;
};

// The place of each expert part inside a record of experts.bin.
struct ExpertLayout {
    std::array<std::uint64_t, kExpertParts.size()> offsets{};
};

} // namespace

struct GpuRunner::Impl {
    Qwen4Config config;
    GpuRunnerOptions options;
    // Declared before device/residency/buffers so mmap regions outlive any no-copy MTL::Buffer.
    FileMaps maps;
    std::optional<SafetensorsFile> fixed_file;
    std::optional<SafetensorsFile> ngram_file;
    std::optional<RepackedExperts> repacked;
    std::vector<LayerWeightStore> layer_stores;
    std::optional<ModelWeightStore> model_store;

    std::optional<metal::Device> device;
    std::optional<metal::PipelineCache> pipelines;
    std::vector<metal::FunctionConstant> model_constants;
    std::array<metal::FunctionConstant, 4> deltanet_conv_constants{};
    std::array<metal::FunctionConstant, 4> ple_conv_constants{};
    bool has_ple_conv_constants = false;
    struct MatvecPipe {
        std::uint32_t cols = 0;
        bool wide = false;
        MTL::ComputePipelineState* state = nullptr;
    };
    struct NormPipe {
        std::uint32_t group = 0;
        std::uint32_t weight_size = 0;
        MTL::ComputePipelineState* state = nullptr;
    };
    std::array<MTL::ComputePipelineState*, kKernelNames.size()> kernel_pipes{};
    std::vector<MatvecPipe> matvec_pipe_cache;
    std::vector<NormPipe> norm_pipe_cache;
    MTL::ComputePipelineState* deltanet_conv_pipe = nullptr;
    MTL::ComputePipelineState* ple_conv_pipe = nullptr;
    MTL::ComputePipelineState* deltanet_conv_pass_pipe = nullptr;
    MTL::ComputePipelineState* deltanet_conv_state_pipe = nullptr;
    MTL::ComputePipelineState* ple_conv_pass_pipe = nullptr;
    MTL::ComputePipelineState* ple_conv_state_pipe = nullptr;
    std::optional<metal::CommandQueue> queue;
    std::optional<metal::CommandQueue> awake_queue; // the empty kernels of keep_gpu_awake
    std::optional<metal::ResidencySet> residency;
    std::array<std::optional<metal::ParamArena>, 2> arenas;
    metal::ParamArena* params = nullptr;        // the arena of the command buffer being encoded
    NS::SharedPtr<MTL::SharedEvent> gate_event; // holds a command buffer encoded ahead
    std::uint64_t gate_value = 0;
    NS::SharedPtr<Table> table;
    std::vector<NS::SharedPtr<MTL::Buffer>> buffers;
    std::uint64_t arena_used = 0;
    std::uint64_t fixed = 0;

    // No-copy Metal buffers wrapping page-aligned slices of mapped fixed.safetensors.
    struct NoCopySpan {
        const std::uint8_t* begin = nullptr;
        const std::uint8_t* end = nullptr;
        Address gpu_base = 0;
        NS::SharedPtr<MTL::Buffer> buffer;
    };
    std::vector<NoCopySpan> no_copy_spans;

    std::vector<GpuLayer> layers;
    GpuResidual final_mix;
    GpuMatrix head;
    std::unique_ptr<experts::ExpertStore> store;
    ExpertLayout layout;
    // The memory watch (shrink_cache), and the slots that a shrink keeps.
    std::optional<experts::CacheWatch> cache_watch;
    std::size_t min_cache_slots = 0;
    // When each decode command buffer could start: its commit or the opening of its gate.
    std::vector<std::pair<std::uint64_t, double>> decode_allowed;
    // Set when a decode step or a prompt pass failed after it gave the GPU work. That work can
    // still run and write into the buffers, so the state is not the state of any position
    // until settle() ran. A failed pass's loan waits here until the GPU is done with it.
    bool unsettled = false;
    std::optional<experts::SlotLoan> held_loan;
    // For tests: the GPU waits that still succeed before one gives up at once. -1: none.
    int fail_after = -1;

    // Scratch values of one token.
    GpuBuf streams;
    GpuBuf normed;
    GpuBuf low;
    GpuBuf mixed;
    GpuBuf inject;
    GpuBuf out;
    GpuBuf attn_out;
    GpuBuf experts_picked;
    GpuBuf expert_weights;
    GpuBuf guessed; // the next layer's router on this layer's input
    GpuBuf guess_weights;
    GpuBuf guess_logits;
    std::array<GpuBuf, 2> router_bonus{};
    bool guess_predictor_loaded = false;
    GpuBuf ngram;
    GpuBuf logits;
    GpuBuf inv_freq;
    static constexpr std::size_t kAttnGqaSplits = 16;
    GpuBuf attn_split_out;
    GpuBuf attn_split_meta;
    GpuBuf zeros; // the arguments of the empty kernel
    std::array<GpuBuf, kScratch> scratch{};
    std::array<GpuBuf, 2> product_tables{};

    std::vector<std::int32_t> ple_context;
    std::vector<int> picked;
    std::vector<int> guesses;
    std::int64_t position = 0;
    DecodeProfile profile;
    metal::QueueStats profile_start;
    // With options.profile_parts: a timestamp after each part, and the part it ends.
    std::optional<metal::TimestampHeap> stamps;
    std::vector<DecodePart> stamp_parts;

    void mark(Encoder* e, DecodePart part) {
        if (!stamps || stamp_parts.size() >= stamps->size()) {
            return;
        }
        stamps->write(e, stamp_parts.size(), true);
        stamp_parts.push_back(part);
    }
    // Adds the time between consecutive timestamps to the part that the later one ends.
    void collect_stamps() {
        if (!stamps || stamp_parts.empty()) {
            return;
        }
        const auto times = stamps->resolve(0, stamp_parts.size());
        for (std::size_t i = 1; i < times.size(); ++i) {
            if (times[i] && times[i - 1]) {
                profile.part_seconds[static_cast<std::size_t>(stamp_parts[i])] +=
                    *times[i] - *times[i - 1];
            }
        }
        stamps->invalidate(0, stamp_parts.size());
        stamp_parts.clear();
    }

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

    // Wraps mapped fixed.safetensors in page-aligned no-copy Metal buffers so place() avoids
    // copying gigabytes of BF16 weights into new shared buffers. Fails silently to fall back.
    void map_fixed_no_copy(const std::filesystem::path& fixed_path) {
        const auto mapped = maps.mapped_bytes(fixed_path);
        if (mapped.empty()) {
            return;
        }
        const std::size_t page = static_cast<std::size_t>(getpagesize());
        if (page == 0 || (reinterpret_cast<std::uintptr_t>(mapped.data()) % page) != 0) {
            return;
        }
        const std::size_t total_padded = (mapped.size() + page - 1) / page * page;
        const std::size_t max_chunk =
            std::min(static_cast<std::size_t>(device->info().max_buffer_length) / page * page,
                     static_cast<std::size_t>(kArenaChunk) / page * page);
        if (max_chunk == 0) {
            return;
        }
        const auto* base = reinterpret_cast<const std::uint8_t*>(mapped.data());
        std::vector<NoCopySpan> created;
        for (std::size_t off = 0; off < total_padded; off += max_chunk) {
            const std::size_t len = std::min(max_chunk, total_padded - off);
            auto buf = device->new_shared_buffer_no_copy(base + off, len, "qwen4 fixed mmap");
            if (!buf) {
                return;
            }
            const std::size_t valid_len = std::min(len, mapped.size() - off);
            created.push_back(NoCopySpan{
                .begin = base + off,
                .end = base + off + valid_len,
                .gpu_base = (*buf)->gpuAddress(),
                .buffer = std::move(*buf),
            });
        }
        for (auto& span : created) {
            residency->add(span.buffer.get());
        }
        no_copy_spans = std::move(created);
    }

    // Copies bytes into the weight arena, or returns a zero-copy GPU address into the mapped
    // fixed weights file when aligned to `alignment` bytes and contained inside one chunk.
    Result<Address> place(std::span<const std::uint8_t> bytes, std::size_t alignment = 16) {
        if (!bytes.empty() && !no_copy_spans.empty() &&
            (reinterpret_cast<std::uintptr_t>(bytes.data()) % alignment) == 0) {
            const std::uint8_t* ptr = bytes.data();
            const std::uint8_t* ptr_end = ptr + bytes.size();
            for (const NoCopySpan& span : no_copy_spans) {
                if (ptr >= span.begin && ptr_end <= span.end) {
                    fixed += (bytes.size() + 255) / 256 * 256;
                    return span.gpu_base + static_cast<Address>(ptr - span.begin);
                }
            }
        }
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
            std::span(reinterpret_cast<const std::uint8_t*>(values.data()), values.size_bytes()),
            16);
    }
    Result<GpuMatrix> place(const Bf16Matrix& m) {
        // BF16 kernels access weights as ushort4 (8-byte aligned) or bfloat (2-byte aligned).
        auto address = place(m.bytes, 8);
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
        init_function_constants();
        auto made_queue = metal::CommandQueue::create(*device, "qwen4");
        if (!made_queue) {
            return forward_error(made_queue);
        }
        queue.emplace(std::move(*made_queue));
        if (options.keep_gpu_awake && options.encode_ahead && !options.profile_parts) {
            auto made_awake = metal::CommandQueue::create(*device, "qwen4 keep awake");
            if (!made_awake) {
                return forward_error(made_awake);
            }
            awake_queue.emplace(std::move(*made_awake));
        }
        auto made_residency = metal::ResidencySet::create(*device, "qwen4");
        if (!made_residency) {
            return forward_error(made_residency);
        }
        residency.emplace(std::move(*made_residency));
        for (auto& arena : arenas) {
            auto made_params = metal::ParamArena::create(*device, 1 << 20, "qwen4 params");
            if (!made_params) {
                return forward_error(made_params);
            }
            arena.emplace(std::move(*made_params));
            residency->add(arena->buffer());
        }
        params = &*arenas[0];
        gate_event = NS::TransferPtr(device->get()->newSharedEvent());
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

        map_fixed_no_copy(repack / "fixed.safetensors");
        if (auto placed = place_weights(); !placed) {
            return placed;
        }
        if (auto loaded_pred = load_guess_predictor(repack); !loaded_pred) {
            return loaded_pred;
        }
        if (auto made = make_state(); !made) {
            return made;
        }
        if (auto opened = open_store(repack); !opened) {
            return opened;
        }
        if (options.profile_parts) {
            auto heap = metal::TimestampHeap::create(*device, 64, "qwen4 parts");
            if (!heap) {
                return forward_error(heap);
            }
            stamps.emplace(std::move(*heap));
        }
        residency->commit();
        queue->add_residency_set(*residency);
        queue->add_residency_set(store->pool().residency());
        if (awake_queue) {
            awake_queue->add_residency_set(*residency);
        }
        // reset() keeps the entries, so the load clears them once.
        clear_entries();
        reset();
        // Metal makes the memory of the residency sets resident for the first command buffer
        // that runs: the fixed weights and the whole expert cache. When RAM is short, macOS
        // needs many seconds for that. The warm-up lets it happen at load, with a long limit,
        // as in the DeepSeek-V4 and Inkling-2-Mini runners (ADR-056), and not in the first
        // step, whose waits give up after 10 s.
        if (options.warm_up) {
            if (auto warmed = warm_up(); !warmed) {
                return warmed;
            }
        }
        // The memory watch counts from here, so the load's own swapping does not count.
        if (options.shrink_cache) {
            cache_watch.emplace(options.memory_watch);
        }
        return {};
    }

    // One empty kernel, as ping_gpu() sends, on the main queue.
    Status warm_up() {
        auto list = queue->begin("qwen4 warm up");
        if (!list) {
            return forward_error(list);
        }
        const Address z = zeros.address;
        metal::dispatch(list->compute(), table.get(), pipeline("qwen4_add"), {z, z, z, z}, 1, 32);
        const std::uint64_t value = queue->submit(*list);
        if (!queue->wait(value, std::chrono::seconds(120))) {
            return fail(ErrorCode::Timeout, "the warm-up command buffer did not finish in 120 s");
        }
        (void)queue->drain_timings_through(value); // the first token's profile starts clean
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
            g.guess_router = g.router;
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

    // Loads <repack>/predictor.safetensors when present (ADR-064): one BF16 matrix
    // [num_experts][hidden_size] per layer, replacing layer l's router for early guesses.
    Status load_guess_predictor(const std::filesystem::path& repack) {
        if (!options.guess_predictor) {
            return {};
        }
        const std::filesystem::path predictor_path = repack / "predictor.safetensors";
        std::error_code ec;
        if (!std::filesystem::exists(predictor_path, ec)) {
            return {};
        }
        auto predictor = SafetensorsFile::open(predictor_path);
        if (!predictor) {
            return forward_error(predictor);
        }
        const auto& c = config;
        std::vector<std::pair<int, const TensorInfo*>> found;
        std::uint64_t bytes = 0;
        for (int l = 0; l < c.num_layers; ++l) {
            const TensorInfo* info = predictor->find(std::format("layers.{}.guess.weight", l));
            if (info == nullptr) {
                continue;
            }
            if (info->dtype != DType::BF16 || info->shape.size() != 2 ||
                info->shape[0] != c.num_experts || info->shape[1] != c.hidden_size) {
                return fail(ErrorCode::Format, "{}: layers.{}.guess.weight must be BF16 [{}, {}]",
                            predictor_path.string(), l, c.num_experts, c.hidden_size);
            }
            found.emplace_back(l, info);
            bytes += (info->size + 255) / 256 * 256;
        }
        if (found.empty()) {
            return {};
        }
        auto buffer =
            device->new_shared_buffer(static_cast<std::size_t>(bytes), "qwen4 guess predictor");
        if (!buffer) {
            return forward_error(buffer);
        }
        residency->add(buffer->get());
        auto* dst = static_cast<std::byte*>((*buffer)->contents());
        std::uint64_t at = 0;
        for (const auto& [l, info] : found) {
            if (auto read = predictor->read(*info, 0, {dst + at, info->size}); !read) {
                return read;
            }
            layers[sz(l)].guess_router = GpuMatrix{.address = (*buffer)->gpuAddress() + at,
                                                   .rows = sz(c.num_experts),
                                                   .cols = sz(c.hidden_size)};
            at += (info->size + 255) / 256 * 256;
        }
        fixed += bytes;
        buffers.push_back(std::move(*buffer));
        guess_predictor_loaded = true;
        return {};
    }

    Status make_state() {
        const auto& c = config;
        const std::size_t max_context = static_cast<std::size_t>(options.max_context);
        const std::size_t ratio = sz(c.compress_ratio);
        const std::size_t wide = std::max(
            {sz(c.stream_size()), sz(c.linear_conv_channels()), sz(c.num_heads * 2 * c.head_dim),
             sz(c.experts_per_token * c.moe_intermediate_size), sz(c.moe_intermediate_size),
             sz(c.shared_intermediate_size), sz(c.num_experts),
             sz((c.index_heads + 1) * c.index_head_dim)});
        const auto make = [&](GpuBuf& to, std::size_t bytes, const char* label) -> Status {
            auto made = new_buffer(bytes, label);
            if (!made) {
                return forward_error(made);
            }
            to = GpuBuf(*made);
            return {};
        };
        const std::size_t f = sizeof(float);
        Status status;
        for (auto* to : {&streams, &normed, &low, &mixed, &inject, &out, &attn_out}) {
            if (!(status = make(*to, wide * f, "qwen4 scratch"))) {
                return status;
            }
        }
        for (auto& to : scratch) {
            if (!(status = make(to, wide * f, "qwen4 scratch"))) {
                return status;
            }
        }
        for (auto& to : product_tables) {
            if (!(status = make(to, MACINFER_QWEN4_MAX_TOP_K * sizeof(Qwen4ExpertProduct),
                                "qwen4 expert products"))) {
                return status;
            }
        }
        if (!(status = make(guessed, MACINFER_QWEN4_MAX_TOP_K * 4, "qwen4 guesses")) ||
            !(status = make(guess_weights, MACINFER_QWEN4_MAX_TOP_K * f, "qwen4 guesses")) ||
            !(status = make(guess_logits, sz(c.num_experts) * f, "qwen4 guess logits"))) {
            return status;
        }
        for (auto& to : router_bonus) {
            if (!(status = make(to, sz(c.num_experts) * f, "qwen4 router bonus"))) {
                return status;
            }
        }
        if (!(status = make(experts_picked, MACINFER_QWEN4_MAX_TOP_K * 4, "qwen4 picks")) ||
            !(status = make(expert_weights, MACINFER_QWEN4_MAX_TOP_K * f, "qwen4 weights")) ||
            !(status = make(ngram, sz(c.ple_embed_dim) * f, "qwen4 ngram")) ||
            !(status = make(logits, sz(c.vocab_size) * f, "qwen4 logits")) ||
            !(status = make(attn_split_out, sz(c.num_heads) * kAttnGqaSplits * sz(c.head_dim) * f,
                            "qwen4 attn split")) ||
            !(status = make(attn_split_meta, sz(c.num_heads) * kAttnGqaSplits * 2 * f,
                            "qwen4 attn meta")) ||
            !(status = make(zeros, 64, "qwen4 zeros"))) {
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
            const std::uint64_t used =
                fixed + kMargin + options.rolling_copies * rolling_bytes() + options.host_bytes;
            budget = set > used ? set - used : 0;
        }
        budget = std::min(budget, all);
        experts::StoreConfig store_config;
        store_config.pool_bytes = budget;
        // The guesses never take the slots that the next step needs.
        store_config.prefetch_reserve = options.prefetch ? config.experts_per_token : 0;
        store_config.max_buffer_bytes = device->info().max_buffer_length / 2;
        // The pool is made of blocks that shrink() can give back one at a time.
        store_config.block_bytes =
            options.cache_block_bytes > 0 ? options.cache_block_bytes : kCacheBlockBytes;
        auto opened = experts::ExpertStore::open(*device, repack, store_config);
        if (!opened) {
            return forward_error(opened);
        }
        store = std::move(*opened);
        const std::size_t step = sz(config.experts_per_token);
        if (store->pool().num_slots() < 2 * step) {
            return fail(ErrorCode::OutOfMemory, "{} expert slots cannot hold two steps' experts",
                        store->pool().num_slots());
        }
        // Two steps' experts, the slots that the GPU still reads and those of the next step,
        // and the slots that the guesses leave free.
        min_cache_slots =
            std::max(kMinCacheBlocks * store->pool().slots_per_buffer(),
                     2 * step + static_cast<std::size_t>(store_config.prefetch_reserve));
        return {};
    }

    static Result<experts::ExpertIndex> repacked_index(const std::filesystem::path& repack) {
        return experts::read_expert_index(repack / "experts.json");
    }

    void init_function_constants() {
        using FC = metal::FunctionConstant;
        const Qwen4Config& c = config;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t inter = sz(c.moe_intermediate_size);
        const std::uint32_t in_block_rows = u32(inter / groups_of(inter, 128));
        const std::uint32_t in_block_cols = u32(hidden / groups_of(hidden, 128));
        const std::uint32_t out_block_rows = u32(hidden / groups_of(hidden, 128));
        const std::uint32_t out_block_cols = u32(inter / groups_of(inter, 128));

        model_constants = {
            FC::from_uint(MACINFER_QWEN4_FC_KEY_HEADS, u32(c.linear_key_heads)),
            FC::from_uint(MACINFER_QWEN4_FC_VALUE_HEADS, u32(c.linear_value_heads)),
            FC::from_uint(MACINFER_QWEN4_FC_KEY_DIM, u32(c.linear_key_dim)),
            FC::from_uint(MACINFER_QWEN4_FC_VALUE_DIM, u32(c.linear_value_dim)),
            FC::from_uint(MACINFER_QWEN4_FC_ATTN_HEADS, u32(c.num_heads)),
            FC::from_uint(MACINFER_QWEN4_FC_KV_HEADS, u32(c.num_kv_heads)),
            FC::from_uint(MACINFER_QWEN4_FC_HEAD_DIM, u32(c.head_dim)),
            FC::from_uint(MACINFER_QWEN4_FC_ROTARY_DIM, u32(c.rotary_dim)),
            FC::from_uint(MACINFER_QWEN4_FC_INDEX_HEADS, u32(c.index_heads)),
            FC::from_uint(MACINFER_QWEN4_FC_INDEX_DIM, u32(c.index_head_dim)),
            FC::from_uint(MACINFER_QWEN4_FC_COMPRESS_RATIO, u32(c.compress_ratio)),
            FC::from_uint(MACINFER_QWEN4_FC_INDEX_PICK, u32(c.index_groups())),
            FC::from_uint(MACINFER_QWEN4_FC_HIDDEN, u32(c.hidden_size)),
            FC::from_uint(MACINFER_QWEN4_FC_INTER, u32(c.moe_intermediate_size)),
            FC::from_uint(MACINFER_QWEN4_FC_EXPERTS_K, u32(c.experts_per_token)),
            FC::from_uint(MACINFER_QWEN4_FC_NUM_EXPERTS, u32(c.num_experts)),
            FC::from_bool(MACINFER_QWEN4_FC_NORM_TOPK, c.norm_topk_prob),
            FC::from_uint(MACINFER_QWEN4_FC_IN_BLOCK_ROWS, in_block_rows),
            FC::from_uint(MACINFER_QWEN4_FC_IN_BLOCK_COLS, in_block_cols),
            FC::from_uint(MACINFER_QWEN4_FC_OUT_BLOCK_ROWS, out_block_rows),
            FC::from_uint(MACINFER_QWEN4_FC_OUT_BLOCK_COLS, out_block_cols),
            FC::from_uint(MACINFER_QWEN4_FC_STREAMS, u32(c.hc_count)),
            FC::from_uint(MACINFER_QWEN4_FC_HC_RANK, u32(c.hc_lowrank)),
            FC::from_uint(MACINFER_QWEN4_FC_SHARED_INTER, u32(c.shared_intermediate_size)),
        };

        deltanet_conv_constants = {
            FC::from_uint(MACINFER_QWEN4_FC_CONV_TAPS, u32(c.linear_conv_kernel)),
            FC::from_uint(MACINFER_QWEN4_FC_CONV_DILATION, 1u),
            FC::from_uint(MACINFER_QWEN4_FC_CONV_STATE_ROWS, u32(c.linear_conv_kernel - 1)),
            FC::from_uint(MACINFER_QWEN4_FC_CONV_CHANNELS, u32(c.linear_conv_channels())),
        };
        if (c.ple_layer >= 0 && c.ple_conv_kernel > 1 && c.ngram_size > 0) {
            ple_conv_constants = {
                FC::from_uint(MACINFER_QWEN4_FC_CONV_TAPS, u32(c.ple_conv_kernel)),
                FC::from_uint(MACINFER_QWEN4_FC_CONV_DILATION, u32(c.ngram_size)),
                FC::from_uint(MACINFER_QWEN4_FC_CONV_STATE_ROWS,
                              u32((c.ple_conv_kernel - 1) * c.ngram_size)),
                FC::from_uint(MACINFER_QWEN4_FC_CONV_CHANNELS, u32(c.stream_size())),
            };
            has_ple_conv_constants = true;
        }
    }

    // --- Encoding ----------------------------------------------------------------------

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
    MTL::ComputePipelineState* matvec_pipeline(std::uint32_t cols, bool wide) {
        for (const MatvecPipe& entry : matvec_pipe_cache) {
            if (entry.cols == cols && entry.wide == wide) {
                return entry.state;
            }
        }
        const std::array fc = {
            metal::FunctionConstant::from_uint(MACINFER_QWEN4_FC_MATVEC_COLS, cols)};
        MTL::ComputePipelineState* state =
            pipeline(wide ? "qwen4_matvec_bf16_wide" : "qwen4_matvec_bf16", fc);
        if (state != nullptr) {
            matvec_pipe_cache.push_back({.cols = cols, .wide = wide, .state = state});
        }
        return state;
    }
    MTL::ComputePipelineState* norm_pipeline(std::uint32_t group, std::uint32_t weight_size) {
        for (const NormPipe& entry : norm_pipe_cache) {
            if (entry.group == group && entry.weight_size == weight_size) {
                return entry.state;
            }
        }
        const std::array fc = {
            metal::FunctionConstant::from_uint(MACINFER_QWEN4_FC_NORM_GROUP, group),
            metal::FunctionConstant::from_uint(MACINFER_QWEN4_FC_NORM_WEIGHT_SIZE, weight_size)};
        MTL::ComputePipelineState* state = pipeline("qwen4_rms_norm", fc);
        if (state != nullptr) {
            norm_pipe_cache.push_back({.group = group, .weight_size = weight_size, .state = state});
        }
        return state;
    }
    template <class T> Address param(const T& value) {
        auto address = params->push(value);
        return address ? *address : 0;
    }
    // A dispatch, then a barrier so that the next dispatch sees its output. With barrier =
    // false the next dispatch may run at the same time: for independent products of one input.
    void step(Encoder* e, KernelId id, std::initializer_list<Address> args, std::size_t groups,
              std::size_t threads, bool barrier = true) {
        metal::dispatch(e, table.get(), pipeline(id), args, groups, threads);
        if (barrier) {
            metal::barrier(e);
        }
    }
    void elementwise(Encoder* e, KernelId id, std::initializer_list<Address> args,
                     std::size_t count) {
        step(e, id, args, groups_of(count, kThreads), kThreads);
    }
    void elementwise_pipe(Encoder* e, MTL::ComputePipelineState* state,
                          std::initializer_list<Address> args, std::size_t count) {
        metal::dispatch(e, table.get(), state, args, groups_of(count, kThreads), kThreads);
        metal::barrier(e);
    }
    MTL::ComputePipelineState* cached_pipe(MTL::ComputePipelineState*& slot, const char* name,
                                           std::span<const metal::FunctionConstant> constants) {
        if (slot == nullptr) {
            slot = pipeline(name, constants);
        }
        return slot;
    }
    // Matrices with few rows take a threadgroup per row; the others a SIMD group per row.
    void matvec(Encoder* e, const GpuMatrix& w, Address x, Address y, bool barrier = true) {
        const Qwen4MatvecParams p{.rows = u32(w.rows), .cols = u32(w.cols)};
        const bool wide = w.rows < kWideRows;
        metal::dispatch(e, table.get(), matvec_pipeline(p.cols, wide), {w.address, x, y, param(p)},
                        wide ? w.rows : groups_of(w.rows, kRowsPerGroup), kThreads);
        if (barrier) {
            metal::barrier(e);
        }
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
        metal::dispatch(e, table.get(), norm_pipeline(p.group, p.weight_size), {x, w, y, param(p)},
                        rows, kThreads);
        metal::barrier(e);
    }
    void rope(Encoder* e, Address x, std::size_t heads, std::size_t head_dim, std::uint32_t at) {
        const Qwen4RopeParams p{.heads = u32(heads),
                                .head_dim = u32(head_dim),
                                .rotary_dim = u32(config.rotary_dim),
                                .position = at};
        elementwise(e, "qwen4_rope", {x, inv_freq.address, param(p)},
                    heads * sz(config.rotary_dim) / 2);
    }
    static Address addr(const GpuBuf& b, std::size_t floats = 0) {
        return b.address + floats * sizeof(float);
    }
    static Address addr(MTL::Buffer* b, std::size_t floats = 0) {
        return b->gpuAddress() + floats * sizeof(float);
    }

    // The gated residual in three dispatches: the norm of the streams, qwen4_mix_down (the down
    // product with its silu, and the inject product, which reads the same normed streams), and
    // qwen4_mix_up (the up product and the stream mix). Six dispatches with a barrier each took
    // 4 ms per token for 80 mixes, against about 2.4 ms for their bytes.
    void mix(Encoder* e, const GpuResidual& r, bool with_inject) {
        const std::size_t hidden = sz(config.hidden_size);
        const std::size_t hc = sz(config.hc_count);
        norm(e, addr(streams), r.norm, addr(normed), hidden, hc, hidden * hc);
        const std::size_t inject_rows = with_inject ? r.inject.rows : 0;
        const Qwen4MixDownParams d{.rank = u32(r.down.rows),
                                   .inject_rows = u32(inject_rows),
                                   .cols = u32(r.down.cols),
                                   .scale = 1.0f / static_cast<float>(hc)};
        step(e, "qwen4_mix_down",
             {r.down.address, with_inject ? r.inject.address : r.down.address, addr(normed),
              addr(low), addr(inject), param(d)},
             r.down.rows + inject_rows, kThreads);
        const Qwen4MixUpParams u{
            .hidden = u32(hidden), .streams = u32(hc), .rank = u32(r.down.rows), .pad = 0};
        step(e, "qwen4_mix_up", {r.up.address, addr(low), addr(normed), addr(mixed), param(u)},
             groups_of(hidden, kRowsPerGroup), kThreads);
    }
    void add_block(Encoder* e, const GpuBuf& block_out) {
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
        const auto conv_consts = has_ple_conv_constants
                                     ? std::span<const metal::FunctionConstant>(ple_conv_constants)
                                     : std::span<const metal::FunctionConstant>{};
        elementwise_pipe(
            e, cached_pipe(ple_conv_pipe, "qwen4_conv_step", conv_consts),
            {addr(scratch[4]), addr(g.ple_state), g.ple_conv, addr(scratch[5]), param(cp)}, width);
        const Qwen4CountParams n{.count = u32(width), .pad = 0};
        elementwise(e, "qwen4_add",
                    {addr(scratch[3]), addr(scratch[5]), addr(scratch[3]), param(n)}, width);
        elementwise(e, "qwen4_add", {addr(streams), addr(scratch[3]), addr(streams), param(n)},
                    width);
    }

    void deltanet(Encoder* e, const GpuLayer& g) {
        const auto& c = config;
        matvec(e, g.in_qkv, addr(mixed), addr(scratch[0]), false);
        matvec(e, g.in_z, addr(mixed), addr(scratch[1]), false);
        matvec(e, g.in_b, addr(mixed), addr(scratch[2]), false);
        matvec(e, g.in_a, addr(mixed), addr(scratch[3]));
        const std::size_t channels = sz(c.linear_conv_channels());
        const std::size_t rows = sz(c.linear_conv_kernel - 1);
        const Qwen4ConvParams cp{.channels = u32(channels),
                                 .taps = u32(c.linear_conv_kernel),
                                 .dilation = 1,
                                 .state_rows = u32(rows),
                                 .head = u32(static_cast<std::size_t>(position) % rows),
                                 .pad = 0};
        elementwise_pipe(
            e, cached_pipe(deltanet_conv_pipe, "qwen4_conv_step", deltanet_conv_constants),
            {addr(scratch[0]), addr(g.conv_state), g.conv, addr(scratch[4]), param(cp)}, channels);
        const Qwen4DeltaNetParams dp{.key_heads = u32(c.linear_key_heads),
                                     .value_heads = u32(c.linear_value_heads),
                                     .key_dim = u32(c.linear_key_dim),
                                     .value_dim = u32(c.linear_value_dim),
                                     .eps = c.rms_norm_eps,
                                     .pad = 0};
        step(e, "qwen4_deltanet_step",
             {addr(scratch[4]), addr(scratch[3]), addr(scratch[2]), addr(scratch[1]), g.a_log,
              g.dt_bias, g.gnorm, addr(g.state), addr(scratch[5]), param(dp)},
             sz(c.linear_value_heads), sz(c.linear_value_dim) * MACINFER_QWEN4_DELTANET_PARTS);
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
        matvec(e, g.q, addr(mixed), addr(scratch[0]), false);
        matvec(e, g.k, addr(mixed), addr(scratch[1]), false);
        matvec(e, g.v, addr(mixed), addr(scratch[2]), false);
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
        // qwen4_topk writes the picked groups' positions and the unfinished group's with no
        // gap, so the attention reads exactly this many.
        const std::size_t attended =
            std::min(finished, sz(c.index_groups())) * ratio + (at + 1) % ratio;
        const bool use_gqa = attended > 64 && heads % kv_heads == 0 && (heads / kv_heads) <= 8 &&
                             (hd == 128 || hd == 256);
        if (use_gqa) {
            const std::size_t group_size = heads / kv_heads;
            const Qwen4AttentionGqaSplitParams gqa_p{.heads = u32(heads),
                                                     .kv_heads = u32(kv_heads),
                                                     .head_dim = u32(hd),
                                                     .count = u32(attended),
                                                     .scale =
                                                         1.0f / std::sqrt(static_cast<float>(hd)),
                                                     .splits = u32(kAttnGqaSplits)};
            metal::dispatch(e, table.get(), pipeline("qwen4_sparse_attention_gqa_split"),
                            {addr(scratch[4]), addr(g.keys), addr(g.values), addr(g.positions),
                             addr(attn_split_out), addr(attn_split_meta), param(gqa_p)},
                            MTL::Size{kv_heads, kAttnGqaSplits, 1}, group_size * 32);
            metal::barrier(e);
            step(e, "qwen4_sparse_attention_gqa_reduce",
                 {addr(attn_split_out), addr(attn_split_meta), addr(scratch[5]), addr(scratch[6]),
                  param(gqa_p)},
                 heads, hd / 4);
        } else {
            const Qwen4AttentionParams ap{.heads = u32(heads),
                                          .kv_heads = u32(kv_heads),
                                          .head_dim = u32(hd),
                                          .count = u32(attended),
                                          .scale = 1.0f / std::sqrt(static_cast<float>(hd)),
                                          .pad = 0};
            step(e, "qwen4_sparse_attention",
                 {addr(scratch[4]), addr(g.keys), addr(g.values), addr(g.positions),
                  addr(scratch[5]), addr(scratch[6]), param(ap)},
                 heads, MACINFER_QWEN4_ATTENTION_SIMDGROUPS * 32);
        }
        matvec(e, g.o, addr(scratch[6]), addr(attn_out));
    }

    // Writes the GPU addresses of the experts' parts, in their slots, into a product table.
    void fill_products(MTL::Buffer* table_buffer, std::span<const int> slots) {
        auto* products = static_cast<Qwen4ExpertProduct*>(table_buffer->contents());
        const auto& o = layout.offsets;
        for (std::size_t k = 0; k < slots.size(); ++k) {
            const Address base = store->pool().gpu_address(slots[k]);
            products[k] = {.gate = base + o[0],
                           .gate_scales = base + o[1],
                           .up = base + o[2],
                           .up_scales = base + o[3],
                           .down = base + o[4],
                           .down_scales = base + o[5]};
        }
    }

    // The layer's experts, and the block's output into the streams: the shared expert's gate
    // and up, its down product and its gate, then all routed experts in two dispatches
    // (qwen4_experts_gate_up and qwen4_experts_down). The routed experts' parts come from the
    // product table, which the CPU fills before the GPU runs this.
    void encode_experts(Encoder* e, const GpuLayer& g, const GpuBuf& table_buffer) {
        const auto& c = config;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t inter = sz(c.moe_intermediate_size);
        const std::size_t count = sz(c.experts_per_token);
        const Qwen4GateUpParams gu{.rows = u32(g.shared_gate.rows), .cols = u32(hidden)};
        step(e, "qwen4_gate_up_bf16",
             {g.shared_gate.address, g.shared_up.address, addr(mixed), addr(scratch[3]), param(gu)},
             groups_of(g.shared_gate.rows, kRowsPerGroup), kThreads, false);
        matvec(e, g.shared_expert_gate, addr(mixed), addr(scratch[5]), false);
        const Qwen4ExpertParams ep{.hidden = u32(hidden),
                                   .inter = u32(inter),
                                   .products = u32(count),
                                   .groups_per_product = u32(groups_of(inter, kRowsPerGroup)),
                                   .in_block_rows = u32(inter / groups_of(inter, 128)),
                                   .in_block_cols = u32(hidden / groups_of(hidden, 128)),
                                   .out_block_rows = u32(hidden / groups_of(hidden, 128)),
                                   .out_block_cols = u32(inter / groups_of(inter, 128))};
        step(e, "qwen4_experts_gate_up",
             {addr(mixed), addr(scratch[1]), table_buffer.address, param(ep)},
             count * groups_of(inter, kRowsPerGroup), kThreads);
        matvec(e, g.shared_down, addr(scratch[3]), addr(scratch[4]));
        step(e, "qwen4_experts_down",
             {addr(scratch[1]), addr(expert_weights), addr(scratch[4]), addr(scratch[5]), addr(out),
              table_buffer.address, param(ep)},
             groups_of(hidden, kRowsPerGroup), kThreads);
        add_block(e, out);
        mark(e, DecodePart::Experts);
    }

    // The first part of layer l: the n-gram step, the attention block, the expert block's mix
    // and the router, which writes the picks that the CPU reads.
    void encode_layer(Encoder* e, int l) {
        const auto& c = config;
        const GpuLayer& g = layers[sz(l)];
        if (g.has_ple) {
            ple(e, g);
            mark(e, DecodePart::Ngram);
        }
        mix(e, g.attn_residual, true);
        mark(e, DecodePart::Mix);
        if (c.kind(l) == LayerKind::DeltaNet) {
            deltanet(e, g);
            mark(e, DecodePart::DeltaNet);
        } else {
            attention(e, g);
            mark(e, DecodePart::Attention);
        }
        add_block(e, attn_out);
        mark(e, DecodePart::Inject);
        mix(e, g.mlp_residual, true);
        mark(e, DecodePart::Mix);
        matvec(e, g.router, addr(mixed), addr(scratch[0]));
        const Qwen4RouterParams rp{.experts = u32(c.num_experts),
                                   .top_k = u32(c.experts_per_token),
                                   .normalize = c.norm_topk_prob ? 1u : 0u,
                                   .pad = 0};
        if (options.cache_bonus > 0.0f) {
            step(e, "qwen4_router_bonus",
                 {addr(scratch[0]), addr(experts_picked), addr(expert_weights),
                  addr(router_bonus[static_cast<std::size_t>(l) % 2]), param(rp)},
                 1, MACINFER_QWEN4_ROUTER_THREADS);
        } else {
            step(e, "qwen4_router",
                 {addr(scratch[0]), addr(experts_picked), addr(expert_weights), param(rp)}, 1,
                 MACINFER_QWEN4_ROUTER_THREADS);
        }
        // The guess for the next layer: its guess matrix (predictor or router) on this layer's
        // expert input. With bonus_guesses and cache_bonus > 0, the CPU ranks guess_logits with
        // the bonus so we skip the GPU router dispatch here.
        if (options.prefetch && l + 1 < c.num_layers) {
            matvec(e, layers[sz(l + 1)].guess_router, addr(mixed), addr(guess_logits));
            if (!(options.bonus_guesses && options.cache_bonus > 0.0f)) {
                step(e, "qwen4_router",
                     {addr(guess_logits), addr(guessed), addr(guess_weights), param(rp)}, 1,
                     MACINFER_QWEN4_ROUTER_THREADS);
            }
        }
        mark(e, DecodePart::Router);
    }

    // Command buffer l of a token: layer l - 1's experts (from `table`), then layer l's first
    // part, or the last mix and the output head after the last layer.
    void encode_command(Encoder* e, int l, MTL::Buffer* table_buffer) {
        mark(e, DecodePart::Count); // the start
        if (l > 0) {
            encode_experts(e, layers[sz(l - 1)], table_buffer);
        }
        if (l == config.num_layers) {
            mix(e, final_mix, false);
            mark(e, DecodePart::Mix);
            matvec(e, head, addr(mixed), addr(logits));
            mark(e, DecodePart::Head);
            return;
        }
        encode_layer(e, l);
    }

    // The `qwen4_add` kernel with a count of 0 writes nothing. Its count comes from a buffer of
    // zeros, not from the parameter arena: the next token resets the arena, maybe before the
    // GPU ran the kernel. A ping that cannot start costs only speed, so a failure is ignored.
    void ping_gpu() {
        auto list = awake_queue->begin("qwen4 keep awake");
        if (!list) {
            return;
        }
        const Address z = zeros.address;
        metal::dispatch(list->compute(), table.get(), pipeline("qwen4_add"), {z, z, z, z}, 1, 32);
        awake_queue->submit(*list);
        ++profile.awake_pings;
    }

    // The experts of layer l from the router's picks, acquired for the command buffer with
    // timeline value use_until. It keeps the guesses for layer l + 1 for prefetch_guesses().
    // With keep_awake, the next command buffer waits at its gate, and each wait for a read
    // starts with an empty kernel on the second queue.
    Result<std::vector<int>> acquire_layer(int l, std::uint64_t use_until, bool keep_awake) {
        const auto* chosen = static_cast<const std::uint32_t*>(experts_picked->contents());
        picked.assign(chosen, chosen + config.experts_per_token);
        guesses.clear();
        if (options.prefetch && l + 1 < config.num_layers) {
            if (options.bonus_guesses && options.cache_bonus > 0.0f) {
                // Rank next-layer guess logits with the same cache bonus that the router will
                // apply, picking experts_per_token winners (cached ones cost no SSD read).
                const auto* g_logits = static_cast<const float*>(guess_logits->contents());
                const auto cached = store->cached(l + 1);
                const std::size_t num_experts = sz(config.num_experts);
                const std::size_t want =
                    sz(options.prefetch_guesses > 0
                           ? std::min(options.prefetch_guesses, config.experts_per_token)
                           : config.experts_per_token);
                const std::size_t pick_n =
                    options.prefetch_guesses == 4 ? sz(config.experts_per_token) : want;
                std::vector<int> order(num_experts);
                std::iota(order.begin(), order.end(), 0);
                std::vector<float> scores(num_experts);
                for (std::size_t e = 0; e < num_experts; ++e) {
                    scores[e] = g_logits[e] + (cached[e] ? options.cache_bonus : 0.0f);
                }
                std::partial_sort(order.begin(),
                                  order.begin() + static_cast<std::ptrdiff_t>(pick_n), order.end(),
                                  [&](int a, int b) {
                                      const float sa = scores[sz(a)];
                                      const float sb = scores[sz(b)];
                                      return sa != sb ? sa > sb : a < b;
                                  });
                guesses.assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(pick_n));
            } else {
                // The router writes its picks by falling weight, so the first guesses are the
                // likeliest.
                const auto* g = static_cast<const std::uint32_t*>(guessed->contents());
                const int count = options.prefetch_guesses > 0
                                      ? std::min(options.prefetch_guesses, config.experts_per_token)
                                      : config.experts_per_token;
                guesses.assign(g, g + count);
            }
        }
        experts::AcquireInfo info;
        auto acquisition =
            store->begin_acquire(l, picked, use_until, queue->completed_value(), &info);
        if (!acquisition) {
            return forward_error(acquisition);
        }
        while (!acquisition->done()) {
            if (keep_awake) {
                ping_gpu();
            }
            double waited = 0;
            if (auto ready = store->wait_any(*acquisition, &waited); !ready) {
                return forward_error(ready);
            }
            profile.expert_wait_seconds += waited;
        }
        profile.expert_hits += static_cast<std::uint64_t>(info.hits);
        profile.expert_misses += static_cast<std::uint64_t>(info.misses);
        return std::move(acquisition->slots);
    }

    using Clock = std::chrono::steady_clock;
    static double seconds_since(Clock::time_point from) {
        return std::chrono::duration<double>(Clock::now() - from).count();
    }

    // Starts the reads of the guessed experts of layer l + 1. It runs after the gate opens,
    // so that the GPU does not wait for it.
    void prefetch_guesses(int l) {
        if (guesses.empty()) {
            return;
        }
        const auto start = Clock::now();
        store->prefetch(l + 1, guesses, queue->completed_value());
        profile.prefetch_seconds += seconds_since(start);
    }

    // Starts command buffer l; gated: the GPU starts it only once `gate` reaches gate_value.
    Result<std::uint64_t> submit_command(int l, MTL::Buffer* table_buffer, bool gated) {
        const auto encode_start = Clock::now();
        params = &*arenas[static_cast<std::size_t>(l) % arenas.size()];
        params->reset();
        auto list = queue->begin("qwen4 decode");
        if (!list) {
            return forward_error(list);
        }
        encode_command(list->compute(), l, table_buffer);
        const std::uint64_t value =
            gated ? queue->submit_gated(*list, gate_event.get(), gate_value) : queue->submit(*list);
        profile.encode_seconds += seconds_since(encode_start);
        ++profile.submits;
        return value;
    }

    // The error for a wait that timed out, with the reason when the GPU gave one. A command
    // buffer that the GPU stops with an error never signals its value, and Metal then skips the
    // command buffers after it, so every later wait times out too. The GPU's own message tells
    // a fault, a GPU timeout and a skipped command buffer apart.
    Error stalled(std::string what) {
        std::string reason = "the GPU reported no error";
        for (const metal::GpuTiming& timing : queue->drain_timings()) {
            if (timing.error) {
                reason = "the GPU reported " + timing.error->message;
                break;
            }
        }
        return Error{ErrorCode::Io,
                     std::format("{} did not finish in time ({}; {} of {} command buffers done)",
                                 what, reason, queue->completed_value(),
                                 queue->last_submitted_value())};
    }

    // Waits for a command buffer of a step: false after 10 s. A sleeping thread wakes about
    // 0.1 ms after the GPU signals, a polling one at once.
    bool wait_gpu(std::uint64_t value) {
        if (fail_after == 0) {
            fail_after = -1;
            return false; // a test's timeout: the GPU still runs the work
        }
        if (fail_after > 0) {
            --fail_after;
        }
        return queue->wait_polling(value, std::chrono::microseconds(200));
    }

    Status wait_for(std::uint64_t value) {
        const auto wait_start = Clock::now();
        if (!wait_gpu(value)) {
            return std::unexpected(stalled("a decode step"));
        }
        profile.gpu_wait_seconds += seconds_since(wait_start);
        collect_stamps();
        return {};
    }

    // --- Decode ------------------------------------------------------------------------

    // The embedding row into every stream, and the n-gram rows, from the mapped files.
    void prepare_token(std::int32_t token) {
        const auto& c = config;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t hc = sz(c.hc_count);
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
            pw.table.decode_rows(rows, std::span(e, rows.size() * pw.table.head_dim));
            ple_context.erase(ple_context.begin());
            ple_context.push_back(token);
        }
    }

    void write_bonus(int l) {
        if (options.cache_bonus <= 0.0f || l >= config.num_layers) {
            return;
        }
        const auto cached = store->cached(l);
        auto* dst = static_cast<float*>(router_bonus[static_cast<std::size_t>(l) % 2]->contents());
        for (std::size_t e = 0; e < cached.size(); ++e) {
            dst[e] = cached[e] ? options.cache_bonus : 0.0f;
        }
    }

    // One command buffer at a time: encode, submit, wait, read the picks.
    Status decode_in_order() {
        for (int l = 0; l <= config.num_layers; ++l) {
            write_bonus(l);
            MTL::Buffer* table_buffer = product_tables[0];
            auto value = submit_command(l, table_buffer, false);
            if (!value) {
                return std::unexpected(value.error());
            }
            decode_allowed.emplace_back(*value, metal::host_time_seconds());
            if (auto waited = wait_for(*value); !waited) {
                return waited;
            }
            if (l == config.num_layers) {
                break;
            }
            auto slots = acquire_layer(l, queue->last_submitted_value() + 1, false);
            if (!slots) {
                return std::unexpected(slots.error());
            }
            fill_products(table_buffer, *slots);
            prefetch_guesses(l);
        }
        return {};
    }

    // Encode ahead: while the GPU runs command buffer l, the CPU encodes and submits command
    // buffer l + 1, gated. Once l's router has picked, the CPU acquires the experts, writes
    // their addresses into l + 1's product table, and opens the gate, so the GPU goes on
    // without waiting for a commit. The product tables and the parameter arenas alternate:
    // the ones of the command buffer before stay as they are while it may still run.
    Status decode_ahead() {
        write_bonus(0);
        auto running = submit_command(0, product_tables[0], false);
        if (!running) {
            return std::unexpected(running.error());
        }
        decode_allowed.emplace_back(*running, metal::host_time_seconds());
        for (int l = 0; l < config.num_layers; ++l) {
            MTL::Buffer* table_buffer = product_tables[static_cast<std::size_t>(l) % 2];
            ++gate_value;
            auto next = submit_command(l + 1, table_buffer, true);
            if (!next) {
                return std::unexpected(next.error());
            }
            if (auto waited = wait_for(*running); !waited) {
                gate_event->setSignaledValue(gate_value); // let the gated work drain
                return waited;
            }
            auto slots = acquire_layer(l, *next, awake_queue.has_value());
            if (!slots) {
                gate_event->setSignaledValue(gate_value);
                return std::unexpected(slots.error());
            }
            fill_products(table_buffer, *slots);
            if (options.cache_bonus > 0.0f) {
                // Start next-layer prefetches before writing the bonus so loading guesses
                // count as cached when layer l + 1 routes.
                prefetch_guesses(l);
                write_bonus(l + 1);
                gate_event->setSignaledValue(gate_value);
                decode_allowed.emplace_back(*next, metal::host_time_seconds());
            } else {
                gate_event->setSignaledValue(gate_value);
                decode_allowed.emplace_back(*next, metal::host_time_seconds());
                prefetch_guesses(l);
            }
            running = next;
        }
        return wait_for(*running);
    }

    // The memory watch after a decode token, or after a layer of a prompt pass, where no
    // command buffer runs. A shrink keeps the slots of a pass's loan on top of the minimum.
    void observe_memory(double seconds, double launch, bool in_prompt) {
        if (!cache_watch) {
            return;
        }
        cache_watch->observe(seconds, launch, position, in_prompt,
                             [&]() -> std::optional<experts::CacheWatch::Freed> {
                                 const auto freed = store->shrink(queue->completed_value(),
                                                                  min_cache_slots + loan.count);
                                 if (!freed) {
                                     return std::nullopt;
                                 }
                                 return experts::CacheWatch::Freed{
                                     .bytes = *freed, .cache_bytes = store->pool().live_bytes()};
                             });
    }

    Result<std::span<const float>> decode(std::int32_t token) {
        const auto& c = config;
        if (auto settled = settle(); !settled) {
            return std::unexpected(settled.error());
        }
        if (token < 0 || token >= c.vocab_size) {
            return fail(ErrorCode::InvalidArgument, "token {} is outside the vocabulary of {}",
                        token, c.vocab_size);
        }
        if (position >= options.max_context) {
            return fail(ErrorCode::InvalidArgument, "the context of {} positions is full",
                        options.max_context);
        }
        const auto token_start = Clock::now();
        prepare_token(token);
        // The timestamps of the part profile need one command buffer at a time.
        const Status done = options.encode_ahead && !stamps ? decode_ahead() : decode_in_order();
        if (!done) {
            unsettled = true;
            return std::unexpected(done.error());
        }
        store->end_token();
        if (awake_queue) {
            (void)awake_queue->drain_timings(); // nothing reads the pings' times
        }
        // The launch waits of the command buffers whose times arrived. A time can arrive after
        // its token: it counts at the next one, which the watch's window of 16 tokens absorbs.
        double launch = 0;
        const auto timings = queue->drain_timings();
        for (const metal::GpuTiming& timing : timings) {
            const auto it = std::ranges::find(decode_allowed, timing.value,
                                              &std::pair<std::uint64_t, double>::first);
            if (it != decode_allowed.end()) {
                launch += std::max(0.0, timing.gpu_start_s - it->second);
            }
        }
        if (!timings.empty()) {
            std::erase_if(decode_allowed, [&](const auto& allowed) {
                return allowed.first <= timings.back().value;
            });
        }
        profile.launch_seconds += launch;
        const double token_seconds = seconds_since(token_start);
        observe_memory(token_seconds, launch, false);
        ++position;
        ++profile.tokens;
        profile.wall_seconds += token_seconds;
        return std::span(static_cast<const float*>(logits->contents()), sz(c.vocab_size));
    }

    // --- Prompt passes -----------------------------------------------------------------
    //
    // A pass reads many tokens of a prompt at once (kernels/qwen4_prompt.h,
    // kernels/qwen4_matmul.h), as the Inkling-2-Mini passes do (ADR-074). Each layer runs as:
    //
    //   layer    One command buffer for all T tokens: the experts' sum of the layer before into
    //            the streams, the n-gram step, the attention block's mix, the DeltaNet or the
    //            sparse attention, the block's output into the streams, the expert block's
    //            mix, the router, and the shared expert, which starts each token's sum.
    //   experts  After the hand-off, one command buffer per chunk of experts. The CPU groups
    //            the tokens by expert (experts/token_groups.hpp), and each chunk gathers its
    //            tokens' rows, runs gate, up and down per expert on the matrix units, and adds
    //            the outputs times their routing weights into each token's sum. A chunk holds
    //            at most a third of the cache's free slots. Each chunk's command buffer waits
    //            at the gate while the SSD reads its experts, and runs while the SSD reads the
    //            next chunk's.
    //
    // Each buffer of decode gets a row per token: [T][values]. The pass's buffers live in slots
    // that prompt() borrows from the expert cache with ExpertStore::lend() (ADR-054), so decode
    // keeps its whole cache. A few large buffers serve the steps of a layer in turn, so a pass
    // of 2,048 tokens borrows about 0.6 GB.
    //
    // The products and the attention add in another order than decode, and the large products
    // take half inputs. So a pass matches decode to rounding, not bit for bit. With
    // prompt_float_inputs every product takes float inputs, for the tests.

    std::array<std::uint64_t, kPassBufNames.size()> pass_offsets{};
    experts::SlotLoan loan{};
    std::uint32_t scratch_rows = 0; // the expert rows that one chunk's scratch holds
    std::uint32_t score_stride = 0; // the groups of a token's row of index scores
    experts::TokenGroups pass_groups;
    PromptProfile prompt_profile;

    static constexpr std::uint64_t kPassAlign = 256;
    static constexpr std::uint32_t kExpertRows = 4096;
    // The most bytes of index scores of a pass: a long context makes passes shorter.
    static constexpr std::uint64_t kMostScoreBytes = std::uint64_t{256} << 20;

    Address pass(PassBufId id) const { return loan.gpu_address + pass_offsets[id.index]; }
    template <class T> T* pass_data(PassBufId id) const {
        return reinterpret_cast<T*>(loan.data + pass_offsets[id.index]);
    }
    bool half_inputs() const { return !options.prompt_float_inputs; }
    std::size_t shared_inter() const { return layers[0].shared_gate.rows; }
    bool any_ple() const { return config.ple_layer >= 0; }

    // The pass's buffers for t tokens at the current position, and their total bytes.
    std::uint64_t layout_pass(std::uint32_t tokens) {
        const auto& c = config;
        const std::size_t t = tokens;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t width = hidden * sz(c.hc_count);
        const std::size_t qkv = sz(c.linear_conv_channels());
        const std::size_t value_size = sz(c.linear_value_heads * c.linear_value_dim);
        const std::size_t q_size = sz(c.num_heads * c.head_dim);
        const std::size_t kv_size = sz(c.num_kv_heads * c.head_dim);
        const std::size_t index_q = sz(c.index_heads * c.index_head_dim);
        const std::size_t index_k = sz(c.index_head_dim);
        const std::size_t ratio = sz(c.compress_ratio);
        const std::size_t k = sz(c.experts_per_token);
        const std::size_t inter = sz(c.moe_intermediate_size);
        const std::size_t big = std::max({width, qkv, 2 * q_size});
        score_stride = u32(std::max<std::size_t>(1, (sz(static_cast<int>(position)) + t) / ratio));
        const std::uint32_t most_rows =
            options.prompt_expert_rows > 0 ? u32(options.prompt_expert_rows) : kExpertRows;
        scratch_rows = u32(std::min(std::max<std::size_t>(most_rows, t), t * k));
        const std::size_t rows = scratch_rows;
        const auto f32 = [&](std::size_t values) { return t * values * 4; };
        const std::array<std::size_t, kPassBufNames.size()> sizes{
            f32(width),                                                 // s
            f32(big),                                                   // n
            f32(big),                                                   // g
            any_ple() ? f32(width) : 0,                                 // e
            t * big * 2,                                                // xh
            f32(sz(c.hc_lowrank)),                                      // low
            f32(sz(c.hc_count)),                                        // inj_a
            f32(sz(c.hc_count)),                                        // inj_m
            f32(hidden),                                                // x
            f32(std::max(value_size, q_size)),                          // c
            f32(std::max(value_size, 2 * kv_size + index_q + index_k)), // d
            f32(2 * sz(c.linear_value_heads)),                          // ab
            f32(hidden),                                                // o
            f32(hidden),                                                // mo
            f32(sz(c.num_experts)),                                     // rl
            options.prefetch ? f32(sz(c.num_experts)) : 0,              // gl
            t * k * 4,                                                  // ids
            t * k * 4,                                                  // wts
            t * k * 4,                                                  // etok
            t * k * 4,                                                  // erow
            f32(shared_inter()),                                        // sg
            f32(shared_inter()),                                        // su
            f32(1),                                                     // sgl
            t * score_stride * 4,                                       // scores
            f32(sz(c.index_groups()) * ratio + ratio - 1),              // pos
            any_ple() ? f32(sz(c.ple_embed_dim)) : 0,                   // ng
            rows * hidden * 4,                                          // ex
            rows * inter * 4,                                           // eg
            rows * inter * 4,                                           // eu
            rows * inter * 4,                                           // eh
            rows * hidden * 4,                                          // ed
        };
        std::uint64_t at = 0;
        for (std::size_t i = 0; i < sizes.size(); ++i) {
            pass_offsets[i] = at;
            at += (sizes[i] + kPassAlign - 1) / kPassAlign * kPassAlign;
        }
        return at;
    }

    std::uint32_t min_pass_tokens() const { return u32(std::max(options.prompt_min_tokens, 2)); }

    // The longest pass of at most `tokens` whose buffers fit into half of the cache's slots
    // and into one buffer of the pool, and whose index scores stay below kMostScoreBytes.
    std::uint32_t largest_pass(std::uint32_t tokens) {
        const auto& pool = store->pool();
        const std::uint64_t slot = pool.slot_size();
        const std::uint64_t most =
            std::min<std::uint64_t>(pool.live_slots() / 2, pool.slots_per_buffer());
        const auto fits = [&](std::uint32_t n) {
            const std::uint64_t bytes = layout_pass(n);
            return (bytes + slot - 1) / slot <= most &&
                   std::uint64_t{n} * score_stride * 4 <= kMostScoreBytes;
        };
        std::uint32_t best = 0;
        for (std::uint32_t lo = min_pass_tokens(), hi = tokens; lo <= hi;) {
            const std::uint32_t mid = lo + (hi - lo) / 2;
            if (fits(mid)) {
                best = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        return best;
    }

    Result<std::span<const float>> prompt(std::span<const std::int32_t> tokens) {
        if (tokens.empty()) {
            return fail(ErrorCode::InvalidArgument, "a prompt needs at least one token");
        }
        if (auto settled = settle(); !settled) {
            return std::unexpected(settled.error());
        }
        const std::uint32_t capacity =
            options.prompt_pass_tokens > 1 ? u32(options.prompt_pass_tokens) : 0;
        for (std::size_t first = 0; first < tokens.size();) {
            std::uint32_t count = u32(std::min<std::size_t>(capacity, tokens.size() - first));
            std::optional<experts::SlotLoan> got;
            if (count >= min_pass_tokens()) {
                count = largest_pass(count);
                while (count >= min_pass_tokens() && !got) {
                    const std::uint64_t slot = store->pool().slot_size();
                    const std::uint64_t slots = (layout_pass(count) + slot - 1) / slot;
                    got = store->lend(static_cast<std::size_t>(slots), queue->completed_value());
                    if (!got) {
                        count /= 2;
                    }
                }
            }
            if (!got) {
                // Too few tokens left for a pass to pay off, no passes, or a cache too small
                // to lend their buffers: one by one.
                for (; first < tokens.size(); ++first) {
                    if (auto done = decode(tokens[first]); !done) {
                        return done;
                    }
                }
                break;
            }
            // The loan's size can come from a longer layout: lay out this pass again.
            (void)layout_pass(count);
            loan = *got;
            prompt_profile.lent_bytes = std::max<std::uint64_t>(
                prompt_profile.lent_bytes, loan.count * store->pool().slot_size());
            auto ran = run_pass(tokens.subspan(first, count));
            loan = {};
            if (!ran) {
                // The pass's command buffers can still run and write into the lent slots. They
                // go back to the cache only once the GPU is done with them.
                held_loan = *got;
                unsettled = true;
                (void)settle();
                return std::unexpected(ran.error());
            }
            store->take_back(*got);
            first += count;
        }
        return std::span(static_cast<const float*>(logits->contents()), sz(config.vocab_size));
    }

    static MTL::Size tiles(std::size_t tokens, std::size_t outputs) {
        return {
            (outputs + MACINFER_QWEN4_MATMUL_TILE_OUTPUTS - 1) / MACINFER_QWEN4_MATMUL_TILE_OUTPUTS,
            (tokens + MACINFER_QWEN4_MATMUL_TILE_TOKENS - 1) / MACINFER_QWEN4_MATMUL_TILE_TOKENS,
            1};
    }

    // Y = X W^T for `rows` rows of a BF16 matrix at w: on half X (xh) or float X.
    void matmul(Encoder* e, Address w, std::size_t rows, std::size_t cols, Address x, bool half,
                Address y, std::uint32_t tokens, std::size_t y_stride) {
        const Qwen4MatmulParams p{.tokens = tokens,
                                  .rows = u32(rows),
                                  .cols = u32(cols),
                                  .x_stride = u32(cols),
                                  .y_stride = u32(y_stride),
                                  .pad = 0};
        metal::dispatch(
            e, table.get(),
            pipeline(half ? KernelId("qwen4_matmul_bf16") : KernelId("qwen4_matmul_bf16_f32")),
            {x, w, y, param(p)}, tiles(tokens, rows), kMatmulThreads);
    }
    void matmul(Encoder* e, const GpuMatrix& w, Address x, bool half, Address y,
                std::uint32_t tokens) {
        matmul(e, w.address, w.rows, w.cols, x, half, y, tokens, w.rows);
    }

    // An FP8 expert part: codes and scales of a [rows][cols] matrix in a slot.
    void matmul8(Encoder* e, Address codes, Address scales, std::size_t rows, std::size_t cols,
                 Address x, Address y, std::uint32_t tokens) {
        const Qwen4Fp8MatmulParams p{.tokens = tokens,
                                     .rows = u32(rows),
                                     .cols = u32(cols),
                                     .x_stride = u32(cols),
                                     .y_stride = u32(rows),
                                     .scale_cols = u32(groups_of(cols, MACINFER_QWEN4_FP8_BLOCK))};
        // The float kernel always steps 32 inputs; the half kernel 64 when the columns allow.
        const KernelId kernel = !half_inputs() ? KernelId("qwen4_matmul_fp8_f32")
                                : cols % MACINFER_QWEN4_MATMUL_BLOCK == 0
                                    ? KernelId("qwen4_matmul_fp8")
                                    : KernelId("qwen4_matmul_fp8_32");
        metal::dispatch(e, table.get(), pipeline(kernel), {x, codes, scales, y, param(p)},
                        tiles(tokens, rows), kMatmulThreads);
    }

    // The input of a large product: x itself with float inputs, else its half copy in xh.
    Address product_input(Encoder* e, Address x, std::size_t count) {
        if (!half_inputs()) {
            return x;
        }
        const Qwen4CountParams p{.count = u32(count), .pad = 0};
        elementwise(e, "qwen4_to_half", {x, pass("xh"), param(p)}, count);
        return pass("xh");
    }

    void rope_pass(Encoder* e, Address x, std::uint32_t tokens, std::size_t heads,
                   std::size_t head_dim) {
        const Qwen4RopePassParams p{.tokens = tokens,
                                    .heads = u32(heads),
                                    .head_dim = u32(head_dim),
                                    .rotary_dim = u32(config.rotary_dim),
                                    .first = u32(static_cast<std::size_t>(position)),
                                    .pad = 0};
        elementwise(e, "qwen4_rope_pass", {x, inv_freq.address, param(p)},
                    std::size_t{tokens} * heads * sz(config.rotary_dim) / 2);
    }

    void conv_pass(Encoder* e, Address x, const GpuBuf& ring, Address weight, Address result,
                   std::uint32_t tokens, std::size_t channels, int taps, int dilation,
                   MTL::ComputePipelineState*& pass_pipe, MTL::ComputePipelineState*& state_pipe,
                   std::span<const metal::FunctionConstant> constants) {
        const Qwen4ConvPassParams p{.tokens = tokens,
                                    .channels = u32(channels),
                                    .taps = u32(taps),
                                    .dilation = u32(dilation),
                                    .state_rows = u32((taps - 1) * dilation),
                                    .first = u32(static_cast<std::size_t>(position))};
        elementwise_pipe(e, cached_pipe(pass_pipe, "qwen4_conv_pass", constants),
                         {x, addr(ring), weight, result, param(p)}, std::size_t{tokens} * channels);
        // Every token read the ring: now the pass's last inputs go into it.
        elementwise_pipe(e, cached_pipe(state_pipe, "qwen4_conv_state_pass", constants),
                         {x, addr(ring), param(p)}, std::size_t{tokens} * channels);
    }

    // The gated residual for all tokens: the block input into x, the injection logits into
    // inject_out (none for the final mix).
    void mix_pass(Encoder* e, const GpuResidual& r, std::uint32_t t, Address inject_out) {
        const std::size_t hidden = sz(config.hidden_size);
        const std::size_t hc = sz(config.hc_count);
        const std::size_t width = hidden * hc;
        norm(e, pass("s"), r.norm, pass("n"), hidden, std::size_t{t} * hc, width);
        const Address nx = product_input(e, pass("n"), std::size_t{t} * width);
        matmul(e, r.down, nx, half_inputs(), pass("low"), t);
        if (inject_out != 0) {
            matmul(e, r.inject, pass("n"), false, inject_out, t); // 4 rows: float inputs
        }
        metal::barrier(e);
        const Qwen4SiluScaleParams s{.count = u32(std::size_t{t} * r.down.rows),
                                     .scale = 1.0f / static_cast<float>(hc)};
        elementwise(e, "qwen4_silu_scale", {pass("low"), param(s)}, std::size_t{t} * r.down.rows);
        const Address lx = product_input(e, pass("low"), std::size_t{t} * r.down.rows);
        matmul(e, r.up, lx, half_inputs(), pass("g"), t);
        metal::barrier(e);
        const Qwen4StreamMixPassParams m{
            .tokens = t, .hidden = u32(hidden), .streams = u32(hc), .pad = 0};
        elementwise(e, "qwen4_stream_mix_pass", {pass("n"), pass("g"), pass("x"), param(m)},
                    std::size_t{t} * hidden);
    }

    // streams += 2 * sigmoid(inject / streams) * out, for all tokens.
    void inject_pass(Encoder* e, Address block_out, Address inject_logits, std::uint32_t t) {
        const std::size_t hidden = sz(config.hidden_size);
        const std::size_t hc = sz(config.hc_count);
        const Qwen4StreamsPassParams p{
            .tokens = t, .hidden = u32(hidden), .streams = u32(hc), .pad = 0};
        elementwise(e, "qwen4_inject_pass", {pass("s"), block_out, inject_logits, param(p)},
                    std::size_t{t} * hidden * hc);
    }

    // ple() of decode for all tokens.
    void ple_pass(Encoder* e, const GpuLayer& g, std::uint32_t t) {
        const auto& c = config;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t hc = sz(c.hc_count);
        const std::size_t width = hidden * hc;
        const std::size_t rows = std::size_t{t} * hc;
        const Address ngx = product_input(e, pass("ng"), std::size_t{t} * sz(c.ple_embed_dim));
        matmul(e, g.ple_key, ngx, half_inputs(), pass("g"), t);
        matmul(e, g.ple_value, ngx, half_inputs(), pass("x"), t);
        metal::barrier(e);
        norm(e, pass("g"), g.ple_norm_key, pass("g"), hidden, rows, width);
        norm(e, pass("s"), g.ple_norm_query, pass("n"), hidden, rows, width);
        // The gated values replace the queries: each threadgroup reads its query row before it
        // writes the row.
        const Qwen4StreamsPassParams gp{
            .tokens = t, .hidden = u32(hidden), .streams = u32(hc), .pad = 0};
        step(e, "qwen4_ple_gate_pass", {pass("g"), pass("n"), pass("x"), pass("n"), param(gp)},
             rows, kThreads);
        norm(e, pass("n"), g.ple_norm_conv, pass("g"), hidden, rows, width);
        const auto conv_consts = has_ple_conv_constants
                                     ? std::span<const metal::FunctionConstant>(ple_conv_constants)
                                     : std::span<const metal::FunctionConstant>{};
        conv_pass(e, pass("g"), g.ple_state, g.ple_conv, pass("e"), t, width, c.ple_conv_kernel,
                  c.ngram_size, ple_conv_pass_pipe, ple_conv_state_pipe, conv_consts);
        const Qwen4CountParams n{.count = u32(std::size_t{t} * width), .pad = 0};
        elementwise(e, "qwen4_add", {pass("n"), pass("e"), pass("n"), param(n)},
                    std::size_t{t} * width);
        elementwise(e, "qwen4_add", {pass("s"), pass("n"), pass("s"), param(n)},
                    std::size_t{t} * width);
    }

    // deltanet() of decode for all tokens: block output into o.
    void deltanet_pass(Encoder* e, const GpuLayer& g, std::uint32_t t) {
        const auto& c = config;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t heads = sz(c.linear_value_heads);
        const std::size_t value_size = heads * sz(c.linear_value_dim);
        const Address mx = product_input(e, pass("x"), std::size_t{t} * hidden);
        matmul(e, g.in_qkv, mx, half_inputs(), pass("g"), t);
        matmul(e, g.in_z, mx, half_inputs(), pass("c"), t);
        const Address a = pass("ab");
        const Address b = pass("ab") + std::size_t{t} * heads * 4;
        matmul(e, g.in_a, pass("x"), false, a, t);
        matmul(e, g.in_b, pass("x"), false, b, t);
        metal::barrier(e);
        conv_pass(e, pass("g"), g.conv_state, g.conv, pass("n"), t, sz(c.linear_conv_channels()),
                  c.linear_conv_kernel, 1, deltanet_conv_pass_pipe, deltanet_conv_state_pipe,
                  deltanet_conv_constants);
        const Qwen4DeltaNetPassParams dp{.tokens = t,
                                         .key_heads = u32(c.linear_key_heads),
                                         .value_heads = u32(c.linear_value_heads),
                                         .key_dim = u32(c.linear_key_dim),
                                         .value_dim = u32(c.linear_value_dim),
                                         .eps = c.rms_norm_eps};
        step(e, "qwen4_deltanet_pass",
             {pass("n"), a, b, pass("c"), g.a_log, g.dt_bias, g.gnorm, addr(g.state), pass("d"),
              param(dp)},
             heads, sz(c.linear_value_dim) * MACINFER_QWEN4_DELTANET_PARTS);
        const Address dx = product_input(e, pass("d"), std::size_t{t} * value_size);
        matmul(e, g.out_proj, dx, half_inputs(), pass("o"), t);
        metal::barrier(e);
    }

    // attention() of decode for all tokens: block output into o.
    void attention_pass(Encoder* e, const GpuLayer& g, std::uint32_t t) {
        const auto& c = config;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t heads = sz(c.num_heads);
        const std::size_t kv_heads = sz(c.num_kv_heads);
        const std::size_t hd = sz(c.head_dim);
        const std::size_t iheads = sz(c.index_heads);
        const std::size_t idim = sz(c.index_head_dim);
        const std::size_t ratio = sz(c.compress_ratio);
        const std::size_t pick = sz(c.index_groups());
        const std::size_t at = static_cast<std::size_t>(position);
        const std::size_t q_size = heads * hd;
        const std::size_t kv_size = kv_heads * hd;
        const Address keys_in = pass("d");
        const Address values_in = keys_in + std::size_t{t} * kv_size * 4;
        const Address index_q = values_in + std::size_t{t} * kv_size * 4;
        const Address index_k = index_q + std::size_t{t} * iheads * idim * 4;
        const Address queries = pass("n");
        const Address gates = pass("n") + std::size_t{t} * q_size * 4;

        const Address mx = product_input(e, pass("x"), std::size_t{t} * hidden);
        matmul(e, g.q, mx, half_inputs(), pass("g"), t);
        matmul(e, g.k, mx, half_inputs(), keys_in, t);
        matmul(e, g.v, mx, half_inputs(), values_in, t);
        // The indexer's queries are the first rows of index_qk, its key the last rows.
        matmul(e, g.index_qk.address, iheads * idim, g.index_qk.cols, mx, half_inputs(), index_q, t,
               iheads * idim);
        matmul(e, g.index_qk.address + iheads * idim * g.index_qk.cols * 2, idim, g.index_qk.cols,
               mx, half_inputs(), index_k, t, idim);
        metal::barrier(e);
        const Qwen4SplitQueryParams sp{.heads = u32(std::size_t{t} * heads), .head_dim = u32(hd)};
        elementwise(e, "qwen4_split_query", {pass("g"), queries, gates, param(sp)},
                    std::size_t{t} * q_size);
        norm(e, queries, g.q_norm, queries, hd, std::size_t{t} * heads, hd);
        rope_pass(e, queries, t, heads, hd);
        norm(e, keys_in, g.k_norm, keys_in, hd, std::size_t{t} * kv_heads, hd);
        rope_pass(e, keys_in, t, kv_heads, hd);
        // qwen4_store_kv writes `size` values from row `position`: the pass's rows lie next to
        // each other, so they are one row of t * kv_size values at the pass's first position.
        const Qwen4StoreKvParams kp{.size = u32(std::size_t{t} * kv_size), .position = 0};
        elementwise(e, "qwen4_store_kv",
                    {keys_in, values_in, g.keys.address + at * kv_size * 2,
                     g.values.address + at * kv_size * 2, param(kp)},
                    std::size_t{t} * kv_size);
        norm(e, index_q, g.iq_norm, index_q, idim, std::size_t{t} * iheads, idim);
        rope_pass(e, index_q, t, iheads, idim);
        // The groups that finish in the pass, then the raw keys of the group still open.
        const std::size_t finished_before = at / ratio;
        const std::size_t finished_after = (at + t) / ratio;
        if (finished_after > finished_before) {
            const Qwen4GroupKeyPassParams gp{.groups = u32(finished_after - finished_before),
                                             .first_group = u32(finished_before),
                                             .first = u32(at),
                                             .dim = u32(idim),
                                             .ratio = u32(ratio),
                                             .rotary_dim = u32(c.rotary_dim),
                                             .eps = c.rms_norm_eps,
                                             .pad = 0};
            step(e, "qwen4_group_key_pass",
                 {addr(g.open), index_k, g.ik_norm, addr(inv_freq), addr(g.group_keys), param(gp)},
                 finished_after - finished_before, kThreads);
        }
        const std::size_t open_from = std::max(finished_after * ratio, at);
        if (open_from < at + t) {
            const Qwen4OpenPassParams op{.from = u32(open_from),
                                         .first = u32(at),
                                         .tokens = t,
                                         .dim = u32(idim),
                                         .ratio = u32(ratio),
                                         .pad = 0};
            elementwise(e, "qwen4_open_pass", {index_k, addr(g.open), param(op)},
                        (at + t - open_from) * idim);
        }
        if (finished_after > pick) {
            const Qwen4IndexScorePassParams ip{.tokens = t,
                                               .first = u32(at),
                                               .heads = u32(iheads),
                                               .dim = u32(idim),
                                               .ratio = u32(ratio),
                                               .pick = u32(pick),
                                               .stride = score_stride,
                                               .pad = 0};
            metal::dispatch(e, table.get(), pipeline("qwen4_index_scores_pass"),
                            {index_q, addr(g.group_keys), pass("scores"), param(ip)},
                            MTL::Size{groups_of(finished_after, kThreads / 32), t, 1}, kThreads);
            metal::barrier(e);
        }
        const std::size_t stride = pick * ratio + ratio - 1;
        const Qwen4TopkPassParams tp{.tokens = t,
                                     .first = u32(at),
                                     .pick = u32(pick),
                                     .ratio = u32(ratio),
                                     .stride = u32(stride),
                                     .score_stride = score_stride};
        step(e, "qwen4_topk_pass", {pass("scores"), pass("pos"), param(tp)}, t,
             MACINFER_QWEN4_TOPK_THREADS);
        const Qwen4AttentionPassParams ap{.tokens = t,
                                          .heads = u32(heads),
                                          .kv_heads = u32(kv_heads),
                                          .head_dim = u32(hd),
                                          .first = u32(at),
                                          .pick = u32(pick),
                                          .ratio = u32(ratio),
                                          .stride = u32(stride),
                                          .scale = 1.0f / std::sqrt(static_cast<float>(hd)),
                                          .pad = 0};
        if (heads % kv_heads == 0 && (heads / kv_heads) <= 8 && (hd == 128 || hd == 256)) {
            const std::size_t group_size = heads / kv_heads;
            metal::dispatch(
                e, table.get(), pipeline("qwen4_sparse_attention_gqa_pass"),
                {queries, addr(g.keys), addr(g.values), pass("pos"), gates, pass("c"), param(ap)},
                MTL::Size{kv_heads, t, 1}, group_size * 32);
        } else {
            metal::dispatch(
                e, table.get(), pipeline("qwen4_sparse_attention_pass"),
                {queries, addr(g.keys), addr(g.values), pass("pos"), gates, pass("c"), param(ap)},
                MTL::Size{heads, t, 1}, MACINFER_QWEN4_ATTENTION_SIMDGROUPS * 32);
        }
        metal::barrier(e);
        const Address cx = product_input(e, pass("c"), std::size_t{t} * q_size);
        matmul(e, g.o, cx, half_inputs(), pass("o"), t);
        metal::barrier(e);
    }

    // The router and the shared expert for all tokens. The shared expert times its gate starts
    // each token's sum in mo; the expert chunks add the routed experts.
    void moe_start_pass(Encoder* e, int l, std::uint32_t t) {
        const auto& c = config;
        const GpuLayer& g = layers[sz(l)];
        const std::size_t hidden = sz(c.hidden_size);
        matmul(e, g.router, pass("x"), false, pass("rl"), t);
        matmul(e, g.shared_expert_gate, pass("x"), false, pass("sgl"), t);
        // The guess of the next layer's experts, as in decode: its router on this layer's
        // expert input. The hand-off starts their reads.
        if (options.prefetch && l + 1 < c.num_layers) {
            matmul(e, layers[sz(l + 1)].guess_router, pass("x"), false, pass("gl"), t);
        }
        metal::barrier(e);
        const Qwen4RouterPassParams rp{.tokens = t,
                                       .experts = u32(c.num_experts),
                                       .top_k = u32(c.experts_per_token),
                                       .normalize = c.norm_topk_prob ? 1u : 0u};
        step(e, "qwen4_router_pass", {pass("rl"), pass("ids"), pass("wts"), param(rp)}, t,
             MACINFER_QWEN4_ROUTER_THREADS);
        const Address mx = product_input(e, pass("x"), std::size_t{t} * hidden);
        matmul(e, g.shared_gate, mx, half_inputs(), pass("sg"), t);
        matmul(e, g.shared_up, mx, half_inputs(), pass("su"), t);
        metal::barrier(e);
        const std::size_t inter = shared_inter();
        const Qwen4SwigluParams sw{.count = u32(std::size_t{t} * inter), .pad = 0};
        elementwise(e, "qwen4_swiglu", {pass("sg"), pass("su"), pass("sg"), param(sw)},
                    std::size_t{t} * inter);
        const Address hx = product_input(e, pass("sg"), std::size_t{t} * inter);
        matmul(e, g.shared_down, hx, half_inputs(), pass("o"), t);
        metal::barrier(e);
        const Qwen4ExpertSumParams sp{
            .tokens = t, .hidden = u32(hidden), .k = 0, .first = 0, .rows = 0, .pad = 0};
        elementwise(e, "qwen4_expert_start_pass", {pass("o"), pass("sgl"), pass("mo"), param(sp)},
                    std::size_t{t} * hidden);
    }

    void encode_pass_layer(Encoder* e, int l, std::uint32_t t) {
        const GpuLayer& g = layers[sz(l)];
        if (g.has_ple) {
            ple_pass(e, g, t);
        }
        mix_pass(e, g.attn_residual, t, pass("inj_a"));
        if (config.kind(l) == LayerKind::DeltaNet) {
            deltanet_pass(e, g, t);
        } else {
            attention_pass(e, g, t);
        }
        inject_pass(e, pass("o"), pass("inj_a"), t);
        mix_pass(e, g.mlp_residual, t, pass("inj_m"));
        moe_start_pass(e, l, t);
    }

    // After the last layer: the last token's streams into decode's buffer, then decode's last
    // mix and the output head into the logits.
    void encode_pass_head(Encoder* e, std::uint32_t t) {
        const std::size_t width = sz(config.hidden_size) * sz(config.hc_count);
        const Qwen4CountParams p{.count = u32(width), .pad = 0};
        elementwise(e, "qwen4_copy",
                    {pass("s") + std::size_t{t - 1} * width * 4, addr(streams), param(p)}, width);
        mix(e, final_mix, false);
        matvec(e, head, addr(mixed), addr(logits));
    }

    // The experts of groups [first, end) of layer l's hand-off. Their rows lie next to each
    // other, because the groups are in order of expert id.
    void encode_pass_chunk(Encoder* e, std::size_t first, std::size_t end,
                           std::span<const Address> slots, std::uint32_t t) {
        const auto& c = config;
        const auto& groups = pass_groups.groups;
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t inter = sz(c.moe_intermediate_size);
        const std::uint64_t row0 = groups[first].first;
        const std::uint64_t rows = groups[end - 1].first + groups[end - 1].count - row0;
        const std::size_t x_bytes = half_inputs() ? 2 : 4;
        const Qwen4RowsParams gp{.rows = u32(static_cast<std::size_t>(rows)),
                                 .cols = u32(hidden),
                                 .src_stride = u32(hidden),
                                 .dst_stride = u32(hidden)};
        elementwise(
            e, half_inputs() ? KernelId("qwen4_gather_rows_half") : KernelId("qwen4_gather_rows"),
            {pass("x"), pass("etok") + row0 * 4, pass("ex"), param(gp)}, rows * hidden);
        const auto& o = layout.offsets;
        // The groups write separate rows, so their products need no barrier between them.
        for (std::size_t i = first; i < end; ++i) {
            const Address slot = slots[i - first];
            const std::uint64_t row = groups[i].first - row0;
            const Address x = pass("ex") + row * hidden * x_bytes;
            matmul8(e, slot + o[0], slot + o[1], inter, hidden, x, pass("eg") + row * inter * 4,
                    groups[i].count);
            matmul8(e, slot + o[2], slot + o[3], inter, hidden, x, pass("eu") + row * inter * 4,
                    groups[i].count);
        }
        metal::barrier(e);
        const Qwen4SwigluParams sw{.count = u32(static_cast<std::size_t>(rows) * inter), .pad = 0};
        elementwise(e, "qwen4_swiglu", {pass("eg"), pass("eu"), pass("eh"), param(sw)},
                    rows * inter);
        Address h = pass("eh");
        if (half_inputs()) {
            const Qwen4CountParams hp{.count = u32(static_cast<std::size_t>(rows) * inter),
                                      .pad = 0};
            elementwise(e, "qwen4_to_half", {pass("eh"), pass("ex"), param(hp)}, rows * inter);
            h = pass("ex");
        }
        for (std::size_t i = first; i < end; ++i) {
            const Address slot = slots[i - first];
            const std::uint64_t row = groups[i].first - row0;
            matmul8(e, slot + o[4], slot + o[5], hidden, inter, h + row * inter * x_bytes,
                    pass("ed") + row * hidden * 4, groups[i].count);
        }
        metal::barrier(e);
        const Qwen4ExpertSumParams sp{.tokens = t,
                                      .hidden = u32(hidden),
                                      .k = u32(c.experts_per_token),
                                      .first = u32(static_cast<std::size_t>(row0)),
                                      .rows = u32(static_cast<std::size_t>(rows)),
                                      .pad = 0};
        elementwise(e, "qwen4_expert_sum_pass",
                    {pass("erow"), pass("wts"), pass("ed"), pass("mo"), param(sp)},
                    std::size_t{t} * hidden);
    }

    // The hand-off of layer l's experts in chunks, as in the Inkling-2-Mini passes (ADR-074).
    Status pass_hand_off(int l, std::uint32_t t) {
        const auto& c = config;
        const std::size_t k = sz(c.experts_per_token);
        const auto* ids = pass_data<const std::int32_t>("ids");
        auto grouped = experts::group_tokens(std::span(ids, std::size_t{t} * k), k, c.num_experts);
        if (!grouped) {
            return forward_error(grouped, std::format("layer {} experts", l));
        }
        pass_groups = std::move(*grouped);
        std::ranges::copy(pass_groups.tokens, pass_data<std::uint32_t>("etok"));
        std::ranges::copy(pass_groups.rows, pass_data<std::uint32_t>("erow"));
        const auto& groups = pass_groups.groups;
        const std::size_t live = store->pool().live_slots();
        const std::size_t free_slots = live > loan.count + k ? live - loan.count - k : 1;
        const std::size_t per_chunk = std::max<std::size_t>(1, free_slots / 3);
        // A chunk ends after per_chunk groups, or before its rows outgrow the scratch.
        const auto chunk_end = [&](std::size_t first) {
            std::size_t end = first + 1;
            while (end < groups.size() && end - first < per_chunk &&
                   groups[end].first + groups[end].count - groups[first].first <= scratch_rows) {
                ++end;
            }
            return end;
        };
        std::vector<int> wanted;
        std::vector<int> next;
        std::vector<Address> slots;
        std::uint64_t last = 0; // the command buffer of the last chunk
        for (std::size_t first = 0, end = 0; first < groups.size(); first = end) {
            end = chunk_end(first);
            wanted.clear();
            for (std::size_t i = first; i < end; ++i) {
                wanted.push_back(groups[i].expert);
            }
            // The chunk's command buffer reads the slots and gets the next timeline value. The
            // layer's other groups are for the later chunks: keep their reads.
            auto acquisition = store->begin_acquire(l, wanted, queue->last_submitted_value() + 1,
                                                    queue->completed_value(), nullptr, false);
            if (!acquisition) {
                return forward_error(acquisition, std::format("layer {} experts", l));
            }
            slots.clear();
            for (const int slot : acquisition->slots) {
                slots.push_back(store->pool().gpu_address(slot));
            }
            auto list = queue->begin("qwen4 prompt experts", kExpertTag + l);
            ++prompt_profile.chunks;
            if (!list) {
                // The store takes no new acquisition while this one has reads to wait for.
                while (!acquisition->done() && store->wait_any(*acquisition)) {
                }
                return forward_error(list);
            }
            const std::uint64_t gate_at = ++gate_value;
            encode_pass_chunk(list->compute(), first, end, slots, t);
            const std::uint64_t value = queue->submit_gated(*list, gate_event.get(), gate_at);
            // From here on the gate must open on every path, or the queue never runs again.
            const auto fail_open = [&](Error error) -> Status {
                gate_event->setSignaledValue(gate_at);
                (void)queue->wait(value, std::chrono::seconds(60));
                return std::unexpected(std::move(error));
            };
            // The next chunk's reads queue behind this chunk's.
            next.clear();
            for (std::size_t i = end; i < (end < groups.size() ? chunk_end(end) : end); ++i) {
                next.push_back(groups[i].expert);
            }
            if (!next.empty()) {
                store->prefetch(l, next, queue->completed_value());
            }
            // No empty kernels here, unlike decode: a pass reads hundreds of experts per layer,
            // and a kernel per read cost more CPU time (0.6 s in a 512-token pass) than the one
            // slow start of each chunk saves.
            while (!acquisition->done()) {
                double waited = 0;
                if (auto ready = store->wait_any(*acquisition, &waited); !ready) {
                    return fail_open(ready.error());
                }
                prompt_profile.expert_wait_seconds += waited;
            }
            // The chunk before this one shares the scratch and adds into the same sums first.
            const auto chunk_start = Clock::now();
            if (last != 0 && !wait_gpu(last)) {
                return fail_open(stalled(std::format("layer {}: an expert chunk", l)));
            }
            prompt_profile.chunk_wait_seconds += seconds_since(chunk_start);
            gate_event->setSignaledValue(gate_at);
            pass_allowed.emplace_back(value, metal::host_time_seconds());
            last = value;
        }
        // The next layer's likely experts load while the GPU runs this layer's last chunk and
        // the next layer's command buffer.
        if (options.prefetch && l + 1 < c.num_layers) {
            const auto prefetch_start = Clock::now();
            pass_prefetch(l + 1, t);
            prompt_profile.prefetch_seconds += seconds_since(prefetch_start);
        }
        const auto chunk_start = Clock::now();
        if (last != 0 && !wait_gpu(last)) {
            return std::unexpected(stalled(std::format("layer {}: the last expert chunk", l)));
        }
        prompt_profile.chunk_wait_seconds += seconds_since(chunk_start);
        return {};
    }

    // The reads of layer l's likely experts: the best prefetch_guesses guesses of every token,
    // in order of expert id, the order of the hand-off's chunks. The router's softmax keeps the
    // order of the logits, so the largest logits are the best guesses.
    void pass_prefetch(int l, std::uint32_t t) {
        const auto& c = config;
        const std::size_t count = sz(c.num_experts);
        const std::size_t best = sz(options.prefetch_guesses > 0
                                        ? std::min(options.prefetch_guesses, c.experts_per_token)
                                        : c.experts_per_token);
        const auto* pass_gl = pass_data<const float>("gl");
        std::vector<std::uint8_t> likely(count, 0);
        constexpr std::size_t kStackMax = 32;
        if (best <= kStackMax && best <= count) {
            // Only the set of top-K experts matters, not their order, so a small unsorted
            // top-K buffer avoids calling std::partial_sort on all experts for every token.
            std::array<float, kStackMax> top_val{};
            std::array<int, kStackMax> top_id{};
            for (std::uint32_t i = 0; i < t; ++i) {
                const float* row = pass_gl + std::size_t{i} * count;
                std::size_t min_pos = 0;
                for (std::size_t r = 0; r < best; ++r) {
                    top_val[r] = row[r];
                    top_id[r] = static_cast<int>(r);
                    if (top_val[r] < top_val[min_pos] ||
                        (top_val[r] == top_val[min_pos] && top_id[r] > top_id[min_pos])) {
                        min_pos = r;
                    }
                }
                float min_val = top_val[min_pos];
                int min_id = top_id[min_pos];
                for (std::size_t e = best; e < count; ++e) {
                    const float v = row[e];
                    if (v > min_val || (v == min_val && static_cast<int>(e) < min_id)) {
                        top_val[min_pos] = v;
                        top_id[min_pos] = static_cast<int>(e);
                        min_pos = 0;
                        for (std::size_t r = 1; r < best; ++r) {
                            if (top_val[r] < top_val[min_pos] ||
                                (top_val[r] == top_val[min_pos] && top_id[r] > top_id[min_pos])) {
                                min_pos = r;
                            }
                        }
                        min_val = top_val[min_pos];
                        min_id = top_id[min_pos];
                    }
                }
                for (std::size_t r = 0; r < best; ++r) {
                    likely[static_cast<std::size_t>(top_id[r])] = 1;
                }
            }
        } else {
            std::vector<int> order(count);
            for (std::uint32_t i = 0; i < t; ++i) {
                const float* row = pass_gl + std::size_t{i} * count;
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(
                    order.begin(), order.begin() + static_cast<std::ptrdiff_t>(best), order.end(),
                    [&](int a, int b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
                for (std::size_t r = 0; r < best; ++r) {
                    likely[static_cast<std::size_t>(order[r])] = 1;
                }
            }
        }
        std::vector<int> ids;
        ids.reserve(count);
        for (std::size_t e = 0; e < count; ++e) {
            if (likely[e] != 0) {
                ids.push_back(static_cast<int>(e));
            }
        }
        if (!ids.empty()) {
            store->prefetch(l, ids, queue->completed_value());
        }
    }

    // The layers' command buffers carry their layer as the tag, the expert chunks kExpertTag
    // plus their layer.
    static constexpr std::int64_t kExpertTag = 1000;
    // When each command buffer of the pass could start: its commit, or the opening of its
    // gate. The launch wait runs from there to the GPU's start.
    std::vector<std::pair<std::uint64_t, double>> pass_allowed;
    double take_pass_timings(const std::vector<metal::GpuTiming>& timings) {
        double launch = 0;
        for (const metal::GpuTiming& timing : timings) {
            (timing.tag >= kExpertTag ? prompt_profile.expert_gpu_seconds
                                      : prompt_profile.layer_gpu_seconds) += timing.gpu_seconds();
            const auto it = std::ranges::find(pass_allowed, timing.value,
                                              &std::pair<std::uint64_t, double>::first);
            if (it != pass_allowed.end()) {
                launch += std::max(0.0, timing.gpu_start_s - it->second);
            }
        }
        if (!timings.empty()) {
            std::erase_if(pass_allowed, [&](const auto& allowed) {
                return allowed.first <= timings.back().value;
            });
        }
        prompt_profile.launch_seconds += launch;
        return launch;
    }

    Status run_pass(std::span<const std::int32_t> tokens) {
        const auto& c = config;
        const auto t = u32(tokens.size());
        if (position + static_cast<std::int64_t>(t) > options.max_context) {
            return fail(ErrorCode::InvalidArgument,
                        "positions {} to {} are past the context of {} positions", position,
                        position + static_cast<std::int64_t>(t) - 1, options.max_context);
        }
        for (const std::int32_t token : tokens) {
            if (token < 0 || token >= c.vocab_size) {
                return fail(ErrorCode::InvalidArgument, "token {} is outside the vocabulary of {}",
                            token, c.vocab_size);
            }
        }
        const auto pass_start = Clock::now();
        (void)queue->drain_timings();
        // Each token's embedding row in every stream, and its n-gram rows, from the files.
        const std::size_t hidden = sz(c.hidden_size);
        const std::size_t hc = sz(c.hc_count);
        std::vector<float> row(hidden);
        auto* s = pass_data<float>("s");
        for (std::size_t i = 0; i < t; ++i) {
            decode_rows(model_store->weights().embed, static_cast<std::size_t>(tokens[i]), 1, row);
            for (std::size_t j = 0; j < hc; ++j) {
                std::ranges::copy(row, s + (i * hc + j) * hidden);
            }
        }
        if (c.ple_layer >= 0) {
            const PleWeights& pw = *layer_stores[sz(c.ple_layer)].weights().ple;
            auto* ng = pass_data<float>("ng");
            const std::size_t dim = sz(c.ple_embed_dim);
            const auto rows = ngram_rows(pw, c, ple_context, tokens);
            pw.table.decode_rows(rows, std::span(ng, std::size_t{t} * dim));
            const std::size_t ctx_len = ple_context.size();
            if (tokens.size() >= ctx_len) {
                std::copy(tokens.end() - static_cast<std::ptrdiff_t>(ctx_len), tokens.end(),
                          ple_context.begin());
            } else {
                std::shift_left(ple_context.begin(), ple_context.end(),
                                static_cast<std::ptrdiff_t>(tokens.size()));
                std::copy(tokens.begin(), tokens.end(),
                          ple_context.end() - static_cast<std::ptrdiff_t>(tokens.size()));
            }
        }
        prompt_profile.prepare_seconds += seconds_since(pass_start);
        auto sample_start = pass_start;
        for (int l = 0; l <= c.num_layers; ++l) {
            // The CPU waited for every command buffer before this one, so nothing reads the
            // parameters any more.
            params = &*arenas[0];
            params->reset();
            auto list = queue->begin("qwen4 prompt", l);
            if (!list) {
                return forward_error(list);
            }
            Encoder* e = list->compute();
            if (l > 0) {
                inject_pass(e, pass("mo"), pass("inj_m"), t); // the experts of layer l - 1
            }
            if (l < c.num_layers) {
                encode_pass_layer(e, l, t);
            } else {
                encode_pass_head(e, t);
            }
            const std::uint64_t value = queue->submit(*list);
            pass_allowed.emplace_back(value, metal::host_time_seconds());
            const auto wait_start = Clock::now();
            if (!wait_gpu(value)) {
                return std::unexpected(stalled(std::format("layer {} of a prompt pass", l)));
            }
            prompt_profile.layer_wait_seconds += seconds_since(wait_start);
            if (l < c.num_layers) {
                if (auto handed = pass_hand_off(l, t); !handed) {
                    return handed;
                }
            }
            // The watch sees each layer of a pass as a token: from the end of the layer before
            // to the end of this layer's hand-off, where no command buffer runs (ADR-078). So a
            // block can go back in the middle of a long prompt.
            const double launch = take_pass_timings(queue->drain_timings());
            observe_memory(seconds_since(sample_start), launch, true);
            sample_start = Clock::now();
        }
        // The cache policy counts a pass as one token, as the other runners do (ADR-016).
        store->end_token();
        if (awake_queue) {
            (void)awake_queue->drain_timings(); // nothing reads the pings' times
        }
        take_pass_timings(queue->drain_timings_through(queue->last_submitted_value()));
        position += t;
        prompt_profile.passes += 1;
        prompt_profile.tokens += t;
        prompt_profile.wall_seconds += seconds_since(pass_start);
        return {};
    }

    // --- State copies for prompt reuse --------------------------------------------------
    //
    // A server keeps the model's state between requests and goes back to the end of the part
    // of a prompt that matches (generate/model_state.hpp). Qwen 4's state has two parts:
    //   rolling  what each token overwrites in place: each DeltaNet layer's state and
    //            convolution ring, each attention layer's open group of indexer keys, the
    //            n-gram ring and the n-gram layer's token context. The DeltaNet state holds the
    //            whole past, so a copy of it is the only way back to an earlier position.
    //   entries  what each position writes once: the keys and values of the attention layers,
    //            and the indexer's key of each group that the position finishes.
    // All buffers are shared memory, so the CPU copies them while no command buffer runs.

    // The rolling parts in their order, with their exact sizes.
    std::vector<std::span<std::byte>> rolling_parts() const {
        const auto& c = config;
        const std::size_t f = sizeof(float);
        const auto part = [](MTL::Buffer* b, std::size_t bytes) {
            return std::span(static_cast<std::byte*>(b->contents()), bytes);
        };
        std::vector<std::span<std::byte>> parts;
        for (int l = 0; l < c.num_layers; ++l) {
            const GpuLayer& g = layers[sz(l)];
            if (c.kind(l) == LayerKind::DeltaNet) {
                parts.push_back(part(g.conv_state, sz(c.linear_conv_kernel - 1) *
                                                       sz(c.linear_conv_channels()) * f));
                parts.push_back(part(g.state, sz(c.linear_value_heads) * sz(c.linear_key_dim) *
                                                  sz(c.linear_value_dim) * f));
            } else {
                parts.push_back(part(g.open, sz(c.compress_ratio) * sz(c.index_head_dim) * f));
            }
            if (g.has_ple) {
                parts.push_back(part(g.ple_state, sz((c.ple_conv_kernel - 1) * c.ngram_size) *
                                                      sz(c.stream_size()) * f));
            }
        }
        return parts;
    }

    std::size_t rolling_bytes() const {
        std::size_t bytes = ple_context.size() * sizeof(std::int32_t);
        for (const auto& part : rolling_parts()) {
            bytes += part.size();
        }
        return bytes;
    }

    std::vector<std::byte> save_rolling() const {
        std::vector<std::byte> copy;
        copy.reserve(rolling_bytes());
        for (const auto& part : rolling_parts()) {
            copy.insert(copy.end(), part.begin(), part.end());
        }
        const auto context = std::as_bytes(std::span(ple_context));
        copy.insert(copy.end(), context.begin(), context.end());
        return copy;
    }

    Status restore_rolling(std::span<const std::byte> bytes, std::int64_t at) {
        if (auto settled = settle(); !settled) {
            return settled;
        }
        if (bytes.size() != rolling_bytes() || at < 0 || at > options.max_context) {
            return fail(ErrorCode::InvalidArgument,
                        "restore_rolling: {} bytes for {}, position {} of {}", bytes.size(),
                        rolling_bytes(), at, options.max_context);
        }
        for (const auto& part : rolling_parts()) {
            std::copy_n(bytes.begin(), part.size(), part.begin());
            bytes = bytes.subspan(part.size());
        }
        std::memcpy(ple_context.data(), bytes.data(), bytes.size());
        position = at;
        return {};
    }

    // The entry rows of positions [from, to): per attention layer its key rows, its value rows
    // and the keys of groups [from / ratio, to / ratio), the groups that those positions finish.
    struct EntryRange {
        std::size_t kv_first = 0;
        std::size_t kv_size = 0;
        std::size_t group_first = 0;
        std::size_t group_size = 0;
    };
    EntryRange entry_range(std::int64_t from, std::int64_t to) const {
        const auto& c = config;
        const std::size_t row = sz(c.num_kv_heads * c.head_dim) * 2;
        const std::size_t ratio = sz(c.compress_ratio);
        const std::size_t key = sz(c.index_head_dim) * sizeof(float);
        const auto first = static_cast<std::size_t>(from);
        const auto last = static_cast<std::size_t>(to);
        return {.kv_first = first * row,
                .kv_size = (last - first) * row,
                .group_first = first / ratio * key,
                .group_size = (last / ratio - first / ratio) * key};
    }

    std::uint64_t entry_bytes(std::int64_t from, std::int64_t to) const {
        const EntryRange r = entry_range(from, to);
        std::uint64_t layers_with_entries = 0;
        for (int l = 0; l < config.num_layers; ++l) {
            layers_with_entries += config.kind(l) == LayerKind::DeltaNet ? 0 : 1;
        }
        return layers_with_entries * (2 * r.kv_size + r.group_size);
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
        if (unsettled) {
            return fail(ErrorCode::InvalidArgument,
                        "save_entries: the entries are not valid after a failed step");
        }
        if (auto ok = check_entries(from, to, dest.size(), "save_entries"); !ok) {
            return ok;
        }
        const EntryRange r = entry_range(from, to);
        const auto copy = [&](MTL::Buffer* b, std::size_t first, std::size_t size) {
            std::copy_n(static_cast<const std::byte*>(b->contents()) + first, size, dest.begin());
            dest = dest.subspan(size);
        };
        for (int l = 0; l < config.num_layers; ++l) {
            if (config.kind(l) == LayerKind::DeltaNet) {
                continue;
            }
            const GpuLayer& g = layers[sz(l)];
            copy(g.keys, r.kv_first, r.kv_size);
            copy(g.values, r.kv_first, r.kv_size);
            copy(g.group_keys, r.group_first, r.group_size);
        }
        return {};
    }

    Status restore_entries(std::int64_t from, std::int64_t to, std::span<const std::byte> in) {
        if (auto settled = settle(); !settled) {
            return settled;
        }
        if (auto ok = check_entries(from, to, in.size(), "restore_entries"); !ok) {
            return ok;
        }
        const EntryRange r = entry_range(from, to);
        const auto copy = [&](MTL::Buffer* b, std::size_t first, std::size_t size) {
            std::copy_n(in.begin(), size, static_cast<std::byte*>(b->contents()) + first);
            in = in.subspan(size);
        };
        for (int l = 0; l < config.num_layers; ++l) {
            if (config.kind(l) == LayerKind::DeltaNet) {
                continue;
            }
            const GpuLayer& g = layers[sz(l)];
            copy(g.keys, r.kv_first, r.kv_size);
            copy(g.values, r.kv_first, r.kv_size);
            copy(g.group_keys, r.group_first, r.group_size);
        }
        return {};
    }

    // A new sequence at position 0. It clears the rolling state and keeps the entries: a
    // server's parked conversation leaves its entries in these buffers and copies only the
    // chunks that a later read writes over (generate/prefix_state.hpp). No read uses an entry
    // past the position, so the old entries do not change what the new sequence computes.
    void reset() {
        // After a failed step, the next decode or prompt reports the error when this fails.
        (void)settle();
        for (const auto& part : rolling_parts()) {
            std::ranges::fill(part, std::byte{0});
        }
        ple_context.assign(sz(std::max(config.ngram_size - 1, 0)), config.eos_token_id);
        position = 0;
    }

    void clear_entries() {
        for (GpuLayer& g : layers) {
            for (MTL::Buffer* b : {g.keys, g.values, g.group_keys, g.scores, g.positions}) {
                if (b != nullptr) {
                    std::memset(b->contents(), 0, b->length());
                }
            }
        }
    }

    // After a failed decode step or prompt pass: lets the GPU finish all the work that the
    // step gave it, gives a held loan back to the cache, and clears the state, the entries too,
    // back to position 0. The failed step's error went to the caller, which starts again: a
    // server forgets its conversations in RAM (generate/prefix_state.hpp), and a chat stops
    // until a reset. When the GPU does not finish in time, the runner stays unsettled, and the
    // next call waits again.
    Status settle() {
        if (!unsettled) {
            return {};
        }
        gate_event->setSignaledValue(gate_value); // every gated command buffer may run
        const std::uint64_t last = queue->last_submitted_value();
        if (!queue->wait(last, kSettleTimeout)) {
            return fail(ErrorCode::Timeout,
                        "the GPU did not finish the work of a failed step in {} s ({} of {} "
                        "command buffers done); try again, or load the model again",
                        kSettleTimeout.count(), queue->completed_value(), last);
        }
        (void)queue->drain_timings_through(last);
        if (awake_queue) {
            (void)awake_queue->wait(awake_queue->last_submitted_value(), kSettleTimeout);
            (void)awake_queue->drain_timings();
        }
        if (held_loan) {
            store->take_back(*held_loan);
            held_loan.reset();
        }
        decode_allowed.clear();
        pass_allowed.clear();
        unsettled = false;
        clear_entries();
        reset();
        return {};
    }
};

const char* part_name(DecodePart part) {
    switch (part) {
    case DecodePart::Experts:
        return "experts";
    case DecodePart::Ngram:
        return "n-gram";
    case DecodePart::Mix:
        return "stream mix";
    case DecodePart::DeltaNet:
        return "deltanet";
    case DecodePart::Attention:
        return "attention";
    case DecodePart::Inject:
        return "inject";
    case DecodePart::Router:
        return "router";
    case DecodePart::Head:
        return "head";
    case DecodePart::Count:
        break;
    }
    return "?";
}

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
    // The sizes that the kernels hold in registers and threadgroup memory (qwen4_params.h).
    const auto& c = *config;
    if (c.linear_key_dim > MACINFER_QWEN4_MAX_KEY_DIM ||
        c.linear_value_dim > MACINFER_QWEN4_MAX_KEY_DIM ||
        c.linear_key_dim % MACINFER_QWEN4_DELTANET_PARTS != 0 ||
        c.head_dim > MACINFER_QWEN4_MAX_HEAD_DIM || c.head_dim % 32 != 0 ||
        c.experts_per_token > MACINFER_QWEN4_MAX_TOP_K ||
        c.num_experts > MACINFER_QWEN4_ROUTER_THREADS || c.hc_count <= 0 || 32 % c.hc_count != 0 ||
        c.hc_lowrank % 4 != 0) {
        return fail(ErrorCode::Unsupported,
                    "the Qwen 4 kernels cannot run this config: DeltaNet heads of {} keys and {} "
                    "values, attention heads of {}, {} of {} experts, {} streams of rank {}",
                    c.linear_key_dim, c.linear_value_dim, c.head_dim, c.experts_per_token,
                    c.num_experts, c.hc_count, c.hc_lowrank);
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

Result<std::span<const float>> GpuRunner::prompt(std::span<const std::int32_t> tokens) {
    return impl_->prompt(tokens);
}

PromptProfile GpuRunner::prompt_profile() const {
    return impl_->prompt_profile;
}

bool GpuRunner::has_guess_predictor() const {
    return impl_->guess_predictor_loaded;
}

void GpuRunner::reset() {
    impl_->reset();
}

void GpuRunner::fail_a_wait_after(int waits) {
    impl_->fail_after = waits;
}

std::int64_t GpuRunner::position() const {
    return impl_->position;
}

std::int64_t GpuRunner::max_context() const {
    return impl_->options.max_context;
}

const Qwen4Config& GpuRunner::config() const {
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

std::size_t GpuRunner::lent_slots() const {
    return impl_->store->lent_count();
}

DecodeProfile GpuRunner::profile() const {
    DecodeProfile p = impl_->profile;
    const metal::QueueStats now = impl_->queue->stats();
    p.gpu_busy_seconds = now.gpu_busy_s - impl_->profile_start.gpu_busy_s;
    p.gpu_idle_seconds = now.gpu_idle_s - impl_->profile_start.gpu_idle_s;
    return p;
}

void GpuRunner::reset_profile() {
    impl_->profile = {};
    impl_->profile_start = impl_->queue->stats();
}

} // namespace macinfer::qwen4
