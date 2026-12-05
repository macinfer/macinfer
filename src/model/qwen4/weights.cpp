// Reads the weights of Qwen 4 (model/qwen4/weights.hpp; design doc: Models and weight formats).
#include "model/qwen4/weights.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <string>
#include <vector>

namespace macinfer::qwen4 {
namespace {

constexpr std::int64_t kFp8Block = 128;

std::int64_t blocks(std::int64_t size) {
    return (size + kFp8Block - 1) / kFp8Block;
}

class TensorLoader : public TensorReader {
public:
    using TensorReader::TensorReader;

    Bf16Matrix bf16(const std::string& name, std::int64_t rows, std::int64_t cols) {
        return {.bytes = bytes(name, DType::BF16, {rows, cols}),
                .rows = static_cast<std::size_t>(rows),
                .cols = static_cast<std::size_t>(cols)};
    }

    // An FP8 matrix and its weight_scale_inv grid, one scale per 128 x 128 block.
    Fp8Matrix fp8(const std::string& name, std::int64_t rows, std::int64_t cols) {
        return {.codes = bytes(name + ".weight", DType::F8_E4M3, {rows, cols}),
                .scales = floats(name + ".weight_scale_inv", {blocks(rows), blocks(cols)}),
                .rows = static_cast<std::size_t>(rows),
                .cols = static_cast<std::size_t>(cols),
                .scale_rows = static_cast<std::size_t>(blocks(rows)),
                .scale_cols = static_cast<std::size_t>(blocks(cols))};
    }

    GatedResidualWeights residual(const std::string& name, const Qwen4Config& config, bool inject) {
        const std::int64_t streams = config.stream_size();
        GatedResidualWeights w{
            .norm = floats(name + ".hc_norm.weight", {streams}),
            .down = bf16(name + ".input_mix_weight_down.weight", config.hc_lowrank, streams),
            .up = bf16(name + ".input_mix_weight_up.weight", streams, config.hc_lowrank),
            .inject = {},
        };
        if (inject) {
            w.inject = bf16(name + ".block_inject_weight.weight", config.hc_count, streams);
        }
        return w;
    }
};

DeltaNetWeights load_deltanet(TensorLoader& t, const std::string& p, const Qwen4Config& c) {
    const std::int64_t hidden = c.hidden_size;
    const std::int64_t channels = c.linear_conv_channels();
    const std::int64_t value_size = c.linear_value_size();
    return {
        .in_qkv = t.bf16(p + "in_proj_qkv.weight", channels, hidden),
        .in_z = t.bf16(p + "in_proj_z.weight", value_size, hidden),
        .in_b = t.bf16(p + "in_proj_b.weight", c.linear_value_heads, hidden),
        .in_a = t.bf16(p + "in_proj_a.weight", c.linear_value_heads, hidden),
        .out = t.bf16(p + "out_proj.weight", hidden, value_size),
        .conv = t.floats(p + "conv1d.weight", {channels, 1, c.linear_conv_kernel}),
        .a_log = t.floats(p + "A_log", {c.linear_value_heads}),
        .dt_bias = t.floats(p + "dt_bias", {c.linear_value_heads}),
        .norm = t.floats(p + "norm.weight", {c.linear_value_dim}),
    };
}

AttentionWeights load_attention(TensorLoader& t, const std::string& p, const Qwen4Config& c) {
    const std::int64_t hidden = c.hidden_size;
    const std::int64_t q_size = std::int64_t{c.num_heads} * c.head_dim;
    const std::int64_t kv_size = std::int64_t{c.num_kv_heads} * c.head_dim;
    return {
        .q = t.bf16(p + "q_proj.weight", 2 * q_size, hidden),
        .k = t.bf16(p + "k_proj.weight", kv_size, hidden),
        .v = t.bf16(p + "v_proj.weight", kv_size, hidden),
        .o = t.bf16(p + "o_proj.weight", hidden, q_size),
        .q_norm = t.floats(p + "q_norm.weight", {c.head_dim}),
        .k_norm = t.floats(p + "k_norm.weight", {c.head_dim}),
        .index_qk = t.bf16(p + "indexer.index_qk_proj.weight",
                           std::int64_t{c.index_heads + 1} * c.index_head_dim, hidden),
        .index_q_norm = t.floats(p + "indexer.q_layernorm.weight", {c.index_head_dim}),
        .index_k_norm = t.floats(p + "indexer.k_layernorm.weight", {c.index_head_dim}),
    };
}

// The shape and dtype of each part of kExpertParts.
struct StoredPart {
    DType dtype;
    std::vector<std::int64_t> shape;
};

std::array<StoredPart, 6> stored_parts(const Qwen4Config& c) {
    const std::int64_t hidden = c.hidden_size;
    const std::int64_t inter = c.moe_intermediate_size;
    return {{{DType::F8_E4M3, {inter, hidden}},
             {DType::F32, {blocks(inter), blocks(hidden)}},
             {DType::F8_E4M3, {inter, hidden}},
             {DType::F32, {blocks(inter), blocks(hidden)}},
             {DType::F8_E4M3, {hidden, inter}},
             {DType::F32, {blocks(hidden), blocks(inter)}}}};
}

Fp8Matrix repacked_matrix(const RepackedExperts& experts, int layer, int expert, std::size_t part,
                          std::int64_t rows, std::int64_t cols) {
    const auto scales = experts.part(layer, expert, part + 1);
    return {
        .codes = experts.part(layer, expert, part),
        // Parts start on 4 KiB boundaries of a mapped file, so the floats are aligned.
        .scales = {reinterpret_cast<const float*>(scales.data()), scales.size() / sizeof(float)},
        .rows = static_cast<std::size_t>(rows),
        .cols = static_cast<std::size_t>(cols),
        .scale_rows = static_cast<std::size_t>(blocks(rows)),
        .scale_cols = static_cast<std::size_t>(blocks(cols))};
}

MoeWeights load_moe(TensorLoader& t, const std::string& p, const Qwen4Config& c, int layer,
                    const RepackedExperts* repacked) {
    const std::int64_t hidden = c.hidden_size;
    const std::int64_t inter = c.moe_intermediate_size;
    const std::int64_t shared = c.shared_intermediate_size;
    MoeWeights w{
        .router = t.bf16(p + "gate.weight", c.num_experts, hidden),
        .experts = {},
        .shared_gate = t.bf16(p + "shared_expert.gate_proj.weight", shared, hidden),
        .shared_up = t.bf16(p + "shared_expert.up_proj.weight", shared, hidden),
        .shared_down = t.bf16(p + "shared_expert.down_proj.weight", hidden, shared),
        .shared_expert_gate = t.bf16(p + "shared_expert_gate.weight", 1, hidden),
    };
    for (int e = 0; e < c.num_experts; ++e) {
        if (repacked != nullptr) {
            w.experts.push_back({.gate = repacked_matrix(*repacked, layer, e, 0, inter, hidden),
                                 .up = repacked_matrix(*repacked, layer, e, 2, inter, hidden),
                                 .down = repacked_matrix(*repacked, layer, e, 4, hidden, inter)});
            continue;
        }
        const std::string expert = std::format("{}experts.{}.", p, e);
        w.experts.push_back({.gate = t.fp8(expert + "gate_proj", inter, hidden),
                             .up = t.fp8(expert + "up_proj", inter, hidden),
                             .down = t.fp8(expert + "down_proj", hidden, inter)});
    }
    return w;
}

Result<PleWeights> load_ple(TensorLoader& t, const TensorLookup& lookup, const std::string& p,
                            const Qwen4Config& c) {
    const std::int64_t streams = c.stream_size();
    const std::int64_t dim = c.ple_embed_dim;
    const std::int64_t head_dim = c.ngram_head_dim();
    PleWeights w{
        .table = {},
        .multipliers = t.ints(p + "ple_embedding.layer_multipliers", {c.ngram_size}),
        .offsets = t.ints(p + "ple_embedding.ngram_heads_offsets", {c.ngram_heads()}),
        .vocab_sizes = t.ints(p + "ple_embedding.ngram_heads_vocab_sizes", {c.ngram_heads()}),
        .key = t.bf16(p + "key_proj.weight", streams, dim),
        .value = t.bf16(p + "value_proj.weight", c.hidden_size, dim),
        .norm_key = t.floats(p + "norm_key.weight", {streams}),
        .norm_query = t.floats(p + "norm_query.weight", {streams}),
        .norm_conv = t.floats(p + "norm_conv.weight", {streams}),
        .conv = t.floats(p + "conv1d.weight", {streams, 1, c.ple_conv_kernel}),
    };
    // The table comes in shards of equal size. The first shard gives the size.
    const std::string table = p + "ple_embedding.ngram_embedding.";
    const auto first = lookup(std::string(kTextPrefix) + table + "shard_0.weight");
    if (!first || first->tensor->shape.size() != 2 || first->tensor->shape[1] != head_dim) {
        return fail(ErrorCode::Format, "{}shard_0.weight is missing or has the wrong shape", table);
    }
    const std::int64_t shard_rows = first->tensor->shape[0];
    for (int k = 0; lookup(std::format("{}{}shard_{}.weight", kTextPrefix, table, k)); ++k) {
        w.table.shards.push_back(t.bytes(std::format("{}shard_{}.weight", table, k), DType::F8_E4M3,
                                         {shard_rows, head_dim}));
    }
    w.table.rows_per_shard = static_cast<std::size_t>(shard_rows);
    w.table.head_dim = static_cast<std::size_t>(head_dim);
    const auto scale = t.floats(table + "weight_scale", {1});
    if (!scale.empty()) {
        w.table.scale = scale[0];
    }
    // Every row that a hash can give must be in the table.
    const auto last = static_cast<std::size_t>(c.ngram_heads() - 1);
    if (!w.offsets.empty() && !w.vocab_sizes.empty() &&
        static_cast<std::size_t>(w.offsets[last] + w.vocab_sizes[last]) > w.table.rows()) {
        return fail(ErrorCode::Format, "the n-gram table has fewer rows than its heads");
    }
    return w;
}

} // namespace

experts::RepackSpec repack_spec(const Qwen4Config& config) {
    experts::RepackSpec spec;
    spec.num_layers = config.num_layers;
    spec.num_experts = config.num_experts;
    spec.part_names.assign(kExpertParts.begin(), kExpertParts.end());
    spec.expert_tensor_name = [](int layer, int expert, std::string_view part) {
        return std::format("{}layers.{}.mlp.experts.{}.{}", kTextPrefix, layer, expert, part);
    };
    // The n-gram table goes into ngram.safetensors (write_ngram_table), not into the
    // resident fixed.safetensors.
    spec.leave_out = [](std::string_view name) {
        return name.starts_with(kVisionPrefix) || name.starts_with(kMtpPrefix) ||
               is_ngram_table(name);
    };
    return spec;
}

bool is_ngram_table(std::string_view name) {
    return name.starts_with(kTextPrefix) &&
           name.find(".ple.ple_embedding.ngram_embedding.") != std::string_view::npos;
}

Status write_ngram_table(const Checkpoint& checkpoint, const std::filesystem::path& out_dir) {
    std::error_code error;
    std::filesystem::create_directories(out_dir, error);
    if (error) {
        return fail(ErrorCode::Io, "cannot create {}: {}", out_dir.string(), error.message());
    }
    std::vector<TensorSource> table;
    for (const auto& entry : checkpoint.entries()) {
        if (is_ngram_table(entry.tensor->name)) {
            table.push_back(tensor_from_file(entry.tensor->name, *entry.file, *entry.tensor));
        }
    }
    if (table.empty()) {
        return fail(ErrorCode::Format, "the checkpoint has no n-gram table");
    }
    return write_safetensors(out_dir / kNgramFile, table, {{"producer", "macinfer-repack"}});
}

Status verify_ngram_table(const Checkpoint& checkpoint, const std::filesystem::path& out_dir) {
    auto file = SafetensorsFile::open(out_dir / kNgramFile);
    if (!file) {
        return forward_error(file);
    }
    constexpr std::size_t kChunk = std::size_t{8} << 20;
    std::vector<std::byte> a(kChunk);
    std::vector<std::byte> b(kChunk);
    std::size_t expected = 0;
    for (const auto& entry : checkpoint.entries()) {
        if (!is_ngram_table(entry.tensor->name)) {
            continue;
        }
        expected += 1;
        const TensorInfo* copy = file->find(entry.tensor->name);
        if (copy == nullptr || copy->size != entry.tensor->size ||
            copy->dtype != entry.tensor->dtype || copy->shape != entry.tensor->shape) {
            return fail(ErrorCode::Format, "{}: {} is missing or has another shape", kNgramFile,
                        entry.tensor->name);
        }
        for (std::uint64_t done = 0; done < copy->size;) {
            const auto n =
                static_cast<std::size_t>(std::min<std::uint64_t>(kChunk, copy->size - done));
            const std::span<std::byte> sa(a.data(), n);
            const std::span<std::byte> sb(b.data(), n);
            if (auto read = entry.file->read(*entry.tensor, done, sa); !read) {
                return forward_error(read);
            }
            if (auto read = file->read(*copy, done, sb); !read) {
                return forward_error(read);
            }
            if (!std::equal(sa.begin(), sa.end(), sb.begin())) {
                return fail(ErrorCode::Format, "{}: {} differs near byte {}", kNgramFile,
                            entry.tensor->name, done);
            }
            done += n;
        }
    }
    if (file->tensors().size() != expected) {
        return fail(ErrorCode::Format, "{} has {} tensors, expected {}", kNgramFile,
                    file->tensors().size(), expected);
    }
    return {};
}

TensorLookup repack_lookup(const SafetensorsFile& fixed, const SafetensorsFile& ngram) {
    return
        [fixed_lookup = lookup_in(fixed), ngram_lookup = lookup_in(ngram)](std::string_view name) {
            auto found = fixed_lookup(name);
            return found ? found : ngram_lookup(name);
        };
}

Result<RepackedExperts> RepackedExperts::open(const std::filesystem::path& dir,
                                              const Qwen4Config& config) {
    auto index = experts::read_expert_index(dir / "experts.json");
    if (!index) {
        return forward_error(index);
    }
    if (index->layers.size() != static_cast<std::size_t>(config.num_layers)) {
        return fail(ErrorCode::Format, "{}: {} layers, the config has {}", dir.string(),
                    index->layers.size(), config.num_layers);
    }
    RepackedExperts repacked;
    const auto expected = stored_parts(config);
    for (std::size_t i = 0; i < index->layers.size(); ++i) {
        const experts::ExpertLayer& layer = index->layers[i];
        // part() finds a layer by its place in the list.
        if (layer.layer != static_cast<int>(i)) {
            return fail(ErrorCode::Format, "{}: entry {} of experts.json is layer {}", dir.string(),
                        i, layer.layer);
        }
        if (layer.num_experts != config.num_experts) {
            return fail(ErrorCode::Format, "{}: layer {} has {} experts, the config has {}",
                        dir.string(), layer.layer, layer.num_experts, config.num_experts);
        }
        for (std::size_t p = 0; p < kExpertParts.size(); ++p) {
            const experts::ExpertPart* part = layer.find_part(kExpertParts[p]);
            // Every layer has the same parts, so one layout serves them all.
            if (part == nullptr || part->dtype != expected[p].dtype ||
                part->shape != expected[p].shape ||
                (layer.layer > 0 &&
                 (part->offset != repacked.offsets_[p] || part->size != repacked.sizes_[p]))) {
                return fail(ErrorCode::Format, "{}: layer {} has no part {} of the expected shape",
                            dir.string(), layer.layer, kExpertParts[p]);
            }
            repacked.offsets_[p] = part->offset;
            repacked.sizes_[p] = part->size;
        }
    }
    auto data = MappedFile::map(dir / index->data_file);
    if (!data) {
        return forward_error(data);
    }
    if (data->bytes().size() != index->total_bytes()) {
        return fail(ErrorCode::Format, "{} has {} bytes, experts.json says {}",
                    data->path().string(), data->bytes().size(), index->total_bytes());
    }
    repacked.data_ = std::move(*data);
    repacked.index_ = std::move(*index);
    return repacked;
}

std::span<const std::uint8_t> RepackedExperts::part(int layer, int expert, std::size_t part) const {
    const auto record =
        index_.layers[static_cast<std::size_t>(layer)].offsets[static_cast<std::size_t>(expert)];
    const auto bytes = data_.bytes().subspan(record + offsets_[part], sizes_[part]);
    return {reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()};
}

Result<LayerWeightStore> LayerWeightStore::load(const TensorLookup& lookup,
                                                const Qwen4Config& config, int layer,
                                                FileMaps* maps, const RepackedExperts* experts) {
    if (layer < 0 || layer >= config.num_layers) {
        return fail(ErrorCode::InvalidArgument, "layer {} of {}", layer, config.num_layers);
    }
    if (!config.fp8) {
        return fail(ErrorCode::Unsupported, "the engine reads the FP8 release of Qwen 4");
    }
    LayerWeightStore store;
    TensorLoader t(lookup, store.buffers_, std::string(kTextPrefix), maps);
    const std::string p = std::format("layers.{}.", layer);
    LayerWeights& w = store.weights_;
    w.attn_residual = t.residual(p + "attn_hyper_connection", config, true);
    w.mlp_residual = t.residual(p + "mlp_hyper_connection", config, true);
    if (config.kind(layer) == LayerKind::DeltaNet) {
        w.deltanet = load_deltanet(t, p + "linear_attn.", config);
    } else {
        w.attention = load_attention(t, p + "self_attn.", config);
    }
    w.moe = load_moe(t, p + "mlp.", config, layer, experts);
    if (layer == config.ple_layer) {
        auto ple = load_ple(t, lookup, p + "ple.", config);
        if (!ple) {
            return forward_error(ple);
        }
        w.ple = std::move(*ple);
    }
    if (t.error()) {
        return std::unexpected(*t.error());
    }
    return store;
}

Result<ModelWeightStore> ModelWeightStore::load(const TensorLookup& lookup,
                                                const Qwen4Config& config, FileMaps* maps) {
    ModelWeightStore store;
    TensorLoader t(lookup, store.buffers_, std::string(kTextPrefix), maps);
    store.weights_.embed = t.bf16("embed_tokens.weight", config.vocab_size, config.hidden_size);
    store.weights_.final_mix = t.residual("hyper_connection_mixer", config, false);
    TensorLoader head(lookup, store.buffers_, "", maps);
    store.weights_.head = head.bf16("lm_head.weight", config.vocab_size, config.hidden_size);
    for (const auto* loader : {&t, &head}) {
        if (loader->error()) {
            return std::unexpected(*loader->error());
        }
    }
    return store;
}

} // namespace macinfer::qwen4
