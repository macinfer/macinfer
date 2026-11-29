#include "model/deepseek_v4/weights.hpp"

#include <cstring>
#include <format>
#include <string>

#include "core/quant.hpp"

namespace macinfer::deepseek_v4 {

namespace {

// The generic TensorReader with the matrix formats of DeepSeek-V4.
class TensorLoader : public TensorReader {
public:
    using TensorReader::TensorReader;

    // "<base>.weight" in E4M3 and "<base>.scale" with one E8M0 value per 128 x 128 tile.
    Fp8Matrix fp8(const std::string& base, std::int64_t rows, std::int64_t cols) {
        const std::int64_t tile = kFp8Block;
        return {.codes = bytes(base + ".weight", DType::F8_E4M3, {rows, cols}),
                .scales = bytes(base + ".scale", DType::F8_E8M0,
                                {(rows + tile - 1) / tile, (cols + tile - 1) / tile}),
                .rows = static_cast<std::size_t>(rows),
                .cols = static_cast<std::size_t>(cols)};
    }

    // "<base>.weight" with two E2M1 codes per byte, stored as I8, and "<base>.scale" with
    // one E8M0 value per 32 values of a row.
    Fp4Matrix fp4(const std::string& base, std::int64_t rows, std::int64_t cols) {
        return {.codes = bytes(base + ".weight", DType::I8, {rows, cols / 2}),
                .scales = bytes(base + ".scale", DType::F8_E8M0, {rows, cols / 32}),
                .rows = static_cast<std::size_t>(rows),
                .cols = static_cast<std::size_t>(cols)};
    }

    // A BF16 matrix in its stored bytes.
    Bf16Matrix bf16(const std::string& name, std::int64_t rows, std::int64_t cols) {
        return {.bytes = bytes(name, DType::BF16, {rows, cols}),
                .rows = static_cast<std::size_t>(rows),
                .cols = static_cast<std::size_t>(cols)};
    }
};

// The parts of a V4 expert record, in record order.
constexpr std::array<std::string_view, 6> kExpertParts{"w1.weight", "w1.scale",  "w3.weight",
                                                       "w3.scale",  "w2.weight", "w2.scale"};

} // namespace

experts::RepackSpec repack_spec(const DeepseekV4Config& config) {
    experts::RepackSpec spec;
    spec.num_layers = config.num_layers;
    spec.num_experts = config.num_experts;
    spec.part_names.assign(kExpertParts.begin(), kExpertParts.end());
    spec.expert_tensor_name = [](int layer, int expert, std::string_view part) {
        return std::format("layers.{}.ffn.experts.{}.{}", layer, expert, part);
    };
    spec.leave_out = [](std::string_view name) { return name.starts_with("mtp."); };
    return spec;
}

Result<RepackedExperts> RepackedExperts::open(const std::filesystem::path& dir,
                                              const DeepseekV4Config& config) {
    auto index = experts::read_expert_index(dir / "experts.json");
    if (!index) {
        return forward_error(index);
    }
    RepackedExperts repacked;
    repacked.inter_ = static_cast<std::size_t>(config.moe_intermediate_size);
    repacked.hidden_ = static_cast<std::size_t>(config.hidden_size);
    if (index->layers.size() != static_cast<std::size_t>(config.num_layers)) {
        return fail(ErrorCode::Format, "{}: {} layers, the config has {}", dir.string(),
                    index->layers.size(), config.num_layers);
    }
    const std::int64_t inter = config.moe_intermediate_size;
    const std::int64_t hidden = config.hidden_size;
    // The stored shapes: codes [rows][cols / 2] as I8, scales [rows][cols / 32] as E8M0.
    const std::array<std::pair<DType, std::vector<std::int64_t>>, 6> expected{{
        {DType::I8, {inter, hidden / 2}},
        {DType::F8_E8M0, {inter, hidden / 32}},
        {DType::I8, {inter, hidden / 2}},
        {DType::F8_E8M0, {inter, hidden / 32}},
        {DType::I8, {hidden, inter / 2}},
        {DType::F8_E8M0, {hidden, inter / 32}},
    }};
    for (const experts::ExpertLayer& layer : index->layers) {
        if (layer.num_experts != config.num_experts) {
            return fail(ErrorCode::Format, "{}: layer {} has {} experts, the config has {}",
                        dir.string(), layer.layer, layer.num_experts, config.num_experts);
        }
        std::array<std::uint64_t, 6> offsets{};
        for (std::size_t p = 0; p < kExpertParts.size(); ++p) {
            const experts::ExpertPart* part = layer.find_part(kExpertParts[p]);
            if (part == nullptr || part->dtype != expected[p].first ||
                part->shape != expected[p].second) {
                return fail(ErrorCode::Format, "{}: layer {} has no part {} of the V4 shape",
                            dir.string(), layer.layer, kExpertParts[p]);
            }
            offsets[p] = part->offset;
        }
        repacked.part_offsets_.push_back(offsets);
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

RoutedExpertWeights RepackedExperts::expert(int layer, int expert) const {
    const auto l = static_cast<std::size_t>(layer);
    const experts::ExpertLayer& info = index_.layers[l];
    const auto record =
        data_.bytes().subspan(info.offsets[static_cast<std::size_t>(expert)], info.record_size);
    const auto& offsets = part_offsets_[l];
    const auto bytes = [&](std::size_t part, std::size_t size) {
        const auto span = record.subspan(offsets[part], size);
        return std::span(reinterpret_cast<const std::uint8_t*>(span.data()), span.size());
    };
    const auto matrix = [&](std::size_t part, std::size_t rows, std::size_t cols) {
        return Fp4Matrix{.codes = bytes(part, rows * cols / 2),
                         .scales = bytes(part + 1, rows * cols / 32),
                         .rows = rows,
                         .cols = cols};
    };
    return {.w1 = matrix(0, inter_, hidden_),
            .w2 = matrix(4, hidden_, inter_),
            .w3 = matrix(2, inter_, hidden_)};
}

std::uint64_t RepackedExperts::record_size(int layer) const {
    return index_.layers[static_cast<std::size_t>(layer)].record_size;
}

Result<LayerWeightStore> LayerWeightStore::load(const TensorLookup& lookup,
                                                const DeepseekV4Config& config, int layer,
                                                FileMaps* maps, const RepackedExperts* experts) {
    if (layer < 0 || layer >= config.num_layers) {
        return fail(ErrorCode::InvalidArgument, "layer {} is not in [0, {})", layer,
                    config.num_layers);
    }
    return load_tensors(lookup, config, layer, std::format("layers.{}.", layer), maps, experts);
}

Result<LayerWeightStore> LayerWeightStore::load_dspark_stage(const TensorLookup& lookup,
                                                             const DeepseekV4Config& config,
                                                             int stage, FileMaps* maps) {
    if (stage < 0 || stage >= config.dspark.stages) {
        return fail(ErrorCode::InvalidArgument, "DSpark stage {} is not in [0, {})", stage,
                    config.dspark.stages);
    }
    return load_tensors(lookup, config, config.num_layers + stage, std::format("mtp.{}.", stage),
                        maps, nullptr);
}

Result<LayerWeightStore> LayerWeightStore::load_tensors(const TensorLookup& lookup,
                                                        const DeepseekV4Config& config, int layer,
                                                        const std::string& prefix, FileMaps* maps,
                                                        const RepackedExperts* experts) {
    LayerWeightStore store;
    TensorLoader load(lookup, store.buffers_, prefix, maps);
    const std::int64_t hidden = config.hidden_size;
    const std::int64_t heads = config.num_heads;
    const std::int64_t head_dim = config.head_dim;
    const std::int64_t q_rank = config.q_lora_rank;
    const std::int64_t groups = config.o_groups;
    const std::int64_t o_rank = config.o_lora_rank;
    const std::int64_t mix = (2 + config.hc_mult) * config.hc_mult;
    const int num_experts = config.num_experts;
    const std::int64_t inter = config.moe_intermediate_size;
    LayerWeights& w = store.weights_;

    for (auto [weights, name] : {std::pair{&w.hc_attn, "attn"}, std::pair{&w.hc_ffn, "ffn"}}) {
        const std::string base = std::string("hc_") + name;
        weights->fn = load.floats(base + "_fn", {mix, config.hc_mult * hidden});
        weights->base = load.floats(base + "_base", {mix});
        weights->scale = load.floats(base + "_scale", {3});
    }
    w.attn_norm = load.floats("attn_norm.weight", {hidden});
    w.ffn_norm = load.floats("ffn_norm.weight", {hidden});

    AttentionWeights& a = w.attention;
    a.wq_a = load.fp8("attn.wq_a", q_rank, hidden);
    a.q_norm = load.floats("attn.q_norm.weight", {q_rank});
    a.wq_b = load.fp8("attn.wq_b", heads * head_dim, q_rank);
    a.wkv = load.fp8("attn.wkv", head_dim, hidden);
    a.kv_norm = load.floats("attn.kv_norm.weight", {head_dim});
    a.attn_sink = load.floats("attn.attn_sink", {heads});
    // convert.py decodes wo_a to BF16 for the reference. The values are the same.
    a.wo_a = load.fp8("attn.wo_a", groups * o_rank, heads * head_dim / groups);
    a.wo_b = load.fp8("attn.wo_b", hidden, groups * o_rank);

    const AttentionKind kind = config.attention(layer);
    const auto load_compressor = [&](const std::string& base, std::int64_t ratio,
                                     std::int64_t dim) {
        const std::int64_t width = (ratio == 4 ? 2 : 1) * dim;
        return CompressorWeights{.wkv = load.floats(base + ".wkv.weight", {width, hidden}),
                                 .wgate = load.floats(base + ".wgate.weight", {width, hidden}),
                                 .ape = load.floats(base + ".ape", {ratio, width}),
                                 .norm = load.floats(base + ".norm.weight", {dim})};
    };
    if (kind != AttentionKind::Window) {
        const std::int64_t ratio = config.compress_ratios[static_cast<std::size_t>(layer)];
        a.compressor = load_compressor("attn.compressor", ratio, head_dim);
    }
    if (kind == AttentionKind::Csa) {
        const std::int64_t index_heads = config.index_heads;
        const std::int64_t index_dim = config.index_head_dim;
        a.indexer.wq_b = load.fp8("attn.indexer.wq_b", index_heads * index_dim, q_rank);
        a.indexer.weights_proj =
            load.floats("attn.indexer.weights_proj.weight", {index_heads, hidden});
        a.indexer.compressor = load_compressor("attn.indexer.compressor", 4, index_dim);
    }

    MoeWeights& m = w.moe;
    m.gate = load.floats("ffn.gate.weight", {num_experts, hidden});
    if (config.hash_routed(layer)) {
        m.tid2eid = load.ints("ffn.gate.tid2eid", {config.vocab_size, config.experts_per_token});
    } else {
        m.gate_bias = load.floats("ffn.gate.bias", {num_experts});
    }
    store.experts_.reserve(static_cast<std::size_t>(num_experts));
    for (int e = 0; e < num_experts; ++e) {
        if (experts != nullptr) {
            store.experts_.push_back(experts->expert(layer, e));
            continue;
        }
        const std::string base = std::format("ffn.experts.{}.", e);
        store.experts_.push_back({.w1 = load.fp4(base + "w1", inter, hidden),
                                  .w2 = load.fp4(base + "w2", hidden, inter),
                                  .w3 = load.fp4(base + "w3", inter, hidden)});
    }
    m.experts = store.experts_;
    m.shared = {.w1 = load.fp8("ffn.shared_experts.w1", inter, hidden),
                .w2 = load.fp8("ffn.shared_experts.w2", hidden, inter),
                .w3 = load.fp8("ffn.shared_experts.w3", inter, hidden)};

    if (load.error()) {
        return std::unexpected(*load.error());
    }
    return store;
}

Result<HeadWeightStore> HeadWeightStore::load(const TensorLookup& lookup,
                                              const DeepseekV4Config& config, FileMaps* maps) {
    HeadWeightStore store;
    TensorLoader load(lookup, store.buffers_, "", maps);
    const std::int64_t hidden = config.hidden_size;
    const std::int64_t hc = config.hc_mult;
    HeadWeights& w = store.weights_;
    w.hc_head = {.fn = load.floats("hc_head_fn", {hc, hc * hidden}),
                 .base = load.floats("hc_head_base", {hc}),
                 .scale = load.floats("hc_head_scale", {1})};
    w.norm = load.floats("norm.weight", {hidden});
    w.head = load.bf16("head.weight", config.vocab_size, hidden);
    if (load.error()) {
        return std::unexpected(*load.error());
    }
    return store;
}

Result<DsparkWeightStore> DsparkWeightStore::load(const TensorLookup& lookup,
                                                  const DeepseekV4Config& config, FileMaps* maps) {
    const DsparkConfig& d = config.dspark;
    if (d.stages <= 0) {
        return fail(ErrorCode::InvalidArgument, "the config has no DSpark stages");
    }
    DsparkWeightStore store;
    for (int stage = 0; stage < d.stages; ++stage) {
        auto loaded = LayerWeightStore::load_dspark_stage(lookup, config, stage, maps);
        if (!loaded) {
            return forward_error(loaded);
        }
        store.stages_.push_back(std::move(*loaded));
        store.weights_.stages.push_back(store.stages_.back().weights());
    }

    const std::int64_t hidden = config.hidden_size;
    const std::int64_t hc = config.hc_mult;
    const std::int64_t targets = static_cast<std::int64_t>(d.target_layers.size());
    const std::int64_t rank = d.markov_rank;
    DsparkWeights& w = store.weights_;
    TensorLoader first(lookup, store.buffers_, "mtp.0.", maps);
    w.main_proj = first.fp8("main_proj", hidden, targets * hidden);
    w.main_norm = first.floats("main_norm.weight", {hidden});
    TensorLoader last(lookup, store.buffers_, std::format("mtp.{}.", d.stages - 1), maps);
    w.hc_head = {.fn = last.floats("hc_head_fn", {hc, hc * hidden}),
                 .base = last.floats("hc_head_base", {hc}),
                 .scale = last.floats("hc_head_scale", {1})};
    w.norm = last.floats("norm.weight", {hidden});
    w.markov_embed = last.bf16("markov_head.markov_w1.weight", config.vocab_size, rank);
    w.markov_head = last.bf16("markov_head.markov_w2.weight", config.vocab_size, rank);
    w.confidence = last.floats("confidence_head.proj.weight", {1, hidden + rank});
    TensorLoader shared(lookup, store.buffers_, "", maps);
    w.head = shared.bf16("head.weight", config.vocab_size, hidden);
    for (const TensorLoader* loader : {&first, &last, &shared}) {
        if (loader->error()) {
            return std::unexpected(*loader->error());
        }
    }
    return store;
}

std::uint64_t DsparkWeightStore::size_bytes() const {
    std::uint64_t total = buffers_.size_bytes();
    for (const LayerWeightStore& stage : stages_) {
        total += stage.size_bytes();
    }
    return total;
}

Result<std::vector<float>> embed_tokens(const TensorLookup& lookup, const DeepseekV4Config& config,
                                        std::span<const std::int32_t> token_ids) {
    const auto entry = lookup("embed.weight");
    const std::vector<std::int64_t> shape{config.vocab_size, config.hidden_size};
    if (!entry || entry->tensor->dtype != DType::BF16 || entry->tensor->shape != shape) {
        return fail(ErrorCode::Format, "the checkpoint has no BF16 embed.weight of shape [{}, {}]",
                    config.vocab_size, config.hidden_size);
    }
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    std::vector<float> out(token_ids.size() * hidden);
    std::vector<std::uint16_t> row(hidden);
    for (std::size_t t = 0; t < token_ids.size(); ++t) {
        const std::int32_t id = token_ids[t];
        if (id < 0 || id >= config.vocab_size) {
            return fail(ErrorCode::InvalidArgument, "token {} is not in [0, {})", id,
                        config.vocab_size);
        }
        const std::uint64_t offset = static_cast<std::uint64_t>(id) * hidden * 2;
        if (auto status =
                entry->file->read(*entry->tensor, offset, std::as_writable_bytes(std::span(row)));
            !status) {
            return forward_error(status);
        }
        for (std::size_t i = 0; i < hidden; ++i) {
            out[t * hidden + i] = bf16_to_float(row[i]);
        }
    }
    return out;
}

} // namespace macinfer::deepseek_v4
