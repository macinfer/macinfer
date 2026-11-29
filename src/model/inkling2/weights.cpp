#include "model/inkling2/weights.hpp"

#include <array>
#include <format>
#include <functional>
#include <numeric>

namespace macinfer::inkling2 {
namespace {

// The dtype and shape of one stored part of one expert, without the expert dimension.
// Every dtype of a part has 1 byte per element, so the shape also gives the size.
struct StoredPart {
    DType dtype = DType::U8;
    std::vector<std::int64_t> shape;

    std::size_t size() const {
        return static_cast<std::size_t>(
            std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies<>()));
    }
};

// The parts of kExpertParts in a layer of the given format. The gate and up matrix has
// 2 * inter rows of hidden values. The down matrix has hidden rows of inter values.
//   NVFP4: codes U8 with 2 values per byte, and an E4M3 scale per 16 values.
//   MXFP8: values E4M3 with 1 value per byte, and an E8M0 scale per 32 values, stored as U8.
std::array<StoredPart, 4> stored_parts(ExpertFormat format, std::int64_t inter,
                                       std::int64_t hidden) {
    const std::array<std::pair<std::int64_t, std::int64_t>, 2> matrices{
        {{2 * inter, hidden}, {hidden, inter}}};
    const bool nvfp4 = format == ExpertFormat::Nvfp4;
    const std::int64_t per_byte = nvfp4 ? 2 : 1;
    const auto group = static_cast<std::int64_t>(nvfp4 ? kNvfp4Group : kMxfp8Group);
    std::array<StoredPart, 4> parts;
    for (std::size_t m = 0; m < matrices.size(); ++m) {
        const auto [rows, cols] = matrices[m];
        parts[2 * m] = {.dtype = nvfp4 ? DType::U8 : DType::F8_E4M3,
                        .shape = {rows, cols / per_byte}};
        parts[2 * m + 1] = {.dtype = nvfp4 ? DType::F8_E4M3 : DType::U8,
                            .shape = {rows, cols / group}};
    }
    return parts;
}

// The format of a layer from the dtype of its stored codes.
ExpertFormat format_of(DType codes) {
    return codes == DType::F8_E4M3 ? ExpertFormat::Mxfp8 : ExpertFormat::Nvfp4;
}

// The generic TensorReader with the matrix formats of Inkling 2.
class TensorLoader : public TensorReader {
public:
    using TensorReader::TensorReader;

    Bf16Matrix bf16(const std::string& name, std::int64_t rows, std::int64_t cols) {
        return {.bytes = bytes(name, DType::BF16, {rows, cols}),
                .rows = static_cast<std::size_t>(rows),
                .cols = static_cast<std::size_t>(cols)};
    }

    // The experts of a layer, with the tensors "<base>.<part>". The codes and scales come
    // from the checkpoint, where each part is one tensor for all experts, or from the
    // records of a repack. The NVFP4 factors come from the lookup in both cases.
    std::vector<ExpertWeights> experts(const std::string& base, const Inkling2Config& config,
                                       int layer, const RepackedExperts* repacked,
                                       ExpertFormat& format) {
        const auto count = static_cast<std::int64_t>(config.num_experts);
        const auto hidden = static_cast<std::int64_t>(config.hidden_size);
        const auto inter = static_cast<std::int64_t>(config.moe_intermediate_size);
        const auto part_name = [&](std::size_t p) {
            return base + "." + std::string(kExpertParts[p]);
        };
        // A missing tensor counts as NVFP4 here. The reads below then report it.
        format = repacked != nullptr ? repacked->format(layer)
                                     : format_of(dtype(part_name(0)).value_or(DType::U8));
        const auto parts = stored_parts(format, inter, hidden);

        // From the checkpoint: each part's bytes for all experts.
        std::array<std::span<const std::uint8_t>, 4> all{};
        if (repacked == nullptr) {
            for (std::size_t p = 0; p < parts.size(); ++p) {
                std::vector<std::int64_t> shape{count};
                shape.insert(shape.end(), parts[p].shape.begin(), parts[p].shape.end());
                all[p] = bytes(part_name(p), parts[p].dtype, shape);
            }
        }
        // The factors of the two NVFP4 matrices: amax per expert, one denominator.
        std::array<std::span<const float>, 2> amax{};
        std::array<std::span<const float>, 2> denominator{};
        if (format == ExpertFormat::Nvfp4) {
            for (std::size_t m = 0; m < 2; ++m) {
                amax[m] = floats(part_name(2 * m) + "_amax", {count});
                denominator[m] = floats(part_name(2 * m) + "_outer_scale_denominator", {1});
            }
        }
        if (error()) {
            return {};
        }

        std::vector<ExpertWeights> experts(static_cast<std::size_t>(count));
        for (std::size_t e = 0; e < experts.size(); ++e) {
            const auto part = [&](std::size_t p) {
                return repacked != nullptr ? repacked->part(layer, static_cast<int>(e), p)
                                           : all[p].subspan(e * parts[p].size(), parts[p].size());
            };
            for (std::size_t m = 0; m < 2; ++m) {
                const auto rows = static_cast<std::size_t>(m == 0 ? 2 * inter : hidden);
                const auto cols = static_cast<std::size_t>(m == 0 ? hidden : inter);
                ExpertMatrix matrix;
                if (format == ExpertFormat::Nvfp4) {
                    // transformers divides in float32: amax / denominator.
                    matrix = Nvfp4Matrix{.codes = part(2 * m),
                                         .scales = part(2 * m + 1),
                                         .factor = amax[m][e] / denominator[m][0],
                                         .rows = rows,
                                         .cols = cols};
                } else {
                    matrix = Mxfp8Matrix{.values = part(2 * m),
                                         .scales = part(2 * m + 1),
                                         .rows = rows,
                                         .cols = cols};
                }
                (m == 0 ? experts[e].gate_up : experts[e].down) = matrix;
            }
        }
        return experts;
    }
};

MessageGateWeights message_gate_weights(TensorLoader& load, const std::string& base,
                                        const Inkling2Config& config) {
    const auto hidden = static_cast<std::int64_t>(config.hidden_size);
    const auto rank = static_cast<std::int64_t>(config.loop.gate_rank);
    return {.down = load.bf16(base + ".down_weight", rank, 2 * hidden),
            .forget = load.bf16(base + ".forget_weight", hidden, rank),
            .gain = load.bf16(base + ".gain_weight", hidden, rank)};
}

} // namespace

experts::RepackSpec repack_spec(const Inkling2Config& config) {
    experts::RepackSpec spec;
    spec.num_layers = config.num_layers;
    spec.num_experts = config.num_experts;
    spec.part_names.assign(kExpertParts.begin(), kExpertParts.end());
    spec.tensor_name = [](int layer, std::string_view part) {
        return std::format("{}layers.{}.mlp.experts.{}", kTextPrefix, layer, part);
    };
    spec.leave_out = [](std::string_view name) { return name.starts_with(kVisionPrefix); };
    return spec;
}

Result<RepackedExperts> RepackedExperts::open(const std::filesystem::path& dir,
                                              const Inkling2Config& config) {
    auto index = experts::read_expert_index(dir / "experts.json");
    if (!index) {
        return forward_error(index);
    }
    if (index->layers.size() != static_cast<std::size_t>(config.num_layers)) {
        return fail(ErrorCode::Format, "{}: {} layers, the config has {}", dir.string(),
                    index->layers.size(), config.num_layers);
    }
    RepackedExperts repacked;
    for (const experts::ExpertLayer& layer : index->layers) {
        if (layer.num_experts != config.num_experts) {
            return fail(ErrorCode::Format, "{}: layer {} has {} experts, the config has {}",
                        dir.string(), layer.layer, layer.num_experts, config.num_experts);
        }
        const experts::ExpertPart* codes = layer.find_part(kExpertParts[0]);
        if (codes == nullptr) {
            return fail(ErrorCode::Format, "{}: layer {} has no part {}", dir.string(), layer.layer,
                        kExpertParts[0]);
        }
        const ExpertFormat format = format_of(codes->dtype);
        const auto expected =
            stored_parts(format, config.moe_intermediate_size, config.hidden_size);
        std::array<PartPlace, 4> places{};
        for (std::size_t p = 0; p < kExpertParts.size(); ++p) {
            const experts::ExpertPart* part = layer.find_part(kExpertParts[p]);
            if (part == nullptr || part->dtype != expected[p].dtype ||
                part->shape != expected[p].shape) {
                return fail(ErrorCode::Format, "{}: layer {} has no part {} of the {} shape",
                            dir.string(), layer.layer, kExpertParts[p],
                            format == ExpertFormat::Nvfp4 ? "NVFP4" : "MXFP8");
            }
            places[p] = {.offset = part->offset, .size = part->size};
        }
        repacked.formats_.push_back(format);
        repacked.part_places_.push_back(places);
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
    const auto l = static_cast<std::size_t>(layer);
    const PartPlace& place = part_places_[l][part];
    const auto record = index_.layers[l].offsets[static_cast<std::size_t>(expert)];
    const auto bytes = data_.bytes().subspan(record + place.offset, place.size);
    return {reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()};
}

std::uint64_t RepackedExperts::record_size(int layer) const {
    return index_.layers[static_cast<std::size_t>(layer)].record_size;
}

Result<LayerWeightStore> LayerWeightStore::load(const TensorLookup& lookup,
                                                const Inkling2Config& config, int layer,
                                                FileMaps* maps, const RepackedExperts* experts) {
    if (layer < 0 || layer >= config.num_layers) {
        return fail(ErrorCode::InvalidArgument, "layer {} of {}", layer, config.num_layers);
    }
    LayerWeightStore store;
    const auto hidden = static_cast<std::int64_t>(config.hidden_size);
    const auto heads = static_cast<std::int64_t>(config.num_heads);
    const auto kv_heads = static_cast<std::int64_t>(config.num_kv_heads);
    const auto head_dim = static_cast<std::int64_t>(config.head_dim);
    const auto rel_dim = static_cast<std::int64_t>(config.rel_dim);
    const auto taps = static_cast<std::int64_t>(config.conv_kernel_size);
    const auto q_size = heads * head_dim;
    const auto kv_size = kv_heads * head_dim;
    const bool global = config.attention(layer) == AttentionKind::Global;

    LayerWeights& w = store.weights_;
    w.layer = layer;
    TensorLoader top(lookup, store.buffers_, std::string(kTextPrefix), maps);
    if (layer > 0) {
        const auto name = std::format("attn_res.attn_queries.{}", layer - 1);
        w.attn_query = global ? top.floats(name, {3, hidden}) : top.floats(name, {hidden});
    }
    w.mlp_query = top.floats(std::format("attn_res.mlp_queries.{}", layer), {hidden});

    TensorLoader load(lookup, store.buffers_, std::format("{}layers.{}.", kTextPrefix, layer),
                      maps);
    AttentionWeights& a = w.attn;
    a.wq = load.bf16("attn.wq_du.weight", q_size, hidden);
    a.wk = load.bf16("attn.wk_dv.weight", kv_size, hidden);
    a.wv = load.bf16("attn.wv_dv.weight", kv_size, hidden);
    a.wr = load.bf16("attn.wr_du.weight", heads * rel_dim, hidden);
    a.gate = load.bf16("attn.gate_attn.weight", q_size, hidden);
    a.wo = load.bf16("attn.wo_ud.weight", hidden, q_size);
    a.sink = load.bf16("attn.attn_sink_proj.weight", heads, hidden);
    a.q_scale = load.floats("attn.q_l2_clip.scale", {heads, head_dim});
    a.rel_scale = load.floats("attn.rel_l2_clip.scale", {heads, rel_dim});
    a.rel_proj = load.floats("attn.rel_logits_proj.proj", {rel_dim, config.rel_extent_of(layer)});
    if (global) {
        a.k_static = load.floats("attn.k_sconv.static_w", {taps, kv_size});
        a.v_static = load.floats("attn.v_sconv.static_w", {taps, kv_size});
        a.k_taps = load.bf16("attn.k_sconv.weight_proj", kv_heads * taps, hidden);
        a.v_taps = load.bf16("attn.v_sconv.weight_proj", kv_heads * taps, hidden);
        w.q_norm = load.floats("q_input_norm.weight", {hidden});
        w.k_norm = load.floats("k_input_norm.weight", {hidden});
        w.v_norm = load.floats("v_input_norm.weight", {hidden});
    } else {
        a.k_conv = load.floats("attn.k_sconv.weight", {kv_size, 1, taps});
        a.v_conv = load.floats("attn.v_sconv.weight", {kv_size, 1, taps});
        w.attn_norm = load.floats("attn_norm.weight", {hidden});
    }
    w.attn_conv = load.floats("attn_sconv.weight", {hidden, 1, taps});
    w.mlp_conv = load.floats("mlp_sconv.weight", {hidden, 1, taps});
    w.mlp_norm = load.floats("mlp_norm.weight", {hidden});

    MoeWeights& m = w.moe;
    m.router = load.floats("mlp.gate.weight", {config.num_experts, hidden});
    m.bias = load.floats("mlp.gate.bias", {config.num_experts});
    m.experts = load.experts("mlp.experts", config, layer, experts, store.format_);

    if (config.looped(layer)) {
        const char* parts[] = {"attn", "k", "v", "mlp"};
        for (std::size_t i = 0; i < w.gates.size(); ++i) {
            w.gates[i] =
                message_gate_weights(load, std::format("controllers.{}", parts[i]), config);
        }
    }
    for (const auto* reader :
         {static_cast<const TensorReader*>(&top), static_cast<const TensorReader*>(&load)}) {
        if (reader->error()) {
            return std::unexpected(*reader->error());
        }
    }
    return store;
}

Result<ModelWeightStore> ModelWeightStore::load(const TensorLookup& lookup,
                                                const Inkling2Config& config, FileMaps* maps) {
    ModelWeightStore store;
    const auto hidden = static_cast<std::int64_t>(config.hidden_size);
    const auto loop_layers = static_cast<std::int64_t>(config.loop.layers());
    TensorLoader load(lookup, store.buffers_, std::string(kTextPrefix), maps);
    ModelWeights& w = store.weights_;
    w.embed = load.bf16("embed.weight", config.vocab_size, hidden);
    w.embed_norm = load.floats("embed_norm.weight", {hidden});
    w.output_query = load.floats("attn_res.output_query", {hidden});
    w.norm = load.floats("norm.weight", {hidden});
    // The head keeps its padded rows in the file. Only the first unpadded_vocab_size rows
    // are tokens. transformers drops the other rows at load time.
    w.head = load.bf16("unembed.weight", config.vocab_size, hidden);
    w.head.rows = static_cast<std::size_t>(config.unpadded_vocab_size);
    const auto queries = load.floats("middle_cycle_cross_pass_queries", {2 * loop_layers, hidden});
    const auto kv_queries =
        load.floats("middle_cycle_cross_pass_kv_queries", {2 * loop_layers, hidden});
    if (load.error()) {
        return std::unexpected(*load.error());
    }
    // [query, experts] and [key, value] of each loop layer become [query, key, value,
    // experts], as transformers' Inkling2LoopMergeMessageQueries orders them.
    const auto h = static_cast<std::size_t>(hidden);
    w.message_queries.resize(static_cast<std::size_t>(loop_layers) * 4 * h);
    for (std::size_t l = 0; l < static_cast<std::size_t>(loop_layers); ++l) {
        const float* sources[4] = {queries.data() + (2 * l) * h, kv_queries.data() + (2 * l) * h,
                                   kv_queries.data() + (2 * l + 1) * h,
                                   queries.data() + (2 * l + 1) * h};
        for (std::size_t m = 0; m < 4; ++m) {
            std::copy_n(sources[m], h, w.message_queries.data() + (l * 4 + m) * h);
        }
    }
    return store;
}

namespace {

bool same_parts(const experts::ExpertPart& a, const experts::ExpertPart& b) {
    return a.name == b.name && a.dtype == b.dtype && a.shape == b.shape && a.offset == b.offset &&
           a.size == b.size;
}

bool same_layers(const experts::ExpertIndex& a, const experts::ExpertIndex& b) {
    if (a.data_file != b.data_file || a.layers.size() != b.layers.size()) {
        return false;
    }
    for (std::size_t l = 0; l < a.layers.size(); ++l) {
        const experts::ExpertLayer& x = a.layers[l];
        const experts::ExpertLayer& y = b.layers[l];
        if (x.layer != y.layer || x.num_experts != y.num_experts ||
            x.record_size != y.record_size || x.offsets != y.offsets ||
            x.parts.size() != y.parts.size()) {
            return false;
        }
        for (std::size_t p = 0; p < x.parts.size(); ++p) {
            if (!same_parts(x.parts[p], y.parts[p])) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

Result<std::vector<std::filesystem::path>> write_format_indexes(const std::filesystem::path& dir) {
    auto index = experts::read_expert_index(dir / "experts.json");
    if (!index) {
        return forward_error(index);
    }
    // The data file is one directory up from each format's index.
    std::array<experts::ExpertIndex, 2> parts;
    for (auto& part : parts) {
        part.data_file = (std::filesystem::path("..") / index->data_file).string();
    }
    for (const experts::ExpertLayer& layer : index->layers) {
        const experts::ExpertPart* codes = layer.find_part(kExpertParts[0]);
        if (codes == nullptr) {
            return fail(ErrorCode::Format, "{}: layer {} has no part {}", dir.string(), layer.layer,
                        kExpertParts[0]);
        }
        parts[format_of(codes->dtype) == ExpertFormat::Nvfp4 ? 0 : 1].layers.push_back(layer);
    }
    if (parts[0].layers.empty() || parts[1].layers.empty()) {
        return std::vector<std::filesystem::path>{};
    }
    std::vector<std::filesystem::path> dirs;
    for (std::size_t f = 0; f < parts.size(); ++f) {
        const std::filesystem::path sub = dir / kFormatDirs[f];
        dirs.push_back(sub);
        const std::filesystem::path json = sub / "experts.json";
        std::error_code error;
        if (std::filesystem::exists(json, error)) {
            if (auto current = experts::read_expert_index(json);
                current && same_layers(*current, parts[f])) {
                continue;
            }
        }
        std::filesystem::create_directories(sub, error);
        if (error) {
            return fail(ErrorCode::Io, "cannot make {}: {}", sub.string(), error.message());
        }
        if (auto written = experts::write_expert_index(json, parts[f]); !written) {
            return forward_error(written);
        }
    }
    return dirs;
}

} // namespace macinfer::inkling2
