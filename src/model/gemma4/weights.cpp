// Reads the weights of Gemma 4 from a Hugging Face checkpoint (model/gemma4/weights.hpp;
// design doc: Models and weight formats; ADR-099).
#include "model/gemma4/weights.hpp"

#include <format>
#include <optional>
#include <string>
#include <vector>

namespace macinfer::gemma4 {
namespace {

std::string detect_prefix(const TensorLookup& lookup, std::optional<int> layer = std::nullopt) {
    if (lookup(std::string(kTextPrefix) + "embed_tokens.weight").has_value()) {
        return std::string(kTextPrefix);
    }
    const int probe_layer = layer.value_or(0);
    if (lookup(std::format("{}layers.{}.input_layernorm.weight", kTextPrefix, probe_layer))
            .has_value()) {
        return std::string(kTextPrefix);
    }
    return std::string(kStandalonePrefix);
}

Bf16Matrix read_bf16(TensorReader& reader, const std::string& name, std::int64_t rows,
                     std::int64_t cols) {
    return {reader.bytes(name, DType::BF16, {rows, cols}), static_cast<std::size_t>(rows),
            static_cast<std::size_t>(cols)};
}

} // namespace

experts::RepackSpec repack_spec(const Gemma4Config& config) {
    experts::RepackSpec spec;
    spec.num_layers = config.num_layers;
    spec.num_experts = config.num_experts;
    spec.part_names = {std::string(kExpertParts[0]), std::string(kExpertParts[1])};
    spec.tensor_name = [](int layer, std::string_view part) {
        return std::format("{}layers.{}.experts.{}", kTextPrefix, layer, part);
    };
    // Keep text weights only; drop vision tower and multimodal projector weights.
    spec.leave_out = [](std::string_view name) { return !name.starts_with(kTextPrefix); };
    return spec;
}

Result<RepackedExperts> RepackedExperts::open(const std::filesystem::path& dir,
                                              const Gemma4Config& config) {
    auto index = experts::read_expert_index(dir / "experts.json");
    if (!index) {
        return forward_error(index);
    }
    if (index->layers.size() != static_cast<std::size_t>(config.num_layers)) {
        return fail(ErrorCode::Format, "gemma4 repack: expected {} layers, got {}",
                    config.num_layers, index->layers.size());
    }

    const auto h = static_cast<std::int64_t>(config.hidden_size);
    const auto m = static_cast<std::int64_t>(config.moe_intermediate_size);
    const std::array<std::vector<std::int64_t>, 2> expected_shapes{
        {{2 * m, h}, {h, m}},
    };
    const std::array<std::uint64_t, 2> expected_sizes{
        static_cast<std::uint64_t>(2 * m * h * 2),
        static_cast<std::uint64_t>(h * m * 2),
    };

    RepackedExperts out;
    for (int layer = 0; layer < config.num_layers; ++layer) {
        const experts::ExpertLayer& layout = index->layers[static_cast<std::size_t>(layer)];
        if (layout.num_experts != config.num_experts) {
            return fail(ErrorCode::Format, "gemma4 repack: layer {} has {} experts, expected {}",
                        layer, layout.num_experts, config.num_experts);
        }
        for (std::size_t p = 0; p < kExpertParts.size(); ++p) {
            const experts::ExpertPart* part = layout.find_part(kExpertParts[p]);
            if (part == nullptr || part->dtype != DType::BF16 ||
                part->shape != expected_shapes[p] || part->size != expected_sizes[p]) {
                return fail(ErrorCode::Format, "gemma4 repack: layer {} part {} layout mismatch",
                            layer, kExpertParts[p]);
            }
            if (layer == 0) {
                out.part_places_[p] = {part->offset, part->size};
            } else if (part->offset != out.part_places_[p].offset) {
                return fail(ErrorCode::Format, "gemma4 repack: layer {} part {} offset differs",
                            layer, kExpertParts[p]);
            }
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
    out.index_ = std::move(*index);
    out.data_ = std::move(*data);
    return out;
}

std::span<const std::uint8_t> RepackedExperts::part(int layer, int expert, std::size_t p) const {
    const auto l = static_cast<std::size_t>(layer);
    const std::uint64_t record = index_.layers[l].offsets[static_cast<std::size_t>(expert)];
    const auto bytes = data_.bytes().subspan(record + part_places_[p].offset, part_places_[p].size);
    return {reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()};
}

std::uint64_t RepackedExperts::record_size(int layer) const {
    return index_.layers[static_cast<std::size_t>(layer)].record_size;
}

Result<LayerWeightStore> LayerWeightStore::load(const TensorLookup& lookup,
                                                const Gemma4Config& config, int layer,
                                                FileMaps* maps, const RepackedExperts* experts) {
    if (layer < 0 || layer >= config.num_layers) {
        return fail(ErrorCode::InvalidArgument, "gemma4: layer {} out of range [0, {})", layer,
                    config.num_layers);
    }

    LayerWeightStore store;
    const std::string prefix = std::format("{}layers.{}.", detect_prefix(lookup, layer), layer);
    TensorReader reader(lookup, store.buffers_, prefix, maps);

    const auto h = static_cast<std::int64_t>(config.hidden_size);
    const auto inter = static_cast<std::int64_t>(config.intermediate_size);
    const auto head_dim = static_cast<std::int64_t>(config.head_dim_of(layer));
    const auto q_dim = static_cast<std::int64_t>(config.num_heads) * head_dim;
    const auto kv_dim = static_cast<std::int64_t>(config.kv_heads_of(layer)) * head_dim;

    LayerWeights& w = store.weights_;
    w.layer = layer;

    w.input_layernorm = reader.floats("input_layernorm.weight", {h});
    w.post_attention_layernorm = reader.floats("post_attention_layernorm.weight", {h});
    w.pre_feedforward_layernorm = reader.floats("pre_feedforward_layernorm.weight", {h});
    w.post_feedforward_layernorm = reader.floats("post_feedforward_layernorm.weight", {h});

    w.attn.wq = read_bf16(reader, "self_attn.q_proj.weight", q_dim, h);
    w.attn.wk = read_bf16(reader, "self_attn.k_proj.weight", kv_dim, h);
    if (!config.k_eq_v_of(layer)) {
        w.attn.wv = read_bf16(reader, "self_attn.v_proj.weight", kv_dim, h);
    }
    w.attn.wo = read_bf16(reader, "self_attn.o_proj.weight", h, q_dim);
    w.attn.q_norm = reader.floats("self_attn.q_norm.weight", {head_dim});
    w.attn.k_norm = reader.floats("self_attn.k_norm.weight", {head_dim});

    w.mlp.gate = read_bf16(reader, "mlp.gate_proj.weight", inter, h);
    w.mlp.up = read_bf16(reader, "mlp.up_proj.weight", inter, h);
    w.mlp.down = read_bf16(reader, "mlp.down_proj.weight", h, inter);

    if (config.enable_moe_block) {
        const auto num_experts = static_cast<std::int64_t>(config.num_experts);
        const auto moe_inter = static_cast<std::int64_t>(config.moe_intermediate_size);

        w.post_feedforward_layernorm_1 = reader.floats("post_feedforward_layernorm_1.weight", {h});
        w.pre_feedforward_layernorm_2 = reader.floats("pre_feedforward_layernorm_2.weight", {h});
        w.post_feedforward_layernorm_2 = reader.floats("post_feedforward_layernorm_2.weight", {h});

        w.moe.router_proj = read_bf16(reader, "router.proj.weight", num_experts, h);
        w.moe.router_scale = reader.floats("router.scale", {h});
        w.moe.per_expert_scale = reader.floats("router.per_expert_scale", {num_experts});

        const auto gu_rows = static_cast<std::size_t>(2 * moe_inter);
        const auto gu_cols = static_cast<std::size_t>(h);
        const auto dn_rows = static_cast<std::size_t>(h);
        const auto dn_cols = static_cast<std::size_t>(moe_inter);

        if (experts != nullptr) {
            w.moe.experts.resize(static_cast<std::size_t>(num_experts));
            for (std::size_t e = 0; e < w.moe.experts.size(); ++e) {
                w.moe.experts[e].gate_up = {experts->part(layer, static_cast<int>(e), 0), gu_rows,
                                            gu_cols};
                w.moe.experts[e].down = {experts->part(layer, static_cast<int>(e), 1), dn_rows,
                                         dn_cols};
            }
        } else {
            const auto gate_up_all =
                reader.bytes("experts.gate_up_proj", DType::BF16, {num_experts, 2 * moe_inter, h});
            const auto down_all =
                reader.bytes("experts.down_proj", DType::BF16, {num_experts, h, moe_inter});
            if (!reader.error()) {
                const std::size_t gu_stride = gu_rows * gu_cols * 2;
                const std::size_t dn_stride = dn_rows * dn_cols * 2;

                w.moe.experts.resize(static_cast<std::size_t>(num_experts));
                for (std::size_t e = 0; e < w.moe.experts.size(); ++e) {
                    w.moe.experts[e].gate_up = {gate_up_all.subspan(e * gu_stride, gu_stride),
                                                gu_rows, gu_cols};
                    w.moe.experts[e].down = {down_all.subspan(e * dn_stride, dn_stride), dn_rows,
                                             dn_cols};
                }
            }
        }
    }

    const auto scalar = reader.floats("layer_scalar", {1});
    if (reader.error()) {
        return std::unexpected(*reader.error());
    }
    w.layer_scalar = scalar[0];
    return store;
}

Result<ModelWeightStore> ModelWeightStore::load(const TensorLookup& lookup,
                                                const Gemma4Config& config, FileMaps* maps) {
    ModelWeightStore store;
    const std::string prefix = detect_prefix(lookup);
    TensorReader reader(lookup, store.buffers_, prefix, maps);

    const auto h = static_cast<std::int64_t>(config.hidden_size);
    const auto vocab = static_cast<std::int64_t>(config.vocab_size);

    store.weights_.embed = read_bf16(reader, "embed_tokens.weight", vocab, h);
    store.weights_.norm = reader.floats("norm.weight", {h});
    if (config.tie_word_embeddings) {
        store.weights_.head = store.weights_.embed;
    } else {
        TensorReader root_reader(lookup, store.buffers_, "", maps);
        store.weights_.head = read_bf16(root_reader, "lm_head.weight", vocab, h);
        if (root_reader.error()) {
            return std::unexpected(*root_reader.error());
        }
    }
    if (reader.error()) {
        return std::unexpected(*reader.error());
    }
    return store;
}

} // namespace macinfer::gemma4
