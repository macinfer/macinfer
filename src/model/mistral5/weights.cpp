// Reads Mistral 5 weights from a checkpoint or repack (model/mistral5/weights.hpp; design doc:
// Models and weight formats).
#include "model/mistral5/weights.hpp"

#include <cassert>
#include <format>
#include <string>
#include <vector>

namespace macinfer::mistral5 {
namespace {

struct ExpectedPart {
    DType dtype;
    std::vector<std::int64_t> shape;
};

std::array<ExpectedPart, 4> stored_parts(const Mistral5Config& c) {
    const std::int64_t latent = c.moe_latent_size;
    const std::int64_t inter = c.moe_intermediate_size;
    return {{
        {DType::U8, {inter, latent / 2}},
        {DType::U8, {inter, latent / 32}},
        {DType::U8, {latent, inter / 2}},
        {DType::U8, {latent, inter / 32}},
    }};
}

bool should_leave_out(std::string_view name) {
    if (name.starts_with("mtp_") || name.starts_with("vision_encoder.") ||
        name.starts_with("patch_merger.") || name.starts_with("pre_mm_projector_norm.") ||
        name.starts_with("vision_language_adapter.") || name.starts_with("mm_embeddings.")) {
        return true;
    }
    if (name.ends_with(".qscale_weight") || name.ends_with(".qscale_act") ||
        name.find(".image_tokens_fake_quantizer") != std::string_view::npos) {
        return true;
    }
    return false;
}

class TensorLoader : public TensorReader {
public:
    using TensorReader::TensorReader;

    Bf16Matrix bf16(const std::string& name, std::int64_t rows, std::int64_t cols) {
        return {.bytes = bytes(name, DType::BF16, {rows, cols}),
                .rows = static_cast<std::size_t>(rows),
                .cols = static_cast<std::size_t>(cols)};
    }

    Mxfp4Matrix mxfp4(const std::string& base, std::int64_t rows, std::int64_t cols) {
        return {.codes = bytes(base + ".weight", DType::U8, {rows, cols / 2}),
                .scales = bytes(base + ".weight_scale", DType::U8, {rows, cols / 32}),
                .rows = static_cast<std::size_t>(rows),
                .cols = static_cast<std::size_t>(cols)};
    }

    WideConnectionWeights wide_conn(const std::string& prefix, std::int64_t streams) {
        return {
            .read_logit = floats(prefix + ".reader.read_logit", {streams}),
            .write_logit = floats(prefix + ".writer.write_logit", {streams}),
            .retention_logit = floats(prefix + ".writer.discount.retention_logit", {streams}),
        };
    }
};

Mxfp4Matrix repacked_matrix(const RepackedExperts& experts, int ffn_sublayer, int expert,
                            std::size_t part, std::int64_t rows, std::int64_t cols) {
    return {
        .codes = experts.part(ffn_sublayer, expert, part),
        .scales = experts.part(ffn_sublayer, expert, part + 1),
        .rows = static_cast<std::size_t>(rows),
        .cols = static_cast<std::size_t>(cols),
    };
}

} // namespace

experts::RepackSpec repack_spec(const Mistral5Config& config) {
    experts::RepackSpec spec;
    spec.num_layers = config.num_sublayers;
    spec.num_experts = config.num_experts;
    spec.expert_layers = config.moe_sublayers();
    spec.part_names.assign(kExpertParts.begin(), kExpertParts.end());
    spec.expert_tensor_name = [](int sublayer, int expert, std::string_view part) {
        return std::format("layers.{}.experts.{}.{}", sublayer, expert, part);
    };
    spec.leave_out = [](std::string_view name) { return should_leave_out(name); };
    return spec;
}

Result<RepackedExperts> RepackedExperts::open(const std::filesystem::path& dir,
                                              const Mistral5Config& config) {
    auto index = experts::read_expert_index(dir / "experts.json");
    if (!index) {
        return forward_error(index);
    }
    const std::vector<int> expected_layers = config.moe_sublayers();
    if (index->layers.size() != expected_layers.size()) {
        return fail(ErrorCode::Format, "experts.json has {} MoE layers, params.json has {}",
                    index->layers.size(), expected_layers.size());
    }
    const auto expected = stored_parts(config);
    RepackedExperts store;
    store.sublayer_to_index_.assign(static_cast<std::size_t>(config.num_sublayers), -1);

    for (std::size_t i = 0; i < index->layers.size(); ++i) {
        const auto& layer = index->layers[i];
        if (layer.layer != expected_layers[i]) {
            return fail(ErrorCode::Format, "experts.json entry {} has sublayer {}, expected {}", i,
                        layer.layer, expected_layers[i]);
        }
        if (layer.num_experts != config.num_experts) {
            return fail(ErrorCode::Format,
                        "sublayer {} has {} experts in experts.json, expected {}", layer.layer,
                        layer.num_experts, config.num_experts);
        }
        if (layer.parts.size() != kExpertParts.size()) {
            return fail(ErrorCode::Format, "sublayer {} has {} parts in experts.json, expected {}",
                        layer.layer, layer.parts.size(), kExpertParts.size());
        }
        for (std::size_t p = 0; p < kExpertParts.size(); ++p) {
            const auto& part = layer.parts[p];
            if (part.name != kExpertParts[p] || part.dtype != expected[p].dtype ||
                part.shape != expected[p].shape) {
                return fail(ErrorCode::Format,
                            "sublayer {} part {} in experts.json does not match params.json",
                            layer.layer, part.name);
            }
            if (i == 0) {
                store.offsets_[p] = part.offset;
                store.sizes_[p] = part.size;
            } else if (part.offset != store.offsets_[p] || part.size != store.sizes_[p]) {
                return fail(ErrorCode::Format, "sublayer {} part {} layout differs from first MoE",
                            layer.layer, part.name);
            }
        }
        store.sublayer_to_index_[static_cast<std::size_t>(layer.layer)] = static_cast<int>(i);
    }

    auto data = MappedFile::map(dir / index->data_file);
    if (!data) {
        return forward_error(data);
    }
    if (data->bytes().size() != index->total_bytes()) {
        return fail(ErrorCode::Format, "experts.bin is {} bytes, experts.json expects {}",
                    data->bytes().size(), index->total_bytes());
    }
    store.index_ = std::move(*index);
    store.data_ = std::move(*data);
    return store;
}

int RepackedExperts::expert_layer_index(int ffn_sublayer) const {
    if (ffn_sublayer < 0 || static_cast<std::size_t>(ffn_sublayer) >= sublayer_to_index_.size()) {
        return -1;
    }
    return sublayer_to_index_[static_cast<std::size_t>(ffn_sublayer)];
}

std::span<const std::uint8_t> RepackedExperts::part(int ffn_sublayer, int expert,
                                                    std::size_t part) const {
    const int idx = expert_layer_index(ffn_sublayer);
    assert(idx >= 0 && part < kExpertParts.size());
    const auto& layer = index_.layers[static_cast<std::size_t>(idx)];
    assert(expert >= 0 && expert < layer.num_experts);
    const std::uint64_t record = layer.offsets[static_cast<std::size_t>(expert)];
    const auto bytes = data_.bytes().subspan(record + offsets_[part], sizes_[part]);
    return {reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()};
}

Result<BlockWeightStore> BlockWeightStore::load(const TensorLookup& lookup,
                                                const Mistral5Config& config, int block_index,
                                                FileMaps* maps, const RepackedExperts* experts,
                                                bool load_experts) {
    if (block_index < 0 || block_index >= config.num_blocks) {
        return fail(ErrorCode::InvalidArgument, "block {} is outside 0..{}", block_index,
                    config.num_blocks - 1);
    }
    const BlockSpec& spec = config.blocks[static_cast<std::size_t>(block_index)];
    const std::int64_t hidden = config.hidden_size;
    const std::int64_t streams = config.num_residual_streams;

    BlockWeightStore store;
    const std::string mixer_prefix = std::format("layers.{}.", spec.mixer_sublayer);
    TensorLoader mt(lookup, store.buffers_, mixer_prefix, maps);

    store.weights_.attn_conn = mt.wide_conn("attention_connection", streams);
    store.weights_.attention_norm = mt.floats("attention_norm.weight", {hidden});

    if (spec.mixer == MixerKind::Gdp) {
        const std::int64_t q_dim = config.gdp_q_dim();
        const std::int64_t k_dim = config.gdp_k_dim();
        const std::int64_t v_dim = config.gdp_v_dim();
        const std::int64_t out_dim = config.gdp_out_dim();
        const std::int64_t v_heads = config.gdp_num_v_heads;
        const std::int64_t hh = config.gdp_num_householder;
        const std::int64_t conv_k = config.gdp_conv_kernel;

        auto& g = store.weights_.gdp;
        g.wq = mt.bf16("attention.wq.weight", q_dim, hidden);
        g.wk = mt.bf16("attention.wk.weight", k_dim, hidden);
        g.wv = mt.bf16("attention.wv.weight", v_dim, hidden);
        g.wo_gate = mt.bf16("attention.wo_gate.weight", out_dim, hidden);
        g.w_decay = mt.bf16("attention.w_decay.weight", v_heads, hidden);
        g.w_beta = mt.bf16("attention.w_beta.weight", v_heads * hh, hidden);
        g.wo = mt.bf16("attention.wo.weight", hidden, out_dim);
        g.a_log = mt.floats("attention.decay.A_log", {v_heads});
        g.dt_bias = mt.floats("attention.decay.dt_bias", {v_heads});
        g.o_norm = mt.floats("attention.o_norm.weight", {out_dim});

        const auto q_conv = mt.floats("attention.q_conv1d.weight", {q_dim, conv_k});
        const auto k_conv = mt.floats("attention.k_conv1d.weight", {k_dim, conv_k});
        const auto v_conv = mt.floats("attention.v_conv1d.weight", {v_dim, conv_k});
        if (!mt.error()) {
            std::vector<float> fused;
            fused.reserve(q_conv.size() + k_conv.size() + v_conv.size());
            fused.insert(fused.end(), q_conv.begin(), q_conv.end());
            fused.insert(fused.end(), k_conv.begin(), k_conv.end());
            fused.insert(fused.end(), v_conv.begin(), v_conv.end());
            store.buffers_.floats.push_back(std::move(fused));
            g.conv = store.buffers_.floats.back();
        }
    } else {
        const std::int64_t q_dim = std::int64_t{config.num_heads} * config.head_dim;
        const std::int64_t head_dim = config.head_dim;
        auto& a = store.weights_.attn;
        a.wq = mt.bf16("attention.wq.weight", q_dim, hidden);
        a.wk = mt.bf16("attention.wk.weight", head_dim, hidden);
        a.wv = mt.bf16("attention.wv.weight", head_dim, hidden);
        a.wo = mt.bf16("attention.wo.weight", hidden, q_dim);

        if (spec.has_indexer) {
            const std::int64_t idx_heads = config.index_heads;
            const std::int64_t idx_dim = config.index_head_dim;
            a.indexer_q_norm_weight = mt.floats("attention.indexer.q_input_norm.weight", {hidden});
            a.indexer_q_norm_bias = mt.floats("attention.indexer.q_input_norm.bias", {hidden});
            a.indexer_wq_b = mt.bf16("attention.indexer.wq_b.weight", idx_heads * idx_dim, hidden);
            a.indexer_wk = mt.bf16("attention.indexer.wk.weight", idx_dim, hidden);
            a.indexer_k_norm_weight = mt.floats("attention.indexer.k_norm.weight", {idx_dim});
            a.indexer_k_norm_bias = mt.floats("attention.indexer.k_norm.bias", {idx_dim});
            a.indexer_weights_proj =
                mt.bf16("attention.indexer.weights_proj.weight", idx_heads, hidden);
        }
    }

    if (mt.error()) {
        return std::unexpected(*mt.error());
    }

    if (spec.ffn != FfnKind::None) {
        const std::string ffn_prefix = std::format("layers.{}.", spec.ffn_sublayer);
        TensorLoader ft(lookup, store.buffers_, ffn_prefix, maps);

        store.weights_.ffn_conn = ft.wide_conn("ffn_connection", streams);
        store.weights_.ffn_norm = ft.floats("ffn_norm.weight", {hidden});

        if (spec.ffn == FfnKind::Dense) {
            const std::int64_t inter = config.intermediate_size;
            store.weights_.dense_ffn.w1 = ft.bf16("ffn.ffn.w1.weight", inter, hidden);
            store.weights_.dense_ffn.w2 = ft.bf16("ffn.ffn.w2.weight", hidden, inter);
        } else {
            const std::int64_t num_experts = config.num_experts;
            const std::int64_t latent = config.moe_latent_size;
            const std::int64_t inter = config.moe_intermediate_size;
            const std::int64_t shared_inter = config.shared_intermediate_size();

            auto& m = store.weights_.moe;
            m.shortcut_read_logit = ft.floats("shortcut_moe_reader.read_logit", {streams});
            m.shortcut_pre_norm = ft.floats("shortcut_moe_pre_norm.weight", {hidden});
            m.router = ft.bf16("gate.weight", num_experts, hidden);
            if (config.use_load_balancing_bias) {
                m.router_bias = ft.floats("router_biases", {num_experts});
            }
            m.down_proj = ft.bf16("routed_expert_down_proj.weight", latent, hidden);
            m.latent_norm = ft.floats("routed_expert_norm.weight", {latent});
            m.up_proj = ft.bf16("routed_expert_up_proj.weight", hidden, latent);
            m.shared_expert.w1 = ft.bf16("shared_experts.w1.weight", shared_inter, hidden);
            m.shared_expert.w2 = ft.bf16("shared_experts.w2.weight", hidden, shared_inter);

            if (load_experts) {
                m.experts.resize(static_cast<std::size_t>(num_experts));
                for (int e = 0; e < config.num_experts; ++e) {
                    auto& dst = m.experts[static_cast<std::size_t>(e)];
                    if (experts != nullptr) {
                        dst.w1 = repacked_matrix(*experts, spec.ffn_sublayer, e, 0, inter, latent);
                        dst.w2 = repacked_matrix(*experts, spec.ffn_sublayer, e, 2, latent, inter);
                    } else {
                        const std::string ep = std::format("experts.{}.", e);
                        dst.w1 = ft.mxfp4(ep + "w1", inter, latent);
                        dst.w2 = ft.mxfp4(ep + "w2", latent, inter);
                    }
                }
            }
        }
        if (ft.error()) {
            return std::unexpected(*ft.error());
        }
    }

    return store;
}

Result<ModelWeightStore> ModelWeightStore::load(const TensorLookup& lookup,
                                                const Mistral5Config& config, FileMaps* maps) {
    ModelWeightStore store;
    TensorLoader t(lookup, store.buffers_, "", maps);

    const std::int64_t vocab = config.vocab_size;
    const std::int64_t hidden = config.hidden_size;
    const std::int64_t streams = config.num_residual_streams;

    store.weights_.embed = t.bf16("tok_embeddings.weight", vocab, hidden);
    store.weights_.readout_logit = t.floats("wide_residual_readout.read_logit", {streams});
    store.weights_.norm = t.floats("norm.weight", {hidden});
    store.weights_.head =
        config.tied_embeddings ? store.weights_.embed : t.bf16("output.weight", vocab, hidden);

    if (t.error()) {
        return std::unexpected(*t.error());
    }
    return store;
}

} // namespace macinfer::mistral5
