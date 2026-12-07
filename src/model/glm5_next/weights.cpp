// Reads the weights of GLM-5.3-Flash from its checkpoint (model/glm5_next/weights.hpp; design
// doc: Models and weight formats).
#include "model/glm5_next/weights.hpp"

#include <cassert>
#include <charconv>
#include <format>
#include <string>
#include <vector>

namespace macinfer::glm5_next {
namespace {

constexpr std::int64_t kFp8Block = 128;

std::int64_t blocks(std::int64_t size) {
    return (size + kFp8Block - 1) / kFp8Block;
}

struct ExpectedPart {
    DType dtype;
    std::vector<std::int64_t> shape;
};

std::array<ExpectedPart, 6> stored_parts(const Glm5NextConfig& c) {
    const std::int64_t hidden = c.hidden_size;
    const std::int64_t inter = c.moe_intermediate_size;
    const std::int64_t hb = blocks(hidden);
    const std::int64_t ib = blocks(inter);
    return {{
        {DType::F8_E4M3, {inter, hidden}},
        {DType::F32, {ib, hb}},
        {DType::F8_E4M3, {inter, hidden}},
        {DType::F32, {ib, hb}},
        {DType::F8_E4M3, {hidden, inter}},
        {DType::F32, {hb, ib}},
    }};
}

// True for checkpoint layers past the text decoder, such as the release's MTP drafter at layer 45.
bool is_extra_layer(std::string_view name, int num_layers) {
    constexpr std::string_view kLayersPrefix = "model.language_model.layers.";
    if (!name.starts_with(kLayersPrefix)) {
        return false;
    }
    const std::string_view rest = name.substr(kLayersPrefix.size());
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0) {
        return false;
    }
    int layer = -1;
    const auto [ptr, ec] = std::from_chars(rest.data(), rest.data() + dot, layer);
    return ec == std::errc{} && ptr == rest.data() + dot && layer >= num_layers;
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
        .scale_cols = static_cast<std::size_t>(blocks(cols)),
    };
}

class TensorLoader : public TensorReader {
public:
    using TensorReader::TensorReader;

    Bf16Matrix bf16(const std::string& name, std::int64_t rows, std::int64_t cols) {
        return {.bytes = bytes(name, DType::BF16, {rows, cols}),
                .rows = static_cast<std::size_t>(rows),
                .cols = static_cast<std::size_t>(cols)};
    }

    Fp8Matrix fp8(const std::string& name, std::int64_t rows, std::int64_t cols) {
        return {.codes = bytes(name + ".weight", DType::F8_E4M3, {rows, cols}),
                .scales = floats(name + ".weight_scale_inv", {blocks(rows), blocks(cols)}),
                .rows = static_cast<std::size_t>(rows),
                .cols = static_cast<std::size_t>(cols),
                .scale_rows = static_cast<std::size_t>(blocks(rows)),
                .scale_cols = static_cast<std::size_t>(blocks(cols))};
    }

    HcWeights hc(const std::string& prefix, const Glm5NextConfig& c) {
        const std::int64_t mix = std::int64_t{2 + c.hc_mult} * c.hc_mult;
        const std::int64_t width = c.stream_size();
        return {
            .fn = bf16(prefix + "_fn", mix, width),
            .base = floats(prefix + "_base", {mix}),
            .scale = floats(prefix + "_scale", {3}),
        };
    }

    ExpertWeights fp8_mlp(const std::string& prefix, std::int64_t hidden, std::int64_t inter) {
        return {
            .gate = fp8(prefix + "gate_proj", inter, hidden),
            .up = fp8(prefix + "up_proj", inter, hidden),
            .down = fp8(prefix + "down_proj", hidden, inter),
        };
    }
};

KdaWeights load_kda(TensorLoader& t, TensorBuffers& buffers, const std::string& p,
                    const Glm5NextConfig& c) {
    const std::int64_t hidden = c.hidden_size;
    const std::int64_t qkv = c.qkv_dim();
    const std::int64_t heads = c.linear_num_heads;
    const std::int64_t dim = c.linear_head_dim;
    const std::int64_t kernel = c.linear_conv_kernel;

    const auto q_conv = t.floats(p + "q_conv1d.weight", {qkv, 1, kernel});
    const auto k_conv = t.floats(p + "k_conv1d.weight", {qkv, 1, kernel});
    const auto v_conv = t.floats(p + "v_conv1d.weight", {qkv, 1, kernel});

    std::vector<float> fused_conv;
    fused_conv.reserve(q_conv.size() + k_conv.size() + v_conv.size());
    fused_conv.insert(fused_conv.end(), q_conv.begin(), q_conv.end());
    fused_conv.insert(fused_conv.end(), k_conv.begin(), k_conv.end());
    fused_conv.insert(fused_conv.end(), v_conv.begin(), v_conv.end());
    buffers.floats.push_back(std::move(fused_conv));
    const std::span<const float> conv_span(buffers.floats.back());

    return {
        .q_proj = t.bf16(p + "q_proj.weight", qkv, hidden),
        .k_proj = t.bf16(p + "k_proj.weight", qkv, hidden),
        .v_proj = t.bf16(p + "v_proj.weight", qkv, hidden),
        .o_proj = t.bf16(p + "o_proj.weight", hidden, qkv),
        .b_proj = t.bf16(p + "b_proj.weight", heads, hidden),
        .f_a_proj = t.bf16(p + "f_a_proj.weight", dim, hidden),
        .f_b_proj = t.bf16(p + "f_b_proj.weight", qkv, dim),
        .g_a_proj = t.bf16(p + "g_a_proj.weight", dim, hidden),
        .g_b_proj = t.bf16(p + "g_b_proj.weight", qkv, dim),
        .conv = conv_span,
        .a_log = t.floats(p + "A_log", {heads}),
        .dt_bias = t.floats(p + "dt_bias", {qkv}),
        .o_norm = t.floats(p + "o_norm.weight", {dim}),
    };
}

DsaWeights load_dsa(TensorLoader& t, const std::string& p, const Glm5NextConfig& c) {
    const std::int64_t hidden = c.hidden_size;
    const std::int64_t heads = c.num_heads;
    const std::int64_t q_lora = c.q_lora_rank;
    const std::int64_t kv_lora = c.kv_lora_rank;
    const std::int64_t qk_dim = c.qk_nope_head_dim;
    const std::int64_t v_dim = c.v_head_dim;
    const std::int64_t idx_heads = c.index_heads;
    const std::int64_t idx_dim = c.index_head_dim;
    const std::int64_t kpool = c.index_kpool;

    return {
        .q_a_proj = t.fp8(p + "q_a_proj", q_lora, hidden),
        .q_a_layernorm = t.floats(p + "q_a_layernorm.weight", {q_lora}),
        .q_b_proj = t.fp8(p + "q_b_proj", heads * qk_dim, q_lora),
        .kv_a_proj = t.fp8(p + "kv_a_proj_with_mqa", kv_lora, hidden),
        .kv_a_layernorm = t.floats(p + "kv_a_layernorm.weight", {kv_lora}),
        .kv_b_proj = t.bf16(p + "kv_b_proj.weight", heads * (qk_dim + v_dim), kv_lora),
        .o_proj = t.fp8(p + "o_proj", hidden, heads * v_dim),
        .indexer_wq_b = t.bf16(p + "indexer.wq_b.weight", idx_heads * idx_dim, q_lora),
        .indexer_wk = t.bf16(p + "indexer.wk.weight", idx_dim, hidden),
        .indexer_k_norm_weight = t.floats(p + "indexer.k_norm.weight", {idx_dim}),
        .indexer_k_norm_bias = t.floats(p + "indexer.k_norm.bias", {idx_dim}),
        .indexer_weights_proj = t.bf16(p + "indexer.weights_proj.weight", idx_heads, hidden),
        .indexer_compress_gate = t.bf16(p + "indexer.index_kpool_compress_gate", idx_dim, hidden),
        .indexer_compress_ape = t.floats(p + "indexer.index_kpool_compress_ape", {kpool, idx_dim}),
    };
}

MoeWeights load_moe(TensorLoader& t, const std::string& p, const Glm5NextConfig& c, int layer,
                    const RepackedExperts* repacked) {
    const std::int64_t hidden = c.hidden_size;
    const std::int64_t inter = c.moe_intermediate_size;
    const std::int64_t shared = c.shared_intermediate_size();
    MoeWeights w{
        .router = t.bf16(p + "gate.weight", c.num_experts, hidden),
        .router_bias = t.floats(p + "gate.e_score_correction_bias", {c.num_experts}),
        .experts = {},
        .shared_expert = t.fp8_mlp(p + "shared_experts.", hidden, shared),
    };
    w.experts.reserve(static_cast<std::size_t>(c.num_experts));
    for (int e = 0; e < c.num_experts; ++e) {
        if (repacked != nullptr) {
            w.experts.push_back({
                .gate = repacked_matrix(*repacked, layer, e, 0, inter, hidden),
                .up = repacked_matrix(*repacked, layer, e, 2, inter, hidden),
                .down = repacked_matrix(*repacked, layer, e, 4, hidden, inter),
            });
            continue;
        }
        w.experts.push_back(t.fp8_mlp(std::format("{}experts.{}.", p, e), hidden, inter));
    }
    return w;
}

} // namespace

experts::RepackSpec repack_spec(const Glm5NextConfig& config) {
    experts::RepackSpec spec;
    spec.num_layers = config.num_layers;
    spec.num_experts = config.num_experts;
    for (int layer = 0; layer < config.num_layers; ++layer) {
        if (config.is_moe(layer)) {
            spec.expert_layers.push_back(layer);
        }
    }
    spec.part_names.assign(kExpertParts.begin(), kExpertParts.end());
    spec.expert_tensor_name = [](int layer, int expert, std::string_view part) {
        return std::format("{}layers.{}.mlp.experts.{}.{}", kTextPrefix, layer, expert, part);
    };
    const int num_layers = config.num_layers;
    spec.leave_out = [num_layers](std::string_view name) {
        return name.starts_with(kVisionPrefix) || name.starts_with(kMtpPrefix) ||
               is_extra_layer(name, num_layers);
    };
    return spec;
}

Result<RepackedExperts> RepackedExperts::open(const std::filesystem::path& dir,
                                              const Glm5NextConfig& config) {
    auto index = experts::read_expert_index(dir / "experts.json");
    if (!index) {
        return forward_error(index);
    }
    std::vector<int> expected_layers;
    for (int layer = 0; layer < config.num_layers; ++layer) {
        if (config.is_moe(layer)) {
            expected_layers.push_back(layer);
        }
    }
    if (index->layers.size() != expected_layers.size()) {
        return fail(ErrorCode::Format, "{}: {} MoE layers, the config has {}", dir.string(),
                    index->layers.size(), expected_layers.size());
    }
    RepackedExperts repacked;
    repacked.layer_to_index_.assign(static_cast<std::size_t>(config.num_layers), -1);
    const auto expected = stored_parts(config);
    for (std::size_t i = 0; i < index->layers.size(); ++i) {
        const experts::ExpertLayer& layer = index->layers[i];
        if (layer.layer != expected_layers[i]) {
            return fail(ErrorCode::Format, "{}: entry {} of experts.json is layer {}, expected {}",
                        dir.string(), i, layer.layer, expected_layers[i]);
        }
        if (layer.num_experts != config.num_experts) {
            return fail(ErrorCode::Format, "{}: layer {} has {} experts, the config has {}",
                        dir.string(), layer.layer, layer.num_experts, config.num_experts);
        }
        for (std::size_t p = 0; p < kExpertParts.size(); ++p) {
            const experts::ExpertPart* part = layer.find_part(kExpertParts[p]);
            if (part == nullptr || part->dtype != expected[p].dtype ||
                part->shape != expected[p].shape ||
                (i > 0 &&
                 (part->offset != repacked.offsets_[p] || part->size != repacked.sizes_[p]))) {
                return fail(ErrorCode::Format, "{}: layer {} has no part {} of the expected shape",
                            dir.string(), layer.layer, kExpertParts[p]);
            }
            repacked.offsets_[p] = part->offset;
            repacked.sizes_[p] = part->size;
        }
        repacked.layer_to_index_[static_cast<std::size_t>(layer.layer)] = static_cast<int>(i);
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

int RepackedExperts::expert_layer_index(int layer) const {
    if (layer < 0 || static_cast<std::size_t>(layer) >= layer_to_index_.size()) {
        return -1;
    }
    return layer_to_index_[static_cast<std::size_t>(layer)];
}

std::span<const std::uint8_t> RepackedExperts::part(int layer, int expert, std::size_t part) const {
    const int idx = expert_layer_index(layer);
    assert(idx >= 0 && part < kExpertParts.size());
    const auto record =
        index_.layers[static_cast<std::size_t>(idx)].offsets[static_cast<std::size_t>(expert)];
    const auto bytes = data_.bytes().subspan(record + offsets_[part], sizes_[part]);
    return {reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()};
}

Result<LayerWeightStore> LayerWeightStore::load(const TensorLookup& lookup,
                                                const Glm5NextConfig& config, int layer,
                                                FileMaps* maps, const RepackedExperts* experts) {
    if (layer < 0 || layer >= config.num_layers) {
        return fail(ErrorCode::InvalidArgument, "layer {} is out of range [0, {})", layer,
                    config.num_layers);
    }
    LayerWeightStore store;
    const std::string layer_prefix = std::format("{}layers.{}.", kTextPrefix, layer);
    TensorLoader t(lookup, store.buffers_, layer_prefix, maps);

    store.weights_.attn_hc = t.hc("hc_attn", config);
    store.weights_.ffn_hc = t.hc("hc_ffn", config);
    store.weights_.input_layernorm = t.floats("input_layernorm.weight", {config.hidden_size});
    store.weights_.post_attention_layernorm =
        t.floats("post_attention_layernorm.weight", {config.hidden_size});

    if (config.attention_kind(layer) == AttentionKind::Kda) {
        store.weights_.kda = load_kda(t, store.buffers_, "self_attn.", config);
    } else {
        store.weights_.dsa = load_dsa(t, "self_attn.", config);
    }

    if (config.is_moe(layer)) {
        store.weights_.moe = load_moe(t, "mlp.", config, layer, experts);
    } else {
        store.weights_.dense_mlp = t.fp8_mlp("mlp.", config.hidden_size, config.intermediate_size);
    }

    if (t.error()) {
        return std::unexpected(*t.error());
    }
    return store;
}

Result<ModelWeightStore> ModelWeightStore::load(const TensorLookup& lookup,
                                                const Glm5NextConfig& config, FileMaps* maps) {
    ModelWeightStore store;
    TensorLoader text(lookup, store.buffers_, std::string(kTextPrefix), maps);
    store.weights_.embed = text.bf16("embed_tokens.weight", config.vocab_size, config.hidden_size);
    store.weights_.norm = text.floats("norm.weight", {config.hidden_size});
    if (text.error()) {
        return std::unexpected(*text.error());
    }
    TensorLoader root(lookup, store.buffers_, "", maps);
    store.weights_.head = root.bf16("lm_head.weight", config.vocab_size, config.hidden_size);
    if (root.error()) {
        return std::unexpected(*root.error());
    }
    return store;
}

} // namespace macinfer::glm5_next
