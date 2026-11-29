#include "model/gpt_oss/loaded_model.hpp"

#include <algorithm>
#include <optional>
#include <string_view>

#include "experts/expert_file.hpp"

namespace macinfer::gpt_oss {
namespace {

constexpr std::string_view kExpertPrefix = "mlp.experts.";

// The part name of an expert tensor: "model.layers.3.mlp.experts.down_proj_bias" gives
// "down_proj_bias".
std::string_view expert_part(std::string_view tensor) {
    const auto at = tensor.find(kExpertPrefix);
    return at == std::string_view::npos ? std::string_view{}
                                        : tensor.substr(at + kExpertPrefix.size());
}

} // namespace

Result<LoadedModel> load_model(const metal::Device& device, const std::filesystem::path& model_dir,
                               const ModelLoadOptions& options) {
    auto config = GptOssConfig::load(model_dir / "config.json");
    if (!config) {
        return forward_error(config);
    }
    const auto repacked = options.repacked.empty() ? model_dir / "macinfer" : options.repacked;
    auto weights = WeightStore::load(device, repacked / "fixed.safetensors");
    if (!weights) {
        return forward_error(weights, "the fixed weights");
    }
    auto kv = KvCache::create(device, kv_layers(*config),
                              {.max_context = options.max_context,
                               .max_chunk = std::max<std::int64_t>(1, options.max_chunk),
                               .row_multiple = options.kv_row_multiple,
                               .dtype = DType::F32});
    if (!kv) {
        return forward_error(kv);
    }
    auto index = experts::read_expert_index(repacked / "experts.json");
    if (!index) {
        return forward_error(index);
    }

    // Byte sizes for the plan: fixed tensors from the weight store, expert tensors from the
    // repack index (one expert's part times the number of experts).
    const auto& fixed = *weights;
    const auto& layers = index->layers;
    const TensorBytes tensor_bytes = [&](std::string_view name) -> std::optional<std::uint64_t> {
        if (const auto* tensor = fixed.find(name)) {
            return tensor->size;
        }
        const auto part = expert_part(name);
        for (const auto& layer : layers) {
            if (name.starts_with(layer_tensor(layer.layer, kExpertPrefix))) {
                if (const auto* found = layer.find_part(part)) {
                    return found->size * static_cast<std::uint64_t>(layer.num_experts);
                }
            }
        }
        return std::nullopt;
    };
    auto plan = decode_plan(*config, tensor_bytes, options.plan);
    if (!plan) {
        return forward_error(plan);
    }

    // The expert pool: as asked, or what is left of the GPU working set after the fixed
    // weights, the KV cache, the runner's work buffers and 1 GiB of margin, and never more
    // than all experts. The work buffers grow with the prompt pass (ADR-040).
    std::uint64_t pool = options.expert_cache_bytes;
    if (pool == 0) {
        const std::uint64_t budget = device.info().recommended_max_working_set;
        const std::uint64_t workspace =
            options.workspace_bytes ? options.workspace_bytes(*config, *plan) : 0;
        const std::uint64_t used =
            weights->total_bytes() + kv->total_bytes() + workspace + (std::uint64_t{1} << 30U);
        pool = budget > used ? budget - used : 0;
    }
    pool = std::min(pool, index->total_bytes());
    const std::uint64_t minimum =
        index->slot_size() * static_cast<std::uint64_t>(2 * config->experts_per_token);
    if (pool < minimum) {
        return fail(ErrorCode::OutOfMemory,
                    "the expert cache of {} bytes is below {} bytes, two steps of experts", pool,
                    minimum);
    }
    experts::StoreConfig store_config;
    store_config.pool_bytes = pool;
    store_config.prefetch_reserve = options.prefetch_reserve_steps * config->experts_per_token;
    store_config.reader = options.reader;
    auto store = experts::ExpertStore::open(device, repacked, store_config);
    if (!store) {
        return forward_error(store);
    }

    auto rope = yarn_rope(*config);
    if (!rope) {
        return forward_error(rope);
    }
    return LoadedModel{.config = std::move(*config),
                       .weights = std::move(*weights),
                       .kv = std::move(*kv),
                       .store = std::move(*store),
                       .rope = std::move(*rope),
                       .plan = std::move(*plan)};
}

} // namespace macinfer::gpt_oss
