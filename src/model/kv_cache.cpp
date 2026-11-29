#include "model/kv_cache.hpp"

#include <algorithm>
#include <cstring>
#include <format>

namespace macinfer {

Result<KvCache> KvCache::create(const metal::Device& device, std::vector<KvLayerSpec> layers,
                                const KvCacheConfig& config) {
    if (config.max_context <= 0 || config.max_chunk <= 0) {
        return fail(ErrorCode::InvalidArgument, "max_context {} and max_chunk {} must be positive",
                    config.max_context, config.max_chunk);
    }
    if (config.dtype != DType::F16 && config.dtype != DType::BF16 && config.dtype != DType::F32) {
        return fail(ErrorCode::Unsupported, "KV cache dtype {} is not F16, BF16 or F32",
                    dtype_name(config.dtype));
    }
    auto residency = metal::ResidencySet::create(device, "kv cache", layers.size());
    if (!residency) {
        return forward_error(residency);
    }
    KvCache cache(std::move(*residency), config);
    const std::uint64_t element_bytes = dtype_bits(config.dtype) / 8;

    for (std::size_t l = 0; l < layers.size(); ++l) {
        const KvLayerSpec& spec = layers[l];
        if (spec.kv_heads <= 0 || spec.head_dim <= 0 || spec.window < 0) {
            return fail(ErrorCode::InvalidArgument,
                        "layer {}: kv_heads {}, head_dim {} and window {} are not valid", l,
                        spec.kv_heads, spec.head_dim, spec.window);
        }
        Layer layer;
        layer.spec = spec;
        layer.capacity = capacity_for(spec, config);
        layer.row_bytes = static_cast<std::uint64_t>(spec.kv_heads) *
                          static_cast<std::uint64_t>(spec.head_dim) * element_bytes;
        const std::uint64_t bytes =
            2 * static_cast<std::uint64_t>(layer.capacity) * layer.row_bytes;
        auto buffer = device.new_shared_buffer(static_cast<std::size_t>(bytes),
                                               std::format("kv cache layer {}", l));
        if (!buffer) {
            return forward_error(buffer, std::format("kv cache layer {}", l));
        }
        // Rows that no token wrote must hold finite values: the tiled prompt attention reads
        // whole tiles of rows and gives such rows a weight of 0, and 0 times NaN is NaN.
        std::memset((*buffer)->contents(), 0, static_cast<std::size_t>(bytes));
        layer.buffer = std::move(*buffer);
        cache.residency_.add(layer.buffer.get());
        cache.layers_.push_back(std::move(layer));
    }
    cache.residency_.commit();
    cache.residency_.request_residency();
    return cache;
}

std::int64_t KvCache::capacity_for(const KvLayerSpec& layer, const KvCacheConfig& config) {
    const std::int64_t rows =
        layer.window == 0 ? config.max_context
                          : std::min(layer.window - 1 + config.max_chunk, config.max_context);
    const std::int64_t multiple = std::max<std::int64_t>(1, config.row_multiple);
    return (rows + multiple - 1) / multiple * multiple;
}

std::uint64_t KvCache::bytes_needed(const std::vector<KvLayerSpec>& layers,
                                    const KvCacheConfig& config) {
    std::uint64_t total = 0;
    for (const auto& layer : layers) {
        total += 2 * static_cast<std::uint64_t>(capacity_for(layer, config)) *
                 static_cast<std::uint64_t>(layer.kv_heads) *
                 static_cast<std::uint64_t>(layer.head_dim) * dtype_bits(config.dtype) / 8;
    }
    return total;
}

Status KvCache::check_append(std::int64_t tokens) const {
    if (tokens <= 0 || tokens > config_.max_chunk) {
        return fail(ErrorCode::InvalidArgument, "a pass of {} tokens; the limit is 1 to {}", tokens,
                    config_.max_chunk);
    }
    if (length_ + tokens > config_.max_context) {
        return fail(ErrorCode::OutOfMemory,
                    "the sequence would reach {} positions; the KV cache holds {}",
                    length_ + tokens, config_.max_context);
    }
    return {};
}

Status KvCache::advance(std::int64_t tokens) {
    if (auto ok = check_append(tokens); !ok) {
        return ok;
    }
    length_ += tokens;
    return {};
}

std::int64_t KvCache::first_visible(int layer, std::int64_t position) const {
    // transformers: key position k is visible when k > q - window, so the window holds the
    // query itself and the window - 1 positions before it.
    const std::int64_t window = at(layer).spec.window;
    return window == 0 ? 0 : std::max<std::int64_t>(0, position - window + 1);
}

std::byte* KvCache::keys(int layer, std::int64_t position) const {
    return static_cast<std::byte*>(buffer(layer)->contents()) +
           static_cast<std::uint64_t>(row(layer, position)) * row_bytes(layer);
}

std::byte* KvCache::values(int layer, std::int64_t position) const {
    return keys(layer, position) + values_offset(layer);
}

std::uint64_t KvCache::total_bytes() const {
    std::uint64_t total = 0;
    for (const auto& layer : layers_) {
        total += 2 * static_cast<std::uint64_t>(layer.capacity) * layer.row_bytes;
    }
    return total;
}

} // namespace macinfer
