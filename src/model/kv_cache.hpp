// The key-value cache of attention (design doc: Kernels, "Attention"; Expert streaming,
// "Pool size", which counts the KV state).
//
// Attention at position p reads the key and the value vector of every earlier position
// that p may see. Those vectors come out of the layer once, when that token passes through
// it, and the cache keeps them, so no token is ever computed twice.
//
// Each layer has one shared buffer, keys first, then values:
//
//     keys    [capacity][kv_heads][head_dim]
//     values  [capacity][kv_heads][head_dim]
//
// Position p lives in row p mod capacity, in every layer.
//
// A full-attention layer sees all earlier positions, so its capacity is the whole context
// and its rows never wrap. A sliding-window layer sees only the last `window` positions,
// itself included. Its rows form a ring: a row is reused once its position has left every
// window that can still look at it. In one pass of n new tokens, the first new token looks
// back window - 1 positions, and the pass writes all n new rows before attention runs. So
// the ring needs window - 1 + max_chunk rows. For gpt-oss (window 128, chunks of up to 512
// tokens) that is 639 rows, where a full layer at 131,072 tokens needs 131,072.
//
// With row_multiple, every layer's rows round up to a multiple of it. The tiled prompt
// attention reads 64 rows at a time straight from the cache, so with a multiple of 64 no
// tile crosses the end of a ring or of a buffer (ADR-039). The extra rows hold no position
// at first, and a ring uses them like the others.
//
// The cache holds one sequence. length() is the number of positions written so far, and
// the next token gets position length().
#pragma once

#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/error.hpp"
#include "core/tensor_view.hpp"
#include "metal/device.hpp"
#include "metal/residency.hpp"

namespace macinfer {

struct KvLayerSpec {
    int kv_heads = 0;
    int head_dim = 0;
    std::int64_t window = 0; // 0: full attention
};

struct KvCacheConfig {
    std::int64_t max_context = 0;  // the most positions in one sequence
    std::int64_t max_chunk = 0;    // the most new tokens in one pass
    std::int64_t row_multiple = 1; // each layer's rows round up to a multiple of this
    DType dtype = DType::BF16;     // F16, BF16 or F32
};

class KvCache {
public:
    static Result<KvCache> create(const metal::Device& device, std::vector<KvLayerSpec> layers,
                                  const KvCacheConfig& config);

    // The rows of one layer, and the bytes of the whole cache, before any allocation.
    static std::int64_t capacity_for(const KvLayerSpec& layer, const KvCacheConfig& config);
    static std::uint64_t bytes_needed(const std::vector<KvLayerSpec>& layers,
                                      const KvCacheConfig& config);

    std::int64_t length() const { return length_; }
    // Checks that the next `tokens` positions fit: at most max_chunk of them, and the
    // sequence stays within max_context.
    Status check_append(std::int64_t tokens) const;
    // Marks `tokens` more positions as written, after the GPU has written them.
    Status advance(std::int64_t tokens);
    // Starts a new sequence. The memory keeps its old bytes. The tiled prompt attention reads
    // them, but gives them a weight of 0. The bytes start at zero, so they are always finite.
    void reset() { length_ = 0; }

    // The first position that a token at `position` can see in this layer.
    std::int64_t first_visible(int layer, std::int64_t position) const;
    std::int64_t capacity(int layer) const { return at(layer).capacity; }
    std::int64_t row(int layer, std::int64_t position) const {
        return position % at(layer).capacity;
    }
    std::uint64_t row_bytes(int layer) const { return at(layer).row_bytes; }

    // For the kernels: the buffer, and the GPU addresses of the key rows and value rows.
    MTL::Buffer* buffer(int layer) const { return at(layer).buffer.get(); }
    std::uint64_t keys_address(int layer) const { return buffer(layer)->gpuAddress(); }
    std::uint64_t values_address(int layer) const {
        return keys_address(layer) + values_offset(layer);
    }
    // For tests and the CPU reference: the row of one position.
    std::byte* keys(int layer, std::int64_t position) const;
    std::byte* values(int layer, std::int64_t position) const;

    int num_layers() const { return static_cast<int>(layers_.size()); }
    const KvCacheConfig& config() const { return config_; }
    std::uint64_t total_bytes() const;
    metal::ResidencySet& residency() { return residency_; }

private:
    struct Layer {
        KvLayerSpec spec;
        std::int64_t capacity = 0;
        std::uint64_t row_bytes = 0;
        NS::SharedPtr<MTL::Buffer> buffer;
    };

    KvCache(metal::ResidencySet residency, KvCacheConfig config)
        : residency_(std::move(residency)), config_(config) {}

    const Layer& at(int layer) const { return layers_[static_cast<std::size_t>(layer)]; }
    std::uint64_t values_offset(int layer) const {
        return static_cast<std::uint64_t>(at(layer).capacity) * at(layer).row_bytes;
    }

    metal::ResidencySet residency_;
    KvCacheConfig config_;
    std::vector<Layer> layers_;
    std::int64_t length_ = 0;
};

} // namespace macinfer
