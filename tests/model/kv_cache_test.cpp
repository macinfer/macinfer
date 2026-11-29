// Tests for the KV cache: sizes, the ring of the sliding-window layers, positions and
// limits. A CPU stand-in for the kernels writes and reads the real shared buffers.
#include <gtest/gtest.h>

#include <algorithm>

#include <cstring>
#include <random>

#include "model/kv_cache.hpp"

namespace macinfer {
namespace {

// gpt-oss-20b: 24 layers, sliding window of 128 on the even layers, 8 KV heads of 64.
std::vector<KvLayerSpec> gpt_oss_like(int layers = 24) {
    std::vector<KvLayerSpec> specs;
    specs.reserve(static_cast<std::size_t>(layers));
    for (int l = 0; l < layers; ++l) {
        specs.push_back({.kv_heads = 8, .head_dim = 64, .window = l % 2 == 0 ? 128 : 0});
    }
    return specs;
}

metal::Device device() {
    auto created = metal::Device::create_default();
    if (!created) {
        throw std::runtime_error(created.error().describe());
    }
    return std::move(*created);
}

TEST(KvCache, SizesAndAddresses) {
    const auto gpu = device();
    auto cache = KvCache::create(gpu, gpt_oss_like(),
                                 {.max_context = 4096, .max_chunk = 512, .dtype = DType::BF16});
    ASSERT_TRUE(cache) << cache.error().describe();
    EXPECT_EQ(cache->num_layers(), 24);
    EXPECT_EQ(cache->capacity(0), 127 + 512) << "sliding: window - 1 + max_chunk rows";
    EXPECT_EQ(cache->capacity(1), 4096) << "full: the whole context";
    EXPECT_EQ(cache->row_bytes(0), 8u * 64u * 2u);
    // 12 full and 12 sliding layers, keys and values.
    EXPECT_EQ(cache->total_bytes(), 12u * (4096u + 639u) * 1024u * 2u);
    EXPECT_EQ(KvCache::bytes_needed(gpt_oss_like(), cache->config()), cache->total_bytes());
    EXPECT_EQ(cache->residency().allocation_count(), 24u);
    EXPECT_EQ(cache->keys_address(1), cache->buffer(1)->gpuAddress());
    EXPECT_EQ(cache->values_address(1) - cache->keys_address(1), 4096u * 1024u);
    EXPECT_EQ(cache->buffer(3)->length(), 2u * 4096u * 1024u);

    // A short context needs no ring: the sliding layers then hold the whole context too.
    auto small = KvCache::create(gpu, gpt_oss_like(2), {.max_context = 300, .max_chunk = 512});
    ASSERT_TRUE(small);
    EXPECT_EQ(small->capacity(0), 300);
}

TEST(KvCache, RowsRoundUpToTheirMultipleAndStartAtZero) {
    // The GPU runner asks for a multiple of 64 rows, the key tile of the tiled prompt
    // attention (ADR-039). The ring of 639 rows becomes 640, and a full layer of 4,000
    // rows becomes 4,032.
    const auto gpu = device();
    auto cache = KvCache::create(
        gpu, gpt_oss_like(2),
        {.max_context = 4000, .max_chunk = 512, .row_multiple = 64, .dtype = DType::F32});
    ASSERT_TRUE(cache) << cache.error().describe();
    EXPECT_EQ(cache->capacity(0), 640);
    EXPECT_EQ(cache->capacity(1), 4032);
    // No row holds a position yet, and every byte is zero, so a read of any row is finite.
    for (int layer = 0; layer < 2; ++layer) {
        const auto* bytes = static_cast<const std::byte*>(cache->buffer(layer)->contents());
        const auto length = cache->buffer(layer)->length();
        EXPECT_TRUE(
            std::all_of(bytes, bytes + length, [](std::byte b) { return b == std::byte{0}; }))
            << "layer " << layer;
    }
    // The length limit stays max_context.
    EXPECT_TRUE(cache->check_append(512));
}

TEST(KvCache, WindowFollowsTransformers) {
    const auto gpu = device();
    auto cache = KvCache::create(gpu, gpt_oss_like(2), {.max_context = 1024, .max_chunk = 64});
    ASSERT_TRUE(cache);
    // Key k is visible from query q when k > q - 128: q itself and the 127 before it.
    EXPECT_EQ(cache->first_visible(0, 0), 0);
    EXPECT_EQ(cache->first_visible(0, 127), 0);
    EXPECT_EQ(cache->first_visible(0, 128), 1);
    EXPECT_EQ(cache->first_visible(0, 1000), 873);
    EXPECT_EQ(cache->first_visible(1, 1000), 0) << "a full layer sees everything";
}

TEST(KvCache, RingNeverOverwritesAVisibleRow) {
    // Passes of random length up to max_chunk, from position 0 to the end of the context.
    // In each pass, every position that a new token can see must have its own row.
    const auto gpu = device();
    auto cache = KvCache::create(gpu, gpt_oss_like(2), {.max_context = 5000, .max_chunk = 100});
    ASSERT_TRUE(cache);
    std::mt19937_64 rng(9); // NOLINT(bugprone-random-generator-seed): repeatable failures
    std::uniform_int_distribution<std::int64_t> chunk(1, 100);
    while (cache->length() < 5000) {
        const std::int64_t start = cache->length();
        const std::int64_t n = std::min(chunk(rng), 5000 - start);
        const std::int64_t first = cache->first_visible(0, start);
        std::vector<bool> used(static_cast<std::size_t>(cache->capacity(0)), false);
        for (std::int64_t p = first; p < start + n; ++p) {
            const auto row = static_cast<std::size_t>(cache->row(0, p));
            ASSERT_FALSE(used[row]) << "position " << p << " shares row " << row;
            used[row] = true;
        }
        ASSERT_TRUE(cache->advance(n));
    }
}

TEST(KvCache, CpuStandInForTheKernels) {
    // Writes each position's number into its key and value rows, pass by pass, the way the
    // kernels will. Then every position that the last token sees must still hold its own
    // number in both layers.
    const auto gpu = device();
    auto cache = KvCache::create(gpu, gpt_oss_like(2),
                                 {.max_context = 2000, .max_chunk = 50, .dtype = DType::F32});
    ASSERT_TRUE(cache);
    const auto put = [](std::byte* row, std::int64_t value, std::uint64_t bytes) {
        for (std::uint64_t i = 0; i < bytes; i += sizeof(float)) {
            const auto f = static_cast<float>(value);
            std::memcpy(row + i, &f, sizeof f);
        }
    };
    while (cache->length() < 2000) {
        const std::int64_t start = cache->length();
        const std::int64_t n = std::min<std::int64_t>(37, 2000 - start);
        for (int l = 0; l < 2; ++l) {
            for (std::int64_t p = start; p < start + n; ++p) {
                put(cache->keys(l, p), p, cache->row_bytes(l));
                put(cache->values(l, p), -p, cache->row_bytes(l));
            }
        }
        ASSERT_TRUE(cache->advance(n));
    }
    const std::int64_t last = cache->length() - 1;
    for (int l = 0; l < 2; ++l) {
        for (std::int64_t p = cache->first_visible(l, last); p <= last; ++p) {
            float key = 0;
            float value = 0;
            std::memcpy(&key, cache->keys(l, p) + cache->row_bytes(l) - sizeof(float), sizeof key);
            std::memcpy(&value, cache->values(l, p), sizeof value);
            ASSERT_EQ(key, static_cast<float>(p)) << "layer " << l;
            ASSERT_EQ(value, static_cast<float>(-p)) << "layer " << l;
        }
    }
}

TEST(KvCache, Limits) {
    const auto gpu = device();
    auto cache = KvCache::create(gpu, gpt_oss_like(2), {.max_context = 100, .max_chunk = 40});
    ASSERT_TRUE(cache);
    EXPECT_FALSE(cache->check_append(0));
    EXPECT_FALSE(cache->check_append(41)) << "more than max_chunk";
    EXPECT_TRUE(cache->advance(40));
    EXPECT_TRUE(cache->advance(40));
    auto full = cache->advance(21);
    ASSERT_FALSE(full) << "past max_context";
    EXPECT_EQ(full.error().code, ErrorCode::OutOfMemory);
    EXPECT_EQ(cache->length(), 80) << "a failed advance changes nothing";
    cache->reset();
    EXPECT_EQ(cache->length(), 0);

    EXPECT_FALSE(KvCache::create(gpu, gpt_oss_like(1), {.max_context = 0, .max_chunk = 1}));
    EXPECT_FALSE(KvCache::create(gpu, gpt_oss_like(1),
                                 {.max_context = 10, .max_chunk = 1, .dtype = DType::I8}));
    EXPECT_FALSE(KvCache::create(gpu, {{.kv_heads = 0, .head_dim = 64, .window = 0}},
                                 {.max_context = 10, .max_chunk = 1}));
}

} // namespace
} // namespace macinfer
