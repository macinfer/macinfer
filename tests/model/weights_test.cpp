// Tests for the fixed-weight loader and the gpt-oss bindings: bytes land in GPU memory
// unchanged, shapes are checked against config.json, and the decode byte budget of the
// real gpt-oss-20b matches the design doc.
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "metal/foundation.hpp"
#include "model/gpt_oss/config.hpp"
#include "model/gpt_oss/weights.hpp"
#include "model/synthetic_gpt_oss.hpp"
#include "model/weights.hpp"
#include "test_support.hpp"

namespace macinfer::gpt_oss {
namespace {

class WeightsTest : public ::testing::Test {
protected:
    void SetUp() override {
        test::write_synthetic_gpt_oss(model_.path());
        auto config = GptOssConfig::load(model_ / "config.json");
        ASSERT_TRUE(config);
        config_ = *config;
        auto checkpoint = Checkpoint::open(model_.path());
        ASSERT_TRUE(checkpoint);
        ASSERT_TRUE(experts::repack(*checkpoint, repack_spec(config_), repacked_.path()));
        auto device = metal::Device::create_default();
        ASSERT_TRUE(device);
        device_.emplace(std::move(*device));
    }

    test::TempDir model_;
    test::TempDir repacked_;
    GptOssConfig config_;
    std::optional<metal::Device> device_;
};

TEST_F(WeightsTest, LoadBindAndCheckBytes) {
    const metal::ScopedPool pool;
    auto store = WeightStore::load(*device_, repacked_ / "fixed.safetensors");
    ASSERT_TRUE(store) << store.error().describe();
    EXPECT_EQ(store->tensor_count(), 2u * 19 + 3 - 2 * 6);

    auto weights = bind_weights(*store, config_);
    ASSERT_TRUE(weights) << weights.error().describe();
    ASSERT_EQ(weights->layers.size(), 2u);
    const WeightTensor* q = weights->layers[1].q_weight;
    EXPECT_EQ(q->shape, (std::vector<std::int64_t>{64, 64}));
    EXPECT_EQ(q->gpu_address() % WeightStore::kAlignment, 0u);
    const auto bytes = q->bytes();
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        ASSERT_EQ(bytes[i], test::pattern_byte("model.layers.1.self_attn.q_proj.weight", i));
    }
}

TEST_F(WeightsTest, SmallBufferLimitSplitsIntoSeveralBuffers) {
    const metal::ScopedPool pool;
    // The embedding is 64 x 64 BF16 = 8 KiB, so 16 KiB buffers need several of them.
    auto store =
        WeightStore::load(*device_, repacked_ / "fixed.safetensors", std::uint64_t{16} * 1024);
    ASSERT_TRUE(store) << store.error().describe();
    EXPECT_GT(store->buffer_count(), 1u);
    EXPECT_TRUE(bind_weights(*store, config_));
}

TEST_F(WeightsTest, WrongConfigIsCaught) {
    const metal::ScopedPool pool;
    auto store = WeightStore::load(*device_, repacked_ / "fixed.safetensors");
    ASSERT_TRUE(store);
    GptOssConfig wrong = config_;
    wrong.hidden_size = 128;
    auto weights = bind_weights(*store, wrong);
    ASSERT_FALSE(weights);
    EXPECT_EQ(weights.error().code, ErrorCode::Format);
}

// The design doc's speed roadmap estimates about 3.7 GB per decode token for gpt-oss-20b:
// 1.27 GB experts, 1.27 GB attention and 1.16 GB output layer. This checks those numbers
// against the real headers.
TEST(DecodeByteBudget, RealGptOss) {
    const auto dir = test::model_dir("gpt-oss-20b");
    if (!std::filesystem::exists(dir / "headers") ||
        !std::filesystem::exists(dir / "config.json")) {
        GTEST_SKIP() << "no gpt-oss-20b headers or config";
    }
    auto config = GptOssConfig::load(dir / "config.json");
    ASSERT_TRUE(config);
    std::map<std::string, std::uint64_t, std::less<>> sizes;
    for (const auto& item : std::filesystem::directory_iterator(dir / "headers")) {
        const auto root = nlohmann::json::parse(*read_text_file(item.path()));
        for (const auto& [name, value] : root.items()) {
            const auto offsets = value["data_offsets"].get<std::vector<std::uint64_t>>();
            sizes[name] = offsets[1] - offsets[0];
        }
    }
    auto budget = decode_byte_budget(*config, [&](std::string_view name) {
        const auto it = sizes.find(name);
        return it == sizes.end() ? std::nullopt : std::optional<std::uint64_t>(it->second);
    });
    ASSERT_TRUE(budget) << budget.error().describe();
    EXPECT_EQ(budget->experts, 24u * 4 * 13'236'480);
    EXPECT_NEAR(static_cast<double>(budget->attention) / 1e9, 1.27, 0.01);
    EXPECT_NEAR(static_cast<double>(budget->lm_head) / 1e9, 1.16, 0.01);
    EXPECT_NEAR(static_cast<double>(budget->total()) / 1e9, 3.70, 0.01);
}

} // namespace
} // namespace macinfer::gpt_oss
