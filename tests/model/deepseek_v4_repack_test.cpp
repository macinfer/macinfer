// Tests for the repack of DeepSeek-V4 (ADR-046): on the small 4-layer model, the repack
// and its byte check, the record layout, and the whole model run from the repack. The
// repack only moves bytes, so the model gives the same logits from the repack as from the
// checkpoint, bit for bit. With the real repack in models/deepseek-v4-flash-0731/macinfer,
// one more test compares records of the real model with the checkpoint.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <vector>

#include "core/safetensors.hpp"
#include "experts/expert_file.hpp"
#include "experts/repack.hpp"
#include "model/deepseek_v4/model.hpp"
#include "model/deepseek_v4/weights.hpp"
#include "model/deepseek_v4_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::deepseek_v4 {
namespace {

// The logits of each pass of the fixture's run: a 30-token prompt, then 6 decode steps.
std::vector<float> run_model(Model& model, std::span<const std::int32_t> ids) {
    std::vector<float> logits;
    std::vector<float> pass(static_cast<std::size_t>(model.config().vocab_size));
    for (std::size_t first = 0; first < ids.size();) {
        const std::size_t count = first == 0 ? 30 : 1;
        const auto status =
            model.forward(ids.subspan(first, count), static_cast<std::int64_t>(first), pass);
        EXPECT_TRUE(status) << status.error().describe();
        logits.insert(logits.end(), pass.begin(), pass.end());
        first += count;
    }
    return logits;
}

class DeepseekV4Repack : public ::testing::Test {
protected:
    void SetUp() override {
        // The fixture folder holds other safetensors files too, so the small model gets a
        // folder of its own.
        std::filesystem::copy_file(test::fixture("deepseek_v4/small_model.safetensors"),
                                   model_ / "model.safetensors");
        auto checkpoint = Checkpoint::open(model_.path());
        ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
        checkpoint_.emplace(std::move(*checkpoint));
    }

    test::TempDir model_;
    test::TempDir out_;
    DeepseekV4Config config_ = test::small_v4_config();
    std::optional<Checkpoint> checkpoint_;
};

TEST_F(DeepseekV4Repack, RecordsHoldTheSixPartsInOrder) {
    const auto spec = repack_spec(config_);
    auto stats = experts::repack(*checkpoint_, spec, out_.path());
    ASSERT_TRUE(stats) << stats.error().describe();
    ASSERT_TRUE(experts::verify_repack(*checkpoint_, spec, out_.path()));
    EXPECT_EQ(stats->left_out_tensors, 0U);

    auto index = experts::read_expert_index(out_ / "experts.json");
    ASSERT_TRUE(index);
    ASSERT_EQ(index->layers.size(), 4U);
    const experts::ExpertLayer& layer = index->layers[2];
    std::vector<std::string> names;
    for (const auto& part : layer.parts) {
        names.push_back(part.name);
    }
    EXPECT_EQ(names, (std::vector<std::string>{"w1.weight", "w1.scale", "w3.weight", "w3.scale",
                                               "w2.weight", "w2.scale"}));
    // Codes of 16 KiB and scales of 1 KiB, each part on a 4 KiB boundary: 60 KiB of parts
    // in a 64 KiB record.
    EXPECT_EQ(layer.find_part("w3.weight")->offset, 20U * 1024);
    EXPECT_EQ(layer.find_part("w2.scale")->offset, 56U * 1024);
    EXPECT_EQ(layer.record_size, 64U * 1024);
    EXPECT_EQ(stats->expert_bytes, 4U * 8 * 3 * (16 + 1) * 1024);

    // fixed.safetensors holds everything else: no tensor of a routed expert.
    auto fixed = SafetensorsFile::open(out_ / "fixed.safetensors");
    ASSERT_TRUE(fixed);
    EXPECT_EQ(fixed->find("layers.2.ffn.experts.3.w1.weight"), nullptr);
    EXPECT_NE(fixed->find("layers.2.ffn.shared_experts.w1.weight"), nullptr);
    EXPECT_NE(fixed->find("head.weight"), nullptr);
}

TEST_F(DeepseekV4Repack, TheModelGivesTheSameLogitsFromTheRepack) {
    ASSERT_TRUE(experts::repack(*checkpoint_, repack_spec(config_), out_.path()));
    auto repacked = RepackedExperts::open(out_.path(), config_);
    ASSERT_TRUE(repacked) << repacked.error().describe();
    auto fixed = SafetensorsFile::open(out_ / "fixed.safetensors");
    ASSERT_TRUE(fixed);

    const test::V4Fixture run("small_run");
    const auto ids = run.ints("ids");
    auto from_checkpoint = Model::load(lookup_in(*checkpoint_), config_);
    ASSERT_TRUE(from_checkpoint) << from_checkpoint.error().describe();
    FileMaps maps;
    auto from_repack = Model::load(lookup_in(*fixed), config_, &maps, &*repacked);
    ASSERT_TRUE(from_repack) << from_repack.error().describe();
    EXPECT_EQ(run_model(*from_repack, ids), run_model(*from_checkpoint, ids));
}

TEST_F(DeepseekV4Repack, OpenChecksTheRecordsAgainstTheConfig) {
    ASSERT_TRUE(experts::repack(*checkpoint_, repack_spec(config_), out_.path()));
    auto wider = config_;
    wider.moe_intermediate_size = 256;
    auto repacked = RepackedExperts::open(out_.path(), wider);
    ASSERT_FALSE(repacked);
    EXPECT_EQ(repacked.error().code, ErrorCode::Format);
    auto more_layers = config_;
    more_layers.num_layers = 5;
    more_layers.compress_ratios.push_back(0);
    EXPECT_FALSE(RepackedExperts::open(out_.path(), more_layers));
}

// The real repack, when it exists: every layer's record, and the bytes of a few experts
// against the checkpoint. macinfer-repack --verify-only compares every byte.
TEST(DeepseekV4RealRepack, RecordsMatchTheCheckpoint) {
    const auto dir = test::model_dir("deepseek-v4-flash-0731");
    const auto repack_dir = dir / "macinfer";
    if (!std::filesystem::exists(repack_dir / "experts.json")) {
        GTEST_SKIP() << "no repack in " << repack_dir << "; run macinfer-repack " << dir;
    }
    if (!test::checkpoint_on_disk(dir)) {
        GTEST_SKIP() << "needs the checkpoint shards in " << dir
                     << " too; the repack alone is not enough for this test";
    }
    auto config = DeepseekV4Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto repacked = RepackedExperts::open(repack_dir, *config);
    ASSERT_TRUE(repacked) << repacked.error().describe();
    auto checkpoint = Checkpoint::open(dir);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    for (int layer = 0; layer < config->num_layers; ++layer) {
        // 4 MiB + 256 KiB for each of w1, w3 and w2, with no padding.
        EXPECT_EQ(repacked->record_size(layer), 13'369'344U) << "layer " << layer;
    }
    for (const auto [layer, expert] : {std::pair{0, 0}, std::pair{2, 17}, std::pair{42, 255}}) {
        const RoutedExpertWeights w = repacked->expert(layer, expert);
        const auto base = std::format("layers.{}.ffn.experts.{}.", layer, expert);
        for (const auto& [name, bytes] :
             {std::pair{"w1.weight", w.w1.codes}, std::pair{"w1.scale", w.w1.scales},
              std::pair{"w2.weight", w.w2.codes}, std::pair{"w2.scale", w.w2.scales},
              std::pair{"w3.weight", w.w3.codes}, std::pair{"w3.scale", w.w3.scales}}) {
            const auto entry = checkpoint->find(base + name);
            ASSERT_TRUE(entry) << base << name;
            auto source = entry->file->read_all(*entry->tensor);
            ASSERT_TRUE(source);
            ASSERT_EQ(source->size(), bytes.size()) << base << name;
            EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(),
                                   reinterpret_cast<const std::uint8_t*>(source->data())))
                << base << name;
        }
    }
}

} // namespace
} // namespace macinfer::deepseek_v4
