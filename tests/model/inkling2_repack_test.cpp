// Tests for the repack of Inkling-2-Mini (ADR-068): on the small 8-layer model, the repack
// and its byte check, the record size of each format, and the whole model run from the
// repack. The repack only moves bytes, so the model gives the same logits from the repack as
// from the checkpoint, bit for bit. With the real repack in models/inkling-2-mini/macinfer,
// one more test compares records of the real model with the checkpoint.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include "core/safetensors.hpp"
#include "experts/expert_file.hpp"
#include "experts/repack.hpp"
#include "model/inkling2/model.hpp"
#include "model/inkling2/weights.hpp"
#include "model/inkling2_fixture.hpp"
#include "test_support.hpp"

namespace macinfer::inkling2 {
namespace {

constexpr std::size_t kPrompt = 20;

// The weights of every layer and the weights outside the layers.
struct LoadedModel {
    std::vector<LayerWeightStore> layers;
    std::optional<ModelWeightStore> model;
};

LoadedModel load_model(const TensorLookup& lookup, const Inkling2Config& config,
                       const RepackedExperts* experts = nullptr) {
    LoadedModel loaded;
    for (int layer = 0; layer < config.num_layers; ++layer) {
        auto store = LayerWeightStore::load(lookup, config, layer, nullptr, experts);
        if (!store) {
            ADD_FAILURE() << "layer " << layer << ": " << store.error().describe();
            return loaded;
        }
        loaded.layers.push_back(std::move(*store));
    }
    auto model = ModelWeightStore::load(lookup, config);
    if (!model) {
        ADD_FAILURE() << model.error().describe();
        return loaded;
    }
    loaded.model.emplace(std::move(*model));
    return loaded;
}

// The logits of the fixture's run: a 20-token prompt, then one pass per token.
std::vector<float> run_model(const Inkling2Config& config, const LoadedModel& loaded,
                             std::span<const std::int32_t> tokens) {
    if (!loaded.model) {
        return {};
    }
    std::vector<const LayerWeights*> layers;
    for (const auto& store : loaded.layers) {
        layers.push_back(&store.weights());
    }
    Model model(config, loaded.model->weights(), layers);
    std::vector<float> logits;
    for (std::size_t first = 0; first < tokens.size();) {
        const std::size_t count = first == 0 ? kPrompt : 1;
        const auto pass = model.forward(tokens.subspan(first, count));
        logits.insert(logits.end(), pass.begin(), pass.end());
        first += count;
    }
    return logits;
}

class Inkling2Repack : public ::testing::Test {
protected:
    void SetUp() override {
        // The fixture folder holds other safetensors files too, so the small model gets a
        // folder of its own. A second file adds a tensor of the vision tower, which the
        // repack must leave out.
        std::filesystem::copy_file(test::fixture("inkling2/small_model.safetensors"),
                                   model_ / "model.safetensors");
        const std::array<float, 4> values{1.0f, 2.0f, 3.0f, 4.0f};
        const std::vector<TensorSource> vision{
            tensor_from_bytes(std::string(kVisionPrefix) + "proj_in.weight", DType::F32, {2, 2},
                              std::as_bytes(std::span(values)))};
        ASSERT_TRUE(write_safetensors(model_ / "vision.safetensors", vision));
        auto checkpoint = Checkpoint::open(model_.path());
        ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
        checkpoint_.emplace(std::move(*checkpoint));
    }

    test::TempDir model_;
    test::TempDir out_;
    Inkling2Config config_ = test::small_inkling2_config();
    std::optional<Checkpoint> checkpoint_;
};

TEST_F(Inkling2Repack, EachLayerGetsTheRecordSizeOfItsFormat) {
    const auto spec = repack_spec(config_);
    auto stats = experts::repack(*checkpoint_, spec, out_.path());
    ASSERT_TRUE(stats) << stats.error().describe();
    const auto verified = experts::verify_repack(*checkpoint_, spec, out_.path());
    ASSERT_TRUE(verified) << verified.error().describe();
    EXPECT_EQ(stats->left_out_tensors, 1U) << "the vision tensor";

    auto index = experts::read_expert_index(out_ / "experts.json");
    ASSERT_TRUE(index) << index.error().describe();
    ASSERT_EQ(index->layers.size(), 8U);
    for (const auto& layer : index->layers) {
        std::vector<std::string> names;
        for (const auto& part : layer.parts) {
            names.push_back(part.name);
        }
        EXPECT_EQ(names, (std::vector<std::string>{"w13_weight", "w13_weight_scale", "w2_weight",
                                                   "w2_weight_scale"}))
            << "layer " << layer.layer;
    }
    // NVFP4 in layer 0: codes of 4 KiB and 2 KiB, scales of 512 and 256 bytes. Each part
    // starts on a 4 KiB boundary, so the record has 16 KiB.
    const experts::ExpertLayer& nvfp4 = index->layers[0];
    EXPECT_EQ(nvfp4.find_part("w13_weight_scale")->dtype, DType::F8_E4M3);
    EXPECT_EQ(nvfp4.find_part("w2_weight")->offset, 8U * 1024);
    EXPECT_EQ(nvfp4.record_size, 16U * 1024);
    // MXFP8 in layer 6: values of 8 KiB and 4 KiB, scales of 256 and 128 bytes. That is
    // 20 KiB of parts in a record of 32 KiB, the next multiple of 16 KiB.
    const experts::ExpertLayer& mxfp8 = index->layers[6];
    EXPECT_EQ(mxfp8.find_part("w13_weight")->dtype, DType::F8_E4M3);
    EXPECT_EQ(mxfp8.find_part("w13_weight_scale")->offset, 8U * 1024);
    EXPECT_EQ(mxfp8.find_part("w2_weight_scale")->offset, 16U * 1024);
    EXPECT_EQ(mxfp8.record_size, 32U * 1024);
    EXPECT_EQ(stats->slot_size, 32U * 1024);
    // 6 NVFP4 layers of 8 experts with 6,912 bytes each, and 2 MXFP8 layers with 12,672
    // bytes each.
    EXPECT_EQ(stats->expert_bytes, 6U * 8 * 6912 + 2U * 8 * 12672);

    // fixed.safetensors holds the other text tensors, the NVFP4 factors among them.
    auto fixed = SafetensorsFile::open(out_ / "fixed.safetensors");
    ASSERT_TRUE(fixed);
    EXPECT_EQ(fixed->find("model.llm.layers.0.mlp.experts.w13_weight"), nullptr);
    EXPECT_EQ(fixed->find("model.llm.layers.6.mlp.experts.w2_weight_scale"), nullptr);
    EXPECT_NE(fixed->find("model.llm.layers.0.mlp.experts.w13_weight_amax"), nullptr);
    EXPECT_NE(fixed->find("model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator"),
              nullptr);
    EXPECT_NE(fixed->find("model.llm.layers.6.mlp.gate.weight"), nullptr);
    EXPECT_NE(fixed->find("model.llm.unembed.weight"), nullptr);
    EXPECT_EQ(fixed->find("model.visual.proj_in.weight"), nullptr);
}

TEST_F(Inkling2Repack, TheModelGivesTheSameLogitsFromTheRepack) {
    ASSERT_TRUE(experts::repack(*checkpoint_, repack_spec(config_), out_.path()));
    auto repacked = RepackedExperts::open(out_.path(), config_);
    ASSERT_TRUE(repacked) << repacked.error().describe();
    EXPECT_EQ(repacked->format(0), ExpertFormat::Nvfp4);
    EXPECT_EQ(repacked->format(6), ExpertFormat::Mxfp8);
    EXPECT_EQ(repacked->record_size(0), 16U * 1024);
    EXPECT_EQ(repacked->slot_size(), 32U * 1024);
    auto fixed = SafetensorsFile::open(out_ / "fixed.safetensors");
    ASSERT_TRUE(fixed);

    const auto tokens = test::Inkling2Fixture("small_run").ints("tokens");
    const auto from_checkpoint = load_model(lookup_in(*checkpoint_), config_);
    const auto from_repack = load_model(lookup_in(*fixed), config_, &*repacked);
    const auto expected = run_model(config_, from_checkpoint, tokens);
    ASSERT_EQ(expected.size(),
              tokens.size() * static_cast<std::size_t>(config_.unpadded_vocab_size));
    EXPECT_EQ(run_model(config_, from_repack, tokens), expected);
}

// The GPU runner keeps a store of each expert format (ADR-076). Its index lists the layers of
// that format and reads the records of the repack's experts.bin. A file that is current stays as
// it is, and a stale one gets written again.
TEST_F(Inkling2Repack, EachFormatGetsItsOwnIndex) {
    ASSERT_TRUE(experts::repack(*checkpoint_, repack_spec(config_), out_.path()));
    auto dirs = write_format_indexes(out_.path());
    ASSERT_TRUE(dirs) << dirs.error().describe();
    ASSERT_EQ(*dirs, (std::vector<std::filesystem::path>{out_ / "nvfp4", out_ / "mxfp8"}));
    auto main_index = experts::read_expert_index(out_ / "experts.json");
    ASSERT_TRUE(main_index);
    const std::array<std::vector<int>, 2> layers{std::vector<int>{0, 1, 2, 3, 4, 5},
                                                 std::vector<int>{6, 7}};
    const std::array<std::uint64_t, 2> slot_sizes{16 * 1024, 32 * 1024};
    for (std::size_t f = 0; f < 2; ++f) {
        auto index = experts::read_expert_index((*dirs)[f] / "experts.json");
        ASSERT_TRUE(index) << index.error().describe();
        EXPECT_EQ(index->data_file, "../experts.bin");
        std::vector<int> numbers;
        for (const auto& layer : index->layers) {
            numbers.push_back(layer.layer);
            const auto& same = main_index->layers[static_cast<std::size_t>(layer.layer)];
            EXPECT_EQ(layer.offsets, same.offsets) << "layer " << layer.layer;
            EXPECT_EQ(layer.record_size, same.record_size) << "layer " << layer.layer;
        }
        EXPECT_EQ(numbers, layers[f]);
        EXPECT_EQ(index->slot_size(), slot_sizes[f]);
    }

    // A current file stays. A stale one, here with a layer too few, gets written again.
    const auto nvfp4 = out_ / "nvfp4" / "experts.json";
    const auto mxfp8 = out_ / "mxfp8" / "experts.json";
    const auto written = std::filesystem::last_write_time(mxfp8);
    auto stale = experts::read_expert_index(nvfp4);
    ASSERT_TRUE(stale);
    stale->layers.pop_back();
    ASSERT_TRUE(experts::write_expert_index(nvfp4, *stale));
    ASSERT_TRUE(write_format_indexes(out_.path()));
    auto fixed = experts::read_expert_index(nvfp4);
    ASSERT_TRUE(fixed);
    EXPECT_EQ(fixed->layers.size(), 6U);
    EXPECT_EQ(std::filesystem::last_write_time(mxfp8), written) << "a current index stays";
}

TEST_F(Inkling2Repack, OpenChecksTheRecordsAgainstTheConfig) {
    ASSERT_TRUE(experts::repack(*checkpoint_, repack_spec(config_), out_.path()));
    auto wider = config_;
    wider.moe_intermediate_size = 128;
    auto repacked = RepackedExperts::open(out_.path(), wider);
    ASSERT_FALSE(repacked);
    EXPECT_EQ(repacked.error().code, ErrorCode::Format);
    auto more_experts = config_;
    more_experts.num_experts = 16;
    EXPECT_FALSE(RepackedExperts::open(out_.path(), more_experts));
    auto more_layers = config_;
    more_layers.num_layers = 9;
    EXPECT_FALSE(RepackedExperts::open(out_.path(), more_layers));
}

// When the real repack exists, this test reads the record size of every layer. It also
// compares a few experts of both formats with the checkpoint, byte for byte.
// macinfer-repack --verify-only compares every byte.
TEST(Inkling2RealRepack, RecordsMatchTheCheckpoint) {
    const auto dir = test::model_dir("inkling-2-mini");
    const auto repack_dir = dir / "macinfer";
    if (!std::filesystem::exists(repack_dir / "experts.json")) {
        GTEST_SKIP() << "no repack in " << repack_dir << "; run macinfer-repack " << dir;
    }
    if (!test::checkpoint_on_disk(dir)) {
        GTEST_SKIP() << "needs the checkpoint shards in " << dir
                     << " too; the repack alone is not enough for this test";
    }
    auto config = Inkling2Config::load(dir / "config.json");
    ASSERT_TRUE(config) << config.error().describe();
    auto repacked = RepackedExperts::open(repack_dir, *config);
    ASSERT_TRUE(repacked) << repacked.error().describe();
    auto checkpoint = Checkpoint::open(dir);
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();

    // Layers 0 to 19 are NVFP4 and layers 20 to 23 MXFP8 (ADR-066). The parts of an NVFP4
    // expert take 4,478,976 bytes, those of an MXFP8 expert 8,211,456 bytes. The alignment
    // of the parts to 4 KiB and of the records to 16 KiB adds less than 0.3 %.
    for (int layer = 0; layer < config->num_layers; ++layer) {
        const bool nvfp4 = layer < 20;
        EXPECT_EQ(repacked->format(layer), nvfp4 ? ExpertFormat::Nvfp4 : ExpertFormat::Mxfp8)
            << "layer " << layer;
        EXPECT_EQ(repacked->record_size(layer), nvfp4 ? 4'489'216U : 8'224'768U)
            << "layer " << layer;
    }
    EXPECT_EQ(repacked->slot_size(), 8'224'768U);

    for (const auto [layer, expert] : {std::pair{0, 0}, std::pair{5, 77}, std::pair{19, 127},
                                       std::pair{20, 3}, std::pair{23, 127}}) {
        for (std::size_t p = 0; p < kExpertParts.size(); ++p) {
            const auto name =
                std::format("{}layers.{}.mlp.experts.{}", kTextPrefix, layer, kExpertParts[p]);
            const auto entry = checkpoint->find(name);
            ASSERT_TRUE(entry) << name;
            const auto bytes = repacked->part(layer, expert, p);
            std::vector<std::byte> source(bytes.size());
            const auto read = entry->file->read(
                *entry->tensor, static_cast<std::uint64_t>(expert) * bytes.size(), source);
            ASSERT_TRUE(read) << name << ": " << read.error().describe();
            EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(),
                                   reinterpret_cast<const std::uint8_t*>(source.data())))
                << name << " expert " << expert;
        }
    }
}

} // namespace
} // namespace macinfer::inkling2
