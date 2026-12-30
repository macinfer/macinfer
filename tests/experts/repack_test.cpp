// Tests for the expert file format and the repack: layout rules, a byte-exact round trip
// on a synthetic gpt-oss checkpoint, corruption detection, the real gpt-oss-20b record
// size computed from the real headers, and checkpoints with one tensor per expert, as
// DeepSeek-V4 stores them.
#include <gtest/gtest.h>

#include <format>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/safetensors.hpp"
#include "experts/expert_file.hpp"
#include "experts/repack.hpp"
#include "model/gpt_oss/config.hpp"
#include "model/synthetic_gpt_oss.hpp"
#include "test_support.hpp"

namespace macinfer::experts {
namespace {

TEST(ExpertLayout, AlignsPartsAndRecords) {
    std::vector<ExpertLayer> layers(2);
    for (int l = 0; l < 2; ++l) {
        layers[static_cast<std::size_t>(l)].layer = l;
        layers[static_cast<std::size_t>(l)].num_experts = 3;
        layers[static_cast<std::size_t>(l)].parts = {{"a", DType::U8, {100}, 0, 100},
                                                     {"b", DType::U8, {5000}, 0, 5000}};
    }
    layout_experts(layers);
    EXPECT_EQ(layers[0].parts[0].offset, 0u);
    EXPECT_EQ(layers[0].parts[1].offset, kPartAlignment);
    EXPECT_EQ(layers[0].record_size, kRecordAlignment);
    EXPECT_EQ(layers[0].offsets, (std::vector<std::uint64_t>{0, 16384, 32768}));
    EXPECT_EQ(layers[1].offsets.front(), 3 * kRecordAlignment) << "layer 1 follows layer 0";
}

TEST(ExpertLayout, RealGptOssRecordSize) {
    // The six expert parts of layer 0 of gpt-oss-20b, from the real header.
    const auto header = test::model_dir("gpt-oss-20b") / "headers" / "model-00000-of-00002.json";
    if (!std::filesystem::exists(header)) {
        GTEST_SKIP() << "no " << header;
    }
    const auto root = nlohmann::json::parse(*read_text_file(header));
    std::vector<ExpertLayer> layers(1);
    layers[0].num_experts = 32;
    std::uint64_t payload = 0;
    for (const auto& part : gpt_oss::expert_part_names()) {
        const auto& entry = root[gpt_oss::layer_tensor(0, "mlp.experts." + part)];
        const auto offsets = entry["data_offsets"].get<std::vector<std::uint64_t>>();
        const auto slice = (offsets[1] - offsets[0]) / 32;
        payload += slice;
        layers[0].parts.push_back({part, DType::U8, {}, 0, slice});
    }
    layout_experts(layers);
    // 13,236,480 bytes of weights per expert; with 4 KiB parts and a 16 KiB record the read
    // is 13,254,656 bytes, so alignment adds 0.14%.
    EXPECT_EQ(payload, 13'236'480u);
    EXPECT_EQ(layers[0].record_size, 13'254'656u);
}

class RepackTest : public ::testing::Test {
protected:
    void SetUp() override {
        test::write_synthetic_gpt_oss(model_.path());
        auto config = gpt_oss::GptOssConfig::load(model_ / "config.json");
        ASSERT_TRUE(config) << config.error().describe();
        spec_ = gpt_oss::repack_spec(*config);
        auto checkpoint = Checkpoint::open(model_.path());
        ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
        checkpoint_.emplace(std::move(*checkpoint));
    }

    test::TempDir model_;
    test::TempDir out_;
    RepackSpec spec_;
    std::optional<Checkpoint> checkpoint_;
};

TEST_F(RepackTest, RoundTripIsByteExact) {
    auto stats = repack(*checkpoint_, spec_, out_.path());
    ASSERT_TRUE(stats) << stats.error().describe();
    // 2 layers x 19 tensors + 3 top-level tensors, minus 2 x 6 expert tensors.
    EXPECT_EQ(stats->fixed_tensors, 2u * 19 + 3 - 2 * 6);
    EXPECT_EQ(stats->slot_size % kRecordAlignment, 0u);
    ASSERT_TRUE(verify_repack(*checkpoint_, spec_, out_.path()));

    // Check one part by hand: layer 1, expert 2, down_proj_scales.
    auto index = read_expert_index(out_ / "experts.json");
    ASSERT_TRUE(index);
    const ExpertLayer& layer = index->layers[1];
    const ExpertPart* part = layer.find_part("down_proj_scales");
    ASSERT_NE(part, nullptr);
    EXPECT_EQ(part->shape, (std::vector<std::int64_t>{64, 2}));
    auto data = File::open_read(out_ / "experts.bin");
    ASSERT_TRUE(data);
    std::vector<std::byte> bytes(part->size);
    ASSERT_TRUE(data->read_exact(layer.offsets[2] + part->offset, bytes));
    const std::string name = "model.layers.1.mlp.experts.down_proj_scales";
    for (std::size_t k = 0; k < bytes.size(); ++k) {
        ASSERT_EQ(bytes[k], test::pattern_byte(name, 2 * part->size + k)) << "byte " << k;
    }
}

TEST_F(RepackTest, VerifyCatchesOneChangedByte) {
    ASSERT_TRUE(repack(*checkpoint_, spec_, out_.path()));
    {
        // Flip one byte inside the first record. File only opens for reading or creates a
        // new file, so this test uses the POSIX calls directly.
        const int fd = ::open((out_ / "experts.bin").c_str(), O_RDWR);
        ASSERT_GE(fd, 0);
        std::byte value{};
        ASSERT_EQ(::pread(fd, &value, 1, 100), 1);
        value ^= std::byte{0xFF};
        ASSERT_EQ(::pwrite(fd, &value, 1, 100), 1);
        ::close(fd);
    }
    auto verified = verify_repack(*checkpoint_, spec_, out_.path());
    ASSERT_FALSE(verified);
    EXPECT_EQ(verified.error().code, ErrorCode::Format);
}

TEST_F(RepackTest, VerifyCatchesNonZeroPaddingByte) {
    ASSERT_TRUE(repack(*checkpoint_, spec_, out_.path()));
    auto index = read_expert_index(out_ / "experts.json");
    ASSERT_TRUE(index);
    const ExpertLayer& layer = index->layers[0];
    // Find an inter-part padding gap and a trailing padding gap inside record 0.
    std::optional<std::uint64_t> between_parts;
    for (std::size_t p = 0; p + 1 < layer.parts.size(); ++p) {
        const std::uint64_t end = layer.parts[p].offset + layer.parts[p].size;
        if (end < layer.parts[p + 1].offset) {
            between_parts = end;
            break;
        }
    }
    ASSERT_TRUE(between_parts.has_value());
    const std::uint64_t tail_pad = layer.parts.back().offset + layer.parts.back().size;
    ASSERT_LT(tail_pad, layer.record_size);

    for (const std::uint64_t pad_offset : {*between_parts, tail_pad}) {
        const int fd = ::open((out_ / "experts.bin").c_str(), O_RDWR);
        ASSERT_GE(fd, 0);
        const std::byte bad{0x01};
        ASSERT_EQ(::pwrite(fd, &bad, 1, static_cast<off_t>(layer.offsets[0] + pad_offset)), 1);
        ::close(fd);

        auto verified = verify_repack(*checkpoint_, spec_, out_.path());
        ASSERT_FALSE(verified);
        EXPECT_EQ(verified.error().code, ErrorCode::Format);
        EXPECT_NE(
            verified.error().message.find(std::format("padding byte {} is not 0", pad_offset)),
            std::string::npos)
            << verified.error().message;

        // Restore zero byte before testing the next gap.
        const int restore = ::open((out_ / "experts.bin").c_str(), O_RDWR);
        ASSERT_GE(restore, 0);
        const std::byte zero{0};
        ASSERT_EQ(::pwrite(restore, &zero, 1, static_cast<off_t>(layer.offsets[0] + pad_offset)),
                  1);
        ::close(restore);
    }
}

TEST_F(RepackTest, VerifyRejectsOverlappingParts) {
    ASSERT_TRUE(repack(*checkpoint_, spec_, out_.path()));
    auto index = read_expert_index(out_ / "experts.json");
    ASSERT_TRUE(index);
    ASSERT_GE(index->layers[0].parts.size(), 2u);
    // Shift part 1 back into part 0 so the two part ranges overlap.
    index->layers[0].parts[1].offset = index->layers[0].parts[0].offset;
    ASSERT_TRUE(write_expert_index(out_ / "experts.json", *index));
    auto verified = verify_repack(*checkpoint_, spec_, out_.path());
    ASSERT_FALSE(verified);
    EXPECT_EQ(verified.error().code, ErrorCode::Format);
    EXPECT_NE(verified.error().message.find("overlapping"), std::string::npos)
        << verified.error().message;
}

TEST_F(RepackTest, MissingExpertTensorIsNotFound) {
    auto spec = spec_;
    spec.part_names.emplace_back("no_such_part");
    auto stats = repack(*checkpoint_, spec, out_.path());
    ASSERT_FALSE(stats);
    EXPECT_EQ(stats.error().code, ErrorCode::NotFound);
}

// A checkpoint with one tensor per expert and part, as DeepSeek-V4 stores its experts: 2
// layers of 3 experts, each with "w.weight" [4][8] and "w.scale" [4][1]. Two more tensors:
// "norm", a fixed weight, and "mtp.extra", which the spec leaves out.
class PerExpertRepackTest : public ::testing::Test {
protected:
    void SetUp() override {
        std::vector<std::string> names;
        std::vector<std::vector<std::int64_t>> shapes;
        for (int l = 0; l < 2; ++l) {
            for (int e = 0; e < 3; ++e) {
                names.push_back(expert_name(l, e, "w.weight"));
                shapes.push_back(l == 1 && e == 2 && odd_shape_ ? std::vector<std::int64_t>{4, 9}
                                                                : std::vector<std::int64_t>{4, 8});
                names.push_back(expert_name(l, e, "w.scale"));
                shapes.push_back({4, 1});
            }
        }
        names.emplace_back("norm");
        shapes.push_back({16});
        names.emplace_back("mtp.extra");
        shapes.push_back({8});
        bytes_.resize(names.size());
        std::vector<TensorSource> sources;
        for (std::size_t i = 0; i < names.size(); ++i) {
            std::int64_t count = 1;
            for (const auto d : shapes[i]) {
                count *= d;
            }
            bytes_[i].resize(static_cast<std::size_t>(count));
            for (std::size_t k = 0; k < bytes_[i].size(); ++k) {
                bytes_[i][k] = test::pattern_byte(names[i], k);
            }
            sources.push_back(tensor_from_bytes(names[i], DType::U8, shapes[i], bytes_[i]));
        }
        ASSERT_TRUE(write_safetensors(model_ / "model.safetensors", sources));
        auto checkpoint = Checkpoint::open(model_.path());
        ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
        checkpoint_.emplace(std::move(*checkpoint));
        spec_.num_layers = 2;
        spec_.num_experts = 3;
        spec_.part_names = {"w.weight", "w.scale"};
        spec_.expert_tensor_name = [](int l, int e, std::string_view part) {
            return expert_name(l, e, part);
        };
        spec_.leave_out = [](std::string_view name) { return name.starts_with("mtp."); };
    }

    static std::string expert_name(int layer, int expert, std::string_view part) {
        return std::format("layers.{}.experts.{}.{}", layer, expert, part);
    }

    bool odd_shape_ = false;
    test::TempDir model_;
    test::TempDir out_;
    std::vector<std::vector<std::byte>> bytes_;
    RepackSpec spec_;
    std::optional<Checkpoint> checkpoint_;
};

TEST_F(PerExpertRepackTest, RoundTripIsByteExact) {
    auto stats = repack(*checkpoint_, spec_, out_.path());
    ASSERT_TRUE(stats) << stats.error().describe();
    EXPECT_EQ(stats->fixed_tensors, 1U);
    EXPECT_EQ(stats->left_out_tensors, 1U);
    EXPECT_EQ(stats->expert_bytes, 2U * 3 * (32 + 4));
    ASSERT_TRUE(verify_repack(*checkpoint_, spec_, out_.path()));

    // The scale of layer 1, expert 2, by hand.
    auto index = read_expert_index(out_ / "experts.json");
    ASSERT_TRUE(index);
    const ExpertLayer& layer = index->layers[1];
    const ExpertPart* part = layer.find_part("w.scale");
    ASSERT_NE(part, nullptr);
    EXPECT_EQ(part->shape, (std::vector<std::int64_t>{4, 1}));
    EXPECT_EQ(part->offset, kPartAlignment);
    auto data = File::open_read(out_ / "experts.bin");
    ASSERT_TRUE(data);
    std::vector<std::byte> bytes(part->size);
    ASSERT_TRUE(data->read_exact(layer.offsets[2] + part->offset, bytes));
    for (std::size_t k = 0; k < bytes.size(); ++k) {
        EXPECT_EQ(bytes[k], test::pattern_byte(expert_name(1, 2, "w.scale"), k));
    }

    auto fixed = SafetensorsFile::open(out_ / "fixed.safetensors");
    ASSERT_TRUE(fixed);
    EXPECT_NE(fixed->find("norm"), nullptr);
    EXPECT_EQ(fixed->find("mtp.extra"), nullptr);
}

TEST_F(PerExpertRepackTest, EveryExpertNeedsTheSameShape) {
    odd_shape_ = true;
    SetUp();
    auto stats = repack(*checkpoint_, spec_, out_.path());
    ASSERT_FALSE(stats);
    EXPECT_EQ(stats.error().code, ErrorCode::Format);
}

TEST_F(PerExpertRepackTest, ASpecNamesTensorsOneWay) {
    auto spec = spec_;
    spec.tensor_name = [](int, std::string_view part) { return std::string(part); };
    auto stats = repack(*checkpoint_, spec, out_.path());
    ASSERT_FALSE(stats);
    EXPECT_EQ(stats.error().code, ErrorCode::InvalidArgument);
}

TEST_F(PerExpertRepackTest, ExpertLayersPacksOnlyListedLayers) {
    // Pack only layer 1 into experts.bin; layer 0 tensors stay in fixed.safetensors.
    auto spec = spec_;
    spec.expert_layers = {1};
    auto stats = repack(*checkpoint_, spec, out_.path());
    ASSERT_TRUE(stats) << stats.error().describe();
    EXPECT_EQ(stats->expert_bytes, 1U * 3 * (32 + 4));
    EXPECT_EQ(stats->fixed_tensors, 1U + 3U * 2U); // norm + layer 0's 3 experts * 2 parts
    ASSERT_TRUE(verify_repack(*checkpoint_, spec, out_.path()));

    auto index = read_expert_index(out_ / "experts.json");
    ASSERT_TRUE(index);
    ASSERT_EQ(index->layers.size(), 1U);
    EXPECT_EQ(index->layers[0].layer, 1);

    auto fixed = SafetensorsFile::open(out_ / "fixed.safetensors");
    ASSERT_TRUE(fixed);
    EXPECT_NE(fixed->find(expert_name(0, 0, "w.weight")), nullptr);
    EXPECT_EQ(fixed->find(expert_name(1, 0, "w.weight")), nullptr);

    // Invalid expert_layers (out of order or out of range) fail cleanly.
    spec.expert_layers = {1, 0};
    EXPECT_FALSE(repack(*checkpoint_, spec, out_.path()));
    spec.expert_layers = {2};
    EXPECT_FALSE(repack(*checkpoint_, spec, out_.path()));
}

// The check that the runners and `macinfer models` share: an index that reads, and
// fixed.safetensors next to it.
TEST(Repack, IsRepackedNeedsAnIndexAndTheFixedFile) {
    test::TempDir out;
    EXPECT_FALSE(is_repacked(out.path())) << "an empty folder";
    ASSERT_TRUE(write_expert_index(out / "experts.json", ExpertIndex{}));
    EXPECT_FALSE(is_repacked(out.path())) << "no fixed.safetensors";
    std::ofstream(out / "fixed.safetensors") << "x";
    EXPECT_TRUE(is_repacked(out.path()));
    std::ofstream(out / "experts.json") << "not an index";
    EXPECT_FALSE(is_repacked(out.path())) << "an index that does not read";
    EXPECT_FALSE(is_repacked(out / "missing"));
}

} // namespace
} // namespace macinfer::experts
