// Tests for core/safetensors: round trips, the format rules, multi-file checkpoints, and
// the real gpt-oss-20b headers when they are on disk.
#include <gtest/gtest.h>

#include <bit>
#include <nlohmann/json.hpp>
#include <vector>

#include "core/safetensors.hpp"
#include "test_support.hpp"

namespace macinfer {
namespace {

std::vector<std::byte> make_bytes(std::size_t count, int seed) {
    std::vector<std::byte> bytes(count);
    for (std::size_t i = 0; i < count; ++i) {
        bytes[i] = static_cast<std::byte>((i * 13 + static_cast<std::size_t>(seed)) & 0xFF);
    }
    return bytes;
}

TEST(Safetensors, WriteAndReadBack) {
    test::TempDir dir;
    const auto path = dir / "model.safetensors";
    const auto a = make_bytes(std::size_t{2} * 3 * 4, 1); // F32 [2, 3]
    const auto b = make_bytes(std::size_t{4} * 2, 2);     // BF16 [4]
    const auto c = make_bytes(5, 3);                      // U8 [5]
    const std::vector<TensorSource> sources{
        tensor_from_bytes("a", DType::F32, {2, 3}, a),
        tensor_from_bytes("b", DType::BF16, {4}, b),
        tensor_from_bytes("c", DType::U8, {5}, c),
    };
    ASSERT_TRUE(write_safetensors(path, sources, {{"format", "pt"}}));

    auto file = SafetensorsFile::open(path);
    ASSERT_TRUE(file) << file.error().describe();
    EXPECT_EQ(file->tensors().size(), 3u);
    EXPECT_EQ(file->data_start() % 8, 0u) << "the writer pads the header to 8 bytes";
    EXPECT_EQ(file->metadata().at("format"), "pt");

    const TensorInfo* info = file->find("a");
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->dtype, DType::F32);
    EXPECT_EQ(info->shape, (std::vector<std::int64_t>{2, 3}));
    auto read = file->read_all(*info);
    ASSERT_TRUE(read);
    EXPECT_EQ(*read, a);

    info = file->find("c");
    ASSERT_NE(info, nullptr);
    std::vector<std::byte> part(2);
    ASSERT_TRUE(file->read(*info, 3, part));
    EXPECT_EQ(part[0], c[3]);
    EXPECT_EQ(part[1], c[4]);
    EXPECT_FALSE(file->read(*info, 4, part)) << "a read past the tensor end must fail";
    EXPECT_EQ(file->find("missing"), nullptr);
}

TEST(Safetensors, StreamingCopyFromAnotherFile) {
    test::TempDir dir;
    const auto big = make_bytes(3u * 1024 * 1024 + 17, 5);
    ASSERT_TRUE(
        write_safetensors(dir / "src.safetensors",
                          std::vector{tensor_from_bytes(
                              "w", DType::U8, {static_cast<std::int64_t>(big.size())}, big)}));
    auto src = SafetensorsFile::open(dir / "src.safetensors");
    ASSERT_TRUE(src);
    const TensorInfo* info = src->find("w");
    ASSERT_NE(info, nullptr);
    ASSERT_TRUE(write_safetensors(dir / "dst.safetensors",
                                  std::vector{tensor_from_file("copy", *src, *info)}));
    auto dst = SafetensorsFile::open(dir / "dst.safetensors");
    ASSERT_TRUE(dst);
    auto bytes = dst->read_all(*dst->find("copy"));
    ASSERT_TRUE(bytes);
    EXPECT_EQ(*bytes, big);
}

// Builds a header and checks it against a file size, as the reader does.
Result<SafetensorsHeader> parse(const std::string& json, std::uint64_t data_bytes) {
    const std::uint64_t data_start = 8 + json.size();
    return parse_safetensors_header(json, data_start, data_start + data_bytes);
}

TEST(Safetensors, HeaderRules) {
    const std::string good = R"({"x": {"dtype": "U8", "shape": [2, 2], "data_offsets": [0, 4]}})";
    EXPECT_TRUE(parse(good, 4));

    struct Case {
        const char* what;
        std::string json;
        std::uint64_t data_bytes;
        ErrorCode code;
    };
    const std::vector<Case> cases{
        {"invalid JSON", "{not json", 0, ErrorCode::Format},
        {"not an object", "[1, 2]", 0, ErrorCode::Format},
        {"unknown dtype", R"({"x": {"dtype": "Q4", "shape": [4], "data_offsets": [0, 4]}})", 4,
         ErrorCode::Unsupported},
        {"size does not match shape",
         R"({"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}})", 4, ErrorCode::Format},
        {"negative dimension", R"({"x": {"dtype": "U8", "shape": [-1], "data_offsets": [0, 0]}})",
         0, ErrorCode::Format},
        {"overlap",
         R"({"x": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
             "y": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]}})",
         6, ErrorCode::Format},
        {"gap",
         R"({"x": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
             "y": {"dtype": "U8", "shape": [2], "data_offsets": [3, 5]}})",
         5, ErrorCode::Format},
        {"data past the end of the file",
         R"({"x": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]}})", 4, ErrorCode::Format},
        {"trailing bytes after the data",
         R"({"x": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}})", 9, ErrorCode::Format},
        {"odd number of FP4 values",
         R"({"x": {"dtype": "F4", "shape": [3], "data_offsets": [0, 2]}})", 2, ErrorCode::Format},
    };
    for (const auto& c : cases) {
        auto result = parse(c.json, c.data_bytes);
        ASSERT_FALSE(result) << c.what;
        EXPECT_EQ(result.error().code, c.code) << c.what << ": " << result.error().describe();
    }
}

TEST(Safetensors, FourBitTensorSize) {
    // 6 FP4 values fill 3 bytes.
    auto header = parse(R"({"x": {"dtype": "F4", "shape": [2, 3], "data_offsets": [0, 3]}})", 3);
    ASSERT_TRUE(header) << header.error().describe();
    EXPECT_EQ(header->tensors[0].size, 3u);
}

TEST(Safetensors, CheckpointWithIndexAndWithout) {
    test::TempDir dir;
    const auto a = make_bytes(4, 1);
    const auto b = make_bytes(8, 2);
    ASSERT_TRUE(write_safetensors(dir / "part-1.safetensors",
                                  std::vector{tensor_from_bytes("layer.a", DType::U8, {4}, a)}));
    ASSERT_TRUE(write_safetensors(dir / "part-2.safetensors",
                                  std::vector{tensor_from_bytes("layer.b", DType::BF16, {4}, b)}));

    // Without an index, every .safetensors file in the folder belongs to the checkpoint.
    auto checkpoint = Checkpoint::open(dir.path());
    ASSERT_TRUE(checkpoint) << checkpoint.error().describe();
    EXPECT_EQ(checkpoint->tensor_count(), 2u);
    auto entry = checkpoint->find("layer.b");
    ASSERT_TRUE(entry);
    EXPECT_EQ(entry->file->path().filename(), "part-2.safetensors");

    // With an index, only the listed files are opened.
    nlohmann::json index;
    index["weight_map"]["layer.a"] = "part-1.safetensors";
    ASSERT_TRUE(write_text_file(dir / "model.safetensors.index.json", index.dump()));
    checkpoint = Checkpoint::open(dir.path());
    ASSERT_TRUE(checkpoint);
    EXPECT_EQ(checkpoint->tensor_count(), 1u);
    EXPECT_FALSE(checkpoint->find("layer.b"));

    // The Entry pointers stay valid after the Checkpoint moves.
    const Checkpoint moved = std::move(*checkpoint);
    auto moved_entry = moved.find("layer.a");
    ASSERT_TRUE(moved_entry);
    auto bytes = moved_entry->file->read_all(*moved_entry->tensor);
    ASSERT_TRUE(bytes);
    EXPECT_EQ(*bytes, a);
}

TEST(Safetensors, DuplicateTensorAcrossFilesIsAnError) {
    test::TempDir dir;
    const auto a = make_bytes(4, 1);
    ASSERT_TRUE(write_safetensors(dir / "x.safetensors",
                                  std::vector{tensor_from_bytes("same", DType::U8, {4}, a)}));
    ASSERT_TRUE(write_safetensors(dir / "y.safetensors",
                                  std::vector{tensor_from_bytes("same", DType::U8, {4}, a)}));
    auto checkpoint = Checkpoint::open(dir.path());
    ASSERT_FALSE(checkpoint);
    EXPECT_EQ(checkpoint.error().code, ErrorCode::Format);
}

// The headers of the real gpt-oss-20b files, fetched with HTTP range requests into
// models/gpt-oss-20b/headers/. The weights themselves are not needed.
TEST(Safetensors, RealGptOssHeaders) {
    const auto dir = test::model_dir("gpt-oss-20b") / "headers";
    if (!std::filesystem::exists(dir)) {
        GTEST_SKIP() << "no gpt-oss-20b headers in " << dir;
    }
    std::size_t total = 0;
    bool saw_expert_blocks = false;
    for (const auto& item : std::filesystem::directory_iterator(dir)) {
        auto json = read_text_file(item.path());
        ASSERT_TRUE(json);
        // The real file size is the end of the last tensor. Compute it from the header.
        const auto root = nlohmann::json::parse(*json);
        std::uint64_t data_bytes = 0;
        for (const auto& [name, value] : root.items()) {
            if (name != "__metadata__") {
                data_bytes = std::max(data_bytes, value["data_offsets"][1].get<std::uint64_t>());
            }
        }
        const std::uint64_t data_start = 8 + json->size();
        auto header = parse_safetensors_header(*json, data_start, data_start + data_bytes);
        ASSERT_TRUE(header) << item.path() << ": " << header.error().describe();
        total += header->tensors.size();
        for (const auto& tensor : header->tensors) {
            if (tensor.name == "model.layers.0.mlp.experts.gate_up_proj_blocks") {
                saw_expert_blocks = true;
                EXPECT_EQ(tensor.dtype, DType::U8);
                EXPECT_EQ(tensor.shape, (std::vector<std::int64_t>{32, 5760, 90, 16}));
            }
            if (tensor.name == "model.layers.0.self_attn.q_proj.weight") {
                EXPECT_EQ(tensor.dtype, DType::BF16);
                EXPECT_EQ(tensor.shape, (std::vector<std::int64_t>{4096, 2880}));
            }
        }
    }
    EXPECT_EQ(total, 459u);
    EXPECT_TRUE(saw_expert_blocks);
}

} // namespace
} // namespace macinfer
