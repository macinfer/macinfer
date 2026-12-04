// Tests for core/file_io: exact reads and writes, errors past the end, the fcntl flags, and
// the file cache: how much of a file it holds, and dropping it.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include "core/file_io.hpp"
#include "test_support.hpp"

namespace macinfer {
namespace {

std::vector<std::byte> pattern_bytes(std::size_t count) {
    std::vector<std::byte> bytes(count);
    for (std::size_t i = 0; i < count; ++i) {
        bytes[i] = static_cast<std::byte>((i * 31 + 7) & 0xFF);
    }
    return bytes;
}

TEST(FileIo, WriteThenReadAtOffsets) {
    test::TempDir dir;
    const auto path = dir / "data.bin";
    const auto bytes = pattern_bytes(10000);
    {
        auto file = File::create(path);
        ASSERT_TRUE(file) << file.error().describe();
        ASSERT_TRUE(file->write_exact(0, bytes));
    }
    auto file = File::open_read(path);
    ASSERT_TRUE(file) << file.error().describe();
    auto size = file->size();
    ASSERT_TRUE(size);
    EXPECT_EQ(*size, bytes.size());

    std::vector<std::byte> middle(1000);
    ASSERT_TRUE(file->read_exact(4321, middle));
    EXPECT_TRUE(std::equal(middle.begin(), middle.end(), bytes.begin() + 4321));
}

TEST(FileIo, OpenWriteKeepsTheBytesOfAFile) {
    test::TempDir dir;
    const auto path = dir.path() / "part";
    {
        auto created = File::open_write(path); // a missing file is created
        ASSERT_TRUE(created) << created.error().describe();
        const std::string head = "first";
        ASSERT_TRUE(created->write_exact(0, std::as_bytes(std::span(head))));
    }
    // A download continues at the end of its part file.
    auto reopened = File::open_write(path);
    ASSERT_TRUE(reopened) << reopened.error().describe();
    ASSERT_EQ(reopened->size().value_or(0), 5u);
    const std::string tail = " second";
    ASSERT_TRUE(reopened->write_exact(5, std::as_bytes(std::span(tail))));
    EXPECT_EQ(read_text_file(path).value_or(""), "first second");
}

TEST(FileIo, ReadPastEndIsAnError) {
    test::TempDir dir;
    const auto path = dir / "small.bin";
    ASSERT_TRUE(write_text_file(path, "hello"));
    auto file = File::open_read(path);
    ASSERT_TRUE(file);
    std::array<std::byte, 8> buffer{};
    auto read = file->read_exact(0, buffer);
    ASSERT_FALSE(read);
    EXPECT_EQ(read.error().code, ErrorCode::Io);
}

TEST(FileIo, MissingFileIsNotFound) {
    auto file = File::open_read("/nonexistent/macinfer/file.bin");
    ASSERT_FALSE(file);
    EXPECT_EQ(file.error().code, ErrorCode::NotFound);
}

TEST(FileIo, NoCacheAndReadAheadFlags) {
    test::TempDir dir;
    const auto path = dir / "flags.bin";
    ASSERT_TRUE(write_text_file(path, "x"));
    auto file = File::open_read(path);
    ASSERT_TRUE(file);
    EXPECT_TRUE(file->set_no_cache(true));
    EXPECT_TRUE(file->set_read_ahead(false));
    EXPECT_TRUE(file->set_no_cache(false));
}

TEST(FileIo, TextRoundTrip) {
    test::TempDir dir;
    const auto path = dir / "config.json";
    ASSERT_TRUE(write_text_file(path, R"({"a": 1})"));
    auto text = read_text_file(path);
    ASSERT_TRUE(text);
    EXPECT_EQ(*text, R"({"a": 1})");
    EXPECT_FALSE(std::filesystem::exists(dir / "config.json.tmp"));
}

// A file that was just read is in the macOS file cache; after drop_cached_pages() none of
// it is, and its bytes are still the same.
TEST(FileIo, DropCachedPages) {
    const test::TempDir dir;
    const auto path = dir / "cached.bin";
    const auto bytes = pattern_bytes(std::size_t{4} * 1024 * 1024);
    {
        auto file = File::create(path);
        ASSERT_TRUE(file);
        ASSERT_TRUE(file->write_exact(0, bytes));
    }
    std::vector<std::byte> back(bytes.size());
    {
        auto file = File::open_read(path);
        ASSERT_TRUE(file);
        ASSERT_TRUE(file->read_exact(0, back));
    }
    auto before = cached_fraction(path);
    ASSERT_TRUE(before) << before.error().describe();
    EXPECT_GT(*before, 0.5);

    ASSERT_TRUE(drop_cached_pages(path));
    auto after = cached_fraction(path);
    ASSERT_TRUE(after);
    EXPECT_EQ(*after, 0.0);
    auto file = File::open_read(path);
    ASSERT_TRUE(file);
    ASSERT_TRUE(file->read_exact(0, back));
    EXPECT_EQ(back, bytes);

    EXPECT_FALSE(cached_fraction(dir / "missing.bin"));
    EXPECT_FALSE(drop_cached_pages(dir / "missing.bin"));
    ASSERT_TRUE(write_text_file(dir / "empty.txt", ""));
    EXPECT_EQ(cached_fraction(dir / "empty.txt").value_or(-1), 0.0);
    EXPECT_TRUE(drop_cached_pages(dir / "empty.txt"));
}

TEST(FileIo, MovedFileKeepsDescriptor) {
    test::TempDir dir;
    const auto path = dir / "move.bin";
    ASSERT_TRUE(write_text_file(path, "abc"));
    auto opened = File::open_read(path);
    ASSERT_TRUE(opened);
    File moved = std::move(*opened);
    EXPECT_TRUE(moved.is_open());
    EXPECT_FALSE(opened->is_open());
    std::array<std::byte, 3> buffer{};
    EXPECT_TRUE(moved.read_exact(0, buffer));
}

TEST(FileIo, MappedFileShowsTheBytes) {
    test::TempDir dir;
    const auto path = dir / "mapped.bin";
    const auto bytes = pattern_bytes(70000); // more than one 16 KiB page
    {
        auto file = File::create(path);
        ASSERT_TRUE(file);
        ASSERT_TRUE(file->write_exact(0, bytes));
    }
    auto mapped = MappedFile::map(path);
    ASSERT_TRUE(mapped) << mapped.error().describe();
    ASSERT_EQ(mapped->bytes().size(), bytes.size());
    EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(), mapped->bytes().begin()));

    // A move hands the mapping over; the moved-from object holds nothing.
    const std::byte* address = mapped->bytes().data();
    MappedFile moved = std::move(*mapped);
    EXPECT_EQ(moved.bytes().data(), address);
    EXPECT_TRUE(mapped->bytes().empty());
    EXPECT_EQ(moved.path(), path);

    ASSERT_TRUE(write_text_file(dir / "empty.txt", ""));
    auto empty = MappedFile::map(dir / "empty.txt");
    ASSERT_TRUE(empty);
    EXPECT_TRUE(empty->bytes().empty());

    auto missing = MappedFile::map(dir / "missing.bin");
    ASSERT_FALSE(missing);
    EXPECT_EQ(missing.error().code, ErrorCode::NotFound);
}

} // namespace
} // namespace macinfer
