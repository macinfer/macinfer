// Tests for the reader threads: the bytes land where asked, a demand read goes before
// queued prefetch reads, promote() moves a queued prefetch to the front, and cancel() drops
// one. A paused start with one thread makes the order of the reads exact.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "core/file_io.hpp"
#include "experts/reader.hpp"
#include "test_support.hpp"

namespace macinfer::experts {
namespace {

constexpr std::size_t kKiB = 1024;

class ReaderTest : public ::testing::Test {
protected:
    void SetUp() override {
        std::vector<std::byte> bytes(kSize);
        for (std::size_t i = 0; i < kSize; ++i) {
            bytes[i] = static_cast<std::byte>(i * 31 + 7);
        }
        auto file = File::create(dir_ / "data.bin");
        ASSERT_TRUE(file);
        ASSERT_TRUE(file->write_exact(0, bytes));
        expected_ = std::move(bytes);
    }

    // A reader with one thread that waits for resume(), and chunks of 1 KiB.
    std::unique_ptr<Reader> paused_reader() {
        auto reader = Reader::open(dir_ / "data.bin",
                                   {.threads = 1, .chunk_bytes = 1024, .start_paused = true});
        EXPECT_TRUE(reader) << reader.error().describe();
        return reader ? std::move(*reader) : nullptr;
    }

    static constexpr std::size_t kSize = 64 * kKiB;
    test::TempDir dir_;
    std::vector<std::byte> expected_;
};

// Records the order in which requests finish, and waits for a number of them.
struct Finished {
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<int> order;

    Reader::Done done(int name) {
        return [this, name](const Status& status) {
            EXPECT_TRUE(status) << status.error().describe();
            const std::scoped_lock lock(mutex);
            order.push_back(name);
            changed.notify_all();
        };
    }
    void wait_for(std::size_t count) {
        std::unique_lock lock(mutex);
        ASSERT_TRUE(changed.wait_for(lock, std::chrono::seconds(10),
                                     [&] { return order.size() >= count; }));
    }
};

TEST_F(ReaderTest, ADemandReadGoesBeforeQueuedPrefetches) {
    auto reader = paused_reader();
    ASSERT_TRUE(reader);
    std::vector<std::vector<std::byte>> targets(4, std::vector<std::byte>(8 * kKiB));
    Finished finished;
    reader->submit(0, targets[0], finished.done(1), ReadPriority::Prefetch);
    reader->submit(8 * kKiB, targets[1], finished.done(2), ReadPriority::Prefetch);
    reader->submit(16 * kKiB, targets[2], finished.done(3), ReadPriority::Prefetch);
    reader->submit(24 * kKiB, targets[3], finished.done(9)); // a demand read, last in
    reader->resume();
    finished.wait_for(4);
    EXPECT_EQ(finished.order, (std::vector<int>{9, 1, 2, 3}));
    for (std::size_t i = 0; i < targets.size(); ++i) {
        ASSERT_TRUE(std::equal(targets[i].begin(), targets[i].end(),
                               expected_.begin() + static_cast<std::ptrdiff_t>(i * 8 * kKiB)))
            << "request " << i;
    }
}

TEST_F(ReaderTest, PromoteMovesAQueuedPrefetchToTheFront) {
    auto reader = paused_reader();
    ASSERT_TRUE(reader);
    std::vector<std::vector<std::byte>> targets(3, std::vector<std::byte>(4 * kKiB));
    Finished finished;
    reader->submit(0, targets[0], finished.done(1), ReadPriority::Prefetch);
    reader->submit(4 * kKiB, targets[1], finished.done(2), ReadPriority::Prefetch);
    const auto third =
        reader->submit(8 * kKiB, targets[2], finished.done(3), ReadPriority::Prefetch);
    EXPECT_TRUE(reader->promote(third));
    EXPECT_FALSE(reader->promote(third)) << "nothing of it is left in the prefetch queue";
    EXPECT_FALSE(reader->promote(12345)) << "an unknown request";
    reader->resume();
    finished.wait_for(3);
    EXPECT_EQ(finished.order, (std::vector<int>{3, 1, 2}));
    EXPECT_EQ(reader->stats().promoted, 1u);
    EXPECT_TRUE(std::equal(targets[2].begin(), targets[2].end(),
                           expected_.begin() + static_cast<std::ptrdiff_t>(8 * kKiB)));
}

TEST_F(ReaderTest, CancelDropsAQueuedPrefetch) {
    auto reader = paused_reader();
    ASSERT_TRUE(reader);
    // The target of the cancelled read keeps its bytes: no thread writes into it.
    std::vector<std::vector<std::byte>> targets(4,
                                                std::vector<std::byte>(4 * kKiB, std::byte{0xEE}));
    Finished finished;
    reader->submit(0, targets[0], finished.done(1), ReadPriority::Prefetch);
    const auto second =
        reader->submit(4 * kKiB, targets[1], finished.done(2), ReadPriority::Prefetch);
    const auto third =
        reader->submit(8 * kKiB, targets[2], finished.done(3), ReadPriority::Prefetch);
    const auto demand = reader->submit(12 * kKiB, targets[3], finished.done(4));
    EXPECT_TRUE(reader->cancel(second));
    EXPECT_FALSE(reader->cancel(second)) << "already cancelled";
    EXPECT_FALSE(reader->cancel(demand)) << "a demand read is never cancelled";
    EXPECT_FALSE(reader->cancel(12345)) << "an unknown request";
    EXPECT_TRUE(reader->promote(third));
    EXPECT_FALSE(reader->cancel(third)) << "a promoted read is a demand read now";
    reader->resume();
    finished.wait_for(3);
    std::this_thread::sleep_for(std::chrono::milliseconds(20)); // room for a wrong callback
    EXPECT_EQ(finished.order, (std::vector<int>{4, 3, 1}));
    EXPECT_TRUE(std::ranges::all_of(targets[1], [](std::byte b) { return b == std::byte{0xEE}; }));
    EXPECT_TRUE(std::equal(targets[2].begin(), targets[2].end(),
                           expected_.begin() + static_cast<std::ptrdiff_t>(8 * kKiB)));
    const auto stats = reader->stats();
    EXPECT_EQ(stats.cancelled, 1u);
    EXPECT_EQ(stats.bytes, std::size_t{3} * 4 * kKiB);
}

TEST_F(ReaderTest, PromoteMiddlePrefetchPreservesOrderAndBytes) {
    auto reader = paused_reader();
    ASSERT_TRUE(reader);
    std::vector<std::vector<std::byte>> targets(3, std::vector<std::byte>(4 * kKiB));
    Finished finished;
    reader->submit(0, targets[0], finished.done(1), ReadPriority::Prefetch);
    const auto second =
        reader->submit(4 * kKiB, targets[1], finished.done(2), ReadPriority::Prefetch);
    reader->submit(8 * kKiB, targets[2], finished.done(3), ReadPriority::Prefetch);
    EXPECT_TRUE(reader->promote(second));
    reader->resume();
    finished.wait_for(3);
    EXPECT_EQ(finished.order, (std::vector<int>{2, 1, 3}));
    EXPECT_EQ(reader->stats().promoted, 1u);
    for (std::size_t i = 0; i < targets.size(); ++i) {
        ASSERT_TRUE(std::equal(targets[i].begin(), targets[i].end(),
                               expected_.begin() + static_cast<std::ptrdiff_t>(i * 4 * kKiB)))
            << "request " << i;
    }
}

TEST_F(ReaderTest, ManyThreadsReadEverything) {
    auto reader = Reader::open(dir_ / "data.bin", {.threads = 4, .chunk_bytes = 3000});
    ASSERT_TRUE(reader);
    std::vector<std::byte> all(kSize);
    Finished finished;
    (*reader)->submit(0, all, finished.done(1), ReadPriority::Prefetch);
    finished.wait_for(1);
    EXPECT_EQ(all, expected_);
    EXPECT_EQ((*reader)->stats().reads, (kSize + 2999) / 3000);
}

} // namespace
} // namespace macinfer::experts
