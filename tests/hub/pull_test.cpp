// Tests for `macinfer pull` against a fake Hub on 127.0.0.1 (hub/pull.hpp, tests/hub/
// fake_hub.hpp). No test reaches the network.
#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "core/file_io.hpp"
#include "hub/catalog.hpp"
#include "hub/fake_hub.hpp"
#include "hub/pull.hpp"
#include "server/model_folders.hpp"
#include "test_support.hpp"

namespace macinfer::test {
namespace {

namespace fs = std::filesystem;

class RecordingReporter : public hub::PullReporter {
public:
    void line(std::string_view text) override {
        const std::scoped_lock lock(mutex_);
        lines_.emplace_back(text);
    }
    void progress(std::uint64_t done, std::uint64_t total) override { EXPECT_LE(done, total); }
    bool has_line(std::string_view part) {
        const std::scoped_lock lock(mutex_);
        for (const auto& line : lines_) {
            if (line.find(part) != std::string::npos) {
                return true;
            }
        }
        return false;
    }
    std::string all() {
        const std::scoped_lock lock(mutex_);
        std::string text;
        for (const auto& line : lines_) {
            text += line + "\n";
        }
        return text;
    }

private:
    std::mutex mutex_;
    std::vector<std::string> lines_;
};

// Bytes that differ at each position, so a byte in the wrong place shows.
std::string pattern(std::size_t size, int seed) {
    std::string bytes(size, '\0');
    std::uint32_t state = static_cast<std::uint32_t>(seed) * 2654435761u + 1;
    for (char& byte : bytes) {
        state = state * 1664525u + 1013904223u;
        byte = static_cast<char>(state >> 24);
    }
    return bytes;
}

class PullTest : public ::testing::Test {
protected:
    void SetUp() override {
        hub_.set_config("gpt_oss");
        hub_.add_file("tokenizer.json", R"({"model":{}})", false);
        hub_.add_file("model.safetensors.index.json",
                      R"({"weight_map":{"a":"model-00001-of-00002.safetensors",)"
                      R"("b":"model-00002-of-00002.safetensors"}})",
                      false);
        hub_.add_file("model-00001-of-00002.safetensors", shard1_, true);
        hub_.add_file("model-00002-of-00002.safetensors", shard2_, true);
        // Weight files that the engine never reads.
        hub_.add_file("mtp.safetensors", pattern(5000, 3), true);
        hub_.add_file("original/model.safetensors", pattern(7000, 4), true);
        hub_.add_file("docs/read me.txt", "spaces in the name\n", false);
        hub_.add_file("empty.txt", "", false);
    }

    hub::PullOptions options() const {
        hub::PullOptions options;
        options.models_dir = dir_.path();
        options.hub.endpoint = hub_.endpoint();
        options.retry_delay = std::chrono::milliseconds(1);
        options.free_bytes = [](const fs::path&) { return std::uint64_t{1} << 50; };
        return options;
    }

    hub::ModelRef ref() const {
        auto parsed = hub::parse_model_ref(FakeHub::kRepo);
        EXPECT_TRUE(parsed);
        return *parsed;
    }

    fs::path folder() const { return dir_.path() / "tiny-model"; }

    std::string read(const std::string& relative) const {
        auto text = read_text_file(folder() / relative);
        EXPECT_TRUE(text) << relative;
        return text.value_or("");
    }

    FakeHub hub_;
    TempDir dir_;
    RecordingReporter reporter_;
    const std::string shard1_ = pattern(300'000, 1);
    const std::string shard2_ = pattern(200'001, 2);
};

TEST_F(PullTest, DownloadsTheFilesThatTheEngineReads) {
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(result->folder, folder());
    EXPECT_EQ(result->family, ModelFamily::GptOss);
    EXPECT_EQ(result->commit, FakeHub::kCommit);
    EXPECT_EQ(result->downloaded_files, 7u);
    EXPECT_TRUE(result->repack_due); // the folder has no repack

    EXPECT_EQ(read("model-00001-of-00002.safetensors"), shard1_);
    EXPECT_EQ(read("model-00002-of-00002.safetensors"), shard2_);
    EXPECT_EQ(read("docs/read me.txt"), "spaces in the name\n");
    EXPECT_TRUE(fs::exists(folder() / "empty.txt"));
    EXPECT_EQ(fs::file_size(folder() / "empty.txt"), 0u);
    EXPECT_FALSE(fs::exists(folder() / "mtp.safetensors"));
    EXPECT_FALSE(fs::exists(folder() / "original"));
    EXPECT_FALSE(fs::exists(folder() / "model-00001-of-00002.safetensors.part"));
    EXPECT_TRUE(fs::exists(folder() / hub::kRecordName));
    EXPECT_EQ(hub_.downloads("model-00001-of-00002.safetensors"), 1);
    EXPECT_EQ(hub_.downloads("mtp.safetensors"), 0);
    EXPECT_TRUE(reporter_.has_line("skips 2 weight files")) << reporter_.all();
    EXPECT_TRUE(reporter_.has_line("license apache-2.0")) << reporter_.all();
}

TEST_F(PullTest, DownloadsNothingTheSecondTime) {
    ASSERT_TRUE(hub::pull_model(ref(), options(), reporter_));
    RecordingReporter second;
    auto again = hub::pull_model(ref(), options(), second);
    ASSERT_TRUE(again) << again.error().describe();
    EXPECT_EQ(again->downloaded_files, 0u);
    EXPECT_EQ(hub_.downloads("model-00001-of-00002.safetensors"), 1);
    EXPECT_TRUE(second.has_line("every file is there")) << second.all();
    // The record vouches for the files, so the second pull reads none of them.
    EXPECT_FALSE(second.has_line("already there")) << second.all();
}

TEST_F(PullTest, VerifyReadsEveryFileAgain) {
    ASSERT_TRUE(hub::pull_model(ref(), options(), reporter_));
    auto verify = options();
    verify.verify = true;
    RecordingReporter second;
    auto again = hub::pull_model(ref(), verify, second);
    ASSERT_TRUE(again) << again.error().describe();
    EXPECT_EQ(again->downloaded_files, 0u);
    EXPECT_TRUE(second.has_line("checks 7 files")) << second.all();
}

TEST_F(PullTest, ReplacesAFileWithOtherBytes) {
    ASSERT_TRUE(hub::pull_model(ref(), options(), reporter_));
    // Same size, other bytes: the time changes, so the record no longer vouches for it.
    std::string broken = shard2_;
    broken[1000] = static_cast<char>(broken[1000] ^ 1);
    ASSERT_TRUE(write_text_file(folder() / "model-00002-of-00002.safetensors", broken));
    RecordingReporter second;
    auto again = hub::pull_model(ref(), options(), second);
    ASSERT_TRUE(again) << again.error().describe();
    EXPECT_EQ(again->downloaded_files, 1u);
    EXPECT_EQ(read("model-00002-of-00002.safetensors"), shard2_);
    EXPECT_TRUE(second.has_line("checksum differs")) << second.all();
}

TEST_F(PullTest, ContinuesAPartFile) {
    fs::create_directories(folder());
    const std::size_t half = shard1_.size() / 2;
    ASSERT_TRUE(write_text_file(folder() / "model-00001-of-00002.safetensors.part",
                                shard1_.substr(0, half)));
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(read("model-00001-of-00002.safetensors"), shard1_);
    const auto ranges = hub_.ranges();
    EXPECT_NE(std::ranges::find(ranges, std::format("bytes={}-", half)), ranges.end());
    EXPECT_TRUE(reporter_.has_line("more are in part files")) << reporter_.all();
}

TEST_F(PullTest, StartsAgainWhenTheServerIgnoresTheRange) {
    fs::create_directories(folder());
    ASSERT_TRUE(write_text_file(folder() / "model-00001-of-00002.safetensors.part",
                                shard1_.substr(0, 1000)));
    hub_.ignore_range = true;
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(read("model-00001-of-00002.safetensors"), shard1_);
}

TEST_F(PullTest, StartsAgainWhenThePartFileHoldsWrongBytes) {
    fs::create_directories(folder());
    ASSERT_TRUE(write_text_file(folder() / "model-00001-of-00002.safetensors.part",
                                std::string(1000, 'x')));
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(read("model-00001-of-00002.safetensors"), shard1_);
    EXPECT_TRUE(reporter_.has_line("checksum")) << reporter_.all();
}

TEST_F(PullTest, StartsAgainWhenThePartFileIsTooLarge) {
    // A part file of another version of the file. The progress never passes the total.
    fs::create_directories(folder());
    ASSERT_TRUE(write_text_file(folder() / "model-00002-of-00002.safetensors.part",
                                std::string(shard2_.size() + 10, 'x')));
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(read("model-00002-of-00002.safetensors"), shard2_);
    EXPECT_FALSE(reporter_.has_line("more are in part files")) << reporter_.all();
}

TEST_F(PullTest, RenamesACompletePartFileWithoutARequest) {
    // A pull that stopped after the download and before the rename. A request for the bytes
    // after the end would get HTTP 416.
    fs::create_directories(folder());
    ASSERT_TRUE(write_text_file(folder() / "model-00001-of-00002.safetensors.part", shard1_));
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(read("model-00001-of-00002.safetensors"), shard1_);
    EXPECT_EQ(hub_.downloads("model-00001-of-00002.safetensors"), 0);
}

TEST_F(PullTest, StartsAgainWhenACompletePartFileHoldsWrongBytes) {
    fs::create_directories(folder());
    ASSERT_TRUE(write_text_file(folder() / "model-00001-of-00002.safetensors.part",
                                std::string(shard1_.size(), 'x')));
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(read("model-00001-of-00002.safetensors"), shard1_);
    EXPECT_EQ(hub_.downloads("model-00001-of-00002.safetensors"), 1);
}

TEST_F(PullTest, StartsAgainAfterHttp416) {
    fs::create_directories(folder());
    ASSERT_TRUE(write_text_file(folder() / "model-00001-of-00002.safetensors.part",
                                shard1_.substr(0, 1000)));
    hub_.refuse_ranges = true;
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(read("model-00001-of-00002.safetensors"), shard1_);
    EXPECT_TRUE(reporter_.has_line("HTTP 416")) << reporter_.all();
}

TEST_F(PullTest, KeepsARepackDueUntilARepackIsNewerThanTheWeights) {
    // An old repack, then new weights without a repack: every later pull says that the
    // repack is due, also when it downloads nothing.
    write_model_folder(folder(), "gpt_oss", true);
    const auto old = fs::file_time_type::clock::now() - std::chrono::hours(1);
    fs::last_write_time(folder() / "macinfer" / "experts.json", old);
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_TRUE(result->repack_due);
    RecordingReporter second;
    auto again = hub::pull_model(ref(), options(), second);
    ASSERT_TRUE(again) << again.error().describe();
    EXPECT_EQ(again->downloaded_files, 0u);
    EXPECT_TRUE(again->repack_due);
    // A repack after the download: experts.json is now the newest file.
    fs::last_write_time(folder() / "macinfer" / "experts.json",
                        fs::file_time_type::clock::now() + std::chrono::seconds(1));
    RecordingReporter third;
    auto after = hub::pull_model(ref(), options(), third);
    ASSERT_TRUE(after) << after.error().describe();
    EXPECT_FALSE(after->repack_due);
}

TEST_F(PullTest, RefusesAPlainHttpMirror) {
    auto opts = options();
    opts.hub.endpoint = "http://hf-mirror.example";
    opts.hub.token = "hf_secret";
    auto result = hub::pull_model(ref(), opts, reporter_);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::InvalidArgument);
    EXPECT_NE(result.error().message.find("https://"), std::string::npos);
}

TEST_F(PullTest, RefusesAFileThatTwoPagesName) {
    hub_.page_size = 2;
    hub_.repeat_first_file = true;
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_FALSE(result);
    EXPECT_NE(result.error().message.find("twice"), std::string::npos) << result.error().describe();
}

TEST_F(PullTest, RefusesBytesWithTheWrongChecksum) {
    hub_.corrupt = true;
    auto opts = options();
    opts.attempts = 2;
    auto result = hub::pull_model(ref(), opts, reporter_);
    ASSERT_FALSE(result);
    EXPECT_NE(result.error().message.find("checksum"), std::string::npos)
        << result.error().describe();
    EXPECT_FALSE(fs::exists(folder() / "model-00001-of-00002.safetensors"));
    EXPECT_FALSE(fs::exists(folder() / "model-00002-of-00002.safetensors"));
}

TEST_F(PullTest, TriesAgainAfterAServerError) {
    hub_.failures_left = 2;
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(read("model-00002-of-00002.safetensors"), shard2_);
    EXPECT_TRUE(reporter_.has_line("HTTP 503")) << reporter_.all();
}

TEST_F(PullTest, ContinuesAfterABrokenTransfer) {
    hub_.cut_after = 50'000;
    auto opts = options();
    opts.jobs = 1;
    auto result = hub::pull_model(ref(), opts, reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(read("model-00001-of-00002.safetensors"), shard1_);
    EXPECT_EQ(read("model-00002-of-00002.safetensors"), shard2_);
    const auto ranges = hub_.ranges();
    EXPECT_NE(std::ranges::find(ranges, "bytes=50000-"), ranges.end()) << reporter_.all();
}

TEST_F(PullTest, SendsTheTokenToTheHubButNotToTheStorage) {
    hub_.required_token = "hf_secret";
    auto opts = options();
    opts.hub.token = "hf_secret";
    auto result = hub::pull_model(ref(), opts, reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    for (const std::string& header : hub_.hub_auth()) {
        EXPECT_EQ(header, "Bearer hf_secret");
    }
    ASSERT_FALSE(hub_.storage_auth().empty());
    for (const std::string& header : hub_.storage_auth()) {
        EXPECT_EQ(header, "");
    }
}

TEST_F(PullTest, ExplainsTheTokenAfterARefusal) {
    hub_.required_token = "hf_secret";
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_FALSE(result);
    EXPECT_NE(result.error().message.find("HF_TOKEN"), std::string::npos)
        << result.error().describe();
    EXPECT_NE(result.error().message.find("401"), std::string::npos);
}

TEST_F(PullTest, StopsBeforeTheWeightsForAnotherModelFamily) {
    hub_.set_config("llama");
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::Unsupported);
    EXPECT_NE(result.error().message.find("\"llama\""), std::string::npos);
    EXPECT_EQ(hub_.downloads("model-00001-of-00002.safetensors"), 0);
    EXPECT_FALSE(fs::exists(folder()));
}

// The FP8 release of Qwen 4 is what the engine runs (milestone 11): pull takes it as any other
// model.
TEST_F(PullTest, DownloadsTheFp8ReleaseOfQwen4) {
    auto config = read_text_file(test::fixture("qwen4/small_config.json"));
    ASSERT_TRUE(config);
    hub_.add_file("config.json", *config, false);
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(result->family, ModelFamily::Qwen4);
    EXPECT_EQ(read("model-00001-of-00002.safetensors"), shard1_);
    EXPECT_TRUE(reporter_.has_line("family qwen4")) << reporter_.all();
}

// A Qwen 4 release in BF16 would need quantized weights, which MacInfer never makes, so pull
// stops before its weights and names the FP8 release. So does a Qwen 4 config that the engine
// cannot read.
TEST_F(PullTest, StopsBeforeTheWeightsOfQwen4WithoutFp8) {
    auto config = read_text_file(test::fixture("qwen4/small_config.json"));
    ASSERT_TRUE(config);
    auto bf16 = nlohmann::json::parse(*config);
    bf16.erase("quantization_config");
    hub_.add_file("config.json", bf16.dump(), false);
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::Unsupported);
    EXPECT_NE(result.error().message.find("BF16"), std::string::npos);
    EXPECT_NE(result.error().message.find("Qwen/Qwen4-35B-A3B-FP8"), std::string::npos);
    EXPECT_EQ(hub_.downloads("model-00001-of-00002.safetensors"), 0);
    EXPECT_FALSE(fs::exists(folder()));

    hub_.set_config("qwen4_moe"); // no keys but the type
    auto unread = hub::pull_model(ref(), options(), reporter_);
    ASSERT_FALSE(unread);
    EXPECT_EQ(unread.error().code, ErrorCode::Unsupported);
    EXPECT_NE(unread.error().message.find("cannot run"), std::string::npos);
    EXPECT_EQ(hub_.downloads("model-00001-of-00002.safetensors"), 0);
}

TEST_F(PullTest, DownloadsTheFp8ReleaseOfGlm5Next) {
    auto config = read_text_file(test::fixture("glm5_next/small_config.json"));
    ASSERT_TRUE(config);
    hub_.add_file("config.json", *config, false);
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(result->family, ModelFamily::Glm5Next);
    EXPECT_EQ(read("model-00001-of-00002.safetensors"), shard1_);
    EXPECT_TRUE(reporter_.has_line("family glm5-next")) << reporter_.all();
}

TEST_F(PullTest, StopsBeforeTheWeightsOfGlm5NextWithoutFp8) {
    auto config = read_text_file(test::fixture("glm5_next/small_config.json"));
    ASSERT_TRUE(config);
    auto bf16 = nlohmann::json::parse(*config);
    bf16.erase("quantization_config");
    hub_.add_file("config.json", bf16.dump(), false);
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::Unsupported);
    EXPECT_NE(result.error().message.find("BF16"), std::string::npos);
    EXPECT_NE(result.error().message.find("zai-org/GLM-5.3-Flash"), std::string::npos);
    EXPECT_EQ(hub_.downloads("model-00001-of-00002.safetensors"), 0);
    EXPECT_FALSE(fs::exists(folder()));

    hub_.set_config("glm5_next");
    auto unread = hub::pull_model(ref(), options(), reporter_);
    ASSERT_FALSE(unread);
    EXPECT_EQ(unread.error().code, ErrorCode::Unsupported);
    EXPECT_NE(unread.error().message.find("cannot run"), std::string::npos);
    EXPECT_EQ(hub_.downloads("model-00001-of-00002.safetensors"), 0);
}

TEST_F(PullTest, StopsWhenTheSsdIsTooSmall) {
    auto opts = options();
    opts.free_bytes = [](const fs::path&) { return std::uint64_t{1000}; };
    auto result = hub::pull_model(ref(), opts, reporter_);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::OutOfMemory);
    EXPECT_EQ(hub_.downloads("model-00001-of-00002.safetensors"), 0);
}

TEST_F(PullTest, ReadsAFileListInPages) {
    hub_.page_size = 2;
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(result->downloaded_files, 7u);
}

TEST_F(PullTest, RefusesAFilePathOutsideTheFolder) {
    hub_.add_file("../outside.txt", "x", false);
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_FALSE(result);
    EXPECT_NE(result.error().message.find("../outside.txt"), std::string::npos);
    EXPECT_FALSE(fs::exists(dir_.path() / "outside.txt"));
}

TEST_F(PullTest, FallsBackToParamsJsonWhenConfigJsonIsUnrecognizedForMistral5) {
    auto params = read_text_file(test::fixture("mistral5/small_params.json"));
    ASSERT_TRUE(params);
    hub_.add_file("config.json", R"({"architectures":["Mistral5ForConditionalGeneration"]})",
                  false);
    hub_.add_file("params.json", *params, false);
    auto result = hub::pull_model(ref(), options(), reporter_);
    ASSERT_TRUE(result) << result.error().describe() << "\n" << reporter_.all();
    EXPECT_EQ(result->family, ModelFamily::Mistral5);
    EXPECT_TRUE(fs::exists(folder() / "params.json"));
}

} // namespace
} // namespace macinfer::test
