// Tests for the Qwen 4 model step (model/qwen4/runner.hpp): the top-k cut and the list of what
// a run still needs. The step itself runs in the real-weight chat check of qwen4_real_gpu_test.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <limits>
#include <vector>

#include "model/qwen4/runner.hpp"
#include "test_support.hpp"

namespace macinfer::qwen4 {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

TEST(Qwen4TopK, KeepsTheLargestAndTheirTies) {
    std::vector<float> logits = {0.5f, 3.0f, -1.0f, 2.0f, 2.0f, 1.0f};
    keep_top_k(logits, 2);
    EXPECT_EQ(logits, (std::vector<float>{-kInf, 3.0f, -kInf, 2.0f, 2.0f, -kInf}))
        << "a tie with the second largest stays, as in transformers";

    std::vector<float> all = {1.0f, 2.0f};
    keep_top_k(all, 0);
    EXPECT_EQ(all, (std::vector<float>{1.0f, 2.0f}));
    keep_top_k(all, 5);
    EXPECT_EQ(all, (std::vector<float>{1.0f, 2.0f}));
}

TEST(Qwen4TopK, SkipsNaN) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> logits = {nan, 1.0f, 4.0f, nan, 3.0f};
    keep_top_k(logits, 2);
    EXPECT_TRUE(std::isnan(logits[0]));
    EXPECT_EQ(logits[1], -kInf);
    EXPECT_EQ(logits[2], 4.0f);
    EXPECT_EQ(logits[4], 3.0f);
}

TEST(Qwen4Runner, ListsWhatARunNeeds) {
    test::TempDir dir;
    const auto missing = missing_for_run(dir.path());
    // config.json, tokenizer.json, generation_config.json and the repack at least.
    EXPECT_GE(missing.size(), 4U);
    auto runner = open_runner(dir.path(), {});
    ASSERT_FALSE(runner);
    EXPECT_NE(runner.error().message.find("cannot run Qwen 4 yet"), std::string::npos);
}

TEST(Qwen4Runner, FindsTheTokenizerOfTheRelease) {
    test::TempDir dir;
    EXPECT_EQ(tokenizer_path(dir.path()), dir.path() / "tokenizer-compat" / "tokenizer.json");
    std::ofstream(dir / "tokenizer.json") << "{}";
    EXPECT_EQ(tokenizer_path(dir.path()), dir.path() / "tokenizer.json");
}

} // namespace
} // namespace macinfer::qwen4
