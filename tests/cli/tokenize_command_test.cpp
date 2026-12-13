// Tests for `macinfer tokenize` and `macinfer detokenize` (src/cli/main.cpp, cmd_tokenize and
// cmd_detokenize). A Qwen 4 release keeps its tokenizer.json in tokenizer-compat/, so both
// commands must find it there, as chat, serve and generate do (qwen4::tokenizer_path()).
#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include "cli/run_macinfer.hpp"
#include "server/model_folders.hpp"
#include "test_support.hpp"
#include "tokenizer/qwen4_byte_tokenizer.hpp"

namespace macinfer::test {
namespace {

namespace fs = std::filesystem;

// A Qwen 4 folder in the shape of the release: config.json, and the synthetic Qwen 4 tokenizer
// in tokenizer-compat/ only. The synthetic tokenizer gives one token for each byte, so "Hi" is
// 72 105.
void write_qwen4_folder(const TempDir& dir) {
    write_model_folder(dir.path(), "qwen4_moe", false);
    qwen4_byte_tokenizer(dir); // writes tokenizer.json in the folder itself
    fs::create_directories(dir / "tokenizer-compat");
    fs::rename(dir / "tokenizer.json", dir / "tokenizer-compat" / "tokenizer.json");
}

TEST(TokenizeCommand, ReadsTheQwen4TokenizerInTokenizerCompat) {
    TempDir dir;
    write_qwen4_folder(dir);
    const auto run = run_macinfer({"tokenize", dir.path().string(), "Hi<|im_end|>"});
    EXPECT_EQ(run.exit_code, 0) << run.err;
    EXPECT_EQ(run.out, "72 105 " + std::to_string(kQwen4ImEndId) + " \n");
    EXPECT_EQ(run.err, "3 tokens\n");
}

TEST(TokenizeCommand, DetokenizeReadsTheQwen4TokenizerInTokenizerCompat) {
    TempDir dir;
    write_qwen4_folder(dir);
    const auto run = run_macinfer({"detokenize", dir.path().string(), "72", "105"});
    EXPECT_EQ(run.exit_code, 0) << run.err;
    EXPECT_EQ(run.out, "Hi\n");
}

// An argument that is not one whole number is not a token ID, also when it starts with one,
// such as "72 105" from a quoted list. "0x48" is 0 followed by text in base 10, and "" is no
// number at all.
TEST(TokenizeCommand, DetokenizeRefusesAnArgumentThatIsNotOneNumber) {
    TempDir dir;
    write_qwen4_folder(dir);
    for (const std::string bad : {"72 105", "0x48", ""}) {
        const auto run = run_macinfer({"detokenize", dir.path().string(), "72", bad});
        EXPECT_EQ(run.exit_code, 2) << bad;
        EXPECT_EQ(run.err, "error: \"" + bad + "\" is not a token ID\n");
        EXPECT_TRUE(run.out.empty()) << run.out;
    }
}

// A folder with no tokenizer names the file that it looked for.
TEST(TokenizeCommand, NamesTheMissingTokenizer) {
    TempDir dir;
    write_model_folder(dir.path(), "gpt_oss", false);
    const auto run = run_macinfer({"tokenize", dir.path().string(), "Hi"});
    EXPECT_EQ(run.exit_code, 1);
    EXPECT_NE(run.err.find((dir / "tokenizer.json").string()), std::string::npos) << run.err;
}

} // namespace
} // namespace macinfer::test
