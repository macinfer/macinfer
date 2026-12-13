// Tests for the arguments of `macinfer generate` and `macinfer chat` (src/cli/main.cpp). They
// run before the model loads, so a folder with only a config.json is enough.
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "cli/run_macinfer.hpp"
#include "server/model_folders.hpp"
#include "test_support.hpp"

namespace macinfer::test {
namespace {

// --seed takes one whole number. A value that only starts with one, such as "12abc", used to
// read as 12. gpt-oss reads --seed in its own code, and the other families in seed_flag().
TEST(GenerateCommand, RefusesASeedThatIsNotOneNumber) {
    for (const char* model_type :
         {"gpt_oss", "deepseek_v4", "inkling2_loop", "qwen4_moe", "glm5_next"}) {
        TempDir dir;
        write_model_folder(dir.path(), model_type, false);
        for (const std::string bad : {"12abc", "12 13", "-1", ""}) {
            const auto run = run_macinfer({"generate", dir.path().string(), "Hi", "--seed", bad});
            EXPECT_EQ(run.exit_code, 2) << model_type << " " << bad;
            EXPECT_EQ(run.err, "error: --seed needs a whole number, got \"" + bad + "\"\n")
                << model_type;
        }
    }
}

TEST(GenerateCommand, ChatRefusesASeedThatIsNotOneNumber) {
    TempDir dir;
    write_model_folder(dir.path(), "qwen4_moe", false);
    const auto run = run_macinfer({"chat", dir.path().string(), "--seed", "12abc"});
    EXPECT_EQ(run.exit_code, 2);
    EXPECT_EQ(run.err, "error: --seed needs a whole number, got \"12abc\"\n");
}

} // namespace
} // namespace macinfer::test
