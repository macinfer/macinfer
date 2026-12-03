// Tests for the measurement of `macinfer bench` (profile/bench.hpp): the built-in prompt is
// bench/prompts/p1024.txt byte for byte, the rates match GenerateStats, and the summary line and
// the JSON object hold the facts of a run.
#include <gtest/gtest.h>

#include "core/file_io.hpp"
#include "generate/generate.hpp"
#include "profile/bench.hpp"
#include "test_support.hpp"

namespace macinfer::profile {
namespace {

// A run on the M5 Pro, with round numbers.
BenchResult example_result() {
    BenchResult result;
    result.version = "0.1.0";
    result.machine = {.chip = "Apple M5 Pro",
                      .gpu_cores = 20,
                      .ram_bytes = std::uint64_t{24} << 30,
                      .macos = "27.2.1"};
    result.model = "deepseek-v4-flash-0731";
    result.family = "deepseek-v4";
    result.routing = "cache bonus 0.32";
    result.cache_bytes = 8'570'000'000;
    result.cache_start_bytes = 8'570'000'000;
    result.swap_in_bytes = 100'000'000;
    result.swap_out_bytes = 200'000'000;
    result.prompt_tokens = 1000;
    result.prompt_seconds = 5.0;
    result.new_tokens = 256;
    result.decode_seconds = 25.5;
    return result;
}

TEST(BenchPrompt, IsTheBenchmarkPromptFile) {
    const auto file = read_text_file(test::source_dir() / "bench" / "prompts" / "p1024.txt");
    ASSERT_TRUE(file) << file.error().describe();
    EXPECT_EQ(bench_prompt(), *file) << "a changed prompt makes old results incomparable";
}

// The summary line names the folder itself, also when the path is "." or ends with a slash.
TEST(BenchModelName, IsTheNameOfTheFolder) {
    EXPECT_EQ(bench_model_name("models/inkling-2-mini"), "inkling-2-mini");
    EXPECT_EQ(bench_model_name("models/inkling-2-mini/"), "inkling-2-mini");
    EXPECT_EQ(bench_model_name("models/inkling-2-mini/."), "inkling-2-mini");
    EXPECT_EQ(bench_model_name("models/inkling-2-mini/tokenizer/.."), "inkling-2-mini");
    EXPECT_EQ(bench_model_name("."), std::filesystem::current_path().filename().string())
        << "not \".\"";
}

TEST(BenchReport, RatesMatchGenerateStats) {
    const BenchResult result = example_result();
    const generate::GenerateStats stats{.prompt_tokens = result.prompt_tokens,
                                        .new_tokens = result.new_tokens,
                                        .prefill_seconds = result.prompt_seconds,
                                        .decode_seconds = result.decode_seconds};
    EXPECT_DOUBLE_EQ(prompt_tokens_per_second(result), stats.prefill_tokens_per_second());
    EXPECT_DOUBLE_EQ(decode_tokens_per_second(result), stats.decode_tokens_per_second());
    EXPECT_DOUBLE_EQ(decode_tokens_per_second(result), 10.0) << "255 tokens in 25.5 s";
    EXPECT_EQ(decode_tokens_per_second(BenchResult{}), 0.0) << "no time, no rate";
}

TEST(BenchReport, SummaryLineHoldsTheMachineModelAndSpeeds) {
    EXPECT_EQ(bench_summary(example_result()),
              "MacInfer 0.1.0 | Apple M5 Pro, 20 GPU cores, 24 GB, macOS 27.2.1 | "
              "deepseek-v4-flash-0731, cache bonus 0.32 | prompt 200 tokens/s | "
              "decode 10.0 tokens/s | cache 8.57 GB");
}

// Swap traffic alone is no pressure, because a 24 GB Mac with apps swaps in every run. A cache
// that the memory watch made smaller is, and the summary line and the JSON name it.
TEST(BenchReport, MemoryPressureIsASmallerCache) {
    BenchResult result = example_result();
    result.swap_out_bytes = 12'000'000'000;
    EXPECT_EQ(memory_pressure_text(result), "") << "much swap, but the same cache";
    EXPECT_EQ(bench_json(result)["swap"]["out_bytes"], 12'000'000'000U) << "swap stays a fact";

    result.cache_start_bytes = 9'000'000'000;
    result.cache_bytes = 7'570'000'000;
    const std::string pressure = "the expert cache shrank from 9.00 to 7.57 GB";
    EXPECT_EQ(memory_pressure_text(result), pressure);
    EXPECT_TRUE(bench_summary(result).ends_with(" | cache 7.57 GB | memory pressure: " + pressure))
        << bench_summary(result);
    const auto json = bench_json(result);
    EXPECT_EQ(json["memory_pressure"], pressure);
    EXPECT_EQ(json["swap"]["in_bytes"], 100'000'000U);
    EXPECT_EQ(json["cache_start_bytes"], 9'000'000'000U);
}

TEST(BenchReport, UnknownFactsStayOut) {
    BenchResult result = example_result();
    result.machine = {.chip = "Apple M2"};
    result.routing.clear();
    result.cache_bytes = 0;
    EXPECT_EQ(machine_text(result.machine), "Apple M2");
    EXPECT_EQ(bench_summary(result), "MacInfer 0.1.0 | Apple M2 | deepseek-v4-flash-0731 | "
                                     "prompt 200 tokens/s | decode 10.0 tokens/s");
    const auto json = bench_json(result);
    EXPECT_TRUE(json["machine"]["gpu_cores"].is_null());
    EXPECT_TRUE(json["machine"]["ram_bytes"].is_null());
    EXPECT_TRUE(json["machine"]["macos"].is_null());
    EXPECT_TRUE(json["routing"].is_null());
    EXPECT_TRUE(json["cache_bytes"].is_null());
    EXPECT_TRUE(json["memory_pressure"].is_null());
}

TEST(BenchReport, JsonHoldsTheSameFacts) {
    const auto json = bench_json(example_result());
    EXPECT_EQ(json["version"], "0.1.0");
    EXPECT_EQ(json["machine"]["chip"], "Apple M5 Pro");
    EXPECT_EQ(json["machine"]["gpu_cores"], 20);
    EXPECT_EQ(json["machine"]["ram_bytes"], std::uint64_t{24} << 30);
    EXPECT_EQ(json["machine"]["macos"], "27.2.1");
    EXPECT_EQ(json["model"], "deepseek-v4-flash-0731");
    EXPECT_EQ(json["family"], "deepseek-v4");
    EXPECT_EQ(json["routing"], "cache bonus 0.32");
    EXPECT_EQ(json["cache_bytes"], 8'570'000'000U);
    EXPECT_EQ(json["prompt"]["tokens"], 1000);
    EXPECT_DOUBLE_EQ(json["prompt"]["tokens_per_second"].get<double>(), 200.0);
    EXPECT_EQ(json["decode"]["tokens"], 256);
    EXPECT_DOUBLE_EQ(json["decode"]["tokens_per_second"].get<double>(), 10.0);
}

} // namespace
} // namespace macinfer::profile
