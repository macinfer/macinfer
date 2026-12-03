// The measurement of `macinfer bench` (ADR-086; design doc: Profiling and benchmarks).
//
// Every run does the same work on every Mac, so that results from different Macs compare:
//
//   - It reads bench/prompts/p1024.txt as raw text, without a chat format. That is 1,024
//     tokens for gpt-oss-20b, and the count differs a little for the other tokenizers.
//   - It then writes 256 tokens with greedy sampling and no stop token, so every run writes
//     all 256, whatever the model says.
//   - The context is 4,096 positions, and the expert cache has the model's automatic size.
//     The run starts from an empty cache, so the prompt time holds the first expert reads
//     from the SSD.
//
// Memory pressure changes the numbers most: when other apps need RAM, the memory watch makes
// the expert cache smaller (ADR-056). So the result holds the cache before and after the run,
// and what macOS swapped during it, and it names the pressure.
//
// The summary line holds the version, the Mac, the model and the two speeds, so a person can
// post it as it is. The JSON object holds the same facts for an app.
#pragma once

#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>

namespace macinfer::profile {

inline constexpr int kBenchNewTokens = 256;
inline constexpr std::int64_t kBenchContext = 4096;

// bench/prompts/p1024.txt, which CMake copies into the program (bench_prompt.cpp.in). The
// file must never change, or results from different versions stop being comparable.
std::string_view bench_prompt();

// The Mac that ran the benchmark.
struct BenchMachine {
    std::string chip;            // the Metal device name, for example "Apple M5 Pro"
    int gpu_cores = 0;           // 0 when unknown
    std::uint64_t ram_bytes = 0; // 0 when unknown
    std::string macos;           // empty when unknown
};

struct BenchResult {
    std::string version; // MacInfer's version
    BenchMachine machine;
    std::string model;             // the name of the model folder
    std::string family;            // "gpt-oss", "deepseek-v4" or "inkling-2-mini"
    std::string routing;           // DeepSeek-V4 only, for example "cache bonus 0.32"
    std::uint64_t cache_bytes = 0; // the expert cache at the end, 0 when the runner has no figure
    std::uint64_t cache_start_bytes = 0; // the expert cache before the run, 0 when unknown
    std::uint64_t swap_in_bytes = 0;     // what macOS read back from its swap files in the run
    std::uint64_t swap_out_bytes = 0;    // what macOS wrote to its swap files in the run
    int prompt_tokens = 0;
    double prompt_seconds = 0; // the prompt and the first new token: the time to first token
    int new_tokens = 0;
    double decode_seconds = 0; // every new token after the first
};

// The name of a model folder in the result: the last part of its absolute path. So "." and
// "models/inkling-2-mini/" give the folder's own name, not "." or nothing.
std::string bench_model_name(const std::filesystem::path& dir);

// The rates as GenerateStats gives them: the prompt tokens over the time to first token, and
// the new tokens after the first over their time. 0 when a time is 0.
double prompt_tokens_per_second(const BenchResult& result);
double decode_tokens_per_second(const BenchResult& result);

// The memory pressure in a run, for example "the expert cache shrank from 9.00 to 7.57 GB".
// Empty when the cache kept its size. Swap traffic alone does not count: a 24 GB Mac with
// apps open swaps some GB in every run, at full speed. The memory watch shrinks the cache only
// when the GPU also waits (ADR-056), so a smaller cache shows real pressure.
std::string memory_pressure_text(const BenchResult& result);

// The Mac in one text, for example "Apple M5 Pro, 20 GPU cores, 24 GB, macOS 27.2.1". A fact
// that is unknown is left out.
std::string machine_text(const BenchMachine& machine);

// One line to post: the version, the Mac, the model, both speeds, the cache, and the memory
// pressure when there was some.
std::string bench_summary(const BenchResult& result);

// The same facts as one JSON object.
nlohmann::ordered_json bench_json(const BenchResult& result);

} // namespace macinfer::profile
