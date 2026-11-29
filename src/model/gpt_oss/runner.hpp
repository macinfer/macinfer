// Where the gpt-oss forward pass plugs into generation (design doc: Architecture;
// milestone 3).
//
// open_runner() returns a generate::ModelStep: the function that reads tokens and returns
// the logits of the last one. By default that is the GPU runner (gpu_runner.hpp), which
// encodes the Metal kernels of the decode plan. With options.cpu it is the CPU runner
// (cpu_runner.hpp): the same plan with CPU math, which needs the repacked weights but no
// kernels.
//
// First it checks everything that a run needs and returns the list of what is missing, so
// that `macinfer generate` prints a to-do list instead of failing at the first missing
// file.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "core/error.hpp"
#include "generate/generate.hpp"
#include "profile/profile.hpp"

namespace macinfer::gpt_oss {

struct RunnerOptions {
    std::filesystem::path metallib{};     // empty: find_metallib()
    std::filesystem::path repacked{};     // the repack output; empty: <model_dir>/macinfer
    std::int64_t max_context = 8192;      // KV cache size in tokens
    std::uint64_t expert_cache_bytes = 0; // 0: as many experts as fit
    bool cpu = false;                     // the CPU runner instead of the GPU runner
    bool prefetch = true;                 // read guessed experts one layer ahead
    int prefetch_guesses = 0;             // 0: the experts of one token (ADR-006)
    profile::Writer* profile = nullptr;   // segment rows, when set
    std::filesystem::path trace{};        // routing trace (ADR-012, ADR-025)
    // Prompt tokens per pass (ADR-016, ADR-031, ADR-040). 0: the runner's own default, 2,048
    // for the GPU runner and 512 for the CPU runner.
    std::int64_t prefill_chunk = 0;
};

struct Runner {
    generate::ModelStep step;
    std::string description;            // one line for the user: the backend and its memory
    std::function<std::string()> stats; // the expert cache and read counters so far
};

// What a run still needs, one line each, in the order to fix them. Empty means ready.
std::vector<std::string> missing_for_run(const std::filesystem::path& model_dir,
                                         const RunnerOptions& options);

// The model step for generation. Fails with the missing list when a run is not possible.
Result<Runner> open_runner(const std::filesystem::path& model_dir, const RunnerOptions& options);

} // namespace macinfer::gpt_oss
