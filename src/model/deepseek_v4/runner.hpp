// Where the DeepSeek-V4 forward pass plugs into generation (design doc: Architecture).
//
// open_runner() returns a generate::ModelStep around the GPU runner (gpu_runner.hpp): the
// function that reads tokens and returns the logits of the last one. Several tokens go
// through GpuRunner::prompt(), which reads them in passes (ADR-053), and one token through
// the same call, which then runs one decode step. Each call goes on from the position where
// the last one stopped, so a chat can feed only the tokens of each new turn.
//
// First it checks everything that a run needs and returns the list of what is missing, as
// the gpt-oss runner does, so that `macinfer generate` prints a to-do list instead of failing
// at the first missing file.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "core/error.hpp"
#include "generate/generate.hpp"
#include "generate/model_state.hpp"

namespace macinfer::deepseek_v4 {

struct RunnerOptions {
    std::filesystem::path repacked{};     // the repack output; empty: <model_dir>/macinfer
    std::int64_t max_context = 8192;      // positions that the caches hold
    std::uint64_t expert_cache_bytes = 0; // 0: as many experts as fit
    bool prefetch = true;                 // read guessed experts one layer ahead (ADR-049)
    int prefetch_guesses = 0;             // 0: the runner's default
    int prompt_pass_tokens = 0;           // the most tokens per prompt pass; 0: the default
    bool shrink_cache = true;      // give cache blocks back to macOS when RAM is short (ADR-056)
    std::filesystem::path trace{}; // a routing trace of each decoded token; empty: none
    float cache_bonus = 0.0f;      // cache-aware routing (ADR-057); 0: the exact router
};

// The expert cache's size, and its hits and misses so far.
struct CacheUse {
    std::uint64_t bytes = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
};

struct Runner {
    generate::ModelStep step;
    std::function<void()> reset;        // starts a new sequence at position 0
    std::string description;            // one line for the user: the backend and its memory
    std::function<std::string()> stats; // the expert cache and read counters so far
    // One line for each block of the expert cache that went back to macOS since the last
    // call (ADR-056), for the user. Empty when nothing changed.
    std::function<std::vector<std::string>()> cache_notes;
    // For the status of `macinfer serve`. Call it on the thread that runs the model.
    std::function<CacheUse()> cache_use;
    std::int64_t max_context = 0;
    // Position and state copies, for the prompt reuse of `macinfer serve`.
    generate::ModelState state;
};

// What a run still needs, one line each, in the order to fix them. Empty means ready.
std::vector<std::string> missing_for_run(const std::filesystem::path& model_dir,
                                         const RunnerOptions& options);

// The model step for generation. Fails with the missing list when a run is not possible.
Result<Runner> open_runner(const std::filesystem::path& model_dir, const RunnerOptions& options);

} // namespace macinfer::deepseek_v4
