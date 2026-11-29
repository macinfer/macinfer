// Where the Inkling-2-Mini forward pass plugs into generation (design doc: Architecture,
// milestone 10).
//
// open_runner() returns a generate::ModelStep around the GPU runner (gpu_runner.hpp): the
// function that reads tokens and returns the logits of the last one. Each call goes on from
// the position where the last one stopped, so a chat can feed only the tokens of each new
// turn. A server also gets the runner's state copies (generate::ModelState), so that it can
// reuse the start of a prompt.
//
// First it checks everything that a run needs and returns the list of what is missing, as the
// other runners do. So `macinfer generate` prints a to-do list instead of failing at the
// first missing file.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "core/error.hpp"
#include "generate/generate.hpp"
#include "generate/model_state.hpp"

namespace macinfer::inkling2 {

struct RunnerOptions {
    std::filesystem::path repacked{};     // the repack output; empty: <model_dir>/macinfer
    std::int64_t max_context = 8192;      // positions that the caches of the global layers hold
    std::uint64_t expert_cache_bytes = 0; // 0: as many experts as fit
    bool shrink_cache = true; // give cache blocks back to macOS when RAM is short (gpu_runner.hpp)
    bool prefetch = true;     // read the next run's guessed experts early (gpu_runner.hpp)
    int prefetch_guesses = 0; // guesses per run; 0: the runner's default
    int prompt_pass_tokens = 0; // the most tokens per prompt pass; 0: the default, 1: none
    // The caller's RAM that the automatic expert cache leaves free (GpuRunnerOptions).
    std::size_t rolling_copies = 0;
    std::uint64_t host_bytes = 0;
};

// The expert cache's size, and its hits and misses so far, for the status of `macinfer
// serve`.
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
    // One line for each block of the expert cache that went back to macOS since the last call.
    std::function<std::vector<std::string>()> cache_notes;
    // For the status of `macinfer serve`. Call it on the thread that runs the model.
    std::function<CacheUse()> cache_use;
    std::int64_t max_context = 0;
    // The position and the state copies, for the prompt reuse of `macinfer serve` (ADR-061).
    generate::ModelState state;
};

// What a run still needs, one line each, in the order to fix them. Empty means ready.
std::vector<std::string> missing_for_run(const std::filesystem::path& model_dir,
                                         const RunnerOptions& options);

// The model step for generation. If a run is not possible, it fails with the missing list.
Result<Runner> open_runner(const std::filesystem::path& model_dir, const RunnerOptions& options);

} // namespace macinfer::inkling2
