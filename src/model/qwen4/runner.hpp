// Where the Qwen 4 forward pass plugs into generation (design doc: Architecture; milestone
// 11).
//
// open_runner() returns a generate::ModelStep around the GPU runner (gpu_runner.hpp): the
// function that reads tokens and returns the logits of the last one. A call with several
// tokens reads them in prompt passes, each layer for all of them at once (GpuRunner::prompt).
// Each call goes on from the position where the last one stopped, so a chat feeds only the
// tokens of each new turn.
//
// Top-k. Qwen 4's generation_config.json samples from the 20 most likely tokens, and then by
// top-p. The shared sampler has temperature and top-p only. So with top_k the step gives the
// other tokens -infinity, and the sampler gives them no weight. That is the order of
// transformers too: top-k first, then top-p. Greedy decoding stays the same.
//
// First it checks everything that a run needs and returns the list of what is missing, as the
// other runners do. So `macinfer generate` prints a to-do list instead of failing at the
// first missing file.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "core/error.hpp"
#include "generate/generate.hpp"
#include "generate/model_state.hpp"

namespace macinfer::qwen4 {

struct RunnerOptions {
    std::int64_t max_context = 8192; // capped by the model's max_position_embeddings
    std::uint64_t cache_bytes = 0;   // the expert cache; 0: the GPU runner's default
    bool prefetch = true;            // guessed expert reads (GpuRunnerOptions::prefetch)
    int top_k = 0;                   // keep the top_k most likely tokens; 0: all
    int prompt_pass_tokens = 0;      // the most tokens per prompt pass; 0: the default, 1: none
    bool shrink_cache = true; // give cache blocks back to macOS when RAM is short (gpu_runner.hpp)
    float cache_bonus = 0.0f; // cache-aware routing during decode; 0: exact router
    // The caller's RAM that the automatic expert cache leaves free (GpuRunnerOptions).
    std::size_t rolling_copies = 0;
    std::uint64_t host_bytes = 0;
};

// The expert cache's size, and its hits and misses so far, for the status of `macinfer serve`.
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
    // The position and the state copies, for the prompt reuse of `macinfer serve`. Its read
    // is the step itself: Qwen 4 has no cache-aware routing.
    generate::ModelState state;
};

// The tokenizer.json of a model folder: the folder's own, or else the one in
// tokenizer-compat/, where the release keeps it.
std::filesystem::path tokenizer_path(const std::filesystem::path& model_dir);

// What a run still needs, one line each, in the order to fix them. Empty means ready.
std::vector<std::string> missing_for_run(const std::filesystem::path& model_dir);

// The model step for generation. If a run is not possible, it fails with the missing list.
Result<Runner> open_runner(const std::filesystem::path& model_dir, const RunnerOptions& options);

// Gives every logit below the top_k-th largest -infinity, as transformers' TopKLogitsWarper
// does: a logit equal to the top_k-th one stays. NaN stays NaN. top_k 0, or not less than the
// count, keeps all.
void keep_top_k(std::span<float> logits, int top_k);

} // namespace macinfer::qwen4
