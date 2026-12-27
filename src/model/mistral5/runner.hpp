// Mistral 5 model step for generation (design doc: Architecture).
//
// open_runner() wraps GpuRunner into a generate::ModelStep and generate::ModelState so CLI
// generation, chat, and `macinfer serve` can run Mistral 5 through the shared generation loop.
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

namespace macinfer::mistral5 {

struct RunnerOptions {
    std::int64_t max_context = 8192;
    std::uint64_t cache_bytes = 0;
    bool shrink_cache = true;
    bool prefetch = true;
    int prefetch_guesses = 0;
    int prompt_pass_tokens = 0;
    float cache_bonus = 0.0f;
    std::size_t rolling_copies = 0;
    std::uint64_t host_bytes = 0;
};

struct CacheUse {
    std::uint64_t bytes = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
};

struct Runner {
    generate::ModelStep step;
    std::function<void()> reset;
    std::string description;
    std::function<std::string()> stats;
    std::function<std::vector<std::string>()> cache_notes;
    std::function<CacheUse()> cache_use;
    std::int64_t max_context = 0;
    generate::ModelState state;
};

std::vector<std::string> missing_for_run(const std::filesystem::path& model_dir);
Result<Runner> open_runner(const std::filesystem::path& model_dir, const RunnerOptions& options);

} // namespace macinfer::mistral5
