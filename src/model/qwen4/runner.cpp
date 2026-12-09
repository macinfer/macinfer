// The Qwen 4 model step for generation (model/qwen4/runner.hpp; design doc: Architecture).
#include "model/qwen4/runner.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <queue>

#include "core/metallib_path.hpp"
#include "experts/repack.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/gpu_runner.hpp"
#include "model/qwen4/weights.hpp"

namespace macinfer::qwen4 {
namespace {

// The runner and the logits of the last call. The step function keeps both alive, and its
// result points into the logits until the next call.
struct Owned {
    std::unique_ptr<GpuRunner> runner;
    std::vector<float> logits;
    int top_k = 0;
};

} // namespace

void keep_top_k(std::span<float> logits, int top_k) {
    if (top_k <= 0 || static_cast<std::size_t>(top_k) >= logits.size()) {
        return;
    }
    // The top_k largest so far, smallest on top. One pass, and most logits fail the first test.
    std::priority_queue<float, std::vector<float>, std::greater<>> largest;
    for (const float value : logits) {
        if (std::isnan(value)) {
            continue;
        }
        if (largest.size() < static_cast<std::size_t>(top_k)) {
            largest.push(value);
        } else if (value > largest.top()) {
            largest.pop();
            largest.push(value);
        }
    }
    if (largest.size() < static_cast<std::size_t>(top_k)) {
        return; // fewer numbers than top_k
    }
    const float threshold = largest.top();
    for (float& value : logits) {
        if (value < threshold) {
            value = -std::numeric_limits<float>::infinity();
        }
    }
}

std::filesystem::path tokenizer_path(const std::filesystem::path& model_dir) {
    std::error_code error;
    if (std::filesystem::exists(model_dir / "tokenizer.json", error)) {
        return model_dir / "tokenizer.json";
    }
    return model_dir / "tokenizer-compat" / "tokenizer.json";
}

std::vector<std::string> missing_for_run(const std::filesystem::path& model_dir) {
    namespace fs = std::filesystem;
    std::vector<std::string> missing;
    std::error_code error;
    if (auto config = Qwen4Config::load(model_dir / "config.json"); !config) {
        missing.push_back(
            std::format("{}: {}", (model_dir / "config.json").string(), config.error().message));
    }
    for (const fs::path& file : {tokenizer_path(model_dir), model_dir / "generation_config.json"}) {
        if (!fs::exists(file, error)) {
            missing.push_back(
                std::format("{}: download it with the model's small files", file.string()));
        }
    }
    const fs::path repacked = model_dir / "macinfer";
    if (!experts::is_repacked(repacked) || !fs::exists(repacked / kNgramFile, error)) {
        missing.push_back(std::format("the repacked weights in {}: run macinfer-repack {}",
                                      repacked.string(), model_dir.string()));
    }
    const fs::path metallib = find_metallib();
    if (!fs::exists(metallib, error)) {
        missing.push_back(std::format(
            "{}: the Metal kernels, which build only with the Metal compiler of full Xcode",
            metallib.string()));
    }
    return missing;
}

Result<Runner> open_runner(const std::filesystem::path& model_dir, const RunnerOptions& options) {
    if (const auto missing = missing_for_run(model_dir); !missing.empty()) {
        std::string list;
        for (const auto& item : missing) {
            list += "\n  - " + item;
        }
        return fail(ErrorCode::NotFound, "cannot run Qwen 4 yet. Missing:{}", list);
    }
    if (options.top_k < 0) {
        return fail(ErrorCode::InvalidArgument, "top_k {} is negative", options.top_k);
    }
    GpuRunnerOptions gpu;
    gpu.cache_bytes = options.cache_bytes;
    gpu.max_context = options.max_context;
    gpu.prefetch = options.prefetch;
    gpu.shrink_cache = options.shrink_cache;
    gpu.cache_bonus = options.cache_bonus;
    gpu.rolling_copies = options.rolling_copies;
    gpu.host_bytes = options.host_bytes;
    if (options.prompt_pass_tokens > 0) {
        gpu.prompt_pass_tokens = options.prompt_pass_tokens;
    }
    auto runner = GpuRunner::open(model_dir, gpu);
    if (!runner) {
        return forward_error(runner);
    }
    auto owned = std::make_shared<Owned>();
    owned->runner = std::move(*runner);
    owned->top_k = options.top_k;
    const GpuRunner& r = *owned->runner;
    const generate::ModelStep step =
        [owned](std::span<const std::int32_t> tokens) -> Result<std::span<const float>> {
        if (tokens.empty()) {
            return fail(ErrorCode::InvalidArgument, "a model step needs at least one token");
        }
        auto read =
            tokens.size() == 1 ? owned->runner->decode(tokens[0]) : owned->runner->prompt(tokens);
        if (!read) {
            return forward_error(read);
        }
        // Skip the 1 MB copy when top-k filtering is disabled (such as greedy decoding).
        if (owned->top_k <= 0 || static_cast<std::size_t>(owned->top_k) >= read->size()) {
            return *read;
        }
        owned->logits.assign(read->begin(), read->end());
        keep_top_k(owned->logits, owned->top_k);
        return std::span<const float>(owned->logits);
    };
    return Runner{
        .step = step,
        .reset = [owned] { owned->runner->reset(); },
        .description = std::format(
            "GPU runner: {:.2f} GB of fixed weights, {:.2f} GB of expert cache, caches for {} "
            "positions, {}",
            static_cast<double>(r.fixed_bytes()) / 1e9, static_cast<double>(r.cache_bytes()) / 1e9,
            r.max_context(),
            gpu.prompt_pass_tokens > 1
                ? std::format("prompt in passes of up to {} tokens", gpu.prompt_pass_tokens)
                : std::string("prompt token by token")),
        .stats =
            [owned] {
                const auto s = owned->runner->store_stats();
                return std::format("expert cache {:.2f} GB; experts: {} hits, {} misses, {:.2f} "
                                   "GB read from the SSD",
                                   static_cast<double>(owned->runner->cache_bytes()) / 1e9, s.hits,
                                   s.misses, static_cast<double>(s.reader.bytes) / 1e9);
            },
        .cache_notes =
            [owned] {
                std::vector<std::string> notes;
                for (const experts::CacheShrink& shrink : owned->runner->take_cache_shrinks()) {
                    notes.push_back(std::format(
                        "the expert cache gave {:.2f} GB back to other apps and holds {:.2f} GB "
                        "now{}: RAM was short, the GPU spent {:.0f}% of the time waiting for "
                        "memory and macOS read {:.0f} MB back from its swap files",
                        static_cast<double>(shrink.bytes) / 1e9,
                        static_cast<double>(shrink.cache_bytes) / 1e9,
                        shrink.prompt ? ", during a prompt" : "", 100.0 * shrink.launch_share,
                        static_cast<double>(shrink.swapin_bytes) / 1e6));
                }
                return notes;
            },
        .cache_use =
            [owned] {
                const experts::StoreStats stats = owned->runner->store_stats();
                return CacheUse{.bytes = owned->runner->cache_bytes(),
                                .hits = stats.hits,
                                .misses = stats.misses};
            },
        .max_context = r.max_context(),
        .state =
            {
                .read = step,
                .position = [owned] { return owned->runner->position(); },
                .save_rolling = [owned] { return owned->runner->save_rolling(); },
                .restore_rolling =
                    [owned](std::span<const std::byte> bytes, std::int64_t position) {
                        return owned->runner->restore_rolling(bytes, position);
                    },
                .entry_bytes =
                    [owned](std::int64_t from, std::int64_t to) {
                        return owned->runner->entry_bytes(from, to);
                    },
                .save_entries =
                    [owned](std::int64_t from, std::int64_t to, std::span<std::byte> out) {
                        return owned->runner->save_entries(from, to, out);
                    },
                .restore_entries =
                    [owned](std::int64_t from, std::int64_t to, std::span<const std::byte> in) {
                        return owned->runner->restore_entries(from, to, in);
                    },
            },
    };
}

} // namespace macinfer::qwen4
