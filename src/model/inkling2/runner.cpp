#include "model/inkling2/runner.hpp"

#include <format>
#include <memory>

#include "core/metallib_path.hpp"
#include "experts/repack.hpp"
#include "model/inkling2/config.hpp"
#include "model/inkling2/gpu_runner.hpp"

namespace macinfer::inkling2 {
namespace {

// The runner and the logits of the last call. The step function keeps both alive, and its
// result points into the logits until the next call.
struct Owned {
    std::unique_ptr<GpuRunner> runner;
    std::vector<float> logits;
};

} // namespace

std::vector<std::string> missing_for_run(const std::filesystem::path& model_dir,
                                         const RunnerOptions& options) {
    std::vector<std::string> missing;
    namespace fs = std::filesystem;
    std::error_code error;
    if (auto config = Inkling2Config::load(model_dir / "config.json"); !config) {
        missing.push_back(
            std::format("{}: {}", (model_dir / "config.json").string(), config.error().message));
    }
    for (const char* file : {"tokenizer.json", "generation_config.json"}) {
        if (!fs::exists(model_dir / file, error)) {
            missing.push_back(std::format("{}: download it with the model's small files",
                                          (model_dir / file).string()));
        }
    }
    const fs::path repacked = options.repacked.empty() ? model_dir / "macinfer" : options.repacked;
    if (!experts::is_repacked(repacked)) {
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
    const auto missing = missing_for_run(model_dir, options);
    if (!missing.empty()) {
        std::string list;
        for (const auto& item : missing) {
            list += "\n  - " + item;
        }
        return fail(ErrorCode::NotFound, "cannot run Inkling-2-Mini yet. Missing:{}", list);
    }
    auto config = Inkling2Config::load(model_dir / "config.json");
    if (!config) {
        return forward_error(config);
    }
    GpuRunnerOptions gpu;
    gpu.max_context = options.max_context;
    gpu.expert_cache_bytes = options.expert_cache_bytes;
    gpu.shrink_cache = options.shrink_cache;
    gpu.prefetch = options.prefetch;
    gpu.prefetch_guesses = options.prefetch_guesses;
    gpu.rolling_copies = options.rolling_copies;
    gpu.host_bytes = options.host_bytes;
    if (options.prompt_pass_tokens > 0) {
        gpu.prompt_pass_tokens = options.prompt_pass_tokens;
    }
    const auto repacked = options.repacked.empty() ? model_dir / "macinfer" : options.repacked;
    auto runner = GpuRunner::create(*config, repacked, gpu);
    if (!runner) {
        return forward_error(runner);
    }
    auto owned = std::make_shared<Owned>();
    owned->runner = std::move(*runner);
    owned->logits.resize(static_cast<std::size_t>(config->unpadded_vocab_size));
    auto& r = *owned->runner;
    const double slots = static_cast<double>(r.expert_slots());
    const double all = static_cast<double>(config->num_layers) * config->num_experts;
    return Runner{
        .step = [owned](std::span<const std::int32_t> tokens) -> Result<std::span<const float>> {
            if (auto done = owned->runner->prompt(tokens, owned->logits); !done) {
                return forward_error(done);
            }
            return std::span<const float>(owned->logits);
        },
        .reset = [owned] { owned->runner->reset(); },
        .description = std::format(
            "GPU runner: {:.2f} GB of fixed weights, {:.2f} GB of expert cache ({:.0f}% of the "
            "experts), caches for {} positions, {}",
            static_cast<double>(r.fixed_bytes()) / 1e9,
            static_cast<double>(r.expert_slot_bytes()) / 1e9, 100.0 * slots / all,
            options.max_context,
            gpu.prompt_pass_tokens > 1
                ? std::format("prompt in passes of up to {} tokens", gpu.prompt_pass_tokens)
                : std::string("prompt token by token")),
        .stats =
            [owned] {
                const auto s = owned->runner->expert_stats();
                return std::format("expert cache {:.2f} GB; experts: {} hits, {} misses, {:.2f} "
                                   "GB read from the SSD",
                                   static_cast<double>(owned->runner->expert_cache_bytes()) / 1e9,
                                   s.hits, s.misses, static_cast<double>(s.reader.bytes) / 1e9);
            },
        .cache_notes =
            [owned] {
                std::vector<std::string> notes;
                for (const CacheShrink& shrink : owned->runner->take_cache_shrinks()) {
                    notes.push_back(std::format(
                        "the expert cache gave {:.2f} GB back to other apps and holds {:.2f} GB "
                        "now: RAM was short, the GPU spent {:.0f}% of the time waiting for "
                        "memory and macOS read {:.0f} MB back from its swap files",
                        static_cast<double>(shrink.bytes) / 1e9,
                        static_cast<double>(shrink.cache_bytes) / 1e9, 100.0 * shrink.launch_share,
                        static_cast<double>(shrink.swapin_bytes) / 1e6));
                }
                return notes;
            },
        .cache_use =
            [owned] {
                const experts::StoreStats stats = owned->runner->expert_stats();
                return CacheUse{.bytes = owned->runner->expert_cache_bytes(),
                                .hits = stats.hits,
                                .misses = stats.misses};
            },
        .max_context = options.max_context,
        // Inkling-2-Mini has no cache-aware routing, so `read` is the step itself.
        .state =
            {
                .read = [owned](std::span<const std::int32_t> tokens)
                    -> Result<std::span<const float>> {
                    if (auto done = owned->runner->prompt(tokens, owned->logits); !done) {
                        return forward_error(done);
                    }
                    return std::span<const float>(owned->logits);
                },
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

} // namespace macinfer::inkling2
