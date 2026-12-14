// Gemma 4 model step for generation (model/gemma4/runner.hpp; design doc: Architecture).
#include "model/gemma4/runner.hpp"

#include <format>
#include <memory>

#include "core/metallib_path.hpp"
#include "experts/repack.hpp"
#include "metal/device.hpp"
#include "model/gemma4/config.hpp"
#include "model/gemma4/gpu_runner.hpp"

namespace macinfer::gemma4 {
namespace {

struct Owned {
    // Device must outlive runner because GpuRunner keeps a reference to it.
    std::unique_ptr<metal::Device> device;
    std::unique_ptr<GpuRunner> runner;
    std::vector<float> logits;
};

} // namespace

std::vector<std::string> missing_for_run(const std::filesystem::path& model_dir) {
    namespace fs = std::filesystem;
    std::vector<std::string> missing;
    std::error_code error;
    if (auto config = Gemma4Config::load(model_dir / "config.json"); !config) {
        missing.push_back(
            std::format("{}: {}", (model_dir / "config.json").string(), config.error().message));
    }
    for (const fs::path& file : {model_dir / "tokenizer.json"}) {
        if (!fs::exists(file, error)) {
            missing.push_back(
                std::format("{}: download it with the model's small files", file.string()));
        }
    }
    const fs::path repacked = model_dir / "macinfer";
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
    if (const auto missing = missing_for_run(model_dir); !missing.empty()) {
        std::string list;
        for (const auto& item : missing) {
            list += "\n  - " + item;
        }
        return fail(ErrorCode::NotFound, "cannot run Gemma 4 yet. Missing:{}", list);
    }
    auto device = metal::Device::create_default();
    if (!device) {
        return forward_error(device);
    }
    auto owned = std::make_shared<Owned>();
    owned->device = std::make_unique<metal::Device>(std::move(*device));

    GpuRunnerOptions gpu;
    gpu.expert_cache_bytes = options.cache_bytes;
    gpu.max_context = options.max_context;
    gpu.shrink_cache = options.shrink_cache;
    gpu.prefetch = options.prefetch;
    gpu.prefetch_guesses = options.prefetch_guesses;
    if (options.prompt_pass_tokens > 0) {
        gpu.prefill_chunk = options.prompt_pass_tokens;
    }
    gpu.rolling_copies = options.rolling_copies;
    gpu.host_bytes = options.host_bytes;
    auto runner = GpuRunner::open(*owned->device, model_dir, gpu);
    if (!runner) {
        return forward_error(runner);
    }
    owned->runner = std::move(*runner);
    const GpuRunner& r = *owned->runner;

    const generate::ModelStep step =
        [owned](std::span<const std::int32_t> tokens) -> Result<std::span<const float>> {
        if (tokens.empty()) {
            return fail(ErrorCode::InvalidArgument, "a model step needs at least one token");
        }
        auto read = owned->runner->step(tokens);
        if (!read) {
            return forward_error(read);
        }
        owned->logits.assign(read->begin(), read->end());
        return std::span<const float>(owned->logits);
    };

    return Runner{
        .step = step,
        .reset = [owned] { owned->runner->reset(); },
        .description = std::format(
            "GPU runner: {:.2f} GB of fixed weights, {:.2f} GB of expert cache, caches for {} "
            "positions",
            static_cast<double>(r.fixed_bytes()) / 1e9,
            static_cast<double>(r.expert_cache_bytes()) / 1e9, r.max_context()),
        .stats =
            [owned] {
                const auto s = owned->runner->expert_stats();
                return std::format(
                    "expert cache {:.2f} GB; experts: {} hits ({} prefetch), {} misses, {:.2f} "
                    "GB read from the SSD",
                    static_cast<double>(owned->runner->expert_cache_bytes()) / 1e9, s.hits,
                    s.prefetch_hits, s.misses, static_cast<double>(s.reader.bytes) / 1e9);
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
                const auto s = owned->runner->expert_stats();
                return CacheUse{
                    .bytes = owned->runner->expert_cache_bytes(),
                    .hits = s.hits,
                    .misses = s.misses,
                };
            },
        .max_context = r.max_context(),
        .state =
            generate::ModelState{
                .read = step,
                .position = [owned] { return owned->runner->position(); },
                .save_rolling = [owned] { return owned->runner->save_rolling(); },
                .restore_rolling =
                    [owned](std::span<const std::byte> bytes, std::int64_t pos) {
                        return owned->runner->restore_rolling(bytes, pos);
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

} // namespace macinfer::gemma4
