#include "model/gpt_oss/runner.hpp"

#include <format>

#include "core/metallib_path.hpp"
#include "experts/expert_file.hpp"
#include "metal/device.hpp"
#include "model/gpt_oss/config.hpp"
#include "model/gpt_oss/cpu_runner.hpp"
#include "model/gpt_oss/gpu_runner.hpp"

namespace macinfer::gpt_oss {
namespace {

// One line for the user about the expert cache, the same for both runners.
std::string cache_text(std::uint64_t fixed, std::uint64_t cache, std::uint64_t all,
                       std::int64_t context) {
    return std::format("{:.2f} GB of fixed weights, {:.2f} GB of expert cache ({:.0f}% of the "
                       "experts), KV cache for {} tokens",
                       static_cast<double>(fixed) / 1e9, static_cast<double>(cache) / 1e9,
                       100.0 * static_cast<double>(cache) / static_cast<double>(all), context);
}

std::string expert_counters(const experts::StoreStats& s) {
    return std::format(
        "experts: {} hits, {} misses, {} prefetch reads ({} used, {} evicted unused, {} "
        "cancelled, {} promoted), {:.2f} GB read from the SSD",
        s.hits, s.misses, s.prefetches, s.prefetch_hits, s.prefetch_waste, s.prefetch_cancelled,
        s.promotions, static_cast<double>(s.reader.bytes) / 1e9);
}

// The device owns nothing that the runner needs after open, but the runner's buffers came
// from it, and the GPU runner keeps a reference. The step function keeps both alive.
template <class R> struct Owned {
    metal::Device device;
    std::unique_ptr<R> runner;
};

Result<Runner> open_cpu(metal::Device device, const std::filesystem::path& model_dir,
                        const RunnerOptions& options) {
    auto owned = std::make_shared<Owned<CpuRunner>>(Owned<CpuRunner>{std::move(device), nullptr});
    auto runner = CpuRunner::open(owned->device, model_dir,
                                  {.repacked = options.repacked,
                                   .max_context = options.max_context,
                                   .expert_cache_bytes = options.expert_cache_bytes,
                                   .prefetch = options.prefetch,
                                   .prefetch_guesses = options.prefetch_guesses,
                                   .profile = options.profile,
                                   .trace = options.trace,
                                   .prefill_chunk = options.prefill_chunk > 0
                                                        ? options.prefill_chunk
                                                        : CpuRunnerOptions{}.prefill_chunk});
    if (!runner) {
        return forward_error(runner);
    }
    owned->runner = std::move(*runner);
    const auto& r = *owned->runner;
    return Runner{
        [owned](std::span<const std::int32_t> tokens) { return owned->runner->step(tokens); },
        std::format("CPU runner: {}, prompt in passes of up to {} tokens",
                    cache_text(r.fixed_bytes(), r.expert_cache_bytes(), r.expert_total_bytes(),
                               options.max_context),
                    r.prefill_chunk()),
        [owned] { return expert_counters(owned->runner->expert_stats()); }};
}

// How the GPU runner gets its experts, in a few words for the user.
std::string gpu_path_text(const GpuRunner& r) {
    if (r.resident()) {
        return "every expert in RAM: one command buffer per token";
    }
    if (r.prefetch_guesses() > 0) {
        return std::format("experts streamed with a CPU hand-off at each router, {} guesses per "
                           "layer read one layer ahead",
                           r.prefetch_guesses());
    }
    return "experts streamed with a CPU hand-off at each router, no prefetch";
}

Result<Runner> open_gpu(metal::Device device, const std::filesystem::path& model_dir,
                        const RunnerOptions& options) {
    if (options.profile != nullptr) {
        return fail(ErrorCode::Unsupported,
                    "the GPU runner writes no profile yet; use --cpu for --profile");
    }
    auto owned = std::make_shared<Owned<GpuRunner>>(Owned<GpuRunner>{std::move(device), nullptr});
    auto runner = GpuRunner::open(owned->device, model_dir,
                                  {.metallib = options.metallib,
                                   .repacked = options.repacked,
                                   .max_context = options.max_context,
                                   .expert_cache_bytes = options.expert_cache_bytes,
                                   .prefetch = options.prefetch,
                                   .prefetch_guesses = options.prefetch_guesses,
                                   .prefill_chunk = options.prefill_chunk > 0
                                                        ? options.prefill_chunk
                                                        : GpuRunnerOptions{}.prefill_chunk,
                                   .trace = options.trace});
    if (!runner) {
        return forward_error(runner);
    }
    owned->runner = std::move(*runner);
    const auto& r = *owned->runner;
    return Runner{
        [owned](std::span<const std::int32_t> tokens) { return owned->runner->step(tokens); },
        std::format(
            "GPU runner: {}, {}, {}",
            cache_text(r.fixed_bytes(), r.expert_cache_bytes(), r.expert_total_bytes(),
                       options.max_context),
            r.prefill_chunk() > 1
                ? std::format("prompt in passes of up to {} tokens on TensorOps", r.prefill_chunk())
                : std::string("prompt token by token"),
            gpu_path_text(r)),
        [owned] { return expert_counters(owned->runner->expert_stats()); }};
}

} // namespace

std::vector<std::string> missing_for_run(const std::filesystem::path& model_dir,
                                         const RunnerOptions& options) {
    std::vector<std::string> missing;
    namespace fs = std::filesystem;
    std::error_code error;
    if (auto config = GptOssConfig::load(model_dir / "config.json"); !config) {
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
    const bool repacked_ok = experts::read_expert_index(repacked / "experts.json").has_value() &&
                             fs::exists(repacked / "fixed.safetensors", error);
    if (!repacked_ok) {
        missing.push_back(std::format(
            "the repacked weights in {}: download the weights (13.8 GB for gpt-oss-20b), then "
            "run macinfer-repack {}",
            repacked.string(), model_dir.string()));
    }
    if (options.cpu) {
        return missing; // the CPU runner needs no kernels
    }
    const fs::path metallib = find_metallib(options.metallib);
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
        return fail(ErrorCode::NotFound, "cannot run gpt-oss yet. Missing:{}{}", list,
                    options.cpu ? "" : "\n  (or use --cpu: the CPU runner needs no kernels)");
    }
    auto device = metal::Device::create_default();
    if (!device) {
        return forward_error(device);
    }
    return options.cpu ? open_cpu(std::move(*device), model_dir, options)
                       : open_gpu(std::move(*device), model_dir, options);
}

} // namespace macinfer::gpt_oss
