// The summary line and the JSON object of `macinfer bench` (ADR-086; design doc: Profiling
// and benchmarks).
#include "profile/bench.hpp"

#include <format>

namespace macinfer::profile {
namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

// RAM as Apple sells it: 24 GB is 24 GiB.
std::string ram_text(std::uint64_t bytes) {
    return std::format("{:.0f} GB", static_cast<double>(bytes) / kGiB);
}

// Cache sizes in decimal gigabytes, as the runners print them.
double decimal_gb(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1e9;
}

} // namespace

std::string bench_model_name(const std::filesystem::path& dir) {
    std::error_code error;
    std::filesystem::path path = std::filesystem::absolute(dir, error);
    if (error) {
        path = dir;
    }
    // "/m/x/." and "/m/x/" become "/m/x/", which has no file name: the folder is its parent.
    path = path.lexically_normal();
    if (!path.has_filename()) {
        path = path.parent_path();
    }
    return path.filename().string();
}

double prompt_tokens_per_second(const BenchResult& result) {
    return result.prompt_seconds > 0 ? result.prompt_tokens / result.prompt_seconds : 0.0;
}

double decode_tokens_per_second(const BenchResult& result) {
    return result.decode_seconds > 0 && result.new_tokens > 1
               ? (result.new_tokens - 1) / result.decode_seconds
               : 0.0;
}

std::string memory_pressure_text(const BenchResult& result) {
    if (result.cache_start_bytes == 0 || result.cache_bytes == 0 ||
        result.cache_bytes >= result.cache_start_bytes) {
        return {};
    }
    return std::format("the expert cache shrank from {:.2f} to {:.2f} GB",
                       decimal_gb(result.cache_start_bytes), decimal_gb(result.cache_bytes));
}

std::string machine_text(const BenchMachine& machine) {
    std::string text = machine.chip.empty() ? "unknown Mac" : machine.chip;
    if (machine.gpu_cores > 0) {
        text += std::format(", {} GPU cores", machine.gpu_cores);
    }
    if (machine.ram_bytes > 0) {
        text += ", " + ram_text(machine.ram_bytes);
    }
    if (!machine.macos.empty()) {
        text += ", macOS " + machine.macos;
    }
    return text;
}

std::string bench_summary(const BenchResult& result) {
    std::string line = std::format("MacInfer {} | {} | {}", result.version,
                                   machine_text(result.machine), result.model);
    if (!result.routing.empty()) {
        line += ", " + result.routing;
    }
    line += std::format(" | prompt {:.0f} tokens/s | decode {:.1f} tokens/s",
                        prompt_tokens_per_second(result), decode_tokens_per_second(result));
    if (result.cache_bytes > 0) {
        line += std::format(" | cache {:.2f} GB", decimal_gb(result.cache_bytes));
    }
    if (const std::string pressure = memory_pressure_text(result); !pressure.empty()) {
        line += " | memory pressure: " + pressure;
    }
    return line;
}

nlohmann::ordered_json bench_json(const BenchResult& result) {
    nlohmann::ordered_json machine = {{"chip", result.machine.chip}};
    machine["gpu_cores"] = result.machine.gpu_cores > 0
                               ? nlohmann::ordered_json(result.machine.gpu_cores)
                               : nlohmann::ordered_json();
    machine["ram_bytes"] = result.machine.ram_bytes > 0
                               ? nlohmann::ordered_json(result.machine.ram_bytes)
                               : nlohmann::ordered_json();
    machine["macos"] = result.machine.macos.empty() ? nlohmann::ordered_json()
                                                    : nlohmann::ordered_json(result.machine.macos);
    nlohmann::ordered_json json = {{"version", result.version},
                                   {"machine", std::move(machine)},
                                   {"model", result.model},
                                   {"family", result.family}};
    json["routing"] =
        result.routing.empty() ? nlohmann::ordered_json() : nlohmann::ordered_json(result.routing);
    json["cache_bytes"] = result.cache_bytes > 0 ? nlohmann::ordered_json(result.cache_bytes)
                                                 : nlohmann::ordered_json();
    json["cache_start_bytes"] = result.cache_start_bytes > 0
                                    ? nlohmann::ordered_json(result.cache_start_bytes)
                                    : nlohmann::ordered_json();
    json["swap"] = {{"in_bytes", result.swap_in_bytes}, {"out_bytes", result.swap_out_bytes}};
    const std::string pressure = memory_pressure_text(result);
    json["memory_pressure"] =
        pressure.empty() ? nlohmann::ordered_json() : nlohmann::ordered_json(pressure);
    json["prompt"] = {{"tokens", result.prompt_tokens},
                      {"seconds", result.prompt_seconds},
                      {"tokens_per_second", prompt_tokens_per_second(result)}};
    json["decode"] = {{"tokens", result.new_tokens},
                      {"seconds", result.decode_seconds},
                      {"tokens_per_second", decode_tokens_per_second(result)}};
    return json;
}

} // namespace macinfer::profile
